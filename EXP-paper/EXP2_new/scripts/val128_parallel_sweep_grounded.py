#!/usr/bin/env python3
"""Vectorized 512-env (8 configs x 64 val128 serves) EXACT 16 kHz calibration sweep for Grounded Whole-Body Hit."""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
EXPERIMENTS_DIR = Path("/home/autodrive/LZQW/experiments")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
E2_DIR = EXPERIMENTS_DIR / "E2_clean_move_highjump_c5"
MOVE_ROOT = EXPERIMENTS_DIR / "move_to_takeoff_jumpspike"
for _p in (str(SCRIPTS_DIR), str(REAL_ROOT), str(EXPERIMENTS_DIR), str(EXP1_DIR), str(E2_DIR), str(MOVE_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

NET_X_M = 1.50
BRIDGE_V5_CKPT = E2_DIR / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt"
DEFAULT_ETH_CKPT = EXPERIMENTS_DIR / "eth_normal_hit/runs/champion_physx_real_L41/champion_physx_real_L41.pt"


def main() -> None:
    from isaaclab.app import AppLauncher
    from real_shuttle_trajectories import REAL_SHUTTLE_AERO_LENGTH_M, convert_cases_to_real_highclear_batch
    from eval_grounded_common_target import classify_episode_outcome, summarize_episodes

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_ETH_CKPT)
    ap.add_argument("--val-spec", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json"))
    ap.add_argument("--aero-length-m", type=float, default=REAL_SHUTTLE_AERO_LENGTH_M)
    ap.add_argument("--dt-clear", type=float, default=1.05)
    ap.add_argument("--aim-xs", type=str, default="2.45,2.68,2.95,3.25,3.55,3.85,4.15,4.45")
    ap.add_argument("--aim-ys", type=str, default=None, help="Optional comma-separated aim_y matching --aim-xs")
    ap.add_argument("--aim-y", type=float, default=0.18)
    ap.add_argument("--z-sweet", type=float, default=1.26)
    ap.add_argument("--n-serves", type=int, default=64)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    import torch
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from clean_highjump_controller import Go2BMS69SoCGuard
    from eth_normal_hit.config import resolve_robot_usd_path
    from eth_normal_hit.deployment_adapter import MocapNormalHitCommandPlanner
    from eth_normal_hit.eval_eth_normal_hit import load_actor_from_checkpoint
    from eth_normal_hit.models import ACT_DIM
    from eth_normal_hit.shuttle_perception import quat_inverse_rotate, quat_rotate
    from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4, full_racket_cfg

    drag_k = 1.0 / float(args.aero_length_m)
    device = torch.device("cuda:0")
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(DEFAULT_G07_EXECUTION_ROOT.resolve())
    args.output.mkdir(parents=True, exist_ok=True)

    b_meta = torch.load(BRIDGE_V5_CKPT, map_location="cpu", weights_only=False)
    ready_x = float(b_meta["anchor_xy_m"][0]) + 0.144
    ready_y = float(b_meta["anchor_xy_m"][1])

    val256_all = json.loads(args.val_spec.read_text())["cases"]
    half = args.n_serves // 2
    cases_raw = [c for c in val256_all if c["panel"] == "A"][:half] + [c for c in val256_all if c["panel"] == "B"][:half]
    hc = convert_cases_to_real_highclear_batch(
        cases_raw, dt_clear_s=float(args.dt_clear), handoff_slice_rem_s=None,
        drag_k=drag_k, flight_time_mode="add_dt", intercept_x_override=1.10,
    )

    aim_xs = [float(x.strip()) for x in args.aim_xs.split(",")]
    aim_ys = [float(y.strip()) for y in args.aim_ys.split(",")] if args.aim_ys else [float(args.aim_y)] * len(aim_xs)
    assert len(aim_ys) == len(aim_xs)
    K = len(aim_xs)
    N = K * len(hc)
    print(f"[Parallel Grounded Sweep 16kHz L=4.1m] ckpt={args.ckpt.name} K={K} x {len(hc)} = {N} envs, pairs={list(zip(aim_xs, aim_ys))}", flush=True)

    actor, cfg, _ = load_actor_from_checkpoint(args.ckpt, str(device), use_ema=False)
    cfg.targets.target_z_range_m = (0.78, 1.34)
    cfg.targets.shuttle_physics_mode = "eth_real"
    cfg.targets.eth_aero_length_range_m = (float(args.aero_length_m), float(args.aero_length_m))
    cfg.mocap.mocap_latency_steps = 1
    robot_usd = resolve_robot_usd_path(cfg)

    fr_cfg = full_racket_cfg(num_envs=N, physics_dt=6.25e-5)
    fr_cfg.robot.spawn.usd_path = str(robot_usd)
    if cfg.robot.use_badminton_ready_arm_default:
        for i, qv in enumerate(cfg.robot.badminton_ready_arm_rad):
            fr_cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)
    fr_cfg.sim.device = str(device)
    fr_cfg.episode_length_s = 4.80
    fr_cfg.seed = 882072
    fr_cfg.drag_k_per_m = float(drag_k)

    all_cases = [hc[i % len(hc)] for i in range(N)]
    env = FullRacketEnvV4(fr_cfg, cases=all_cases)
    env.court_config["rally_preparation_seconds"] = 0.0

    jids = list(env.joint_ids)
    all_ids = torch.arange(N, dtype=torch.long, device=device)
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

    bms_guard = Go2BMS69SoCGuard(N, jids[:12], device, dt_s=0.01)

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
        default_q18 = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
        limits18 = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
        x_axis = torch.tensor([1.0, 0.0, 0.0], device=device).expand(N, -1)
        scales18 = torch.cat((
            torch.full((12,), cfg.robot.leg_action_scale_rad, device=device),
            torch.full((6,), cfg.robot.arm_action_scale_rad, device=device),
        ))

        aim_xy_all = np.zeros((N, 2), dtype=np.float32)
        for k_i, (ax, ay) in enumerate(zip(aim_xs, aim_ys)):
            aim_xy_all[k_i * len(hc) : (k_i + 1) * len(hc), 0] = ax
            aim_xy_all[k_i * len(hc) : (k_i + 1) * len(hc), 1] = ay

        planner = MocapNormalHitCommandPlanner(N, cfg, target_height_z_m=float(args.z_sweet), device=device)
        assert abs(planner.drag_k - drag_k) < 1e-12
        env.cases = all_cases
        env.reset()
        bms_guard.reset()
        planner.reset()
        planner.set_tactical_goal(goal_id=1, external_target_landing_xy=aim_xy_all)

        root = env.robot.data.default_root_state.clone()
        root[:, :3] += env.scene.env_origins
        root[:, 0] = env.scene.env_origins[:, 0] + ready_x
        root[:, 1] = env.scene.env_origins[:, 1] + ready_y
        env.robot.write_root_state_to_sim(root, env_ids=all_ids)
        env.sim.forward()
        planner.set_ready_pos_xy((ready_x, ready_y))

        prev_act18 = torch.zeros((N, ACT_DIM), device=device)
        active_all = torch.ones(N, dtype=torch.bool, device=device)
        feet_at_hit = torch.full((N,), -1, dtype=torch.long, device=device)
        hit_logged = torch.zeros(N, dtype=torch.bool, device=device)
        v_check_prev = None
        drag_verified = False
        t0 = time.perf_counter()

        for step in range(410):
            if (not drag_verified) and bool(env.launch_done[0]):
                v0_now = env.shuttle.data.root_lin_vel_w[0].cpu().numpy()
                if v_check_prev is None:
                    v_check_prev = v0_now.copy()
                else:
                    a_meas = (v0_now - v_check_prev) / 0.01
                    v_mid = 0.5 * (v0_now + v_check_prev)
                    a_drag = a_meas - np.array([0.0, 0.0, -9.81])
                    k_meas = float(-np.dot(a_drag, v_mid) / max(np.linalg.norm(v_mid) ** 3, 1e-6))
                    print(f"  [PHYSICS AUDIT] k_meas={k_meas:.5f} m^-1 (L={1.0/k_meas:.2f} m)", flush=True)
                    drag_verified = True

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

            newly_hit = env.rally.had_contact & (~hit_logged)
            if bool(newly_hit.any()):
                feet_at_hit = torch.where(newly_hit, foot_c.sum(dim=-1).long(), feet_at_hit)
                hit_logged |= newly_hit

            ball_pos_c = env.shuttle.data.root_pos_w - env.scene.env_origins
            ball_vis = env.ball_observation_enabled & (~env.rally.had_contact)
            plan = planner.step(
                dt_s=0.01, now_s=now_s, ball_pos_court=ball_pos_c, ball_present=ball_vis,
                ball_vel_court=None, base_pos_court=base_pos_c, base_vel_xy=base_vel_w[:, :2], add_noise=False,
            )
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
                d.joint_pos[:, env.joint_ids] - default_q18.unsqueeze(0),
                d.joint_vel[:, env.joint_ids], prev_act18, foot_c,
                rkt_p_b, rkt_n_b, rkt_v_b, ball_p_b, ball_v_b, m_pres_f,
                (ball_p_b - rkt_p_b) * m_pres_f, (ball_v_b - rkt_v_b) * m_pres_f,
                rel_p, cmd_n, cmd_v, t_rem, vis_f,
            ), dim=-1)
            raw = actor.mean_action(actor_obs).clamp(-cfg.robot.action_clip, cfg.robot.action_clip)
            prev_act18.copy_(raw)
            q_tgt = (default_q18.unsqueeze(0) + scales18.unsqueeze(0) * raw).clamp(limits18[:, 0], limits18[:, 1])
            norm_act = 2.0 * (q_tgt - limits18[:, 0]) / (limits18[:, 1] - limits18[:, 0]).clamp_min(1e-6) - 1.0
            env.step(norm_act.clamp(-1.0, 1.0))
            bms_guard.update(env.robot.data.applied_torque, active_mask=active_all & env.rally.in_play)
            if step >= 220 and bool((env.launch_done & (~env.rally.in_play)).all()):
                break

        cursor = len(env.rally_records)
        env._inside_step = True
        try:
            env.reset_time_outs[:] = True
            env._reset_idx(all_ids)
        finally:
            env._inside_step = False
        recs = {int(r["env_id"]): r for r in env.rally_records[cursor:]}

    wall_s = round(time.perf_counter() - t0, 1)
    summary_all: list[dict[str, Any]] = []
    episodes_by_cfg: dict[str, list[dict[str, Any]]] = {}
    for k_i, (ax, ay) in enumerate(zip(aim_xs, aim_ys)):
        tag = f"gh_x{ax:.2f}_y{ay:+.2f}"
        eps: list[dict[str, Any]] = []
        for s_i in range(len(hc)):
            lane = k_i * len(hc) + s_i
            r = recs[lane]
            cp = r.get("contact_point_m") or [float("nan")] * 3
            vel_o = r.get("outgoing_velocity_mps") or [float("nan")] * 3
            land = r.get("first_landing_m") or [float("nan")] * 2
            ct = float(r.get("contact_time_s", float("nan")))
            rt = float(r.get("release_time_s", float("nan")))
            xt = float(r.get("crossing_time_s", float("nan")))
            lt = float(r.get("first_landing_time_s", float("nan")))
            released = bool(r.get("released", False))
            cp_ok = all(math.isfinite(float(x)) for x in cp)
            vel_ok = all(math.isfinite(float(x)) for x in vel_o) and released
            land_ok = all(math.isfinite(float(x)) for x in land)
            bg = bool(r.get("jump", {}).get("body_landing", False))
            rn = bool(r.get("robot_net_fault", False))
            bn = bool(r.get("shuttle_net_contact", False))
            vh = bool(r.get("legal_initial_contact", False) and r.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
            lx = float(land[0]) if land_ok else float("nan")
            ly = float(land[1]) if land_ok else float("nan")
            pk = float(bms_guard.peak_sum12_nm[lane].item())
            gt = float(bms_guard.max_gt230_s[lane].item()) * 1000.0
            bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
            lrs, in_tgt, outcome = classify_episode_outcome(
                valid_hit=vh, released=released, crossed_net=bool(r.get("crossed_net", False)),
                shuttle_net_contact=bn, robot_net_fault=rn, body_landing=bg, bms_safe=bok,
                land_ok=land_ok, lx=lx, ly=ly, box=None,
            )
            v_mag = math.sqrt(sum(float(x) ** 2 for x in vel_o)) if (vh and vel_ok) else float("nan")
            th_deg = math.degrees(math.atan2(float(vel_o[2]), math.hypot(float(vel_o[0]), float(vel_o[1])))) if (vh and vel_ok) else float("nan")
            t_fl = round(1000.0 * (lt - rt), 2) if (lrs and math.isfinite(lt) and math.isfinite(rt) and lt >= rt) else None
            t_net = round(1000.0 * (lt - xt), 2) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
            eps.append({
                "serve_idx": s_i, "case_id": hc[s_i]["case_id"], "panel": hc[s_i]["panel"],
                "aim_x": ax, "aim_y": ay,
                "HR": vh, "LRS": lrs, "in_target": in_tgt, "outcome": outcome, "bms_safe": bok,
                "feet_at_hit": int(feet_at_hit[lane].item()),
                "z_hit_m": round(float(cp[2]), 4) if vh else None,
                "theta_out_deg": round(th_deg, 2) if math.isfinite(th_deg) else None,
                "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                "first_landing_m": [round(lx, 3), round(ly, 3)] if land_ok else None,
                "d_land_m": round(lx - NET_X_M, 3) if lrs else None,
                "T_flight_ms": t_fl, "T_net_ms": t_net,
            })
        s = summarize_episodes(eps, box=None)
        s["aim_x"] = ax
        s["aim_y"] = ay
        s["ckpt"] = str(args.ckpt)
        summary_all.append(s)
        episodes_by_cfg[tag] = eps
        in_a = sum(1 for e in eps if e["LRS"] and 3.00 <= e["first_landing_m"][0] <= 3.80 and -0.60 <= e["first_landing_m"][1] <= 0.60)
        in_b = sum(1 for e in eps if e["LRS"] and 3.80 <= e["first_landing_m"][0] <= 4.60 and -0.60 <= e["first_landing_m"][1] <= 0.60)
        print(
            f"  [x={ax:.2f},y={ay:+.2f}] LRS={s['LRS_pct']:5.1f}% inA={in_a}/64 inB={in_b}/64 "
            f"x={s['x_land_m']['mean']}±{s['x_land_m']['std']} y={s['y_land_m']['mean']}±{s['y_land_m']['std']} "
            f"th={s['theta_out_deg']['mean']} v={s['v_out_mps']['mean']} T_fl={s['T_flight_ms']['mean']}ms",
            flush=True,
        )

    (args.output / "parallel_summary.json").write_text(json.dumps({"wall_s": wall_s, "configs": summary_all}, indent=2) + "\n")
    (args.output / "parallel_episodes.json").write_text(json.dumps(episodes_by_cfg) + "\n")
    print(f"[DONE Parallel Grounded Sweep] wall={wall_s}s saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
