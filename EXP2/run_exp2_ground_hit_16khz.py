#!/usr/bin/env python3
"""Exp. 2 Unified Exact 16 kHz Ground-Hit Evaluator (eth_normal_hit champion_physx_v2.pt)
on the EXACT SAME 640 held-out Zone-HighClear128 trials (128 d=0 + 512 Zone A/B/C1/C2) as Exp. 1 v3.

All physical laws, robot USD (21.4696 kg / 21.485 kg PhysX), 16 kHz PhysX (dt = 6.25e-5 s),
64-string AXFORCE80 racket, 1.524 m suspended net, V37 drag (k = 0.0254423 m^-1), t = 0
simultaneous launch & move, initial spawn offsets, and Go2 69% SoC BMS guard are IDENTICAL
to Ours (Jump-Smash). Ground Hit uses its native RK4 predictor to intercept along the SAME
falling shuttlecock arc inside its downstream comfortable height envelope z* in [0.78, 1.30] m.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any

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
NET_X_M = 1.50


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return [round(100.0 * max(0.0, c - h), 2), round(100.0 * min(1.0, c + h), 2)]


def summarize_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def rate(key: str) -> dict[str, Any]:
        k = sum(1 for r in rows if r[key])
        return {"k": k, "n": n, "pct": round(100.0 * k / n, 2), "ci95": wilson_ci_pct(k, n)}

    def stat(vals: list[float], nd: int = 3) -> dict[str, Any]:
        arr = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
        if not arr:
            return {"n": 0, "mean": None, "std": None, "median": None}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "n": int(len(a)),
            "mean": round(float(a.mean()), nd),
            "std": round(float(a.std(ddof=0)), nd),
            "median": round(float(np.median(a)), nd),
        }

    hit_rows = [r for r in rows if r["HR"]]
    lrs_rows = [r for r in rows if r["LRS"]]
    return {
        "n": n,
        "HR": rate("HR"),
        "LRS": rate("LRS"),
        "DSR": rate("DSR"),
        "DSR_steep10": rate("DSR_steep10"),
        "CSSR_rel": rate("CSSR_rel"),
        "bms_safe": rate("bms_safe"),
        "z_hit_m": stat([r["z_hit_m"] for r in hit_rows], 4),
        "t_int_s": stat([r["t_int_s"] for r in hit_rows], 4),
        "theta_out_deg": stat([r["theta_out_deg"] for r in hit_rows], 2),
        "v_out_mps": stat([r["v_out_mps"] for r in hit_rows], 3),
        "d_land_m": stat([r["d_land_m"] for r in lrs_rows], 3),
        "T_opp_s": stat([r["T_opp_s"] for r in lrs_rows], 4),
        "t_post_hit_s": stat([r["t_post_hit_s"] for r in lrs_rows], 4),
        "body_falls": sum(1 for r in rows if r["body_landing"]),
        "robot_net_faults": sum(1 for r in rows if r["robot_net_fault"]),
        "shuttle_net_hits": sum(1 for r in rows if r["HR"] and r["shuttle_net_contact"]),
        "peak_sum12_tau_nm_max": round(max(float(r["peak_sum12_tau_nm"]) for r in rows), 1),
    }


def main() -> None:
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--aim-x", type=float, default=2.88)
    ap.add_argument("--aim-y", type=float, default=0.00)
    ap.add_argument("--goal-id", type=int, default=3)
    ap.add_argument("--z-min", type=float, default=0.78)
    ap.add_argument("--z-max", type=float, default=1.30)
    ap.add_argument("--z-sweet", type=float, default=1.22)
    ap.add_argument("--ckpt", type=Path, default=ETH_CKPT)
    ap.add_argument("--use-ema", action="store_true")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--output", type=Path, required=True)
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
    from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4, full_racket_cfg

    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)
    args.output.mkdir(parents=True, exist_ok=True)

    # Load exact held-out HighClear128 serves (dt_clear = 1.05 s, identical to Exp. 1 v3)
    js_ck = torch.load(JS_CKPT, map_location="cpu", weights_only=False)
    src_p = Path(js_ck["metadata"]["init_policy_checkpoint"]["path"])
    src = torch.load(src_p, map_location="cpu", weights_only=False)
    _, _, cases_raw, _ = resolve_task_contract(src, src_p, execution_root=exec_root, root=exec_root)
    hc128 = convert_cases_to_highclear_batch(cases_raw, dt_clear_s=1.05, handoff_slice_rem_s=None, flight_time_mode="add_dt")

    # Load exact 640 trial specs from Exp. 1 v3 (128 d=0 anchor + 512 Zone A/B/C1/C2)
    d0_ref = json.loads((EXP1_DIR / "results_sim_highclear_v3/M0_d0_anchor/episodes.json").read_text())["episodes"]
    z_ref = json.loads((EXP1_DIR / "results_sim_highclear_v3/M_ours_sim/episodes.json").read_text())["episodes"]
    all_trials = []
    for e in d0_ref + z_ref:
        all_trials.append({
            "trial_global_idx": int(e["trial_global_idx"]),
            "zone_key": str(e["zone_key"]),
            "zone_label": str(e["zone_label"]),
            "case_idx": int(e["case_idx"]),
            "case_id": str(e["case_id"]),
            "panel": str(e["panel"]),
            "spawn_dir": str(e["spawn_dir"]),
            "spawn_phi_deg": float(e["spawn_phi_deg"]),
            "d_xy_m": float(e["d_xy_m"]),
            "delta_xy_m": [float(e["delta_xy_m"][0]), float(e["delta_xy_m"][1])],
            "start_xy_m": [float(e["start_xy_m"][0]), float(e["start_xy_m"][1])],
            "anchor_xy_m": [float(e["anchor_xy_m"][0]), float(e["anchor_xy_m"][1])],
            "flight_time_s": float(e["flight_time_s"]),
        })

    actor, cfg, _ = load_actor_from_checkpoint(args.ckpt, str(device), use_ema=args.use_ema)
    cfg.targets.target_z_range_m = (float(args.z_min), float(args.z_max))
    robot_usd = resolve_robot_usd_path(cfg)

    batch_size = int(args.batch_size)
    fr_cfg = full_racket_cfg(num_envs=batch_size, physics_dt=6.25e-5)
    fr_cfg.robot.spawn.usd_path = str(robot_usd)
    if cfg.robot.use_badminton_ready_arm_default:
        for i, qv in enumerate(cfg.robot.badminton_ready_arm_rad):
            fr_cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)
    fr_cfg.sim.device = str(device)
    fr_cfg.episode_length_s = 4.80
    fr_cfg.seed = 882072

    init_cases = [hc128[i % len(hc128)] for i in range(batch_size)]
    env = FullRacketEnvV4(fr_cfg, cases=init_cases)
    env.court_config["rally_preparation_seconds"] = 0.0

    jids = list(env.joint_ids)
    all_ids = torch.arange(batch_size, dtype=torch.long, device=device)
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
    bms_guard = Go2BMS69SoCGuard(batch_size, leg_ids, device, dt_s=0.01)
    mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())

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
        x_axis = torch.tensor([1.0, 0.0, 0.0], device=device).expand(batch_size, -1)
        scales18 = torch.cat((
            torch.full((12,), cfg.robot.leg_action_scale_rad, device=device),
            torch.full((6,), cfg.robot.arm_action_scale_rad, device=device),
        ))

        planner = MocapNormalHitCommandPlanner(
            batch_size, cfg,
            target_height_z_m=float(args.z_sweet),
            aim_opponent_xy_m=(float(args.aim_x), float(args.aim_y)),
            device=device,
        )
        planner.set_tactical_goal(goal_id=int(args.goal_id), external_target_landing_xy=(float(args.aim_x), float(args.aim_y)))

        results_ep: list[dict[str, Any]] = []
        n_batches = (len(all_trials) + batch_size - 1) // batch_size
        t_start = time.perf_counter()

        for bi in range(n_batches):
            batch = all_trials[bi * batch_size : (bi + 1) * batch_size]
            n_real = len(batch)
            b_cases = [hc128[tr["case_idx"]] for tr in batch]
            if n_real < batch_size:
                b_cases = b_cases + [b_cases[-1]] * (batch_size - n_real)

            env.cases = b_cases
            env.reset()
            bms_guard.reset()
            planner.reset()
            planner.set_tactical_goal(goal_id=int(args.goal_id), external_target_landing_xy=(float(args.aim_x), float(args.aim_y)))

            root = env.robot.data.default_root_state.clone()
            root[:, :3] += env.scene.env_origins
            ready_arr = np.zeros((batch_size, 2), dtype=np.float32)
            for i in range(batch_size):
                tr = batch[i] if i < n_real else batch[-1]
                root[i, 0] = env.scene.env_origins[i, 0] + float(tr["start_xy_m"][0])
                root[i, 1] = env.scene.env_origins[i, 1] + float(tr["start_xy_m"][1])
                ready_arr[i] = tr["anchor_xy_m"]
            env.robot.write_root_state_to_sim(root, env_ids=all_ids)
            env.sim.forward()
            planner.set_ready_pos_xy(ready_arr)

            prev_act18 = torch.zeros((batch_size, ACT_DIM), device=device)
            active_real = torch.zeros(batch_size, dtype=torch.bool, device=device)
            active_real[:n_real] = True

            t_b = time.perf_counter()
            for step in range(390):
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
                bms_guard.update(env.robot.data.applied_torque, active_mask=active_real & env.rally.in_play)

                if step >= 220 and bool((env.launch_done[:n_real] & (~env.rally.in_play[:n_real])).all()):
                    break

            cursor = len(env.rally_records)
            env._inside_step = True
            try:
                env.reset_time_outs[:] = True
                env._reset_idx(all_ids)
            finally:
                env._inside_step = False
            recs = {int(r["env_id"]): r for r in env.rally_records[cursor:]}

            b_lrs = 0
            for i in range(n_real):
                tr = batch[i]
                r = recs[i]
                cp = r.get("contact_point_m") or [float("nan")] * 3
                vel_o = r.get("outgoing_velocity_mps") or [float("nan")] * 3
                land = r.get("first_landing_m") or [float("nan")] * 2
                ct = float(r.get("contact_time_s", float("nan")))
                xt = float(r.get("crossing_time_s", float("nan")))
                lt = float(r.get("first_landing_time_s", float("nan")))
                cp_ok = all(math.isfinite(float(x)) for x in cp)
                vel_ok = all(math.isfinite(float(x)) for x in vel_o) and bool(r.get("released", False))
                land_ok = all(math.isfinite(float(x)) for x in land)
                bg = bool(r.get("jump", {}).get("body_landing", False))
                rn = bool(r.get("robot_net_fault", False))
                bn = bool(r.get("shuttle_net_contact", False))
                vh = bool(r.get("legal_initial_contact", False) and r.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
                lx = float(land[0]) if land_ok else float("nan")
                ly = float(land[1]) if land_ok else float("nan")
                in_singles = land_ok and (NET_X_M <= lx <= 8.20) and (abs(ly) <= 2.59)
                lrs = bool(vh and r.get("crossed_net", False) and (not bn) and (not rn) and (not bg) and in_singles)
                v_mag = math.sqrt(sum(float(x) ** 2 for x in vel_o)) if (vh and vel_ok) else float("nan")
                th_deg = math.degrees(math.atan2(float(vel_o[2]), math.hypot(float(vel_o[0]), float(vel_o[1])))) if (vh and vel_ok) else float("nan")
                dsr = bool(lrs and math.isfinite(th_deg) and th_deg < 0.0)
                dsr10 = bool(lrs and math.isfinite(th_deg) and th_deg <= -10.0)
                in_smash_box = land_ok and (2.00 <= lx <= 4.00) and (abs(ly) <= 1.00)
                cssr_rel = bool(dsr and in_smash_box)
                t_opp = (lt - xt) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
                t_post = (lt - ct) if (lrs and math.isfinite(lt) and math.isfinite(ct) and lt >= ct) else None
                d_land = (lx - NET_X_M) if lrs else None
                pk = float(bms_guard.peak_sum12_nm[i].item())
                gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
                b_lrs += int(lrs)
                results_ep.append({
                    **tr,
                    "method": args.tag,
                    "HR": vh,
                    "LRS": lrs,
                    "DSR": dsr,
                    "DSR_steep10": dsr10,
                    "CSSR_rel": cssr_rel,
                    "bms_safe": bok,
                    "peak_sum12_tau_nm": round(pk, 1),
                    "max_cont_gt230nm_ms": round(gt, 1),
                    "body_landing": bg,
                    "robot_net_fault": rn,
                    "shuttle_net_contact": bn,
                    "contact_point_m": [round(float(x), 4) for x in cp] if cp_ok else None,
                    "z_hit_m": round(float(cp[2]), 4) if vh else None,
                    "t_int_s": round(ct, 4) if (vh and math.isfinite(ct)) else None,
                    "crossing_time_s": round(xt, 4) if math.isfinite(xt) else None,
                    "first_landing_time_s": round(lt, 4) if math.isfinite(lt) else None,
                    "theta_out_deg": round(th_deg, 2) if math.isfinite(th_deg) else None,
                    "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                    "first_landing_m": [round(lx, 3), round(ly, 3)] if land_ok else None,
                    "d_land_m": round(d_land, 3) if d_land is not None else None,
                    "T_opp_s": round(t_opp, 4) if t_opp is not None else None,
                    "t_post_hit_s": round(t_post, 4) if t_post is not None else None,
                })
            print(f"  [batch {bi+1}/{n_batches}] n={n_real} LRS={b_lrs}/{n_real} ({100*b_lrs/n_real:.1f}%) wall={time.perf_counter()-t_b:.1f}s", flush=True)

    by_zone = {}
    for zk in ("d0_anchor", "zone_a_micro", "zone_b_approach", "zone_c1_extend", "zone_c2_outer"):
        by_zone[zk] = summarize_block([r for r in results_ep if r["zone_key"] == zk])
    abc1 = [r for r in results_ep if r["zone_key"] in ("zone_a_micro", "zone_b_approach", "zone_c1_extend")]
    ab = [r for r in results_ep if r["zone_key"] in ("zone_a_micro", "zone_b_approach")]
    summary = {
        "schema": "exp2-tactical-comparison-v1",
        "tag": args.tag,
        "modality": "ground_hit",
        "ckpt": str(args.ckpt),
        "use_ema": bool(args.use_ema),
        "aim_xy_m": [float(args.aim_x), float(args.aim_y)],
        "goal_id": int(args.goal_id),
        "z_range_m": [float(args.z_min), float(args.z_max)],
        "z_sweet_m": float(args.z_sweet),
        "physics_dt_s": 6.25e-5,
        "physx_mass_kg": round(mass_kg, 4),
        "wall_s": round(time.perf_counter() - t_start, 1),
        "by_zone": by_zone,
        "overall_ab_256": summarize_block(ab),
        "overall_abc1_384": summarize_block(abc1),
        "overall_all_640": summarize_block(results_ep),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"summary": summary, "episodes": results_ep}, indent=2) + "\n")
    print(f"\n[DONE {args.tag}] wall={summary['wall_s']}s | ABC1 LRS={summary['overall_abc1_384']['LRS']['pct']}% DSR={summary['overall_abc1_384']['DSR']['pct']}% BMS={summary['overall_all_640']['bms_safe']['pct']}%", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
