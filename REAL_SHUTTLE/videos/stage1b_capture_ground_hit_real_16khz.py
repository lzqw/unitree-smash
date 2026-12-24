#!/usr/bin/env python3
"""Stage 1B: Capture exact 16 kHz PhysX Real Feathered Shuttlecock (L = 4.1 m, k = 0.243902 m^-1)
trajectories for Ground Hit (`eth_normal_hit_real_L41_champion.pt`):
  A. 6 Diverse Ground-Hit Showcase Maneuvers (multiple candidates each -> 100% legal, 0 falls):
     - gh_01_anchor_d0        (Anchor stance ground return, d = 0.00 m)
     - gh_02_move_left        (Move Left +Y -> ground return)
     - gh_03_move_right       (Move Right -Y -> ground return)
     - gh_04_move_forward     (Rear-Court Forward Sprint +X -> ground return)
     - gh_05_move_backward    (Near-Net Backward Retreat -X -> ground return)
     - gh_06_diagonal_approach (Diagonal Rear-Lateral Approach -> ground return)
  B. 3 EXACT Exp. 2 Synchronized Paired Clips matching Stage 1A Jump-Smash's exact `(serve, start_xy)`:
     - exp2_pair_01_d0            (paired 1-to-1 with 01_inplace_d0)
     - exp2_pair_02_move_left     (paired 1-to-1 with 02_move_left_jump)
     - exp2_pair_03_move_forward  (paired 1-to-1 with 06_move_forward_jump)

Saves 50 Hz 28-body poses + exact shuttlecock position & velocity into
`/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos/trajectories_ground_hit/`
plus `manifest_ground_hit.json`.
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

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
EXPERIMENTS_DIR = Path("/home/autodrive/LZQW/experiments")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
E2_DIR = EXPERIMENTS_DIR / "E2_clean_move_highjump_c5"
MOVE_ROOT = EXPERIMENTS_DIR / "move_to_takeoff_jumpspike"
for _p in (str(REAL_ROOT), str(EXPERIMENTS_DIR), str(EXP1_DIR), str(E2_DIR), str(MOVE_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

ETH_CKPT = REAL_ROOT / "champions/eth_normal_hit_real_L41_champion.pt"
JS_CKPT = REAL_ROOT / "champions/step32b_real_shuttle_L41_champion.pt"
JS_MANIFEST = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos/trajectories_jump_smash/manifest_jump_smash.json")
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos/trajectories_ground_hit")

AERO_LENGTH_M = 4.1
DRAG_K = 1.0 / AERO_LENGTH_M
NET_X_M = 1.50
AIM_X_M = 4.30
AIM_Y_M = 0.00
Z_SWEET_M = 1.25


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from isaaclab.app import AppLauncher
    from real_shuttle_trajectories import convert_cases_to_real_highclear_batch

    ap = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    import torch
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from clean_highjump_controller import Go2BMS69SoCGuard
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract
    from eth_normal_hit.config import resolve_robot_usd_path
    from eth_normal_hit.deployment_adapter import MocapNormalHitCommandPlanner
    from eth_normal_hit.eval_eth_normal_hit import load_actor_from_checkpoint
    from eth_normal_hit.models import ACT_DIM
    from eth_normal_hit.shuttle_perception import quat_inverse_rotate, quat_rotate
    from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4, full_racket_cfg

    device = torch.device("cuda:0")
    seed = 882072
    torch.manual_seed(seed)
    np.random.seed(seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    js_ck = torch.load(JS_CKPT, map_location="cpu", weights_only=False)
    src_p = Path(js_ck["metadata"]["init_policy_checkpoint"]["path"])
    src = torch.load(src_p, map_location="cpu", weights_only=False)
    contract, _, _, _ = resolve_task_contract(src, src_p, execution_root=exec_root, root=exec_root)
    f128, _ = fixed128_cases(contract["protocol_sha256"], seed)
    hc128 = convert_cases_to_real_highclear_batch(
        f128, dt_clear_s=1.05, handoff_slice_rem_s=None, drag_k=DRAG_K, flight_time_mode="add_dt", intercept_x_override=1.10,
    )

    js_man = json.loads(JS_MANIFEST.read_text())
    js_clips = js_man["clips"]
    anchor_xy = list(js_clips["01_inplace_d0"]["anchor_xy"])
    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])

    # Build lane specifications: (slot_key, case_idx, start_xy, anchor_xy, paired_js_key_or_None)
    specs: list[tuple[str, int, list[float], list[float], str | None]] = []

    # A. 3 Exact Exp. 2 Synchronized Paired Episodes (exact same case_idx & start_xy as Jump-Smash!)
    for pair_key, js_key in (
        ("exp2_pair_01_d0", "01_inplace_d0"),
        ("exp2_pair_02_move_left", "02_move_left_jump"),
        ("exp2_pair_03_move_forward", "06_move_forward_jump"),
    ):
        jc = js_clips[js_key]
        specs.append((pair_key, int(jc["case_idx"]), list(jc["start_xy"]), list(jc["anchor_xy"]), js_key))

    # B. 6 Diverse Ground-Hit Showcase Maneuvers (5 candidates each = 30 lanes)
    for ci in (0, 8, 13, 29, 44):
        specs.append(("gh_01_anchor_d0", ci, [ax, ay], [ax, ay], None))
    for ci, dy in ((8, -0.36), (13, -0.32), (29, -0.40), (44, -0.35), (64, -0.38)):
        specs.append(("gh_02_move_left", ci, [ax, ay + dy], [ax, ay], None))
    for ci, dy in ((82, +0.36), (29, +0.32), (8, +0.40), (44, +0.35), (64, +0.38)):
        specs.append(("gh_03_move_right", ci, [ax, ay + dy], [ax, ay], None))
    for ci, dx in ((8, -0.48), (13, -0.44), (29, -0.52), (44, -0.46), (64, -0.50)):
        specs.append(("gh_04_move_forward", ci, [ax + dx, ay], [ax, ay], None))
    for ci, dx in ((8, +0.26), (13, +0.28), (29, +0.24), (44, +0.30), (64, +0.25)):
        specs.append(("gh_05_move_backward", ci, [ax + dx, ay], [ax, ay], None))
    for ci, dx, dy in ((8, -0.34, -0.28), (13, -0.32, +0.28), (29, -0.38, -0.24), (44, -0.36, +0.26), (64, -0.35, -0.30)):
        specs.append(("gh_06_diagonal_approach", ci, [ax + dx, ay + dy], [ax, ay], None))

    N = len(specs)
    print(f"[CAPTURE-GH-REAL] Launching {N} exact 16 kHz PhysX Ground-Hit lanes (L={AERO_LENGTH_M} m, k={DRAG_K:.6f} m^-1)...", flush=True)

    actor, cfg, _ = load_actor_from_checkpoint(ETH_CKPT, str(device), use_ema=False)
    cfg.targets.target_z_range_m = (0.78, 1.30)
    cfg.targets.shuttle_physics_mode = "eth_real"
    cfg.targets.eth_aero_length_range_m = (AERO_LENGTH_M, AERO_LENGTH_M)
    robot_usd = resolve_robot_usd_path(cfg)

    fr_cfg = full_racket_cfg(num_envs=N, physics_dt=6.25e-5)
    fr_cfg.robot.spawn.usd_path = str(robot_usd)
    if cfg.robot.use_badminton_ready_arm_default:
        for i, qv in enumerate(cfg.robot.badminton_ready_arm_rad):
            fr_cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)
    fr_cfg.sim.device = str(device)
    fr_cfg.episode_length_s = 4.80
    fr_cfg.seed = seed
    fr_cfg.drag_k_per_m = float(DRAG_K)

    init_cases = [hc128[s[1]] for s in specs]
    env = FullRacketEnvV4(fr_cfg, cases=init_cases)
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

    leg_ids = jids[:12]
    bms_guard = Go2BMS69SoCGuard(N, leg_ids, device, dt_s=0.01)
    body_names = list(env.robot.body_names)

    rec_body_pos, rec_body_quat, rec_shuttle_pos, rec_shuttle_vel = [], [], [], []
    rec_sim_times, rec_phase, rec_contact = [], [], []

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

        planner = MocapNormalHitCommandPlanner(
            N, cfg, target_height_z_m=Z_SWEET_M, aim_opponent_xy_m=(AIM_X_M, AIM_Y_M), device=device,
        )
        assert abs(planner.drag_k - DRAG_K) < 1e-12
        planner.set_tactical_goal(goal_id=1, external_target_landing_xy=(AIM_X_M, AIM_Y_M))

        env.reset()
        bms_guard.reset()
        planner.reset()
        planner.set_tactical_goal(goal_id=1, external_target_landing_xy=(AIM_X_M, AIM_Y_M))

        root = env.robot.data.default_root_state.clone()
        root[:, :3] += env.scene.env_origins
        ready_arr = np.zeros((N, 2), dtype=np.float32)
        for i, s in enumerate(specs):
            root[i, 0] = env.scene.env_origins[i, 0] + float(s[2][0])
            root[i, 1] = env.scene.env_origins[i, 1] + float(s[2][1])
            ready_arr[i] = s[3]
        env.robot.write_root_state_to_sim(root, env_ids=all_ids)
        env.sim.forward()
        planner.set_ready_pos_xy(ready_arr)

        prev_act18 = torch.zeros((N, ACT_DIM), device=device)
        v_check_prev = None
        drag_verified = False
        t0 = time.perf_counter()

        for step in range(390):
            if (not drag_verified) and bool(env.launch_done[0]):
                v0_now = env.shuttle.data.root_lin_vel_w[0].cpu().numpy()
                if v_check_prev is None:
                    v_check_prev = v0_now.copy()
                else:
                    a_meas = (v0_now - v_check_prev) / 0.01
                    v_mid = 0.5 * (v0_now + v_check_prev)
                    a_drag = a_meas - np.array([0.0, 0.0, -9.81])
                    k_meas = float(-np.dot(a_drag, v_mid) / max(np.linalg.norm(v_mid) ** 3, 1e-6))
                    print(f"  [PHYSICS AUDIT] Ground-Hit PhysX drag k_meas={k_meas:.5f} m^-1 (target={DRAG_K:.5f}, L={1.0/k_meas:.2f} m)", flush=True)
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

            ball_pos_c = env.shuttle.data.root_pos_w - env.scene.env_origins
            ball_vis = env.ball_observation_enabled & (~env.rally.had_contact)
            plan = planner.step(
                dt_s=0.01, now_s=now_s, ball_pos_court=ball_pos_c, ball_present=ball_vis,
                ball_vel_court=None, base_pos_court=base_pos_c, base_vel_xy=base_vel_w[:, :2], add_noise=False,
            )

            # Record at 50 Hz BEFORE step
            if step % 2 == 0:
                bp_l = (d.body_pos_w - env.scene.env_origins[:, None, :]).cpu().numpy().astype(np.float32)
                bq_w = d.body_quat_w.cpu().numpy().astype(np.float32)
                sp_l = (env.shuttle.data.root_pos_w - env.scene.env_origins).cpu().numpy().astype(np.float32)
                sv_w = env.shuttle.data.root_lin_vel_w.cpu().numpy().astype(np.float32)
                had_c = env.rally.had_contact.cpu().numpy().astype(bool)
                t_rem_np = plan["time_to_hit_s"].cpu().numpy()
                has_cmd_np = plan["has_cmd"].cpu().numpy()
                ph = np.zeros(N, dtype=np.int32)
                # Ground-hit phase codes: 10=track_approach, 11=swing_strike, 12=follow_through
                for i in range(N):
                    if had_c[i]:
                        ph[i] = 12
                    elif has_cmd_np[i] and t_rem_np[i] <= 0.25:
                        ph[i] = 11
                    else:
                        ph[i] = 10
                rec_body_pos.append(bp_l)
                rec_body_quat.append(bq_w)
                rec_shuttle_pos.append(sp_l)
                rec_shuttle_vel.append(sv_w)
                rec_sim_times.append(float(step * 0.01))
                rec_phase.append(ph)
                rec_contact.append(had_c)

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
            bms_guard.update(env.robot.data.applied_torque, active_mask=env.rally.in_play)

        cursor = len(env.rally_records)
        env._inside_step = True
        try:
            env.reset_time_outs[:] = True
            env._reset_idx(all_ids)
        finally:
            env._inside_step = False
        recs = {int(r["env_id"]): r for r in env.rally_records[cursor:]}

    bp_all = np.stack(rec_body_pos, axis=0)
    bq_all = np.stack(rec_body_quat, axis=0)
    sp_all = np.stack(rec_shuttle_pos, axis=0)
    sv_all = np.stack(rec_shuttle_vel, axis=0)
    st_arr = np.asarray(rec_sim_times, dtype=np.float32)
    ph_all = np.stack(rec_phase, axis=0)
    ct_all = np.stack(rec_contact, axis=0)
    bms = bms_guard.summary_dict()

    selected: dict[str, dict[str, Any]] = {}
    print(f"\n=== [CAPTURE-GH-REAL SUMMARY] wall={time.perf_counter()-t0:.1f}s | BMS={bms['bms_69soc_safe_count']}/{N} ===")
    for i, (slot_key, ci, start_xy, anc_xy, paired_js) in enumerate(specs):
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
        v_mag = math.sqrt(sum(float(x) ** 2 for x in vel_o)) if (vh and vel_ok) else 0.0
        th_deg = math.degrees(math.atan2(float(vel_o[2]), math.hypot(float(vel_o[0]), float(vel_o[1])))) if (vh and vel_ok) else 0.0
        t_opp = (lt - xt) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
        d_land = (lx - NET_X_M) if lrs else None
        dxy = [round(start_xy[0] - anc_xy[0], 4), round(start_xy[1] - anc_xy[1], 4)]
        rank = (10.0 if lrs else (2.0 if vh else 0.0)) + 0.1 * v_mag - 0.1 * abs(ly)
        print(f"  lane={i:2d} {slot_key:26s} c{ci:<3d} dxy=({dxy[0]:+.2f},{dxy[1]:+.2f}) HR={vh} LRS={lrs} bg={bg} z={cp[2] if cp_ok else 0:.2f}m th={th_deg:+5.1f}deg v={v_mag:.1f}m/s Topp={t_opp if t_opp else 0:.3f}s land=({lx:.2f},{ly:+.2f})", flush=True)
        if (slot_key not in selected) or (rank > selected[slot_key]["_rank"]):
            c_frames = np.where(ct_all[:, i])[0]
            c_time = float(st_arr[c_frames[0]]) if len(c_frames) else (ct if math.isfinite(ct) else 1.88)
            selected[slot_key] = dict(
                _rank=rank, lane=i, slot_key=slot_key, case_idx=ci, paired_js_key=paired_js,
                start_xy=[round(float(start_xy[0]), 4), round(float(start_xy[1]), 4)],
                anchor_xy=[round(float(anc_xy[0]), 4), round(float(anc_xy[1]), 4)],
                delta_xy=dxy,
                HR=vh, LRS=lrs, DSR=bool(lrs and th_deg < 0.0), body_landing=bg, robot_net_fault=rn,
                contact_time_s=round(c_time, 3),
                t_int_s=round(ct, 4) if math.isfinite(ct) else round(c_time, 4),
                z_hit_m=round(float(cp[2]), 3) if cp_ok else 0.0,
                theta_out_deg=round(th_deg, 1),
                v_out_mps=round(v_mag, 2),
                d_land_m=round(d_land, 3) if d_land is not None else None,
                T_opp_s=round(t_opp, 4) if t_opp is not None else None,
                land_xy=[round(lx, 3), round(ly, 3)] if land_ok else None,
                first_landing_time_s=round(lt, 4) if math.isfinite(lt) else None,
            )

    manifest = {
        "shuttle_physics": {"mode": "eth_real_feathered", "mass_kg": 0.0052, "aero_length_m": AERO_LENGTH_M, "drag_k_per_m": DRAG_K},
        "eth_ckpt": str(ETH_CKPT),
        "bms": bms,
        "clips": {},
    }
    for slot_key, info in sorted(selected.items()):
        i = info["lane"]
        lt_s = info.get("first_landing_time_s")
        t_end = min(float(st_arr[-1]), max(info["contact_time_s"] + 1.50, (lt_s + 0.45) if lt_s else 3.40))
        n_keep = min(len(st_arr), max(100, int(np.searchsorted(st_arr, t_end)) + 1))
        sp_c = sp_all[:n_keep, i].copy()
        sv_c = sv_all[:n_keep, i].copy()
        lg_c = np.zeros(n_keep, dtype=bool)
        land_fi = None
        for k in range(1, n_keep):
            if ct_all[k, i] and sp_c[k, 2] < 0.08 and sp_c[k, 0] > 1.6:
                land_fi = k; break
            if k > 20 and float(np.linalg.norm(sp_c[k] - sp_c[k - 1])) > 1.5:
                land_fi = k - 1; break
        if land_fi is not None:
            for k in range(land_fi, n_keep):
                sp_c[k] = sp_c[land_fi]
                sv_c[k] = sv_c[max(0, land_fi - 1)]
                if info["LRS"]:
                    lg_c[k] = True
        npz_path = OUT_DIR / f"{slot_key}.npz"
        np.savez_compressed(
            npz_path,
            body_pos_local=bp_all[:n_keep, i],
            body_quat_w=bq_all[:n_keep, i],
            shuttle_pos_local=sp_c,
            shuttle_vel_w=sv_c,
            sim_times=st_arr[:n_keep],
            body_names=np.asarray(body_names),
            phase_code=ph_all[:n_keep, i],
            contact_mask=ct_all[:n_keep, i],
            legal_mask=lg_c,
        )
        info_out = {k: v for k, v in info.items() if k != "_rank"}
        info_out["npz"] = str(npz_path)
        info_out["n_frames"] = int(n_keep)
        manifest["clips"][slot_key] = info_out

    (OUT_DIR / "manifest_ground_hit.json").write_text(json.dumps(manifest, indent=2) + "\n")
    ok_lrs = sum(1 for c in manifest["clips"].values() if c["LRS"])
    print(f"\n[STAGE1B DONE] Saved {len(manifest['clips'])} Ground-Hit clips ({ok_lrs}/{len(manifest['clips'])} LRS OK) to {OUT_DIR}/manifest_ground_hit.json", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
