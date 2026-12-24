#!/usr/bin/env python3
"""Quick 3-lane exact 16 kHz Ground-Hit capture to lock a 100% LRS-True paired clip
for Exp. 2 Split-Screen Pair 2 (exact same serve + start_xy as Jump-Smash 03_move_right_jump / 08_move_backward_retreat)."""
from __future__ import annotations

import argparse, json, math, os, signal, sys, time, traceback
from pathlib import Path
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
GH_MANIFEST = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos/trajectories_ground_hit/manifest_ground_hit.json")
OUT_DIR = GH_MANIFEST.parent
DRAG_K = 1.0 / 4.1
NET_X_M = 1.50


def main() -> None:
    from isaaclab.app import AppLauncher
    from real_shuttle_trajectories import convert_cases_to_real_highclear_batch
    ap = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(ap); args = ap.parse_args()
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

    device = torch.device("cuda:0"); seed = 882072; torch.manual_seed(seed); np.random.seed(seed)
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
    js_clips = json.loads(JS_MANIFEST.read_text())["clips"]
    specs = [
        ("exp2_pair_02_move_right", "03_move_right_jump", 4.30),
        ("exp2_pair_02_retreat", "08_move_backward_retreat", 4.30),
        ("exp2_pair_02_move_left_nom", "02_move_left_jump", 3.90),
    ]
    N = len(specs)

    actor, cfg, _ = load_actor_from_checkpoint(ETH_CKPT, str(device), use_ema=False)
    cfg.targets.target_z_range_m = (0.78, 1.30)
    cfg.targets.shuttle_physics_mode = "eth_real"
    cfg.targets.eth_aero_length_range_m = (4.1, 4.1)
    fr_cfg = full_racket_cfg(num_envs=N, physics_dt=6.25e-5)
    fr_cfg.robot.spawn.usd_path = str(resolve_robot_usd_path(cfg))
    if cfg.robot.use_badminton_ready_arm_default:
        for i, qv in enumerate(cfg.robot.badminton_ready_arm_rad):
            fr_cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)
    fr_cfg.sim.device = str(device); fr_cfg.episode_length_s = 4.80; fr_cfg.seed = seed; fr_cfg.drag_k_per_m = DRAG_K

    env = FullRacketEnvV4(fr_cfg, cases=[hc128[int(js_clips[s[1]]["case_idx"])] for s in specs])
    env.court_config["rally_preparation_seconds"] = 0.0
    jids = list(env.joint_ids); all_ids = torch.arange(N, dtype=torch.long, device=device)
    eff = env.robot.data.joint_effort_limits.clone(); vel = env.robot.data.joint_vel_limits.clone()
    kp = env.robot.data.joint_stiffness.clone(); kd = env.robot.data.joint_damping.clone()
    eff[:, jids[:8]] = cfg.robot.go2_hip_thigh_effort_nm; eff[:, jids[8:12]] = cfg.robot.go2_calf_effort_nm
    vel[:, jids[:8]] = cfg.robot.go2_hip_thigh_vel_rad_s; vel[:, jids[8:12]] = cfg.robot.go2_calf_vel_rad_s
    kp[:, jids[:12]] = cfg.robot.go2_kp; kd[:, jids[:12]] = cfg.robot.go2_kd
    if cfg.robot.piper_real_caps:
        eff[:, jids[12:]] = torch.tensor(cfg.robot.piper_effort_nm, device=device)[None, :]
        vel[:, jids[12:]] = torch.tensor(cfg.robot.piper_vel_rad_s, device=device)[None, :]
    kp[:, jids[12:]] = cfg.robot.piper_kp; kd[:, jids[12:]] = cfg.robot.piper_kd
    bms_guard = Go2BMS69SoCGuard(N, jids[:12], device, dt_s=0.01)
    body_names = list(env.robot.body_names)

    rec_bp, rec_bq, rec_sp, rec_sv, rec_st, rec_ph, rec_ct = [], [], [], [], [], [], []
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
        _, fn_ord = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        snames = list(env.feet_contact.body_names)
        sperm = torch.tensor([snames.index(nm) for nm in fn_ord], dtype=torch.long, device=device)
        dq18 = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
        lim18 = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
        x_axis = torch.tensor([1.0, 0.0, 0.0], device=device).expand(N, -1)
        sc18 = torch.cat((torch.full((12,), cfg.robot.leg_action_scale_rad, device=device), torch.full((6,), cfg.robot.arm_action_scale_rad, device=device)))

        planner = MocapNormalHitCommandPlanner(N, cfg, target_height_z_m=1.25, aim_opponent_xy_m=(4.30, 0.0), device=device)
        env.reset(); bms_guard.reset(); planner.reset()
        planner.set_tactical_goal(goal_id=1, external_target_landing_xy=(4.30, 0.0))
        # Lane 2 uses aim_x = 3.90 m
        planner.aim_xy[2, 0] = 3.90
        root = env.robot.data.default_root_state.clone(); root[:, :3] += env.scene.env_origins
        r_arr = np.zeros((N, 2), dtype=np.float32)
        for i, (_, jk, _) in enumerate(specs):
            jc = js_clips[jk]
            root[i, 0] = env.scene.env_origins[i, 0] + float(jc["start_xy"][0])
            root[i, 1] = env.scene.env_origins[i, 1] + float(jc["start_xy"][1])
            r_arr[i] = jc["anchor_xy"]
        env.robot.write_root_state_to_sim(root, env_ids=all_ids); env.sim.forward()
        planner.set_ready_pos_xy(r_arr)

        prev_act18 = torch.zeros((N, ACT_DIM), device=device)
        for step in range(380):
            now_s = env.episode_length_buf.float() * env.step_dt
            d = env.robot.data
            bp_c = d.root_pos_w - env.scene.env_origins; bq = d.root_link_quat_w; ow = d.root_com_ang_vel_w
            bv_w = d.root_com_lin_vel_w - torch.linalg.cross(ow, quat_rotate(bq, d.body_com_pos_b[:, 0]))
            vb = quat_inverse_rotate(bq, bv_w); wb = quat_inverse_rotate(bq, ow)
            fw = quat_rotate(bq, x_axis); hxy = fw[:, :2] / fw[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
            ep_c = d.body_link_pos_w[:, env.racket_body_id] - env.scene.env_origins; eq = d.body_link_quat_w[:, env.racket_body_id]
            en_c = quat_rotate(eq, x_axis); ev_c = d.body_link_lin_vel_w[:, env.racket_body_id]
            rp_b = quat_inverse_rotate(bq, ep_c - bp_c); rn_b = quat_inverse_rotate(bq, en_c); rv_b = quat_inverse_rotate(bq, ev_c)
            fc = (env.feet_contact.data.net_forces_w.norm(dim=-1)[:, sperm] > 1.0).float()
            ball_c = env.shuttle.data.root_pos_w - env.scene.env_origins; bvis = env.ball_observation_enabled & (~env.rally.had_contact)
            plan = planner.step(dt_s=0.01, now_s=now_s, ball_pos_court=ball_c, ball_present=bvis, ball_vel_court=None, base_pos_court=bp_c, base_vel_xy=bv_w[:, :2], add_noise=False)
            if step % 2 == 0:
                rec_bp.append((d.body_pos_w - env.scene.env_origins[:, None, :]).cpu().numpy().astype(np.float32))
                rec_bq.append(d.body_quat_w.cpu().numpy().astype(np.float32))
                rec_sp.append(ball_c.cpu().numpy().astype(np.float32))
                rec_sv.append(env.shuttle.data.root_lin_vel_w.cpu().numpy().astype(np.float32))
                rec_st.append(float(step * 0.01))
                hc_np = env.rally.had_contact.cpu().numpy().astype(bool)
                tr_np = plan["time_to_hit_s"].cpu().numpy(); has_np = plan["has_cmd"].cpu().numpy()
                rec_ph.append(np.array([12 if hc_np[k] else (11 if (has_np[k] and tr_np[k] <= 0.25) else 10) for k in range(N)], dtype=np.int32))
                rec_ct.append(hc_np)
            mp = plan["mocap_present"].float().unsqueeze(-1)
            bpb = quat_inverse_rotate(bq, plan["mocap_pos_court"] - bp_c) * mp; bvb = quat_inverse_rotate(bq, plan["mocap_vel_court"]) * mp
            vf = plan["has_cmd"].float().unsqueeze(-1)
            obs_a = torch.cat((vb, wb, d.projected_gravity_b, hxy, bp_c[:, :2], d.joint_pos[:, env.joint_ids] - dq18.unsqueeze(0), d.joint_vel[:, env.joint_ids], prev_act18, fc, rp_b, rn_b, rv_b, bpb, bvb, mp, (bpb - rp_b) * mp, (bvb - rv_b) * mp, quat_inverse_rotate(bq, plan["cmd_pos_court"] - ep_c) * vf, quat_inverse_rotate(bq, plan["cmd_normal_court"]) * vf, quat_inverse_rotate(bq, plan["cmd_vel_court"]) * vf, plan["time_to_hit_s"].clamp(-0.6, 2.5).unsqueeze(-1) * vf, vf), dim=-1)
            raw = actor.mean_action(obs_a).clamp(-cfg.robot.action_clip, cfg.robot.action_clip); prev_act18.copy_(raw)
            qt = (dq18.unsqueeze(0) + sc18.unsqueeze(0) * raw).clamp(lim18[:, 0], lim18[:, 1])
            env.step((2.0 * (qt - lim18[:, 0]) / (lim18[:, 1] - lim18[:, 0]).clamp_min(1e-6) - 1.0).clamp(-1.0, 1.0))
            bms_guard.update(env.robot.data.applied_torque, active_mask=env.rally.in_play)
        cursor = len(env.rally_records)
        env._inside_step = True
        try:
            env.reset_time_outs[:] = True; env._reset_idx(all_ids)
        finally:
            env._inside_step = False
        recs = {int(r["env_id"]): r for r in env.rally_records[cursor:]}

    bp_all = np.stack(rec_bp, 0); bq_all = np.stack(rec_bq, 0); sp_all = np.stack(rec_sp, 0)
    sv_all = np.stack(rec_sv, 0); st_arr = np.asarray(rec_st, np.float32); ph_all = np.stack(rec_ph, 0); ct_all = np.stack(rec_ct, 0)
    gh_man = json.loads(GH_MANIFEST.read_text())

    for i, (sk, jk, ax_aim) in enumerate(specs):
        r = recs[i]; jc = js_clips[jk]
        cp = r.get("contact_point_m") or [float("nan")] * 3
        vo = r.get("outgoing_velocity_mps") or [float("nan")] * 3
        ld = r.get("first_landing_m") or [float("nan")] * 2
        ct = float(r.get("contact_time_s", float("nan"))); xt = float(r.get("crossing_time_s", float("nan"))); lt = float(r.get("first_landing_time_s", float("nan")))
        cp_ok = all(math.isfinite(float(x)) for x in cp); vo_ok = all(math.isfinite(float(x)) for x in vo) and bool(r.get("released", False))
        ld_ok = all(math.isfinite(float(x)) for x in ld)
        bg = bool(r.get("jump", {}).get("body_landing", False)); rn = bool(r.get("robot_net_fault", False)); bn = bool(r.get("shuttle_net_contact", False))
        vh = bool(r.get("legal_initial_contact", False) and r.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
        lx, ly = (float(ld[0]), float(ld[1])) if ld_ok else (float("nan"), float("nan"))
        lrs = bool(vh and r.get("crossed_net", False) and (not bn) and (not rn) and (not bg) and ld_ok and (NET_X_M <= lx <= 8.20) and (abs(ly) <= 2.59))
        vm = math.sqrt(sum(float(x) ** 2 for x in vo)) if (vh and vo_ok) else 0.0
        th = math.degrees(math.atan2(float(vo[2]), math.hypot(float(vo[0]), float(vo[1])))) if (vh and vo_ok) else 0.0
        topp = (lt - xt) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
        dl = (lx - NET_X_M) if lrs else None
        print(f"  [PAIR2] {sk:28s} ({jk}) HR={vh} LRS={lrs} bg={bg} z={cp[2] if cp_ok else 0:.2f}m th={th:+5.1f}deg v={vm:.1f}m/s Topp={topp if topp else 0:.3f}s land=({lx:.2f},{ly:+.2f})", flush=True)
        if lrs:
            cf = np.where(ct_all[:, i])[0]; c_time = float(st_arr[cf[0]]) if len(cf) else (ct if math.isfinite(ct) else 1.88)
            t_end = min(float(st_arr[-1]), max(c_time + 1.50, (lt + 0.45) if math.isfinite(lt) else 3.40))
            nk = min(len(st_arr), max(100, int(np.searchsorted(st_arr, t_end)) + 1))
            sp_c = sp_all[:nk, i].copy(); sv_c = sv_all[:nk, i].copy(); lg_c = np.zeros(nk, dtype=bool)
            lfi = None
            for k in range(1, nk):
                if ct_all[k, i] and sp_c[k, 2] < 0.08 and sp_c[k, 0] > 1.6: lfi = k; break
                if k > 20 and float(np.linalg.norm(sp_c[k] - sp_c[k - 1])) > 1.5: lfi = k - 1; break
            if lfi is not None:
                for k in range(lfi, nk):
                    sp_c[k] = sp_c[lfi]; sv_c[k] = sv_c[max(0, lfi - 1)]; lg_c[k] = True
            npz_p = OUT_DIR / f"{sk}.npz"
            np.savez_compressed(npz_p, body_pos_local=bp_all[:nk, i], body_quat_w=bq_all[:nk, i], shuttle_pos_local=sp_c, shuttle_vel_w=sv_c, sim_times=st_arr[:nk], body_names=np.asarray(body_names), phase_code=ph_all[:nk, i], contact_mask=ct_all[:nk, i], legal_mask=lg_c)
            gh_man["clips"][sk] = dict(
                lane=i, slot_key=sk, case_idx=int(jc["case_idx"]), paired_js_key=jk,
                start_xy=list(jc["start_xy"]), anchor_xy=list(jc["anchor_xy"]), delta_xy=list(jc["delta_xy"]),
                HR=vh, LRS=lrs, DSR=False, body_landing=bg, robot_net_fault=rn,
                contact_time_s=round(c_time, 3), t_int_s=round(ct, 4), z_hit_m=round(float(cp[2]), 3),
                theta_out_deg=round(th, 1), v_out_mps=round(vm, 2), d_land_m=round(dl, 3), T_opp_s=round(topp, 4),
                land_xy=[round(lx, 3), round(ly, 3)], first_landing_time_s=round(lt, 4),
                npz=str(npz_p), n_frames=int(nk),
            )
    GH_MANIFEST.write_text(json.dumps(gh_man, indent=2) + "\n")
    print("[PAIR2 DONE]", flush=True)
    os._exit(0)

if __name__ == "__main__":
    try: main()
    except BaseException: traceback.print_exc(); os._exit(1)
