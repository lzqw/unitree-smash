#!/usr/bin/env python3
"""Stage 1C: Capture continuous multi-shot Ground-Hit rally (`gh_07_multi_rally`)
under Real Feathered Shuttlecock aerodynamics (L = 4.1 m, k = 0.243902 m^-1) using
`eth_normal_hit_real_L41_champion.pt` (saves 50 Hz body poses + shuttle pos AND vel!).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXPERIMENTS_DIR = Path("/home/autodrive/LZQW/experiments")
for _p in (str(REAL_ROOT), str(EXPERIMENTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

CKPT_PATH = REAL_ROOT / "champions/eth_normal_hit_real_L41_champion.pt"
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos/trajectories_ground_hit")
AERO_LENGTH_M = 4.1
DRAG_K = 1.0 / AERO_LENGTH_M


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    import torch
    from eth_normal_hit.config import EthNormalHitConfig
    from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env
    from eth_normal_hit.eval_eth_normal_hit import load_actor_from_checkpoint
    from eth_normal_hit.eval_mjx_benchmark import STRINGBED_RADIUS_M, simulate_shuttle_return_flight
    from eth_normal_hit.shuttle_perception import compute_outgoing_velocity, quat_rotate, shuttle_rk4_step

    device = "cuda:0"
    actor, base_cfg, _ = load_actor_from_checkpoint(CKPT_PATH, device, use_ema=False)
    eval_cfg = EthNormalHitConfig.from_dict(base_cfg.to_dict())
    eval_cfg.robot.physics_dt_s = 0.001
    eval_cfg.np3o.num_envs = 32
    eval_cfg.np3o.seed = 20261214
    eval_cfg.physics_device = device
    eval_cfg.domain_rand.enabled = False
    eval_cfg.obs_noise.enabled = False
    eval_cfg.mocap.add_mocap_noise = False
    eval_cfg.curriculum.enabled = False
    eval_cfg.curriculum.initial_difficulty = 1.0
    eval_cfg.targets.standing_env_ratio = 0.0
    eval_cfg.targets.no_target_slot_prob = 0.0
    eval_cfg.targets.post_jump_reset_prob = 0.0
    eval_cfg.targets.shuttle_physics_mode = "eth_real"
    eval_cfg.targets.eth_aero_length_range_m = (AERO_LENGTH_M, AERO_LENGTH_M)
    if not Path(eval_cfg.robot_usd_path).is_file():
        eval_cfg.robot_usd_path = "measured_calibrated"

    env = create_eth_normal_hit_env(eval_cfg)
    env.eval_deterministic_mocap = True

    torch.manual_seed(20261214)
    np.random.seed(20261214)
    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]

    n = env.num_envs
    dev = env.device
    cfg = env.eth_cfg
    restitution = float(cfg.targets.shuttle_restitution)
    tangential_retention = float(getattr(cfg.targets, "shuttle_tangential_retention", 0.730))
    body_names = list(env.robot.body_names)

    n_steps = 1150  # 11.5 s continuous multi-rally (5-6 real feathered shuttlecock shots!)
    rec_body_pos, rec_body_quat, rec_shuttle_pos, rec_shuttle_vel = [], [], [], []
    rec_sim_times, rec_shot_count = [], []

    fallen = np.zeros(n, dtype=bool)
    shots_per_env = [[] for _ in range(n)]
    out_active = torch.zeros(n, dtype=torch.bool, device=dev)
    out_pos = torch.zeros((n, 3), device=dev)
    out_vel = torch.zeros((n, 3), device=dev)
    legal_shots_so_far = np.zeros(n, dtype=np.int32)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for step in range(n_steps):
            if bool(out_active.any()):
                out_pos_n, out_vel_n = shuttle_rk4_step(out_pos, out_vel, 0.01, DRAG_K)
                hit_ground = out_pos_n[:, 2] <= 0.04
                out_pos = torch.where(out_active[:, None], out_pos_n, out_pos)
                out_vel = torch.where(out_active[:, None], out_vel_n, out_vel)
                out_pos[:, 2] = out_pos[:, 2].clamp_min(0.04)
                out_active = out_active & (~hit_ground)

            in_flight = env.last_gt_ball_pres
            out_active = out_active & (~in_flight)
            vis_ball = torch.full((n, 3), -50.0, device=dev)
            vis_vel = torch.zeros((n, 3), device=dev)
            vis_ball = torch.where(out_active[:, None], out_pos, vis_ball)
            vis_vel = torch.where(out_active[:, None], out_vel, vis_vel)
            vis_ball = torch.where(in_flight[:, None], env.last_gt_ball_pos, vis_ball)
            if hasattr(env, "last_gt_ball_vel"):
                vis_vel = torch.where(in_flight[:, None], env.last_gt_ball_vel, vis_vel)

            if step % 2 == 0:
                d = env.robot.data
                rec_body_pos.append((d.body_link_pos_w - env.scene.env_origins[:, None, :]).cpu().numpy().astype(np.float32))
                rec_body_quat.append(d.body_link_quat_w.cpu().numpy().astype(np.float32))
                rec_shuttle_pos.append(vis_ball.cpu().numpy().astype(np.float32))
                rec_shuttle_vel.append(vis_vel.cpu().numpy().astype(np.float32))
                rec_sim_times.append(step * 0.01)
                rec_shot_count.append(legal_shots_so_far.copy())

            act = actor.mean_action(obs)
            obs_dict, _rew, term, _trunc, extras = env.step(act)
            obs = obs_dict["policy"]
            diag = extras["diagnostics"]
            fallen |= term.cpu().numpy()

            hit_mask = diag["hit_mask"] & (~term)
            if bool(hit_mask.any()):
                h_ids = torch.where(hit_mask)[0]
                pos_err = diag["ee_pos_err_m"][h_ids].cpu().numpy()
                d_r = env.robot.data
                ee_p = (d_r.body_link_pos_w[h_ids, env.racket_body_id] - env.scene.env_origins[h_ids]).cpu().numpy()
                ee_q = d_r.body_link_quat_w[h_ids, env.racket_body_id]
                ee_n = quat_rotate(ee_q, env.racket_normal_local.expand(len(h_ids), -1)).cpu().numpy()
                ee_v = d_r.body_link_lin_vel_w[h_ids, env.racket_body_id].cpu().numpy()
                fired_slots = env.scheduler.hit_fired[h_ids]
                s_idx = (fired_slots.long() * torch.arange(fired_slots.shape[1], device=dev).unsqueeze(0)).argmax(dim=-1)
                tgt_p = env.scheduler.target_pos[h_ids, s_idx].cpu().numpy()
                tgt_n = env.scheduler.target_normal[h_ids, s_idx].cpu().numpy()
                in_v = env.scheduler.incoming_vel[h_ids, s_idx].cpu().numpy()

                ee_n_t = torch.from_numpy(ee_n)
                tgt_n_t = torch.from_numpy(tgt_n)
                sign_flip = torch.where((ee_n_t * tgt_n_t).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
                v_out_t = compute_outgoing_velocity(
                    torch.from_numpy(in_v), ee_n_t * sign_flip, torch.from_numpy(ee_v),
                    restitution=restitution, tangential_retention=tangential_retention,
                ).numpy()

                for j, ei in enumerate(h_ids.cpu().tolist()):
                    pe = float(pos_err[j])
                    contact_ok = pe <= STRINGBED_RADIUS_M
                    fl = simulate_shuttle_return_flight(tgt_p[j], v_out_t[j], drag_k=DRAG_K) if contact_ok else {
                        "legal_flight": False, "land_xy": (float("nan"), float("nan")),
                    }
                    legal_ret = bool(contact_ok and fl["legal_flight"])
                    if legal_ret:
                        legal_shots_so_far[ei] += 1
                    shots_per_env[ei].append({
                        "t_s": round((step + 1) * 0.01, 2),
                        "pos_err_cm": round(pe * 100.0, 2),
                        "legal": legal_ret,
                        "land_xy": [round(float(fl["land_xy"][0]), 2), round(float(fl["land_xy"][1]), 2)] if legal_ret else None,
                    })
                    if contact_ok:
                        out_active[ei] = True
                        out_pos[ei] = torch.tensor(ee_p[j], device=dev, dtype=torch.float32)
                        out_vel[ei] = torch.tensor(v_out_t[j], device=dev, dtype=torch.float32)

    bp_all = np.stack(rec_body_pos, axis=0)
    bq_all = np.stack(rec_body_quat, axis=0)
    sp_all = np.stack(rec_shuttle_pos, axis=0)
    sv_all = np.stack(rec_shuttle_vel, axis=0)
    st_arr = np.asarray(rec_sim_times, dtype=np.float32)
    sc_all = np.stack(rec_shot_count, axis=0)

    # Estimate velocity via finite differences where incoming vel wasn't stored
    best_i = None
    best_score = -1e9
    for i in range(n):
        if fallen[i]:
            continue
        shots = shots_per_env[i]
        n_leg = sum(1 for x in shots if x["legal"])
        if n_leg == 0:
            continue
        n_miss = len(shots) - n_leg
        mean_err = float(np.mean([x["pos_err_cm"] for x in shots]))
        sc = n_leg * 100.0 - n_miss * 60.0 - mean_err
        if sc > best_score:
            best_score = sc
            best_i = i

    print(f"[STAGE1C] wall={time.perf_counter()-t0:.1f}s | falls={int(fallen.sum())}/{n} | best env={best_i}", flush=True)
    if best_i is not None:
        sp_b = sp_all[:, best_i].copy()
        sv_b = sv_all[:, best_i].copy()
        for k in range(len(st_arr)):
            if sp_b[k, 0] > -20.0 and float(np.linalg.norm(sv_b[k])) < 0.05:
                k0 = max(0, k - 1); k1 = min(len(st_arr) - 1, k + 1)
                if sp_b[k0, 0] > -20.0 and sp_b[k1, 0] > -20.0 and k1 > k0:
                    dp = sp_b[k1] - sp_b[k0]
                    if float(np.linalg.norm(dp)) < 1.5:
                        sv_b[k] = dp / float((k1 - k0) * 0.02)
        out_npz = OUT_DIR / "gh_07_multi_rally.npz"
        np.savez_compressed(
            out_npz,
            body_pos_local=bp_all[:, best_i],
            body_quat_w=bq_all[:, best_i],
            shuttle_pos_local=sp_b,
            shuttle_vel_w=sv_b,
            sim_times=st_arr,
            shot_count=sc_all[:, best_i],
            body_names=np.asarray(body_names),
        )
        shots = shots_per_env[best_i]
        n_leg = sum(1 for x in shots if x["legal"])
        info = {
            "env_idx": int(best_i),
            "legal_shots": int(n_leg),
            "total_shots": int(len(shots)),
            "shots": shots,
            "npz": str(out_npz),
            "n_frames": int(len(st_arr)),
            "duration_s": round(float(st_arr[-1]), 2),
        }
        (OUT_DIR / "manifest_rally.json").write_text(json.dumps({"gh_07_multi_rally": info}, indent=2) + "\n")
        print(f"  [SAVED] gh_07_multi_rally: legal={n_leg}/{len(shots)} shots={shots}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
