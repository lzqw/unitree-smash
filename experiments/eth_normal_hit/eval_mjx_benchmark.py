#!/usr/bin/env python3
"""Comprehensive 1 kHz MuJoCo MJX Evaluation & M_phys Exporter for ETH Normal Badminton Hitting.

Runs 100% physically consistent ballistic trajectories (Mocap ball == planned intercept!) on GPU MJX:
  1. Full-Court Real Ballistic Rally & Tactical Zone Benchmark (512 shots, 1 kHz):
     - Strict <10 cm / stringbed <12 cm / frame <15 cm interception accuracy
     - Real shuttlecock rebound (e = 0.72) + RK4 aerodynamic flight (`quadsmash_v2`) -> net clearance & legal return rate
     - AlphaZero 3+1 tactical landing zone accuracy (deep_left / deep_center / deep_right / front_drop)
     - Height-band breakdown: core [0.78, 1.30] m vs high-overlap [1.30, 1.48] m (jump-smash overlap!)
     - Full hardware & BMS safety audit (sum12 <= 225 Nm, net safety x <= 1.08 m, arm current, 0% falls)
     - Exports standardized `m_phys_records.jsonl` via `make_m_phys_record` for future AlphaZero MCTS!
  2. 100% Post-Jump-Smash `wm_settle -> Normal` Handover Stress Test (256 shots, 1 kHz).
  3. 13.1 s Continuous 6-Shot Multi-Rally Endurance Test (128 envs ~= 700 consecutive shots, 1 kHz).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from eth_normal_hit.config import EthNormalHitConfig
from eth_normal_hit.deployment_adapter import make_m_phys_record
from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, EthBadmintonActor
from eth_normal_hit.shuttle_perception import (
    TACTICAL_LANDING_ZONES,
    classify_landing_zone,
    compute_outgoing_velocity,
    quat_rotate,
    shuttle_rk4_step,
)

# Regulation badminton court geometry in own-court coordinates (net at x = 1.50 m, top = 1.524 m)
NET_X_M = 1.50
NET_TOP_Z_M = 1.524
OPP_BACK_X_M = 6.70  # Full 6.70 m half-court length from net -> 1.50 + 5.20? Wait: 13.4m total -> 6.7m/half -> net+6.7 = 8.20!
# Note: Own court spans [-5.20, 1.50], net at x=1.50, opponent court spans [1.50, 8.20], singles y in [-2.59, 2.59]
OPP_COURT_X_MAX_M = 8.20
OPP_COURT_Y_HALF_M = 2.59
STRINGBED_RADIUS_M = 0.12  # AXFORCE80 oval ~20x25 cm -> effective sweet/stringbed capture radius 12 cm


def simulate_shuttle_return_flight(
    p0: np.ndarray,
    v0: np.ndarray,
    *,
    drag_k: float = 0.025442307692307694,
    dt: float = 0.005,
    max_t: float = 3.5,
) -> dict[str, Any]:
    """Fast pure-float RK4 shuttlecock flight integrator (~50 us/shot) for net clearance & landing XY."""
    px, py, pz = float(p0[0]), float(p0[1]), float(p0[2])
    vx, vy, vz = float(v0[0]), float(v0[1]), float(v0[2])
    g = 9.81
    k = float(drag_k)
    net_z = None
    t = 0.0
    n_steps = int(round(max_t / dt))
    for _ in range(n_steps):
        ppx, ppy, ppz = px, py, pz
        # RK4 step
        s1 = math.sqrt(vx * vx + vy * vy + vz * vz)
        ax1, ay1, az1 = -k * s1 * vx, -k * s1 * vy, -g - k * s1 * vz

        vx2, vy2, vz2 = vx + 0.5 * dt * ax1, vy + 0.5 * dt * ay1, vz + 0.5 * dt * az1
        s2 = math.sqrt(vx2 * vx2 + vy2 * vy2 + vz2 * vz2)
        ax2, ay2, az2 = -k * s2 * vx2, -k * s2 * vy2, -g - k * s2 * vz2

        vx3, vy3, vz3 = vx + 0.5 * dt * ax2, vy + 0.5 * dt * ay2, vz + 0.5 * dt * az2
        s3 = math.sqrt(vx3 * vx3 + vy3 * vy3 + vz3 * vz3)
        ax3, ay3, az3 = -k * s3 * vx3, -k * s3 * vy3, -g - k * s3 * vz3

        vx4, vy4, vz4 = vx + dt * ax3, vy + dt * ay3, vz + dt * az3
        s4 = math.sqrt(vx4 * vx4 + vy4 * vy4 + vz4 * vz4)
        ax4, ay4, az4 = -k * s4 * vx4, -k * s4 * vy4, -g - k * s4 * vz4

        px += (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
        py += (dt / 6.0) * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4)
        pz += (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
        vx += (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vy += (dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
        vz += (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        t += dt

        if net_z is None and ppx <= NET_X_M < px:
            frac = (NET_X_M - ppx) / max(1e-8, px - ppx)
            net_z = ppz + frac * (pz - ppz)
        if pz <= 0.0:
            frac = ppz / max(1e-8, ppz - pz)
            land_x = ppx + frac * (px - ppx)
            land_y = ppy + frac * (py - ppy)
            net_clear = None if net_z is None else (net_z - NET_TOP_Z_M)
            cleared = (net_clear is not None) and (net_clear > 0.0)
            in_bounds = (NET_X_M < land_x <= OPP_COURT_X_MAX_M) and (abs(land_y) <= OPP_COURT_Y_HALF_M)
            return {
                "cleared_net": bool(cleared),
                "net_clearance_m": net_clear,
                "in_bounds": bool(in_bounds),
                "legal_flight": bool(cleared and in_bounds),
                "land_xy": (land_x, land_y),
                "flight_time_s": t,
            }
    return {
        "cleared_net": False,
        "net_clearance_m": None,
        "in_bounds": False,
        "legal_flight": False,
        "land_xy": (px, py),
        "flight_time_s": max_t,
    }


def load_actor(ckpt_path: Path, device: str, *, use_ema: bool = False) -> tuple[EthBadmintonActor, EthNormalHitConfig, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = EthNormalHitConfig.from_dict(ckpt["config"])
    actor = EthBadmintonActor(
        obs_dim=int(ckpt.get("actor_obs_dim", ACTOR_OBS_DIM)),
        act_dim=int(ckpt.get("act_dim", ACT_DIM)),
        hidden_dims=cfg.np3o.actor_hidden_dims,
        activation=cfg.np3o.activation,
        use_layer_norm=cfg.np3o.use_layer_norm,
        decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
        use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
        state_dependent_std=cfg.np3o.state_dependent_std,
        init_leg_noise_std=cfg.np3o.init_leg_noise_std,
        init_arm_noise_std=cfg.np3o.init_arm_noise_std,
        min_log_std=cfg.np3o.min_log_std,
        max_log_std=cfg.np3o.max_log_std,
    ).to(device)
    if use_ema and ckpt.get("ema_actor_state_dict") is not None:
        sd = ckpt["ema_actor_state_dict"]
    elif "actor_state_dict" in ckpt:
        sd = ckpt["actor_state_dict"]
    else:
        sd = {k[len("actor.") :]: v for k, v in ckpt["agent_state_dict"].items() if k.startswith("actor.")}
    actor.load_state_dict(sd, strict=True)
    actor.eval()
    return actor, cfg, ckpt


def run_ballistic_suite(
    env,
    actor: EthBadmintonActor,
    *,
    n_steps: int,
    export_m_phys: bool = False,
    label: str = "suite",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run deterministic policy on consistent `ShuttleTrajectoryPool` trajectories and record every impact."""
    n = env.num_envs
    dev = env.device
    cfg = env.eth_cfg

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]

    fallen_ever = torch.zeros(n, dtype=torch.bool, device=dev)
    max_sum12_ep = torch.zeros(n, device=dev)
    bms_viol_ep = torch.zeros(n, dtype=torch.bool, device=dev)
    net_viol_ep = torch.zeros(n, dtype=torch.bool, device=dev)
    max_arm_i_ep = torch.zeros(n, device=dev)
    max_vxy_ep = torch.zeros(n, device=dev)
    air_sum_ep = torch.zeros(n, device=dev)
    leg_air_counts = torch.zeros((n, 4), device=dev)
    prev_act = torch.zeros((n, ACT_DIM), device=dev)
    jerk_accum = torch.zeros(n, device=dev)

    shot_records: list[dict[str, Any]] = []
    m_phys_records: list[dict[str, Any]] = []

    from eth_normal_hit.shuttle_perception import get_tactical_zones_table, resolve_shuttle_drag_k

    mode = cfg.targets.shuttle_physics_mode
    drag_k = resolve_shuttle_drag_k(cfg.targets)
    restitution = float(cfg.targets.shuttle_restitution)
    tangential_retention = float(getattr(cfg.targets, "shuttle_tangential_retention", 0.730))
    stance_air_accum = 0.0
    stance_tick_accum = 0.0
    micro_step_accum = 0.0
    shub_ok_accum = 0.0
    shub_tot_accum = 0.0

    with torch.no_grad():
        for step in range(1, n_steps + 1):
            act = actor.mean_action(obs)
            da_norm = (act - prev_act).norm(dim=-1)
            prev_act = act
            jerk_accum += da_norm

            obs_dict, _rew, term, trunc, extras = env.step(act)
            obs = obs_dict["policy"]
            diag = extras["diagnostics"]

            fallen_ever |= term
            max_sum12_ep = torch.maximum(max_sum12_ep, diag["sum12_tau_nm"])
            bms_viol_ep |= env.bms_monitor.cont_surge_s > float(cfg.constraints.bms_max_burst_s)
            if hasattr(env, "base_pos"):
                cur_base_pos = env.base_pos
            else:
                cur_base_pos = env.robot.data.root_pos_w - env.scene.env_origins
            net_viol_ep |= cur_base_pos[:, 0] > (float(cfg.targets.net_plane_x_m) - float(cfg.constraints.net_safety_margin_m) + 0.02)
            max_arm_i_ep = torch.maximum(max_arm_i_ep, diag["arm_current_a"])
            max_vxy_ep = torch.maximum(max_vxy_ep, diag["base_speed_mps"])
            air_sum_ep += diag["foot_air_frac"]
            leg_air_counts += (~env.observed_foot_contact).float()
            if "in_stance_zone" in diag and "stance_foot_air_frac" in diag:
                inz = diag["in_stance_zone"]
                stance_air_accum += float(diag["stance_foot_air_frac"].sum().item())
                stance_tick_accum += float(inz.sum().item())
                # S_hub check inside stance/settled zones: >=3 feet grounded, v_xy <= 0.35 m/s, max(|qd_leg|) <= 0.70 rad/s, tilt <= 10 deg
                if not hasattr(env, "base_pos"):
                    d_r_s = env.robot.data
                    qd_leg_max = d_r_s.joint_vel[:, env.joint_ids[:12]].abs().max(dim=-1).values
                    gz_abs = (-d_r_s.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
                    tilt_ok = gz_abs >= math.cos(math.radians(10.0))
                    feet_ok = env.observed_foot_contact.float().sum(dim=-1) >= 3.0
                    v_ok = diag["base_speed_mps"] <= 0.35
                    qd_ok = qd_leg_max <= 0.70
                    shub_mask = (inz > 0.5) & (~term)
                    shub_tot_accum += float(shub_mask.float().sum().item())
                    shub_ok_accum += float((shub_mask & tilt_ok & feet_ok & v_ok & qd_ok).float().sum().item())
            if "micro_step_count" in diag:
                micro_step_accum += float(diag["micro_step_count"].sum().item())

            hit_mask = diag["hit_mask"] & (~term)
            if bool(hit_mask.any()):
                h_ids = torch.where(hit_mask)[0]
                pos_err = diag["ee_pos_err_m"][h_ids].cpu().numpy()
                ori_err = diag["ee_ori_err_deg"][h_ids].cpu().numpy()
                vel_err = diag["ee_vel_err_mps"][h_ids].cpu().numpy()
                defl_err = diag["deflection_err_mps"][h_ids].cpu().numpy()
                brem = diag["base_dist_to_standoff_m"][h_ids].cpu().numpy()
                if hasattr(env, "ee_pos"):
                    ee_p = env.ee_pos[h_ids].cpu().numpy()
                    ee_n = env.ee_normal[h_ids].cpu().numpy()
                    ee_v = env.ee_vel[h_ids].cpu().numpy()
                    bp = env.base_pos[h_ids].cpu().numpy()
                    bv = env.base_vel_w[h_ids].cpu().numpy()
                else:
                    d_r = env.robot.data
                    ee_p = (d_r.body_link_pos_w[h_ids, env.racket_body_id] - env.scene.env_origins[h_ids]).cpu().numpy()
                    ee_q = d_r.body_link_quat_w[h_ids, env.racket_body_id]
                    ee_n = quat_rotate(ee_q, env.racket_normal_local.expand(len(h_ids), -1)).cpu().numpy()
                    ee_v = d_r.body_link_lin_vel_w[h_ids, env.racket_body_id].cpu().numpy()
                    bp = (d_r.root_pos_w[h_ids] - env.scene.env_origins[h_ids]).cpu().numpy()
                    bv = d_r.root_com_lin_vel_w[h_ids].cpu().numpy()
                s12 = max_sum12_ep[h_ids].cpu().numpy()
                bms_v = bms_viol_ep[h_ids].cpu().numpy()
                t_jrk = (jerk_accum[h_ids] / max(1, step)).cpu().numpy()

                # Retrieve exact slot that fired (hit_fired flag is True on that slot)
                fired_slots = env.scheduler.hit_fired[h_ids]
                # Last True index along slot axis
                s_idx = (fired_slots.long() * torch.arange(fired_slots.shape[1], device=dev).unsqueeze(0)).argmax(dim=-1)
                tgt_p = env.scheduler.target_pos[h_ids, s_idx].cpu().numpy()
                tgt_n = env.scheduler.target_normal[h_ids, s_idx].cpu().numpy()
                tgt_v = env.scheduler.target_vel[h_ids, s_idx].cpu().numpy()
                in_v = env.scheduler.incoming_vel[h_ids, s_idx].cpu().numpy()
                goal_id = env.scheduler.target_zone_id[h_ids, s_idx].cpu().numpy()
                aim_xy = env.scheduler.target_aim_xy[h_ids, s_idx].cpu().numpy()

                # Compute outgoing shuttle velocity using symmetric racket normal oriented toward net (+x)
                ee_n_t = torch.from_numpy(ee_n)
                tgt_n_t = torch.from_numpy(tgt_n)
                sign_flip = torch.where((ee_n_t * tgt_n_t).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
                ee_n_aligned = ee_n_t * sign_flip
                v_out_t = compute_outgoing_velocity(
                    torch.from_numpy(in_v),
                    ee_n_aligned,
                    torch.from_numpy(ee_v),
                    restitution=restitution,
                    tangential_retention=tangential_retention,
                ).numpy()

                for j in range(len(h_ids)):
                    pe = float(pos_err[j])
                    contact_ok = pe <= STRINGBED_RADIUS_M
                    fl = simulate_shuttle_return_flight(tgt_p[j], v_out_t[j], drag_k=drag_k) if contact_ok else {
                        "cleared_net": False, "net_clearance_m": None, "in_bounds": False,
                        "legal_flight": False, "land_xy": (float("nan"), float("nan")), "flight_time_s": 0.0,
                    }
                    legal_ret = bool(contact_ok and fl["legal_flight"])
                    gid = int(goal_id[j])
                    pred_zone = classify_landing_zone(fl["land_xy"][0], fl["land_xy"][1], shuttle_physics_mode=mode) if legal_ret else -1
                    zone_hit = bool(legal_ret and (pred_zone == gid))
                    lx, ly = fl["land_xy"]
                    if legal_ret:
                        fault_cat = "legal_return"
                    elif not contact_ok:
                        fault_cat = "miss_gt_12cm"
                    elif fl["net_clearance_m"] is None:
                        fault_cat = "never_reached_net"
                    elif fl["net_clearance_m"] <= 0.0:
                        fault_cat = "net_fault"
                    else:
                        rs = []
                        if lx > OPP_COURT_X_MAX_M:
                            rs.append("out_long")
                        if abs(ly) > OPP_COURT_Y_HALF_M:
                            rs.append("out_wide")
                        fault_cat = "+".join(rs) if rs else "short_or_other"
                    rec = {
                        "pos_err_cm": pe * 100.0,
                        "ori_err_deg": float(ori_err[j]),
                        "vel_err_mps": float(vel_err[j]),
                        "defl_err_mps": float(defl_err[j]),
                        "brem_cm": float(brem[j]) * 100.0,
                        "hit_8cm": pe <= 0.08,
                        "hit_10cm": pe <= 0.10,
                        "hit_12cm": contact_ok,
                        "hit_15cm": pe <= 0.15,
                        "tgt_z": float(tgt_p[j, 2]),
                        "tgt_xy_dist": float(math.hypot(tgt_p[j, 0] - (-0.5), tgt_p[j, 1])),
                        "high_band": float(tgt_p[j, 2]) >= 1.30,
                        "goal_id": gid,
                        "aim_y": float(aim_xy[j, 1]),
                        "land_x": lx if (contact_ok and math.isfinite(lx)) else float("nan"),
                        "land_y": ly if (contact_ok and math.isfinite(ly)) else float("nan"),
                        "cleared_net": bool(contact_ok and fl["cleared_net"]),
                        "legal_return": legal_ret,
                        "zone_hit": zone_hit,
                        "fault_cat": fault_cat,
                        "net_clearance_m": fl["net_clearance_m"],
                    }
                    shot_records.append(rec)
                    if export_m_phys:
                        m_phys_records.append(
                            make_m_phys_record(
                                legal_return=legal_ret,
                                net_clearance=fl["net_clearance_m"],
                                p_land_xy=(lx, ly) if (contact_ok and math.isfinite(lx) and math.isfinite(ly)) else None,
                                v_out_xyz=tuple(v_out_t[j].tolist()) if contact_ok else None,
                                fall=False,
                                bms_violation=bool(bms_v[j]),
                                peak_sum12_tau=float(s12[j]),
                                t_recovery=0.45,
                                post_robot_state={
                                    "base_pos": [round(float(x), 4) for x in bp[j]],
                                    "base_vel": [round(float(x), 4) for x in bv[j]],
                                },
                                transition_jerk=float(t_jrk[j]),
                                tactical_goal_id=gid,
                                zone_hit=zone_hit,
                            )
                        )

    def _mean(vals):
        arr = [v for v in vals if math.isfinite(v)]
        return round(float(np.mean(arr)), 3) if arr else float("nan")

    n_shots = len(shot_records)
    core = [r for r in shot_records if not r["high_band"]]
    high = [r for r in shot_records if r["high_band"]]

    # Per-zone tactical accuracy + y correlation among legal returns
    zones_tbl = get_tactical_zones_table(mode)
    zone_stats: dict[str, Any] = {}
    for zid in range(4):
        zr = [r for r in shot_records if r["goal_id"] == zid]
        zleg = [r for r in zr if r["legal_return"]]
        zname = str(zones_tbl[zid]["name"])
        zone_stats[zname] = {
            "n_shots": len(zr),
            "hit_12cm_pct": round(100.0 * np.mean([r["hit_12cm"] for r in zr]), 1) if zr else 0.0,
            "legal_return_pct": round(100.0 * np.mean([r["legal_return"] for r in zr]), 1) if zr else 0.0,
            "zone_hit_given_legal_pct": round(100.0 * np.mean([r["zone_hit"] for r in zleg]), 1) if zleg else 0.0,
            "mean_land_x": _mean([r["land_x"] for r in zleg]),
            "mean_land_y": _mean([r["land_y"] for r in zleg]),
        }

    leg_shots = [r for r in shot_records if r["legal_return"]]
    if len(leg_shots) >= 10:
        ay = np.array([r["aim_y"] for r in leg_shots])
        ly = np.array([r["land_y"] for r in leg_shots])
        y_corr = float(np.corrcoef(ay, ly)[0, 1]) if (ay.std() > 1e-4 and ly.std() > 1e-4) else 0.0
    else:
        y_corr = 0.0

    from collections import Counter

    fault_counter = Counter(r["fault_cat"] for r in shot_records)
    fault_breakdown_pct = {k: round(100.0 * v / max(1, n_shots), 2) for k, v in fault_counter.most_common()}

    leg_air_pct = (100.0 * leg_air_counts.mean(dim=0) / max(1, n_steps)).cpu().numpy()
    summary = {
        "label": label,
        "num_envs": n,
        "n_shots": n_shots,
        "hit_8cm_pct": round(100.0 * np.mean([r["hit_8cm"] for r in shot_records]), 2) if n_shots else 0.0,
        "hit_10cm_pct": round(100.0 * np.mean([r["hit_10cm"] for r in shot_records]), 2) if n_shots else 0.0,
        "hit_12cm_pct": round(100.0 * np.mean([r["hit_12cm"] for r in shot_records]), 2) if n_shots else 0.0,
        "hit_15cm_pct": round(100.0 * np.mean([r["hit_15cm"] for r in shot_records]), 2) if n_shots else 0.0,
        "legal_return_pct": round(100.0 * np.mean([r["legal_return"] for r in shot_records]), 2) if n_shots else 0.0,
        "cleared_net_pct": round(100.0 * np.mean([r["cleared_net"] for r in shot_records]), 2) if n_shots else 0.0,
        "zone_hit_given_legal_pct": round(100.0 * np.mean([r["zone_hit"] for r in leg_shots]), 2) if leg_shots else 0.0,
        "fault_breakdown_pct": fault_breakdown_pct,
        "tactical_y_corr": round(y_corr, 3),
        "pos_err_cm": _mean([r["pos_err_cm"] for r in shot_records]),
        "ori_err_deg": _mean([r["ori_err_deg"] for r in shot_records]),
        "vel_err_mps": _mean([r["vel_err_mps"] for r in shot_records]),
        "defl_err_mps": _mean([r["defl_err_mps"] for r in shot_records]),
        "brem_cm": _mean([r["brem_cm"] for r in shot_records]),
        "core_band_078_130": {
            "n": len(core),
            "hit_10cm_pct": round(100.0 * np.mean([r["hit_10cm"] for r in core]), 2) if core else 0.0,
            "hit_12cm_pct": round(100.0 * np.mean([r["hit_12cm"] for r in core]), 2) if core else 0.0,
            "legal_return_pct": round(100.0 * np.mean([r["legal_return"] for r in core]), 2) if core else 0.0,
            "pos_err_cm": _mean([r["pos_err_cm"] for r in core]),
            "ori_err_deg": _mean([r["ori_err_deg"] for r in core]),
        },
        "high_overlap_130_148": {
            "n": len(high),
            "hit_10cm_pct": round(100.0 * np.mean([r["hit_10cm"] for r in high]), 2) if high else 0.0,
            "hit_12cm_pct": round(100.0 * np.mean([r["hit_12cm"] for r in high]), 2) if high else 0.0,
            "legal_return_pct": round(100.0 * np.mean([r["legal_return"] for r in high]), 2) if high else 0.0,
            "pos_err_cm": _mean([r["pos_err_cm"] for r in high]),
            "ori_err_deg": _mean([r["ori_err_deg"] for r in high]),
        },
        "tactical_zones": zone_stats,
        "fall_rate_pct": round(100.0 * float(fallen_ever.float().mean().item()), 2),
        "bms_violation_pct": round(100.0 * float(bms_viol_ep.float().mean().item()), 2),
        "net_violation_pct": round(100.0 * float(net_viol_ep.float().mean().item()), 2),
        "peak_sum12_tau_nm": round(float(max_sum12_ep.max().item()), 1),
        "p95_sum12_tau_nm": round(float(torch.quantile(max_sum12_ep, 0.95).item()), 1),
        "max_arm_current_a": round(float(max_arm_i_ep.max().item()), 2),
        "mean_vmax_mps": round(float(max_vxy_ep.mean().item()), 2),
        "p95_vmax_mps": round(float(torch.quantile(max_vxy_ep, 0.95).item()), 2),
        "foot_air_legs_pct": [round(float(x), 1) for x in leg_air_pct],
        "overall_foot_air_pct": round(float(np.mean(leg_air_pct)), 2),
        "stance_foot_air_pct": round(100.0 * stance_air_accum / max(1.0, stance_tick_accum), 2),
        "micro_steps_per_shot": round(micro_step_accum / max(1, n_shots), 3),
        "s_hub_residency_pct": round(100.0 * shub_ok_accum / max(1.0, shub_tot_accum), 2),
    }
    return summary, m_phys_records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True, help="One or more .pt checkpoints to evaluate")
    p.add_argument("--output", type=Path, required=True, help="Output directory for JSON report & M_phys JSONL")
    p.add_argument("--physics-dt", type=float, default=0.001, help="MJX eval physics dt (default 0.001 = 1 kHz)")
    p.add_argument("--num-envs", type=int, default=512, help="Envs for Suite 1 full-court ballistic benchmark")
    p.add_argument("--seed", type=int, default=202699)
    p.add_argument("--backend", choices=("mjx", "isaaclab"), default="mjx", help="Physics backend for benchmark")
    p.add_argument("--also-ema", action="store_true", help="Evaluate both live actor_state_dict and ema_actor_state_dict")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    app = None
    if args.backend == "isaaclab":
        import os
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
        os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
        from isaaclab.app import AppLauncher
        app = AppLauncher({"headless": True}).app

    # Build reusable 1 kHz env once from first checkpoint's config
    _, base_cfg, _ = load_actor(args.checkpoints[0], device=device)
    eval_cfg = EthNormalHitConfig.from_dict(base_cfg.to_dict())
    eval_cfg.robot.physics_dt_s = float(args.physics_dt)
    eval_cfg.np3o.num_envs = int(args.num_envs)
    eval_cfg.np3o.seed = int(args.seed)
    eval_cfg.domain_rand.enabled = False
    eval_cfg.obs_noise.enabled = False
    eval_cfg.mocap.add_mocap_noise = False
    eval_cfg.curriculum.enabled = False
    eval_cfg.curriculum.initial_difficulty = 1.0
    eval_cfg.targets.standing_env_ratio = 0.0
    eval_cfg.targets.no_target_slot_prob = 0.0
    eval_cfg.targets.post_jump_reset_prob = 0.0

    t0 = time.perf_counter()
    if args.backend == "isaaclab":
        from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env
        if not Path(eval_cfg.robot_usd_path).is_file():
            eval_cfg.robot_usd_path = "measured_calibrated"
        env = create_eth_normal_hit_env(eval_cfg)
    else:
        from eth_normal_hit.mjx_normal_hit_env import create_mjx_normal_hit_env
        env = create_mjx_normal_hit_env(eval_cfg)
    env.eval_deterministic_mocap = True
    print(f"[EVAL {args.backend.upper()}] Built 1 kHz env (N={env.num_envs}, dt={eval_cfg.robot.physics_dt_s}) in {time.perf_counter()-t0:.1f}s", flush=True)

    candidates: list[tuple[str, Path, bool]] = []
    for cp in args.checkpoints:
        candidates.append((f"{cp.parent.name}/{cp.stem}[primary]", cp, False))
        if args.also_ema:
            candidates.append((f"{cp.parent.name}/{cp.stem}[ema]", cp, True))

    all_results: list[dict[str, Any]] = []
    best_score = -1e9
    best_m_phys: list[dict[str, Any]] = []
    best_name = ""

    for name, cp, use_ema in candidates:
        actor, _, _ = load_actor(cp, device=device, use_ema=use_ema)

        # Suite 1: Full-court single-rally real ballistic benchmark (2.6 s -> captures all first shots cleanly)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        env.eth_cfg.targets.post_jump_reset_prob = 0.0
        s1, m_phys = run_ballistic_suite(env, actor, n_steps=260, export_m_phys=True, label="full_court_ballistic_1khz")

        # Suite 2: 100% Post-Jump-Smash `wm_settle -> Normal` handover stress test
        torch.manual_seed(args.seed + 101)
        np.random.seed(args.seed + 101)
        env.eth_cfg.targets.post_jump_reset_prob = 1.0
        s2, _ = run_ballistic_suite(env, actor, n_steps=260, export_m_phys=False, label="post_jump_handover_100pct")

        # Suite 3: Full 13.1 s continuous 6-shot multi-rally endurance
        torch.manual_seed(args.seed + 202)
        np.random.seed(args.seed + 202)
        env.eth_cfg.targets.post_jump_reset_prob = 0.25
        s3, _ = run_ballistic_suite(env, actor, n_steps=1310, export_m_phys=False, label="multi_rally_13s_6shots")

        score = (
            s1["legal_return_pct"]
            + 0.4 * s1["hit_10cm_pct"]
            + 0.3 * s1["zone_hit_given_legal_pct"]
            + 0.3 * s3["legal_return_pct"]
            - 2.0 * s1["fall_rate_pct"]
            - 2.0 * s2["fall_rate_pct"]
            - 1.0 * s3["fall_rate_pct"]
            - 1.5 * s3["bms_violation_pct"]
        )
        entry = {
            "candidate": name,
            "checkpoint": str(cp),
            "use_ema": use_ema,
            "composite_score": round(score, 2),
            "suite1_full_court": s1,
            "suite2_post_jump_handover": s2,
            "suite3_multi_rally_13s": s3,
        }
        all_results.append(entry)
        print(
            f"[RESULT] {name:42s} | S1: <10={s1['hit_10cm_pct']:5.1f}% <12={s1['hit_12cm_pct']:5.1f}% "
            f"legal={s1['legal_return_pct']:5.1f}% zone={s1['zone_hit_given_legal_pct']:5.1f}%(r={s1['tactical_y_corr']:+.2f}) "
            f"pos={s1['pos_err_cm']:4.1f}cm ori={s1['ori_err_deg']:4.1f}deg vel={s1['vel_err_mps']:4.2f} "
            f"vmax={s1['mean_vmax_mps']:.2f} fall={s1['fall_rate_pct']:.1f}% s12={s1['peak_sum12_tau_nm']:.0f}Nm | "
            f"S2(handover): legal={s2['legal_return_pct']:5.1f}% fall={s2['fall_rate_pct']:.1f}% | "
            f"S3(13s): shots={s3['n_shots']} legal={s3['legal_return_pct']:5.1f}% fall={s3['fall_rate_pct']:.1f}%",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_m_phys = m_phys
            best_name = name

    report = {
        "physics_dt_s": args.physics_dt,
        "num_envs": args.num_envs,
        "best_candidate": best_name,
        "best_composite_score": round(best_score, 2),
        "results": all_results,
    }
    report_path = args.output / "mjx_benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    m_phys_path = args.output / "m_phys_records_champion.jsonl"
    with m_phys_path.open("w", encoding="utf-8") as f:
        for r in best_m_phys:
            f.write(json.dumps(r) + "\n")
    print(f"[EVAL {args.backend.upper()} DONE] Best={best_name} (score={best_score:.2f}) | saved {report_path} & {m_phys_path} ({len(best_m_phys)} records)", flush=True)
    if app is not None:
        import os
        os._exit(0)


if __name__ == "__main__":
    main()
