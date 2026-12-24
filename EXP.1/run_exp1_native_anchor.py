#!/usr/bin/env python3
"""Exact Official SuperMimicEnvV1 Zero-Offset Native Anchor (d=0 m, 16 kHz) with Dual-Track Metrics.

Matches `step10d_eval_official_fixed128_t2.py` bit-for-bit while also exporting Track A
(LRS, z_hit, theta_out, v_out, T_opp) and Track B (AHR, TSR, SRR, CSSR, BMS) in the exact
Exp. 1 `summary.json` / `episodes.json` schema.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

EXP1_DIR = Path(__file__).resolve().parent
E2_ROOT = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(E2_ROOT), str(EXP1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

from run_exp1_zone_fixed128 import CHAMPION_STEP28, sha256_file, summarize_subset


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import CHAMPION_CHECKPOINT, DEFAULT_G07_EXECUTION_ROOT, FrozenJumpSpikeGuard

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy-ckpt", type=Path, default=CHAMPION_STEP28)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=882072)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg, resolve_task_contract, validate_sweep_contract, zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1)

    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_robot_usd_override,
        compute_causal_height_adaptive_push, configure_env_actuators,
        resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract["relaxed_scoring"])
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    cases, ident = fixed128_cases(contract["protocol_sha256"], args.seed)
    lanes = len(cases)
    assert lanes == 128

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed = int(args.seed)
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)
    active_usd = apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    class OfficialNativeEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = OfficialNativeEnv(
        cfg, cases=cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
    rc = env._sm_residual_controller.reference_controller

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained["actor"], strict=True)
    actor.configure_approach_gate(pe["arm_preparation_seconds"]); actor.eval()
    frozen_guard = FrozenJumpSpikeGuard(actor, args.policy_ckpt)

    actor_hz, _ = load_ppo_initialized_actor(source_path, device)
    actor_hz.load_state_dict(trained["actor_highz_specialist"], strict=True)
    actor_hz.configure_approach_gate(pe["arm_preparation_seconds"]); actor_hz.eval()
    actor_ext, _ = load_ppo_initialized_actor(source_path, device)
    actor_ext.load_state_dict(trained["actor_ext_highz_specialist"], strict=True)
    actor_ext.configure_approach_gate(pe["arm_preparation_seconds"]); actor_ext.eval()
    actor_lf, _ = load_ppo_initialized_actor(source_path, device)
    actor_lf.load_state_dict(trained["actor_lf_specialist"], strict=True)
    actor_lf.configure_approach_gate(pe["arm_preparation_seconds"]); actor_lf.eval()

    exec_actor = CausalHighZGatedDualActor(
        actor, actor_hz, env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
        actor_ext_hz=actor_ext, dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
        actor_lf=actor_lf, dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )

    t0 = time.perf_counter()
    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    obs, _ = wrapper.reset()
    p_obs = obs["policy"]
    ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
    peak_base_z = torch.zeros(lanes, device=device)
    peak_racket_z = torch.zeros(lanes, device=device)
    cursor = len(env.rally_records)
    first_rec = {}
    max_ticks = int(round(cfg.episode_length_s / 0.01)) + 10

    with torch.inference_mode():
        for tick in range(max_ticks):
            rg = recovery_gate(env.rally, p_obs, mode=rec_mode).reshape(-1, 1)
            res = exec_actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
            if tick >= 200:
                jc = p_obs[:, 775]
                kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                    rc, jc, active_mask=ep0_active,
                    dz_thr_m=float(meta_c.get("dz_thr", 0.024)), dz_span_m=float(meta_c.get("dz_span", 0.085)),
                    base_calf_nm=23.5, max_calf_nm=float(meta_c.get("calf_nm", 40.5)),
                    base_kp=25.0, max_kp=float(meta_c.get("push_kp", 31.8)),
                    base_kd=0.50, min_kd=float(meta_c.get("push_kd", 0.44)),
                    push_lo=float(meta_c.get("push_local_lo", 1.04)), push_hi=float(meta_c.get("push_local_hi", 1.21)),
                )
                kd_l = apply_causal_posthit_landing_settle_kd(kd_l, p_obs, jc, rg, env.rally.release_time, meta_c, active_mask=ep0_active, rc=rc)
                res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res, kp_l, kd_l, cf_l, meta_c, active_mask=ep0_active)
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
            obs_n, _, _, _ = wrapper.step(res)
            p_obs = obs_n["policy"]
            if tick >= 200 and bool(ep0_active.any()):
                d = env.robot.data
                bms_guard.update(d.applied_torque, active_mask=ep0_active)
                root_loc = d.root_link_pos_w - env.scene.env_origins
                peak_base_z = torch.where(ep0_active, torch.maximum(peak_base_z, root_loc[:, 2]), peak_base_z)
                peak_racket_z = torch.where(ep0_active, torch.maximum(peak_racket_z, d.body_link_pos_w[:, env.racket_body_id, 2]), peak_racket_z)
            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec; ep0_active[ln] = False
            cursor = len(env.rally_records)
            if len(first_rec) == lanes:
                break

    dt_wall = time.perf_counter() - t0
    assert len(first_rec) == lanes
    ep_rows = []
    for i, c in enumerate(cases):
        raw = first_rec[i]
        sr = score_terminal_episode(raw, scoring_rel)
        ss = score_terminal_episode(raw, scoring_str)
        pk_sum12 = float(bms_guard.peak_sum12_nm[i].item())
        gt230_ms = float(bms_guard.max_gt230_s[i].item()) * 1000.0
        bms_ok = (gt230_ms <= 40.0 + 1e-4) and (pk_sum12 <= 288.1)
        cp = raw.get("contact_point_m") or [float("nan")] * 3
        vel = raw.get("outgoing_velocity_mps") or [float("nan")] * 3
        land = raw.get("first_landing_m") or [float("nan")] * 2
        c_t, x_t, l_t = float(raw.get("contact_time_s", float("nan"))), float(raw.get("crossing_time_s", float("nan"))), float(raw.get("first_landing_time_s", float("nan")))
        cp_ok = all(math.isfinite(float(v)) for v in cp)
        vel_ok = all(math.isfinite(float(v)) for v in vel) and bool(raw.get("released", False))
        land_ok = all(math.isfinite(float(v)) for v in land)
        lx, ly = (float(land[0]), float(land[1])) if land_ok else (float("nan"), float("nan"))
        bg = bool(raw["jump"].get("body_landing", False))
        rnet = bool(raw.get("robot_net_fault", False))
        bnet = bool(raw.get("shuttle_net_contact", False))
        valid_hit = bool(raw.get("legal_initial_contact", False) and raw.get("string_hit", False) and cp_ok and float(cp[0]) < 1.50)
        z_hit = float(cp[2]) if valid_hit else None
        v_out = math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2) if (valid_hit and vel_ok) else None
        theta_out = math.degrees(math.atan2(vel[2], math.hypot(vel[0], vel[1]))) if (valid_hit and vel_ok) else None
        in_singles = land_ok and (1.50 <= lx <= 8.20) and (abs(ly) <= 2.59)
        lrs = bool(valid_hit and raw.get("crossed_net", False) and (not bnet) and (not rnet) and (not bg) and (not ss.get("rally_fault", False)) and in_singles)
        t_opp = (l_t - x_t) if (lrs and math.isfinite(l_t) and math.isfinite(x_t) and (l_t - x_t) >= 0.0) else None
        ahr = bool(ss["qualified_airborne_string_contact"])
        ep_rows.append({
            "trial_global_idx": i, "zone_key": "anchor_native_d0", "zone_label": "Anchor: Official Native Takeoff (d=0 m)",
            "case_idx": i, "case_id": c["case_id"], "panel": c["panel"], "direction": "zero", "d_xy_m": 0.0,
            "d_ball_ready_m": round(abs(float(c["prediction_only"]["intercept_position_m"][1])), 6),
            "start_xy_m": [0.0, 0.0], "net_safe_circle_projected": False,
            "AHR": ahr, "TSR_str": bool(ss["ball_side_complete_except_recovery"]), "TSR_rel": bool(sr["ball_side_complete_except_recovery"]),
            "SRR_str": bool(ss["recovery_success"] and bms_ok), "SRR_rel": bool(sr["recovery_success"] and bms_ok),
            "CSSR_str": bool(ss["complete5"] and bms_ok), "CSSR_rel": bool(sr["complete5"] and bms_ok),
            "no_body_fall": (not bg), "body_landing": bg, "robot_net_fault": rnet, "shuttle_net_contact": bnet and ahr,
            "loob": bool(ahr and (not bnet) and land_ok and lx > 4.0), "woob": bool(ahr and (not bnet) and land_ok and abs(ly) > 1.0),
            "frame_only_hit": bool(raw.get("frame_hit", False) and not ahr), "numerical_failures": int(raw.get("numerical_failures", 0)),
            "LRS": lrs, "valid_hit": valid_hit,
            "z_hit_m": round(z_hit, 4) if z_hit is not None else None,
            "theta_out_deg": round(theta_out, 2) if theta_out is not None else None,
            "v_out_mps": round(v_out, 3) if v_out is not None else None,
            "T_opp_s": round(t_opp, 4) if t_opp is not None else None,
            "first_landing_m": [round(lx, 3), round(ly, 3)] if land_ok else None,
            "move_arrived": True, "move_timed_out": False, "move_fall": False,
            "T_0A_s": 0.0, "T_0B_s": 0.0, "T_pre_total_s": 0.0,
            "T_jump_s": round(c_t - 2.0, 4) if (valid_hit and math.isfinite(c_t)) else None,
            "handoff_pos_err_cm": 0.0, "handoff_yaw_err_deg": 0.0, "handoff_vel_mps": 0.0,
            "max_body_x_move_m": 0.0, "peak_base_z_m": round(float(peak_base_z[i].item()), 4),
            "peak_racket_z_m": round(float(peak_racket_z[i].item()), 4),
            "peak_sum12_tau_nm": round(pk_sum12, 1), "max_cont_gt230nm_ms": round(gt230_ms, 1), "bms_safe": bms_ok,
        })

    overall = summarize_subset(ep_rows)
    by_panel = {p: summarize_subset([r for r in ep_rows if r["panel"] == p]) for p in ("A", "B")}
    audit = frozen_guard.verify(raise_on_mutation=True)
    summary = {
        "schema": "exp1-zone-fixed128-result-v1", "method": "M0_native_official",
        "method_label": "Official Native Takeoff Anchor (d=0 m, SuperMimicEnvV1)",
        "policy_ckpt": str(args.policy_ckpt.resolve()), "policy_sha256": sha256_file(args.policy_ckpt),
        "robot_usd": active_usd, "robot_mass_kg": round(phys_mass_kg, 4), "physics_dt_s": cfg.sim.dt,
        "wall_s": round(dt_wall, 1), "total_trials": lanes, "v33d_disk_sha256": sha256_file(CHAMPION_CHECKPOINT),
        "frozen_weight_audit": audit.to_dict() if hasattr(audit, "to_dict") else dict(audit.__dict__),
        "overall": overall, "by_zone": {"anchor_native_d0": {"overall": overall, "by_panel": by_panel, "by_direction": {}}},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"method": "M0_native_official", "episodes": ep_rows}, indent=2) + "\n")
    tb, ta = overall["track_b"], overall["track_a"]
    print(f"[M0_native_official DONE in {dt_wall:.1f}s] AHR={tb['AHR']['pct']}% CSSR_str={tb['CSSR_str']['k']}/128({tb['CSSR_str']['pct']}%) CSSR_rel={tb['CSSR_rel']['k']}/128({tb['CSSR_rel']['pct']}%) | LRS={ta['LRS']['pct']}% z={ta['z_hit_m']['mean']}m th={ta['theta_out_deg']['mean']}deg v={ta['v_out_mps']['mean']}m/s Topp={ta['T_opp_s']['mean']}s | bg={tb['body_falls']} rnet={tb['robot_net_faults']} BMS={tb['bms_safe']['k']}/128", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
