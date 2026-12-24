#!/usr/bin/env python3
"""Exact 16 kHz Evaluator for Zero-Wait Simultaneous Launch (`FastCrouchBridge 0..0.34 s -> Unmodified Step 28`).

Protocol (100% Zero-Wait Simultaneous Launch, ZERO 2.00 s pre-launch bridge wait!):
  - At t_sim = 0.00 s: shuttle launches (`rally_preparation_seconds = 0.0`) AND robot starts upright
    standing (`default_q`, z = 0.323 m, v = 0) at `anchor_xy + (dx, dy)`.
  - For t_sim in [0.00, t_handoff_s) (e.g. 0.00..0.34 s): strictly-causal 57D `FastCrouchBridgeRunner`
    crouches onto Step 28's exact 16 kHz manifold (5.0 rad/s arm slew limit, 25/0.5/23.5 Nm leg PD),
    while Step 28's `reference_controller` passively observes and forecasts the live incoming shuttle.
  - At t_sim >= t_handoff_s (0.34 s): hands off directly to 100% UNMODIFIED Step 28 (`jc = 2.00 + t_sim`),
    with Go2 69%-SoC BMS guard & official `score_terminal_episode` (`preparation_seconds = 0.0`).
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

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

STEP28_CKPT = HERE / "final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt"


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bridge-ckpt", type=Path, required=True)
    ap.add_argument("--base-ckpt", type=Path, default=STEP28_CKPT)
    ap.add_argument("--panel", default="val128", choices=["val128", "fixed128", "fixed128_zone_a"])
    ap.add_argument("--max-offset", type=float, default=0.0, help="Uniform random offset radius in m (0 = d=0; ignored for fixed128_zone_a)")
    ap.add_argument("--causal-ev-warp", action="store_true", help="Causal serve-tempo-aligned crouch warp t_ho=clamp(t_h+(ev_t-2.75),0.19,0.32)")
    ap.add_argument("--t-ho-min", type=float, default=0.19)
    ap.add_argument("--t-ho-max", type=float, default=0.32)
    ap.add_argument("--physics-dt", type=float, default=6.25e-5)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=882072)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg, resolve_task_contract, validate_sweep_contract, zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_robot_usd_override,
        compute_causal_height_adaptive_push, configure_env_actuators,
        resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner
    from simultaneous_jump_controller import build_zero_wait_env_class

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    trained = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    lanes = 128
    bridge = FastCrouchBridgeRunner(args.bridge_ckpt, lanes, device)
    ax, ay = bridge.anchor_xy

    dx = np.zeros(lanes, dtype=np.float32)
    dy = np.zeros(lanes, dtype=np.float32)
    if args.panel == "val128":
        val_all = json.loads(Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json").read_text())["cases"]
        pa = [c for c in val_all if c["panel"] == "A"][:64]
        pb = [c for c in val_all if c["panel"] == "B"][:64]
        cases = pa + pb
    else:
        cases, _ = fixed128_cases(contract["protocol_sha256"], args.seed)
        if args.panel == "fixed128_zone_a":
            manifest = json.loads((EXP1_DIR / "zone_fixed128_manifest.json").read_text())
            za_rows = manifest["zones"]["Zone_A"]
            for i, row in enumerate(za_rows):
                dx[i] = float(row["start_xy_m"][0])
                dy[i] = float(row["start_xy_m"][1])
    if args.max_offset > 1e-4 and args.panel != "fixed128_zone_a":
        rng = np.random.default_rng(20261208)
        for i in range(lanes):
            r_m = float(rng.uniform(0.02, args.max_offset))
            ang = [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi][i % 4]
            dx[i] = r_m * math.cos(ang); dy[i] = r_m * math.sin(ang)

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 3.80
    cfg.seed = args.seed
    cfg.sim.device = "cuda:0"
    if abs(cfg.sim.dt - 6.25e-5) < 1e-9:
        validate_sweep_contract(cfg, run_contract, None)
    active_usd = apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    ZeroWaitEnv = build_zero_wait_env_class()
    noise = zero_panel_reset_noise(lanes, args.seed)
    noise["root_xy_m"][:, 0] = ax + dx
    noise["root_xy_m"][:, 1] = ay + dy
    env = ZeroWaitEnv(
        cfg, cases=cases, reset_noise=noise,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    assert abs(phys_mass_kg - 21.47) < 0.05

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)

    def load_act(key: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(trained[key], strict=True)
        a.configure_approach_gate(pe["arm_preparation_seconds"]); a.eval()
        return a

    exec_actor = CausalHighZGatedDualActor(
        load_act("actor"), load_act("actor_highz_specialist"), env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
        actor_ext_hz=load_act("actor_ext_highz_specialist"), dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
        actor_lf=load_act("actor_lf_specialist"), dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )

    t0 = time.perf_counter()
    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    bridge.reset()
    obs, _ = wrapper.reset()
    p_obs = obs["policy"]
    rc = env._sm_residual_controller.reference_controller
    ep0 = torch.ones(lanes, dtype=torch.bool, device=device)
    cursor = len(env.rally_records)
    first_rec: dict[int, dict] = {}
    T_H = bridge.t_handoff_idx
    handoff_diag = {}
    handed = torch.zeros(lanes, dtype=torch.bool, device=device)
    ho_p_err = torch.zeros(lanes, device=device); ho_z_err = torch.zeros(lanes, device=device)
    ho_q_err = torch.zeros(lanes, device=device); ho_a_err = torch.zeros(lanes, device=device)
    ho_ticks = torch.full((lanes,), T_H, dtype=torch.long, device=device)

    with torch.inference_mode():
        for tick in range(385):
            t_sim = env.episode_length_buf.float() * env.step_dt
            jc = t_sim + 2.00
            jobs = p_obs.clone()
            jobs[:, 775] = jc
            jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)

            if bridge.is_tempo:
                done_br = bridge.update_tempo_from_rc(rc, ep0 & (~handed))
                newly_h = ep0 & (~handed) & done_br
            elif args.causal_ev_warp:
                ev_t = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device))
                t_ho = (float(T_H) * 0.01 + float(rc.teacher.leg_event_time_gain) * (ev_t - 2.75)).clamp(args.t_ho_min, args.t_ho_max)
                w_idx = torch.round((t_sim / t_ho).clamp(0.0, 1.0) * float(T_H)).long().clamp(0, T_H)
                bridge.ref_idx.copy_(torch.where(~handed, w_idx, bridge.ref_idx))
                newly_h = ep0 & (~handed) & (t_sim >= t_ho - 1e-5)
            else:
                newly_h = ep0 & (~handed) & (tick >= T_H)

            if bool(newly_h.any()):
                d = env.robot.data
                rloc = d.root_link_pos_w - env.scene.env_origins
                pe_v = (rloc[:, :2] - bridge.ref_pos[T_H, :2]).norm(dim=-1)
                ze_v = (rloc[:, 2] - bridge.ref_pos[T_H, 2]).abs()
                qe_v = (d.joint_pos[:, env.joint_ids[:12]] - bridge.ref_leg_q[T_H]).square().mean(-1).sqrt()
                ae_v = (d.joint_pos[:, env.joint_ids[12:]] - bridge.ref_arm_q[T_H]).square().mean(-1).sqrt()
                ho_p_err = torch.where(newly_h, pe_v, ho_p_err)
                ho_z_err = torch.where(newly_h, ze_v, ho_z_err)
                ho_q_err = torch.where(newly_h, qe_v, ho_q_err)
                ho_a_err = torch.where(newly_h, ae_v, ho_a_err)
                ho_ticks = torch.where(newly_h, torch.full_like(ho_ticks, tick), ho_ticks)
                handed |= newly_h

            in_bridge = ep0 & (~handed)
            in_s28 = ep0 & handed

            if bool(in_s28.any()):
                rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
                lrt = env.rally.release_time + 2.00
                res = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                    rc, jc, active_mask=in_s28,
                    dz_thr_m=float(meta_c.get("dz_thr", 0.024)), dz_span_m=float(meta_c.get("dz_span", 0.085)),
                    base_calf_nm=23.5, max_calf_nm=float(meta_c.get("calf_nm", 40.5)),
                    base_kp=25.0, max_kp=float(meta_c.get("push_kp", 31.8)),
                    base_kd=0.50, min_kd=float(meta_c.get("push_kd", 0.44)),
                    push_lo=float(meta_c.get("push_local_lo", 1.04)), push_hi=float(meta_c.get("push_local_hi", 1.21)),
                )
                kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, meta_c, active_mask=in_s28, rc=rc)
                res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res, kp_l, kd_l, cf_l, meta_c, active_mask=in_s28)
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
                if bool(in_bridge.any()):
                    br_act = bridge.step_action(env, default_q, limits, active_mask=in_bridge)
                    env._sm_residual_controller.mixer.reset(torch.where(in_bridge)[0])
                    act = torch.where(in_bridge[:, None], br_act, act)
            else:
                _ = env._sm_residual_controller.base.action({"policy": jobs}, default_q, limits)
                update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235)
                act = bridge.step_action(env, default_q, limits, active_mask=in_bridge)

            obs_n, _, _, _ = wrapper.step(act)
            p_obs = obs_n["policy"]
            bms_guard.update(env.step_snap["applied_torque"], active_mask=ep0)

            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec; ep0[ln] = False
            cursor = len(env.rally_records)
            if len(first_rec) == lanes:
                break

    handoff_diag = {
        "xy_cm": round(float(ho_p_err.mean().item() * 100.0), 2),
        "dz_cm": round(float(ho_z_err.mean().item() * 100.0), 2),
        "leg_q_rmse": round(float(ho_q_err.mean().item()), 4),
        "arm_q_rmse": round(float(ho_a_err.mean().item()), 4),
        "ho_tick_range": [int(ho_ticks.min().item()), int(ho_ticks.max().item())],
        "causal_ev_warp": bool(args.causal_ev_warp),
    }

    rem = [i for i in range(lanes) if i not in first_rec]
    if rem:
        rids = torch.tensor(rem, dtype=torch.long, device=device)
        env._inside_step = True
        try:
            env.reset_time_outs[rids] = True; env._reset_idx(rids)
        finally:
            env._inside_step = False
        for rec in env.rally_records[cursor:]:
            ln = int(rec["env_id"])
            if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                first_rec[ln] = rec

    def summarize(sl_idx: list[int]) -> dict:
        n = len(sl_idx)
        ahr = br = bs = rr = rs = rel = st = bg = rn = bnet = loob = woob = bms_n = 0
        for i in sl_idx:
            raw = first_rec[i]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            pk = float(bms_guard.peak_sum12_nm[i].item())
            gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
            bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
            bms_n += int(bok)
            q = bool(sr["qualified_airborne_string_contact"])
            ahr += int(q); br += int(sr["ball_side_complete_except_recovery"]); bs += int(ss["ball_side_complete_except_recovery"])
            rr += int(sr["recovery_success"] and bok); rs += int(ss["recovery_success"] and bok)
            rel += int(sr["complete5"] and bok); st += int(ss["complete5"] and bok)
            bg += int(bool(raw["jump"].get("body_landing", False))); rn += int(bool(raw.get("robot_net_fault", False)))
            bn = bool(raw.get("shuttle_net_contact", False)); bnet += int(q and bn)
            land = raw.get("first_landing_m") or [float("nan"), float("nan")]
            if q and (not bn) and math.isfinite(float(land[0])) and math.isfinite(float(land[1])):
                loob += int(float(land[0]) > 4.0); woob += int(abs(float(land[1])) > 1.0)
        return dict(
            n=n, AHR=ahr, AHR_pct=round(100.0*ahr/n, 2), b_rel=br, b_str=bs, rec_r=rr, rec_s=rs,
            REL_c5=rel, REL_pct=round(100.0*rel/n, 2), STR_c5=st, STR_pct=round(100.0*st/n, 2),
            bg=bg, rnet=rn, bnet=bnet, loob=loob, woob=woob, bms_ok=bms_n,
        )

    s_all = summarize(list(range(lanes)))
    s_pa = summarize([i for i in range(lanes) if cases[i]["panel"] == "A"])
    s_pb = summarize([i for i in range(lanes) if cases[i]["panel"] == "B"])
    bms_d = bms_guard.summary_dict()
    wall = round(time.perf_counter() - t0, 1)

    print(
        f"\n[ZERO-WAIT FastCrouchBridge -> Step28 | {args.panel} max_r={args.max_offset}m | {1.0/cfg.sim.dt/1000:.1f} kHz | {wall}s]\n"
        f"  Handoff@{T_H/100:.2f}s: {handoff_diag}\n"
        f"  ALL (128): AHR={s_all['AHR']}/128({s_all['AHR_pct']:.2f}%) b_rel={s_all['b_rel']} b_str={s_all['b_str']} rec={s_all['rec_r']} "
        f"| REL_c5={s_all['REL_c5']}/128({s_all['REL_pct']:.2f}%) STR_c5={s_all['STR_c5']}/128({s_all['STR_pct']:.2f}%) "
        f"| bg={s_all['bg']} rn={s_all['rnet']} bnet={s_all['bnet']} loob={s_all['loob']} woob={s_all['woob']}\n"
        f"  PA   (64): REL_c5={s_pa['REL_c5']}/64({s_pa['REL_pct']:.2f}%) STR_c5={s_pa['STR_c5']}/64({s_pa['STR_pct']:.2f}%) | AHR={s_pa['AHR']}/64\n"
        f"  PB   (64): REL_c5={s_pb['REL_c5']}/64({s_pb['REL_pct']:.2f}%) STR_c5={s_pb['STR_c5']}/64({s_pb['STR_pct']:.2f}%) | AHR={s_pb['AHR']}/64\n"
        f"  BMS      : {bms_d['bms_69soc_safe_count']}/128 ({bms_d['peak_sum12_tau_nm']} Nm, {bms_d['max_cont_gt230nm_ms']} ms)",
        flush=True,
    )
    if args.output is not None:
        args.output = args.output.resolve(); args.output.mkdir(parents=True, exist_ok=True)
        ep_rows = []
        for i in range(lanes):
            raw = first_rec[i]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            pk = float(bms_guard.peak_sum12_nm[i].item())
            gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
            bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
            ep_rows.append({
                "idx": i,
                "case_id": cases[i]["case_id"],
                "panel": cases[i]["panel"],
                "flight_time_s": round(float(cases[i]["prediction_only"]["flight_time_s"]), 4),
                "ho_tick": int(ho_ticks[i].item()),
                "AHR": bool(sr["qualified_airborne_string_contact"]),
                "b_rel": bool(sr["ball_side_complete_except_recovery"]),
                "b_str": bool(ss["ball_side_complete_except_recovery"]),
                "REL_c5": bool(sr["complete5"] and bok),
                "STR_c5": bool(ss["complete5"] and bok),
                "bms_safe": bok,
                "body_landing": bool(raw["jump"].get("body_landing", False)),
                "robot_net_fault": bool(raw.get("robot_net_fault", False)),
                "shuttle_net_contact": bool(raw.get("shuttle_net_contact", False)),
                "first_landing_m": [round(float(v), 4) if math.isfinite(float(v)) else None for v in (raw.get("first_landing_m") or [float("nan"), float("nan")])],
            })
        out = {
            "schema": "exp1b-zero-wait-fast-crouch-v1",
            "panel": args.panel, "max_offset_m": args.max_offset,
            "bridge_ckpt": str(args.bridge_ckpt.resolve()),
            "base_ckpt": str(args.base_ckpt.resolve()),
            "t_launch_s": 0.0, "t_handoff_s": bridge.t_handoff_s,
            "anchor_xy_m": bridge.anchor_xy, "physics_dt_s": cfg.sim.dt,
            "robot_usd": active_usd, "robot_mass_kg": round(phys_mass_kg, 4),
            "wall_s": wall, "handoff_diag": handoff_diag,
            "summary": s_all, "panel_A": s_pa, "panel_B": s_pb, "bms": bms_d,
            "episodes": ep_rows,
        }
        (args.output / f"summary_{args.panel}.json").write_text(json.dumps(out, indent=2) + "\n")
    os._exit(0)


if __name__ == "__main__":
    main()
