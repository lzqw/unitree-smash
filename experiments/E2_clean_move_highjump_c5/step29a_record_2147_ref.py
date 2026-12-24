#!/usr/bin/env python3
"""Step 29A-0: Record exact 21.4696 kg Step 28 winning reference kinematics X*(t)
for t_since_launch in [0.00, 2.50] s (tick 200..450) on:
  - train: 512 non-FIXED128 serves (strictly disjoint from FIXED128, INDEPENDENT512, val256_strict, all reserved IDs)
  - val256: official non-FIXED128 `val256_strict` (256 serves) for Stage 1 kinematic parity monitoring.
Zero FIXED128 exposure!
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
APP_ROOT = Path("/home/autodrive/supermimic_e1_v2_approach_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
for p in (str(APP_ROOT / "scripts"), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def reserved_case_ids(exec_root: Path) -> set[str]:
    ids: set[str] = set()
    p01 = exec_root / "reports/G07_full_racket_v4/protocol_frozen01"
    for name in ("training_cases.json", "A_cases.json", "B_cases.json"):
        p = p01 / name
        if p.is_file():
            d = json.loads(p.read_text())
            rows = d.get("cases", d) if isinstance(d, dict) else d
            ids.update(r["case_id"] for r in rows)
    rs = APP_ROOT / "reports/supermimic_research_scale_20261121"
    for name in ("fixed128.json.gz", "independent512.json.gz"):
        p = rs / name
        if p.is_file():
            d = json.loads(gzip.decompress(p.read_bytes()))
            ids.update(r["case_id"] for r in d["cases"])
    p27 = Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85")
    for name in (
        "val128_strict.spec.json", "val128_strict_tail.spec.json",
        "val256_strict.spec.json", "val64_hard_monitor.spec.json",
        "es_v3_heldout128.spec.json", "hz_fl_heldout128.spec.json",
    ):
        p = p27 / name
        if p.is_file():
            ids.update(c["case_id"] for c in json.loads(p.read_text()).get("cases", []))
    val_rec = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json")
    if val_rec.is_file():
        ids.update(c["case_id"] for c in json.loads(val_rec.read_text()).get("cases", []))
    return ids


def main() -> None:
    from isaaclab.app import AppLauncher
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "step29_simultaneous_ref_2147kg.pt")
    ap.add_argument("--physics-dt", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=992901)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from freeze_full_racket_protocol_v4 import incoming_cases
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_robot_usd_override,
        compute_causal_height_adaptive_push, configure_env_actuators,
        resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    ckpt_p = HERE / "final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt"
    trained = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract["relaxed_scoring"])

    forb = reserved_case_ids(exec_root)
    pa = [c for c in incoming_cases(400, args.seed + 11, "A") if c["case_id"] not in forb][:256]
    pb = [c for c in incoming_cases(400, args.seed + 29, "B") if c["case_id"] not in forb][:256]
    train_cases = pa + pb
    assert len(train_cases) == 512
    assert not (set(c["case_id"] for c in train_cases) & forb)
    val_cases = json.loads(Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json").read_text())["cases"]
    assert len(val_cases) == 256

    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 5.10
    cfg.seed = args.seed
    cfg.sim.device = "cuda:0"
    apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    class RefEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = RefEnv(
        cfg, cases=val_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
    rc = env._sm_residual_controller.reference_controller
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    def load_act(key):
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

    T_REC = 251  # t_rel = 0.00..2.50 s (ticks 200..450)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)

    def record_batch(batch_cases: list[dict], tag: str) -> dict:
        t0 = time.perf_counter()
        env.cases = list(batch_cases)
        update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
        bms_guard.reset()
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        obs, _ = wrapper.reset()
        p_obs = obs["policy"]
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        cursor = len(env.rally_records)
        first_rec = {}

        pos = torch.zeros((T_REC, lanes, 3), dtype=torch.float16)
        vel = torch.zeros((T_REC, lanes, 3), dtype=torch.float16)
        rp = torch.zeros((T_REC, lanes, 2), dtype=torch.float16)
        rkt_p = torch.zeros((T_REC, lanes, 3), dtype=torch.float16)
        rkt_q = torch.zeros((T_REC, lanes, 4), dtype=torch.float16)
        joint_q = torch.zeros((T_REC, lanes, 18), dtype=torch.float16)

        with torch.inference_mode():
            for tick in range(520):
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
                if 200 <= tick <= 450:
                    k = tick - 200
                    d = env.robot.data
                    g_b = d.projected_gravity_b
                    roll = torch.atan2(g_b[:, 1], -g_b[:, 2])
                    pitch = torch.asin(g_b[:, 0].clamp(-1.0, 1.0))
                    pos[k] = (d.root_link_pos_w - env.scene.env_origins).half().cpu()
                    vel[k] = d.root_link_lin_vel_w.half().cpu()
                    rp[k] = torch.stack((roll, pitch), dim=-1).half().cpu()
                    rkt_p[k] = (d.body_link_pos_w[:, env.racket_body_id] - env.scene.env_origins).half().cpu()
                    rkt_q[k] = d.body_link_quat_w[:, env.racket_body_id].half().cpu()
                    joint_q[k] = d.joint_pos[:, env.joint_ids].half().cpu()
                for rec in env.rally_records[cursor:]:
                    ln = int(rec["env_id"])
                    if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec; ep0_active[ln] = False
                cursor = len(env.rally_records)
                if len(first_rec) == lanes:
                    break

        hit_tick = torch.full((lanes,), 75, dtype=torch.long)
        clean = torch.zeros(lanes, dtype=torch.bool)
        for i in range(lanes):
            raw = first_rec[i]
            sr = score_terminal_episode(raw, scoring_rel)
            bg = bool(raw["jump"].get("body_landing", False))
            rn = bool(raw.get("robot_net_fault", False))
            clean[i] = bool(sr["qualified_airborne_string_contact"] and sr["recovery_success"] and (not bg) and (not rn))
            ct = raw.get("contact_time_s")
            if ct is not None and np.isfinite(ct):
                hit_tick[i] = int(round((float(ct) - 2.0) / 0.01))
        print(f"  [{tag}] {time.perf_counter()-t0:.1f}s | clean={int(clean.sum())}/{lanes}", flush=True)
        return dict(cases=batch_cases, pos=pos, vel=vel, rp=rp, rkt_p=rkt_p, rkt_q=rkt_q, joint_q=joint_q, hit_tick=hit_tick, clean_mask=clean)

    tr1 = record_batch(train_cases[:256], "train_part1")
    tr2 = record_batch(train_cases[256:], "train_part2")
    val_d = record_batch(val_cases, "val256_strict")

    train_d = {
        "cases": tr1["cases"] + tr2["cases"],
        "pos": torch.cat([tr1["pos"], tr2["pos"]], dim=1),
        "vel": torch.cat([tr1["vel"], tr2["vel"]], dim=1),
        "rp": torch.cat([tr1["rp"], tr2["rp"]], dim=1),
        "rkt_p": torch.cat([tr1["rkt_p"], tr2["rkt_p"]], dim=1),
        "rkt_q": torch.cat([tr1["rkt_q"], tr2["rkt_q"]], dim=1),
        "joint_q": torch.cat([tr1["joint_q"], tr2["joint_q"]], dim=1),
        "hit_tick": torch.cat([tr1["hit_tick"], tr2["hit_tick"]], dim=0),
        "clean_mask": torch.cat([tr1["clean_mask"], tr2["clean_mask"]], dim=0),
    }
    print(f"Total clean train={int(train_d['clean_mask'].sum())}/512 | val256 clean={int(val_d['clean_mask'].sum())}/256", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "t_rel_len": T_REC,
        "physics_dt": args.physics_dt,
        "train": train_d,
        "val256_kin": val_d,
    }, args.output)
    print(f"Saved -> {args.output}")
    os._exit(0)


if __name__ == "__main__":
    main()
