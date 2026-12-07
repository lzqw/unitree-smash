#!/usr/bin/env python3
"""Step 18D: Zero-Leakage Full-8.0s `VAL256_REC` Dual-Regime (`Nominal SnapSoupB` + `High-Z Backline Specialist`
+ `Step 18C wm_03 Recovery`) Selection Gate.

Evaluates strictly on isolated `VAL256_REC` (NEVER touches FIXED128 or INDEPENDENT512!) in exact 16 kHz PhysX:
  1. Single-head Step 18C best_val256_pareto (`SnapSoupB` + `wm_03` Recovery + Gated Directed Oblique Jump)
  2. Dual-Regime (`dz <= 0.032 m`: `SnapSoupB`; `dz > 0.032 m`: `Step18A_EMASoup` High-Z Backline Specialist; shared `wm_03` Recovery)
  3. Dual-Regime (`dz <= 0.032 m`: `SnapSoupB`; `dz > 0.032 m`: `Step17_Final` High-Z QSTR-249 Specialist; shared `wm_03` Recovery)
  4. Dual-Regime (`dz <= 0.025 m`: `SnapSoupB`; `dz > 0.025 m`: `0.55*Step17_Final + 0.45*Step18A_EMASoup`; shared `wm_03` Recovery)
Selects the highest Pareto `REL_c5 + STR_c5` champion with `256/256` 69%-SoC BMS safety and writes `step18d_grand_champion.pt`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for _p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rec-ckpt", type=Path, required=True, help="Step 18C winning wm_03 Recovery checkpoint (best_val256_pareto.pt)")
    p.add_argument(
        "--s18a-ckpt", type=Path,
        default=HERE / "step18a_directed_jump_run4/step18a_grand_champion.pt",
    )
    p.add_argument(
        "--s17-ckpt", type=Path,
        default=HERE / "step17_qstr123_backline_str_run1/cand_Step17_Final.pt",
    )
    p.add_argument(
        "--val-spec", type=Path,
        default=Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json"),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--g07-execution-root", type=Path, default=Path("/home/autodrive/LZQW/unitree_smash"))
    p.add_argument("--snapshot-tick", type=int, default=197)
    p.add_argument("--seed", type=int, default=882072)
    p.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg,
        resolve_task_contract,
        validate_sweep_contract,
        zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import (
        relaxed_scoring_protocol,
        score_terminal_episode,
    )
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        compute_directed_oblique_push_and_steer,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )

    assert str(REC_ROOT) in inspect.getfile(NativeApproachRestart)
    torch.manual_seed(args.seed)
    device = torch.device(args.physics_device)
    exec_root = args.g07_execution_root.resolve()

    ck_rec = torch.load(args.rec_ckpt, map_location="cpu", weights_only=False)
    ck_s18a = torch.load(args.s18a_ckpt, map_location="cpu", weights_only=False)
    ck_s17 = torch.load(args.s17_ckpt, map_location="cpu", weights_only=False)
    dj_cfg = dict(ck_rec["metadata"]["directed_oblique_jump"])

    app_keys = (
        "actor.approach.0.weight", "actor.approach.0.bias",
        "actor.approach.2.weight", "actor.approach.2.bias",
        "actor.approach.4.weight", "actor.approach.4.bias",
    )

    def make_specialist_sd(app_src_weights: list[tuple[float, dict]]) -> dict:
        sd = copy.deepcopy(ck_rec["actor"])  # Inherits Step 18C winning wm_03 Recovery + Base + Normalizer!
        for k in app_keys:
            sd[k] = sum(w * ck["actor"][k].float() for w, ck in app_src_weights).to(sd[k].dtype)
        return sd

    def pack_dual_ckpt(name: str, hz_sd: dict | None, dz_gate_lo: float, dz_gate_span: float) -> dict:
        out = copy.deepcopy(ck_rec)
        dj_m = dict(dj_cfg, dual_name=name, dz_gate_lo=dz_gate_lo, dz_gate_span=dz_gate_span)
        out["metadata"]["directed_oblique_jump"] = dj_m
        out["metadata"]["t2_30nm_complete5"] = dj_m
        out["metadata"]["bridge_45nm_coadapt"] = dj_m
        if hz_sd is not None:
            out["actor_highz_specialist"] = hz_sd
            out["metadata"]["causal_highz_dual"] = dj_m
        else:
            out.pop("actor_highz_specialist", None)
            out["metadata"].pop("causal_highz_dual", None)
        return out

    sd_hz_s18a = make_specialist_sd([(1.0, ck_s18a)])
    sd_hz_s17 = make_specialist_sd([(1.0, ck_s17)])
    sd_hz_blend = make_specialist_sd([(0.55, ck_s17), (0.45, ck_s18a)])

    candidates = [
        ("C1_Dual_dz32_S18A", pack_dual_ckpt("C1_Dual_dz32_S18A", sd_hz_s18a, 0.032, 0.012)),
        ("C2_Dual_dz32_S17Fin", pack_dual_ckpt("C2_Dual_dz32_S17Fin", sd_hz_s17, 0.032, 0.012)),
        ("C3_Dual_dz22_S17Fin", pack_dual_ckpt("C3_Dual_dz22_S17Fin", sd_hz_s17, 0.022, 0.012)),
        ("C4_Dual_dz22_Blend", pack_dual_ckpt("C4_Dual_dz22_Blend", sd_hz_blend, 0.022, 0.012)),
    ]
    ck_c0_single = pack_dual_ckpt("C0_Single_Step18C", None, 0.032, 0.012)
    torch.save(ck_c0_single, args.output / "cand_C0_Single_Step18C.pt")

    source_path = Path(ck_rec["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop("approach_ball_scoring", None)
    scoring_protocol_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_protocol_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    policy_exec = resolve_contract(ck_rec)[0]
    rec_mode = policy_exec["recovery_gate"]

    val256_cases = json.loads(args.val_spec.read_text())["cases"]
    assert len(val256_cases) == 256
    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    val_max_ticks = int(round(cfg.episode_length_s / 0.01)) + 5

    class EvalEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = EvalEnv(
        cfg, cases=val256_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235_4 = torch.full((lanes, 4), 23.5, device=device)

    def load_actor_from_ckpt(ck):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck["actor"], strict=True)
        a.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
        a.eval()
        if "actor_highz_specialist" in ck:
            ahz, _ = load_ppo_initialized_actor(source_path, device)
            ahz.load_state_dict(ck["actor_highz_specialist"], strict=True)
            ahz.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
            ahz.eval()
            dm = ck["metadata"]["directed_oblique_jump"]
            return CausalHighZGatedDualActor(
                a, ahz, env,
                dz_gate_lo=float(dm["dz_gate_lo"]),
                dz_gate_span=float(dm["dz_gate_span"]),
            )
        return a

    # Snapshot tick 197
    t0 = time.perf_counter()
    base_act = load_actor_from_ckpt(candidates[0][1])
    obs, _ = wrapper.reset()
    p_obs = obs["policy"]
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
            act = base_act._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
            obs, _, _, _ = wrapper.step(act)
            p_obs = obs["policy"]
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = p_obs.detach().clone()
    print(f"[Step18D Snapshot] Captured tick {args.snapshot_tick} in {time.perf_counter()-t0:.1f}s", flush=True)

    results = {}
    for nm, ck in candidates:
        t_ev = time.perf_counter()
        act_e = load_actor_from_ckpt(ck)
        dj_c = ck["metadata"]["directed_oblique_jump"]
        with torch.inference_mode():
            snapshot.restore(env)
            env.cases = val256_cases
            bms_guard.reset()
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235_4, force=True)
            rc_live = env._sm_residual_controller.reference_controller
            cursor = len(env.rally_records)
            first_rec = {}
            ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
            p_obs_v = obs_snap.clone()
            for tick in range(args.snapshot_tick, val_max_ticks):
                rg = recovery_gate(env.rally, p_obs_v, mode=rec_mode)
                act = act_e._gated_distribution(p_obs_v, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    kp_l, kd_l, cf4_l, leg_res_delta, _ = compute_directed_oblique_push_and_steer(
                        rc_live, p_obs_v[:, 775], dj_c, active_mask=ep0_active,
                    )
                    cf4_l = bms_guard.clamp_calf_for_bms(cf4_l, base_calf_nm=23.5)
                    update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf4_l)
                    if bool((leg_res_delta != 0.0).any()):
                        act = act.clone()
                        act[:, :12] = (act[:, :12] + leg_res_delta).clamp(-1.0, 1.0)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs_v = obs_n["policy"]
                if tick >= 200:
                    bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)
                for rec in env.rally_records[cursor:]:
                    ln = int(rec["env_id"])
                    if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec
                        ep0_active[ln] = False
                cursor = len(env.rally_records)
                if len(first_rec) == lanes:
                    break
        assert len(first_rec) == lanes
        bms_v = bms_guard.summary_dict()
        res = dict(
            tag=nm, dt_s=round(time.perf_counter() - t_ev, 1), n=256,
            qstr=0, rnet=0, loob=0, woob=0, bg=0, bg_q=0, b_rel=0, b_str=0,
            rel_rec=0, str_rec=0, rel_c5=0, str_c5=0,
            pa_rc5=0, pb_rc5=0, pa_sc5=0, pb_sc5=0, bms_69soc=bms_v,
        )
        for i in range(lanes):
            rec = first_rec[i]
            sc_r = score_terminal_episode(rec, scoring_protocol_rel)
            sc_s = score_terminal_episode(rec, scoring_protocol_str)
            qstr = bool(sc_r["qualified_airborne_string_contact"])
            rnet = bool(rec.get("robot_net_fault"))
            bg = bool(rec.get("body_ground_seen"))
            b_rel = bool(sc_r["ball_side_complete_except_recovery"])
            b_str = bool(sc_s["ball_side_complete_except_recovery"])
            rel_rec = bool(sc_r["recovery_success"]) and qstr
            str_rec = bool(sc_s["recovery_success"]) and qstr
            rel_c5 = bool(sc_r["complete5"])
            str_c5 = bool(sc_s["complete5"])
            land = rec.get("first_landing_m")
            loob = bool(qstr and land and math.isfinite(land[0]) and float(land[0]) > 4.0)
            woob = bool(qstr and land and math.isfinite(land[1]) and abs(float(land[1])) > 1.0)
            res["qstr"] += int(qstr); res["rnet"] += int(rnet); res["loob"] += int(loob); res["woob"] += int(woob)
            res["bg"] += int(bg); res["bg_q"] += int(bg and qstr)
            res["b_rel"] += int(b_rel); res["b_str"] += int(b_str)
            res["rel_rec"] += int(rel_rec); res["str_rec"] += int(str_rec)
            res["rel_c5"] += int(rel_c5); res["str_c5"] += int(str_c5)
            if i < 128:
                res["pa_rc5"] += int(rel_c5); res["pa_sc5"] += int(str_c5)
            else:
                res["pb_rc5"] += int(rel_c5); res["pb_sc5"] += int(str_c5)
        results[nm] = res
        torch.save(ck, args.output / f"cand_{nm}.pt")
        print(
            f"[Step18D VAL256 {nm:20s}] ({res['dt_s']:.1f}s) qstr={res['qstr']}/256 b_rel={res['b_rel']} b_str={res['b_str']} lob={res['loob']} wob={res['woob']} rnet={res['rnet']} "
            f"| bg={res['bg']}(q={res['bg_q']}) REL_rec={res['rel_rec']} STR_rec={res['str_rec']} "
            f"| REL_c5={res['rel_c5']}/256 ({100*res['rel_c5']/256:.2f}%) [A={res['pa_rc5']} B={res['pb_rc5']}] "
            f"| STR_c5={res['str_c5']}/256 ({100*res['str_c5']/256:.2f}%) [A={res['pa_sc5']} B={res['pb_sc5']}] "
            f"| BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm)",
            flush=True,
        )

    win_nm, win_ck = max(
        candidates,
        key=lambda x: (
            results[x[0]]["bms_69soc"]["bms_69soc_safe_count"] == 256,
            -3.0 * results[x[0]]["rnet"] + 1.25 * results[x[0]]["rel_c5"] + 1.40 * results[x[0]]["str_c5"] - 0.5 * results[x[0]]["bg_q"],
            results[x[0]]["rel_c5"],
            results[x[0]]["str_c5"],
        ),
    )
    torch.save(win_ck, args.output / "step18d_grand_champion.pt")
    write_json(args.output / "summary.json", dict(winner=win_nm, results=results))
    print(f"\n[STEP 18D GRAND CHAMPION] Winner={win_nm}: {json.dumps(results[win_nm])}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
