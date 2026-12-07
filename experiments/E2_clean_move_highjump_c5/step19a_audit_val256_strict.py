#!/usr/bin/env python3
"""Step 19A: 100% Uninterrupted (0->805, ZERO snapshot.restore!) Audit on Untouched `val256_strict.spec.json`.

Earlier diagnostic proved `NativeApproachRestart.restore(tick=197)` diverged by `root=1.705m, joint=0.216rad`,
explaining the VAL256_REC vs FIXED128 discrepancy. From Step 19A onward, EVERY evaluation runs 100%
uninterrupted from `tick 0 -> 805` via `wrapper.reset()` at exact 16 kHz PhysX!

Benchmarks 4 clean zero-leakage policies on completely untouched `val256_strict.spec.json` (128 PA + 128 PB):
  0. `A0_V33d_Native_0to805`: untouched V33d baseline (23.5 Nm, ZERO actuator edits)
  1. `A2_Mono_V33d_plus_S10cHZ_dz32`: bit-exact V33d (23.5 Nm) for dz<=0.032 + S10c High-Z (27.8->32.5 Nm) for dz>0.032
  2. `A3_Mono_V33dAppS10cRec_plus_S10cHZ_dz32`: V33d Approach + S10c Recovery (23.5 Nm) for dz<=0.032 + S10c High-Z
  3. `A4_Mono_V37AppS10cRec_plus_S10cHZ_dz32`: V37 Approach + S10c Recovery (23.5 Nm) for dz<=0.032 + S10c High-Z
Prints overall + PA/PB + height-bin + |y|-bin + flight-time-bin autopsies for immediate surgical design of Step 19B!
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for _p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

V33D_CKPT = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt")
V37_CKPT = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt")
S10C_CKPT = HERE / "step10c_bms_recovery_run2/best_t2_complete5.pt"
VAL_STRICT_SPEC = Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json")


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def graft_approach_into_rec(app_ck: dict, rec_ck: dict) -> dict:
    out = copy.deepcopy(rec_ck)
    for k, v in app_ck["actor"].items():
        if k.startswith("actor.approach."):
            out["actor"][k] = v.clone()
    return out


def pack_monotonic_dual(name: str, nom_ck: dict, hz_ck: dict, *, dz_gate_lo: float = 0.032, dz_gate_span: float = 0.008) -> dict:
    out = copy.deepcopy(nom_ck)
    out["actor_highz_specialist"] = copy.deepcopy(hz_ck["actor"])
    meta = {
        "schema": "monotonic-causal-highz-dual-bms69-v1",
        "dual_name": name,
        "hw_unlocked": True,
        "phase_scheduled_calf_effort": True,
        "causal_height_adaptive": True,
        "dz_thr": float(dz_gate_lo),
        "dz_gate_lo": float(dz_gate_lo),
        "dz_gate_span": float(dz_gate_span),
        "dz_span": 0.039,
        "hip_thigh_nm": 23.5,
        "base_calf_nm": 23.5,
        "calf_nm": 32.5,
        "min_active_calf_nm": 27.8,
        "hip_thigh_vel": 30.0,
        "calf_vel": 30.0,
        "push_kp": 28.5,
        "min_active_kp": 26.7,
        "push_kd": 0.44,
        "push_local_lo": 1.04,
        "push_local_hi": 1.21,
    }
    out.setdefault("metadata", {})
    out["metadata"].pop("directed_oblique_jump", None)
    out["metadata"]["causal_highz_dual"] = meta
    out["metadata"]["t2_30nm_complete5"] = meta
    out["metadata"]["bridge_45nm_coadapt"] = meta
    return out


def summarize_records(first_rec: dict, cases: list[dict], scoring_rel: dict, scoring_str: dict, bms_dict: dict, tag: str, dt_s: float) -> dict:
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode
    n = len(cases)
    s_rel = [score_terminal_episode(first_rec[i], scoring_rel) for i in range(n)]
    s_str = [score_terminal_episode(first_rec[i], scoring_str) for i in range(n)]

    def subset_stats(idxs: list[int]) -> dict:
        m = len(idxs)
        q = sum(1 for i in idxs if s_rel[i]["qualified_airborne_string_contact"])
        br = sum(1 for i in idxs if s_rel[i]["ball_side_complete_except_recovery"])
        bs = sum(1 for i in idxs if s_str[i]["ball_side_complete_except_recovery"])
        rc = sum(1 for i in idxs if s_rel[i]["complete5"])
        sc = sum(1 for i in idxs if s_str[i]["complete5"])
        rr = sum(1 for i in idxs if s_rel[i]["recovery_success"])
        sr = sum(1 for i in idxs if s_str[i]["recovery_success"])
        bg = sum(1 for i in idxs if first_rec[i]["jump"].get("body_landing"))
        rn = sum(1 for i in idxs if first_rec[i].get("robot_net_fault"))
        loob = sum(1 for i in idxs if s_rel[i]["qualified_airborne_string_contact"] and np.isfinite(first_rec[i]["first_landing_m"][0]) and first_rec[i]["first_landing_m"][0] > 4.0)
        woob = sum(1 for i in idxs if s_rel[i]["qualified_airborne_string_contact"] and np.isfinite(first_rec[i]["first_landing_m"][1]) and abs(first_rec[i]["first_landing_m"][1]) > 1.0)
        bnet = sum(1 for i in idxs if first_rec[i].get("shuttle_net_contact") and s_rel[i]["qualified_airborne_string_contact"])
        return {
            "n": m, "qstr": q, "b_rel": br, "b_str": bs,
            "rel_c5": rc, "rel_c5_pct": round(100.0 * rc / max(m, 1), 2),
            "str_c5": sc, "str_c5_pct": round(100.0 * sc / max(m, 1), 2),
            "rec_rel": rr, "rec_str": sr,
            "loob": loob, "woob": woob, "bnet": bnet, "rnet": rn, "bg": bg,
            "no_qstr": m - q, "q_noball": q - br, "ball_norec": br - rc,
        }

    zs = [c["prediction_only"]["intercept_position_m"][2] for c in cases]
    ys = [c["prediction_only"]["intercept_position_m"][1] for c in cases]
    fts = [c["prediction_only"]["flight_time_s"] for c in cases]

    bins = {
        "all": list(range(n)),
        "PA": [i for i in range(n) if cases[i]["panel"] == "A"],
        "PB": [i for i in range(n) if cases[i]["panel"] == "B"],
        "z<=1.800": [i for i in range(n) if zs[i] <= 1.800],
        "z_1.800_1.832": [i for i in range(n) if 1.800 < zs[i] <= 1.832],
        "z_1.832_1.860": [i for i in range(n) if 1.832 < zs[i] <= 1.860],
        "z>1.860": [i for i in range(n) if zs[i] > 1.860],
        "wideY_|y|>0.12": [i for i in range(n) if abs(ys[i]) > 0.12],
        "fast_ft<0.70": [i for i in range(n) if fts[i] < 0.70],
        "slow_ft>0.80": [i for i in range(n) if fts[i] > 0.80],
    }
    stats = {k: subset_stats(v) for k, v in bins.items()}
    out = {"tag": tag, "dt_s": round(dt_s, 1), "bms_69soc": bms_dict, **stats}

    a, pa, pb = stats["all"], stats["PA"], stats["PB"]
    print(
        f"\n[{tag} ({dt_s:.1f}s)] "
        f"REL={a['rel_c5']:3d}/256 ({a['rel_c5_pct']:5.2f}%) [PA={pa['rel_c5']}/128 PB={pb['rel_c5']}/128] | "
        f"STR={a['str_c5']:3d}/256 ({a['str_c5_pct']:5.2f}%) [PA={pa['str_c5']}/128 PB={pb['str_c5']}/128]\n"
        f"  qstr={a['qstr']} b_rel={a['b_rel']} b_str={a['b_str']} rec={a['rec_rel']} srec={a['rec_str']} | "
        f"no_q={a['no_qstr']} q_nb={a['q_noball']} b_nr={a['ball_norec']} | "
        f"loob={a['loob']} woob={a['woob']} bnet={a['bnet']} rnet={a['rnet']} bg={a['bg']} | "
        f"BMS={bms_dict['bms_69soc_safe_count']}/{bms_dict['bms_69soc_total']} ({bms_dict['peak_sum12_tau_nm']:.1f}Nm)",
        flush=True,
    )
    for bk in ("z<=1.800", "z_1.800_1.832", "z_1.832_1.860", "z>1.860", "wideY_|y|>0.12", "fast_ft<0.70", "slow_ft>0.80"):
        s = stats[bk]
        print(
            f"    {bk:15s} (n={s['n']:3d}): REL={s['rel_c5']:3d}({s['rel_c5_pct']:5.1f}%) "
            f"STR={s['str_c5']:3d}({s['str_c5_pct']:5.1f}%) qstr={s['qstr']:3d} no_q={s['no_qstr']:2d} "
            f"lob={s['loob']:2d} wob={s['woob']:2d} bnet={s['bnet']:2d} rnet={s['rnet']:2d} bg={s['bg']:2d}",
            flush=True,
        )
    return out


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "step19a_uninterrupted_val256_strict")
    p.add_argument("--seed", type=int, default=882072)
    p.add_argument("--g07-execution-root", type=Path, default=Path("/home/autodrive/LZQW/unitree_smash"))
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_policy_execution_v1 import policy_forward, recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg,
        resolve_task_contract,
        validate_sweep_contract,
        zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        compute_causal_height_adaptive_push,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    exec_root = args.g07_execution_root.resolve()

    ck_v33d = torch.load(V33D_CKPT, map_location="cpu", weights_only=False)
    ck_v37 = torch.load(V37_CKPT, map_location="cpu", weights_only=False)
    ck_s10c = torch.load(S10C_CKPT, map_location="cpu", weights_only=False)

    ck_a2 = pack_monotonic_dual("A2_Mono_V33d_plus_S10cHZ_dz32", ck_v33d, ck_s10c, dz_gate_lo=0.032, dz_gate_span=0.008)
    ck_a3 = pack_monotonic_dual("A3_Mono_V33dAppS10cRec_plus_S10cHZ_dz32", graft_approach_into_rec(ck_v33d, ck_s10c), ck_s10c, dz_gate_lo=0.032, dz_gate_span=0.008)
    ck_a4 = pack_monotonic_dual("A4_Mono_V37AppS10cRec_plus_S10cHZ_dz32", graft_approach_into_rec(ck_v37, ck_s10c), ck_s10c, dz_gate_lo=0.032, dz_gate_span=0.008)
    torch.save(ck_a2, args.output / "cand_A2_Mono_V33d_plus_S10cHZ_dz32.pt")
    torch.save(ck_a3, args.output / "cand_A3_Mono_V33dAppS10cRec_plus_S10cHZ_dz32.pt")
    torch.save(ck_a4, args.output / "cand_A4_Mono_V37AppS10cRec_plus_S10cHZ_dz32.pt")

    source_path = Path(ck_v33d["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop("approach_ball_scoring", None)
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    policy_exec = resolve_contract(ck_v33d)[0]
    rec_mode = policy_exec["recovery_gate"]

    val_cases = json.loads(VAL_STRICT_SPEC.read_text())["cases"]
    assert len(val_cases) == 256
    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)
    max_ticks = int(round(cfg.episode_length_s / 0.01)) + 5

    class EvalEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = EvalEnv(
        cfg, cases=val_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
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
    full_235 = torch.full((lanes,), 23.5, device=device)

    def load_actor(ck):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck["actor"], strict=True)
        a.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
        a.eval()
        if "actor_highz_specialist" in ck:
            ahz, _ = load_ppo_initialized_actor(source_path, device)
            ahz.load_state_dict(ck["actor_highz_specialist"], strict=True)
            ahz.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
            ahz.eval()
            mc = ck["metadata"]["causal_highz_dual"]
            return CausalHighZGatedDualActor(
                a, ahz, env,
                dz_gate_lo=float(mc["dz_gate_lo"]),
                dz_gate_span=float(mc["dz_gate_span"]),
            )
        return a

    eval_list = [
        ("A0_V33d_Native_0to805", ck_v33d, False),
        ("A2_Mono_V33d_plus_S10cHZ_dz32", ck_a2, True),
        ("A3_Mono_V33dAppS10cRec_plus_S10cHZ_dz32", ck_a3, True),
        ("A4_Mono_V37AppS10cRec_plus_S10cHZ_dz32", ck_a4, True),
    ]
    summary_all = {"val_spec": str(VAL_STRICT_SPEC), "mode": "uninterrupted_0_to_805_zero_snapshot", "results": {}}

    for tag, ck, use_hz_push in eval_list:
        t_ev = time.perf_counter()
        act_e = load_actor(ck)
        mc = ck.get("metadata", {}).get("causal_highz_dual", {})
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        with torch.inference_mode():
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs, _ = wrapper.reset()
            p_obs = obs["policy"].clone()
            bms_guard.reset()
            rc_live = env._sm_residual_controller.reference_controller
            cursor = len(env.rally_records)
            first_rec = {}
            ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)

            for tick in range(max_ticks):
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                act = act_e._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if use_hz_push and tick >= 200:
                    kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                        rc_live, p_obs[:, 775], active_mask=ep0_active,
                        dz_thr_m=float(mc["dz_thr"]), dz_span_m=float(mc["dz_span"]),
                        base_calf_nm=23.5, max_calf_nm=float(mc["calf_nm"]),
                        base_kp=25.0, max_kp=float(mc["push_kp"]),
                        base_kd=0.50, min_kd=float(mc["push_kd"]),
                        push_lo=float(mc.get("push_local_lo", 1.04)),
                        push_hi=float(mc.get("push_local_hi", 1.21)),
                        min_active_calf_nm=mc.get("min_active_calf_nm"),
                        min_active_kp=mc.get("min_active_kp"),
                        gate_span_m=float(mc["dz_gate_span"]),
                    )
                    cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                    update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"].clone()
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
        summary_all["results"][tag] = summarize_records(
            first_rec, val_cases, scoring_rel, scoring_str, bms_guard.summary_dict(),
            tag, time.perf_counter() - t_ev,
        )
        write_json(args.output / "summary.json", summary_all)

    print("\n=== STEP 19A UNINTERRUPTED VAL256_STRICT AUDIT COMPLETE ===", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
