#!/usr/bin/env python3
"""Step 10A-v2: 4-Arm Exact 16 kHz Probe of CAUSAL Height-Adaptive Go2 Takeoff Unlock
on Unseen VAL256_REC Serves (Strictly Zero Leakage from FIXED128!).

Compares 4 arms simultaneously on 32 unseen serves (12 PA + 12 High-Z PB + 8 normal PB = 128 lanes):
  - A0: V33d @ constant 23.5 Nm (exact baseline)
  - A1: V33d + Causal Height-Adaptive (dz > +0.008m -> 23.5..30.5 Nm, Kp 25..27.8)
  - A2: V33d + Causal Height-Adaptive (dz > +0.004m -> 23.5..32.5 Nm, Kp 25..28.5)
  - A3: V37  + Causal Height-Adaptive (dz > +0.004m -> 23.5..32.5 Nm, Kp 25..28.5)
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import time

import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

V33D_CKPT = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt")
V37_CKPT = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt")
VAL256_SPEC = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json")


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import make_task_cfg, resolve_task_contract, validate_sweep_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from clean_highjump_controller import (
        compute_causal_height_adaptive_push,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )

    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    ck33 = torch.load(V33D_CKPT, map_location="cpu", weights_only=False)
    ck37 = torch.load(V37_CKPT, map_location="cpu", weights_only=False)
    source_path = Path(ck33["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(ck33)[0]["recovery_gate"]

    val_all = json.loads(VAL256_SPEC.read_text())["cases"]
    pa = [c for c in val_all if c["case_id"].startswith("A-")][:12]
    pb_hz = [c for c in val_all if c["case_id"].startswith("B-") and c["prediction_only"]["intercept_position_m"][2] >= 1.835][:12]
    pb_ot = [c for c in val_all if c["case_id"].startswith("B-") and c not in pb_hz][:8]
    serves32 = pa + pb_hz + pb_ot
    assert len(serves32) == 32
    n_s = 32

    arms = [
        {"name": "A0_v33d_23.5nm_const",  "actor": "v33d", "thr": 9.9,   "span": 0.075, "max_cf": 23.5, "max_kp": 25.0, "min_kd": 0.50},
        {"name": "A1_v33d_adapt_30.5nm",  "actor": "v33d", "thr": 0.008, "span": 0.075, "max_cf": 30.5, "max_kp": 27.8, "min_kd": 0.45},
        {"name": "A2_v33d_adapt_32.5nm",  "actor": "v33d", "thr": 0.004, "span": 0.075, "max_cf": 32.5, "max_kp": 28.5, "min_kd": 0.44},
        {"name": "A3_v37_adapt_32.5nm",   "actor": "v37",  "thr": 0.004, "span": 0.075, "max_cf": 32.5, "max_kp": 28.5, "min_kd": 0.44},
    ]
    lanes = len(arms) * n_s

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 6.0
    cfg.seed = 20261271
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)

    class ProbeEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = ProbeEnv(
        cfg, cases=serves32 * len(arms), reset_noise=zero_panel_reset_noise(lanes, 20261271),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.1, leg_kp=25.0, leg_kd=0.50,
    )
    ht_idx = torch.tensor(act_state["hip_thigh_ids"], device=device)
    cf_idx = torch.tensor(act_state["calf_ids"], device=device)

    actor33, _ = load_ppo_initialized_actor(source_path, device)
    actor33.load_state_dict(ck33["actor"], strict=True)
    actor33.configure_approach_gate(0.25)
    actor33.eval()

    actor37, _ = load_ppo_initialized_actor(source_path, device)
    actor37.load_state_dict(ck37["actor"], strict=True)
    actor37.configure_approach_gate(0.25)
    actor37.eval()

    rc = env._sm_residual_controller.reference_controller
    T_TOT = 545

    t0 = time.perf_counter()
    with torch.inference_mode():
        obs, _ = wrapper.reset()
        pub = obs["policy"].clone()
        max_z = torch.zeros(lanes, device=device)
        max_rkt = torch.zeros(lanes, device=device)
        peak_cf = torch.zeros(lanes, device=device)
        rel_rec_ever = torch.zeros(lanes, dtype=torch.bool, device=device)
        str_rec_ever = torch.zeros(lanes, dtype=torch.bool, device=device)

        for tick in range(T_TOT):
            rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
            res33 = actor33._gated_distribution(pub[:96], rg[:96], release_time=env.rally.release_time[:96]).loc.clamp(-1.0, 1.0)
            res37 = actor37._gated_distribution(pub[96:], rg[96:], release_time=env.rally.release_time[96:]).loc.clamp(-1.0, 1.0)
            res = torch.cat((res33, res37), dim=0)

            if tick >= 200:
                j_clock = pub[:, 775]
                kp_all = torch.full((lanes,), 25.0, device=device)
                kd_all = torch.full((lanes,), 0.50, device=device)
                cf_all = torch.full((lanes,), 23.5, device=device)
                for ai, a in enumerate(arms):
                    sl = slice(ai * n_s, (ai + 1) * n_s)
                    m_sl = torch.zeros(lanes, dtype=torch.bool, device=device)
                    m_sl[sl] = True
                    kp_i, kd_i, cf_i, _ = compute_causal_height_adaptive_push(
                        rc, j_clock, active_mask=m_sl,
                        dz_thr_m=a["thr"], dz_span_m=a["span"],
                        base_calf_nm=23.5, max_calf_nm=a["max_cf"],
                        base_kp=25.0, max_kp=a["max_kp"],
                        base_kd=0.50, min_kd=a["min_kd"],
                    )
                    kp_all[sl] = kp_i[sl]; kd_all[sl] = kd_i[sl]; cf_all[sl] = cf_i[sl]
                update_leg_pd_and_calf_effort(env, act_state, kp_all, kd_all, cf_all)

            obs, _, _, _ = wrapper.step(res)
            pub = obs["policy"].clone()
            if tick >= 200:
                d = env.robot.data
                max_z = torch.maximum(max_z, d.root_link_pos_w[:, 2])
                max_rkt = torch.maximum(max_rkt, d.body_link_pos_w[:, env.racket_body_id, 2])
                peak_cf = torch.maximum(peak_cf, d.applied_torque[:, cf_idx].abs().amax(dim=1))
                rel_rec_ever |= env.rally_recovery_success
                if env.contact_recovery is not None:
                    str_rec_ever |= env.contact_recovery.success(env) & (~env.body_ground_seen) & (d.root_pos_w[:, 2] >= 0.12)

        r = env.rally
        print(f"\n=== STEP 10A-v2 CAUSAL HEIGHT-ADAPTIVE PROBE ON 32 UNSEEN VAL256 (12PA + 12HZ + 8PB) in {time.perf_counter()-t0:.1f}s ===", flush=True)
        for ai, a in enumerate(arms):
            sl = slice(ai * n_s, (ai + 1) * n_s)
            qstr = r.legal_initial_contact[sl] & r.string_hit[sl] & r.airborne_string_hit[sl]
            b_rel = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 4.5)[sl] & r.crossed_net[sl] & (~r.faulted()[sl])
            b_str = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 5.0)[sl] & r.crossed_net[sl] & (r.outgoing_velocity[sl, 2] < 0.0) & (~r.faulted()[sl])
            rel_c5 = r.complete5(rel_rec_ever, 4.5)[sl] & r.crossed_net[sl] & (~r.faulted()[sl])
            str_c5 = r.complete5(str_rec_ever, 5.0)[sl] & r.crossed_net[sl] & (r.outgoing_velocity[sl, 2] < 0.0) & (~r.faulted()[sl])
            lx = r.landing_point[sl, 0]; ly = r.landing_point[sl, 1]
            loob = int((qstr & torch.isfinite(lx) & (lx > 4.0)).sum())
            woob = int((qstr & torch.isfinite(ly) & (ly.abs() > 1.0)).sum())
            bnet = int((qstr & r.shuttle_net_contact[sl]).sum())
            rnet = int(r.robot_net_fault[sl].sum())
            bg = int(env.body_ground_seen[sl].sum())
            pa_rel = int(rel_c5[:12].sum())
            hz_q = int(qstr[12:24].sum())
            hz_rel = int(rel_c5[12:24].sum())
            med_lx = float(lx[qstr & torch.isfinite(lx)].median()) if (qstr & torch.isfinite(lx)).any() else float("nan")
            print(
                f"[{a['name']:22s}] qstr={int(qstr.sum()):2d}/32 (PA={int(qstr[:12].sum())}/12 HZ={hz_q:2d}/12) "
                f"| b_rel={int(b_rel.sum()):2d} b_str={int(b_str.sum()):2d} loob={loob:2d} woob={woob:2d} bnet={bnet} rnet={rnet} "
                f"| rec={int(rel_rec_ever[sl].sum()):2d} srec={int(str_rec_ever[sl].sum()):2d} bg={bg:2d} "
                f"| REL_c5={int(rel_c5.sum()):2d}/32 ({100*float(rel_c5.sum())/32:5.1f}% | PA={pa_rel}/12 HZ={hz_rel}/12) "
                f"STR_c5={int(str_c5.sum()):2d}/32 ({100*float(str_c5.sum())/32:5.1f}%) "
                f"| lx={med_lx:.2f}m z_hz={float(max_z[sl][12:24].median()):.3f}m rkt_hz={float(max_rkt[sl][12:24].median()):.3f}m cf_max={float(peak_cf[sl].max()):.1f}Nm",
                flush=True,
            )
    os._exit(0)


if __name__ == "__main__":
    main()
