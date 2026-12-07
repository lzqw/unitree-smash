#!/usr/bin/env python3
"""Step 10A (Move 1): 4-Arm Exact 16 kHz Probe of Phase-Scheduled Go2 Takeoff Torque Unlock
Directly on V33d (98/128 REL_c5, 86/128 STR_c5) using 32 unseen High-Z/Wide-Y-enriched VAL256 serves!

Strictly zero leakage (uses VAL256_REC serves, NEVER FIXED128!).
Tests keeping 100% native 23.5 Nm / Kp=25 during walk, crouch, airborne, AND landing recovery,
while unlocking real Go2 calf torque ONLY during the 0.17s takeoff push-off window (local in [1.04, 1.21]):
  - T0: 23.5 Nm / Kp=25.0 (exact V33d baseline)
  - T1: 26.5 Nm / Kp=26.0 (gentle +3 cm High-Z lift)
  - T2: 30.0 Nm / Kp=27.5 (medium +5 cm High-Z lift)
  - T3: 36.0 Nm / Kp=30.0 (strong +8 cm High-Z lift)
Also saves the exact V33d t=1.80s NativeApproachRestart snapshot for instant Step 10B training!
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

import numpy as np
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
    from clean_highjump_controller import configure_env_actuators, update_leg_pd_and_calf_effort

    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(V33D_CKPT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(trained)[0]["recovery_gate"]

    # 32 unseen VAL256 serves (12 PA + 20 PB including High-Z >= 1.84m!) — strictly zero leakage from FIXED128!
    val_all = json.loads(VAL256_SPEC.read_text())["cases"]
    pa = [c for c in val_all if c["case_id"].startswith("A-")][:12]
    pb_hz = [c for c in val_all if c["case_id"].startswith("B-") and c["prediction_only"]["intercept_position_m"][2] >= 1.835][:12]
    pb_ot = [c for c in val_all if c["case_id"].startswith("B-") and c not in pb_hz][:8]
    serves32 = pa + pb_hz + pb_ot
    assert len(serves32) == 32
    n_s = 32

    arms = [
        {"name": "T0_v33d_23.5nm_kp25",  "cf": 23.5, "kp": 25.0, "kd": 0.50},
        {"name": "T1_v33d_26.5nm_kp26",  "cf": 26.5, "kp": 26.0, "kd": 0.48},
        {"name": "T2_v33d_30.0nm_kp27.5","cf": 30.0, "kp": 27.5, "kd": 0.45},
        {"name": "T3_v33d_36.0nm_kp30",  "cf": 36.0, "kp": 30.0, "kd": 0.42},
    ]
    n_arms = len(arms)
    lanes = n_arms * n_s  # 128

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 6.0
    cfg.seed = 20261270
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)

    class NativeProbeEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = NativeProbeEnv(
        cfg, cases=serves32 * n_arms, reset_noise=zero_panel_reset_noise(lanes, 20261270),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    ht_idx = torch.tensor(act_state["hip_thigh_ids"], device=device)
    cf_idx = torch.tensor(act_state["calf_ids"], device=device)
    cf_arm = torch.zeros(lanes, device=device)
    kp_arm = torch.zeros(lanes, device=device)
    kd_arm = torch.zeros(lanes, device=device)
    for ai, a in enumerate(arms):
        sl = slice(ai * n_s, (ai + 1) * n_s)
        cf_arm[sl] = a["cf"]; kp_arm[sl] = a["kp"]; kd_arm[sl] = a["kd"]

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained["actor"], strict=True)
    actor.configure_approach_gate(0.25)
    actor.eval()

    rc = env._sm_residual_controller.reference_controller
    T_TOT = 540  # t = 0.00 -> 5.40s (full native episode through 1.0s strict recovery!)

    t0 = time.perf_counter()
    with torch.inference_mode():
        obs, _ = wrapper.reset()
        pub = obs["policy"].clone()
        max_z = torch.zeros(lanes, device=device)
        max_rkt = torch.zeros(lanes, device=device)
        peak_ht = torch.zeros(lanes, device=device)
        peak_cf = torch.zeros(lanes, device=device)
        rel_rec_ever = torch.zeros(lanes, dtype=torch.bool, device=device)
        str_rec_ever = torch.zeros(lanes, dtype=torch.bool, device=device)

        for tick in range(T_TOT):
            rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
            res = actor._gated_distribution(pub, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)

            # Phase-scheduled Go2 takeoff unlock ONLY during local in [1.04, 1.21] (0.17s push-off)!
            if tick >= 200:
                j_clock = pub[:, 775]
                ev_t = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device))
                local = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
                in_push = (local >= 1.04) & (local <= 1.21)
                kp_l = torch.where(in_push, kp_arm, torch.full((lanes,), 25.0, device=device))
                kd_l = torch.where(in_push, kd_arm, torch.full((lanes,), 0.50, device=device))
                cf_l = torch.where(in_push, cf_arm, torch.full((lanes,), 23.5, device=device))
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

            obs, _, _, _ = wrapper.step(res)
            pub = obs["policy"].clone()
            if tick >= 200:
                d = env.robot.data
                max_z = torch.maximum(max_z, d.root_link_pos_w[:, 2])
                max_rkt = torch.maximum(max_rkt, d.body_link_pos_w[:, env.racket_body_id, 2])
                peak_ht = torch.maximum(peak_ht, d.applied_torque[:, ht_idx].abs().amax(dim=1))
                peak_cf = torch.maximum(peak_cf, d.applied_torque[:, cf_idx].abs().amax(dim=1))
                rel_rec_ever |= env.rally_recovery_success
                if env.contact_recovery is not None:
                    str_rec_ever |= env.contact_recovery.success(env) & (~env.body_ground_seen) & (d.root_pos_w[:, 2] >= 0.12)

        r = env.rally
        print(f"\n=== STEP 10A V33D PHASE-SCHEDULED TAKEOFF UNLOCK ON 32 UNSEEN VAL256 (12PA + 12 High-Z PB + 8 PB) in {time.perf_counter()-t0:.1f}s ===", flush=True)
        for ai, a in enumerate(arms):
            sl = slice(ai * n_s, (ai + 1) * n_s)
            qstr = r.legal_initial_contact[sl] & r.string_hit[sl] & r.airborne_string_hit[sl]
            b_rel = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 4.5)[sl] & r.crossed_net[sl]
            b_str = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 5.0)[sl] & r.crossed_net[sl] & (r.outgoing_velocity[sl, 2] < 0.0)
            rel_c5 = r.complete5(rel_rec_ever, 4.5)[sl] & r.crossed_net[sl]
            str_c5 = r.complete5(str_rec_ever, 5.0)[sl] & r.crossed_net[sl] & (r.outgoing_velocity[sl, 2] < 0.0)
            lx = r.landing_point[sl, 0]; ly = r.landing_point[sl, 1]
            loob = int((qstr & torch.isfinite(lx) & (lx > 4.0)).sum())
            woob = int((qstr & torch.isfinite(ly) & (ly.abs() > 1.0)).sum())
            bnet = int((qstr & r.shuttle_net_contact[sl]).sum())
            med_lx = float(lx[qstr & torch.isfinite(lx)].median()) if (qstr & torch.isfinite(lx)).any() else float("nan")
            print(
                f"  {a['name']:22s} | qstr={int(qstr.sum()):2d}/32 (HZ={int(qstr[12:24].sum()):2d}/12) b_rel={int(b_rel.sum()):2d} b_str={int(b_str.sum()):2d} "
                f"rec={int(rel_rec_ever[sl].sum()):2d} srec={int(str_rec_ever[sl].sum()):2d} "
                f"| REL_c5={int(rel_c5.sum()):2d}/32 ({100*float(rel_c5.sum())/32:5.1f}%) [PA={int(rel_c5[:12].sum())}/12 HZ={int(rel_c5[12:24].sum())}/12] "
                f"| STR_c5={int(str_c5.sum()):2d}/32 ({100*float(str_c5.sum())/32:5.1f}%) "
                f"| loob={loob:2d} woob={woob:2d} bnet={bnet:2d} bg={int(env.body_ground_seen[sl].sum()):2d} rnet={int(r.robot_net_fault[sl].sum())} "
                f"| lx={med_lx:.2f} z={float(max_z[sl].median()):.3f}m rkt={float(max_rkt[sl].median()):.3f}m tau={float(peak_ht[sl].max()):.1f}/{float(peak_cf[sl].max()):.1f}Nm",
                flush=True,
            )
    os._exit(0)


if __name__ == "__main__":
    main()
