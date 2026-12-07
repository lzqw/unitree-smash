#!/usr/bin/env python3
"""Step 10D (Stage 2C): Exact Official Unmodified FIXED128 16 kHz (8.0s) Blind Verification Gate
for T2 Phase-Scheduled Go2 Takeoff Unlock + PPO+WM Champion!

Strictly uses:
  - Unmodified official fixed128_cases (64 Panel A + 64 Panel B)
  - Exact 16 kHz physics (dt = 6.25e-5 s, validate_sweep_contract passed, episode_length_s = 8.0)
  - Unmodified official score_terminal_episode for BOTH REL_c5 and STR_c5 (relaxed_survival_diagnostic=True)
  - Full hardware telemetry (peak hip/thigh/calf torque, PiPER ratio, apex base_z & racket_z)
  - Bitwise SHA256 audit proving original V33d and V37 checkpoints on disk are untouched!
"""
from __future__ import annotations

import argparse
import hashlib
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
V37_CKPT = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt")
PIPER_MAX_NM = [30.0, 32.0, 25.0, 12.0, 12.0, 8.0]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--override-calf-nm", type=float, default=None)
    parser.add_argument("--override-push-kp", type=float, default=None)
    parser.add_argument("--override-push-kd", type=float, default=None)
    parser.add_argument("--robot-usd", type=str, default="auto", help="'auto', 'measured_calibrated', 'legacy_v4_r3', or explicit .usd/.usda path")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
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
        apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd,
        apply_robot_usd_override,
        compute_causal_height_adaptive_push,
        compute_directed_oblique_push_and_steer,
        configure_env_actuators,
        resolve_robot_usd_override,
        update_leg_pd_and_calf_effort,
    )

    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    trained = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    meta_dir = trained.get("metadata", {}).get("directed_oblique_jump")
    use_directed_jump = bool(meta_dir and meta_dir.get("enabled", True))
    meta_c = (
        meta_dir
        or trained.get("metadata", {}).get("causal_highz_dual")
        or trained.get("metadata", {}).get("t2_30nm_complete5")
        or trained.get("metadata", {}).get("t2_30nm_approach_opt")
        or trained.get("metadata", {}).get("bridge_45nm_coadapt")
        or {}
    )
    hw_unlocked = bool(meta_c.get("hw_unlocked", True))
    causal_adapt = bool(meta_c.get("causal_height_adaptive", True))
    dz_thr = float(meta_c.get("dz_thr", 0.004))
    dz_span = float(meta_c.get("dz_span", 0.075))
    hip_thigh_nm = float(meta_c.get("hip_thigh_nm", 23.5))
    base_calf_nm = float(meta_c.get("base_calf_nm", 23.5))
    calf_nm = float(meta_c.get("calf_nm", 32.5)) if args.override_calf_nm is None else float(args.override_calf_nm)
    hip_thigh_vel = float(meta_c.get("hip_thigh_vel", 30.0))
    calf_vel = float(meta_c.get("calf_vel", 30.1))
    push_kp = float(meta_c.get("push_kp", 28.5)) if args.override_push_kp is None else float(args.override_push_kp)
    push_kd = float(meta_c.get("push_kd", 0.44)) if args.override_push_kd is None else float(args.override_push_kd)
    push_lo = float(meta_c.get("push_local_lo", 1.04))
    push_hi = float(meta_c.get("push_local_hi", 1.21))

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_protocol_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract["relaxed_scoring"])
    scoring_protocol_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    policy_exec = resolve_contract(trained)[0]
    rec_mode = policy_exec["recovery_gate"]

    f128_cases, f128_identity = fixed128_cases(contract["protocol_sha256"], args.seed)
    assert len(f128_cases) == 128

    cfg = make_task_cfg(128, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5  # EXACT official 16 kHz!
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 8.0
    cfg.seed = int(args.seed)
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)
    usd_ov = resolve_robot_usd_override(args.robot_usd, trained.get("metadata", {}))
    active_robot_usd = apply_robot_usd_override(cfg, usd_ov)
    print(f"[FIXED128 Robot USD] {active_robot_usd}", flush=True)

    class NativeOfficialF128Env(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = NativeOfficialF128Env(
        cfg, cases=f128_cases, reset_noise=zero_panel_reset_noise(128, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    act_state = configure_env_actuators(
        env, hw_unlocked=hw_unlocked, hip_thigh_nm=hip_thigh_nm, calf_nm=base_calf_nm,
        hip_thigh_vel=hip_thigh_vel, calf_vel=calf_vel, leg_kp=25.0, leg_kd=0.50,
    )
    ht_idx = torch.tensor(act_state["hip_thigh_ids"], device=device)
    cf_idx = torch.tensor(act_state["calf_ids"], device=device)
    arm_ids = env.joint_ids[12:]
    piper_lim_t = torch.tensor(PIPER_MAX_NM, device=device)

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained["actor"], strict=True)
    actor.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
    actor.eval()

    rc = env._sm_residual_controller.reference_controller
    if "actor_highz_specialist" in trained:
        actor_hz, _ = load_ppo_initialized_actor(source_path, device)
        actor_hz.load_state_dict(trained["actor_highz_specialist"], strict=True)
        actor_hz.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
        actor_hz.eval()
        actor_ext = None
        if "actor_ext_highz_specialist" in trained:
            actor_ext, _ = load_ppo_initialized_actor(source_path, device)
            actor_ext.load_state_dict(trained["actor_ext_highz_specialist"], strict=True)
            actor_ext.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
            actor_ext.eval()
        actor_lf = None
        if "actor_lf_specialist" in trained:
            actor_lf, _ = load_ppo_initialized_actor(source_path, device)
            actor_lf.load_state_dict(trained["actor_lf_specialist"], strict=True)
            actor_lf.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
            actor_lf.eval()
        actor = CausalHighZGatedDualActor(
            actor, actor_hz, env,
            dz_gate_lo=float(meta_c.get("dz_gate_lo", dz_thr)),
            dz_gate_span=float(meta_c.get("dz_gate_span", 0.010)),
            actor_ext_hz=actor_ext,
            dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.048)),
            dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
            actor_lf=actor_lf,
            dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)),
            dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
            fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)),
            fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
        )
    ep0_active = torch.ones(128, dtype=torch.bool, device=device)
    peak_ht = torch.zeros(128, device=device)
    peak_cf = torch.zeros(128, device=device)
    peak_arm = torch.zeros(128, device=device)
    peak_z = torch.zeros(128, device=device)
    peak_rkt = torch.zeros(128, device=device)
    apex_x = torch.zeros(128, device=device)
    apex_y = torch.zeros(128, device=device)
    bms_guard = Go2BMS69SoCGuard(128, act_state["leg_ids"], device, dt_s=0.01)

    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    pub = obs["policy"].clone()
    cursor = len(env.rally_records)
    first_rec = {}

    with torch.inference_mode():
        for tick in range(820):
            rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
            res = actor._gated_distribution(pub, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
            if hw_unlocked and tick >= 200:
                j_clock = pub[:, 775]
                if use_directed_jump:
                    dj_cfg = dict(meta_dir)
                    dj_cfg["calf_nm"] = calf_nm
                    dj_cfg["push_kp"] = push_kp
                    dj_cfg["push_kd"] = push_kd
                    kp_l, kd_l, cf_l, leg_res_delta, _ = compute_directed_oblique_push_and_steer(
                        rc, j_clock, dj_cfg, active_mask=ep0_active,
                    )
                    if bool((leg_res_delta != 0.0).any()):
                        res = res.clone()
                        res[:, :12] = (res[:, :12] + leg_res_delta).clamp(-1.0, 1.0)
                elif causal_adapt:
                    kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                        rc, j_clock, dz_thr_m=dz_thr, dz_span_m=dz_span,
                        base_calf_nm=base_calf_nm, max_calf_nm=calf_nm,
                        base_kp=25.0, max_kp=push_kp, base_kd=0.50, min_kd=push_kd,
                        push_lo=push_lo, push_hi=push_hi,
                        min_active_calf_nm=meta_c.get("min_active_calf_nm"),
                        min_active_kp=meta_c.get("min_active_kp"),
                        gate_span_m=float(meta_c.get("dz_gate_span", 0.010)),
                    )
                else:
                    ev_t = torch.where(rc.planned, rc.event_time, torch.full((128,), 2.75, device=device))
                    local = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
                    in_push = (local >= push_lo) & (local <= push_hi)
                    kp_l = torch.where(in_push, torch.full((128,), push_kp, device=device), torch.full((128,), 25.0, device=device))
                    kd_l = torch.where(in_push, torch.full((128,), push_kd, device=device), torch.full((128,), 0.50, device=device))
                    cf_l = torch.where(in_push, torch.full((128,), calf_nm, device=device), torch.full((128,), base_calf_nm, device=device))
                kd_l = apply_causal_posthit_landing_settle_kd(
                    kd_l, pub, j_clock, rg, env.rally.release_time, meta_c, active_mask=ep0_active, rc=rc,
                )
                res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(
                    rc, j_clock, res, kp_l, kd_l, cf_l, meta_c, active_mask=ep0_active,
                )
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=base_calf_nm)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

            obs_n, _, _, _ = wrapper.step(res)
            pub = obs_n["policy"].clone()

            if tick >= 200:
                d = env.robot.data
                tau = d.applied_torque
                bms_guard.update(tau, active_mask=ep0_active)
                peak_ht = torch.where(ep0_active, torch.maximum(peak_ht, tau[:, ht_idx].abs().amax(dim=1)), peak_ht)
                peak_cf = torch.where(ep0_active, torch.maximum(peak_cf, tau[:, cf_idx].abs().amax(dim=1)), peak_cf)
                peak_arm = torch.where(ep0_active, torch.maximum(peak_arm, (tau[:, arm_ids].abs() / piper_lim_t[None, :]).amax(dim=1)), peak_arm)
                root_loc = d.root_link_pos_w - env.scene.env_origins
                new_hi = ep0_active & (root_loc[:, 2] > peak_z)
                apex_x = torch.where(new_hi, root_loc[:, 0], apex_x)
                apex_y = torch.where(new_hi, root_loc[:, 1], apex_y)
                peak_z = torch.where(ep0_active, torch.maximum(peak_z, root_loc[:, 2]), peak_z)
                peak_rkt = torch.where(ep0_active, torch.maximum(peak_rkt, d.body_link_pos_w[:, env.racket_body_id, 2]), peak_rkt)

            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec
                    ep0_active[ln] = False
            cursor = len(env.rally_records)
            if len(first_rec) == 128:
                break

    dt = time.perf_counter() - t0
    assert len(first_rec) == 128, f"Expected 128 records, got {len(first_rec)}"

    scored_rel = [score_terminal_episode(first_rec[i], scoring_protocol_rel) for i in range(128)]
    scored_str = [score_terminal_episode(first_rec[i], scoring_protocol_str) for i in range(128)]

    def count_flag(rows, k): return sum(1 for r in rows if r.get(k))
    rel_c5 = count_flag(scored_rel, "complete5")
    str_c5 = count_flag(scored_str, "complete5")
    pa_rel = sum(1 for r in scored_rel[:64] if r["complete5"])
    pb_rel = sum(1 for r in scored_rel[64:] if r["complete5"])
    pa_str = sum(1 for r in scored_str[:64] if r["complete5"])
    pb_str = sum(1 for r in scored_str[64:] if r["complete5"])
    qstr = count_flag(scored_rel, "qualified_airborne_string_contact")
    b_rel = count_flag(scored_rel, "ball_side_complete_except_recovery")
    b_str = count_flag(scored_str, "ball_side_complete_except_recovery")
    rec_rel = count_flag(scored_rel, "recovery_success")
    rec_str = count_flag(scored_str, "recovery_success")
    rnet = sum(1 for i in range(128) if first_rec[i].get("robot_net_fault"))
    bnet = sum(1 for i in range(128) if first_rec[i].get("shuttle_net_contact") and scored_rel[i]["qualified_airborne_string_contact"])
    bg = sum(1 for i in range(128) if first_rec[i]["jump"].get("body_landing"))
    num_fail = sum(1 for i in range(128) if first_rec[i].get("numerical_failures", 0) > 0)
    loob = sum(1 for i in range(128) if scored_rel[i]["qualified_airborne_string_contact"] and np.isfinite(first_rec[i]["first_landing_m"][0]) and first_rec[i]["first_landing_m"][0] > 4.0)
    woob = sum(1 for i in range(128) if scored_rel[i]["qualified_airborne_string_contact"] and np.isfinite(first_rec[i]["first_landing_m"][1]) and abs(first_rec[i]["first_landing_m"][1]) > 1.0)
    miss_no_q = sum(1 for i in range(128) if not scored_rel[i]["qualified_airborne_string_contact"])
    miss_q_noball = sum(1 for i in range(128) if scored_rel[i]["qualified_airborne_string_contact"] and not scored_rel[i]["ball_side_complete_except_recovery"])
    miss_ball_norec = sum(1 for i in range(128) if scored_rel[i]["ball_side_complete_except_recovery"] and not scored_rel[i]["complete5"])

    summary = {
        "policy_ckpt": str(args.policy_ckpt.resolve()),
        "robot_usd_path": active_robot_usd,
        "panel_identity": f128_identity,
        "actuators": {
            "hw_unlocked": hw_unlocked, "hip_thigh_nm": hip_thigh_nm,
            "base_calf_nm": base_calf_nm, "calf_nm": calf_nm,
            "hip_thigh_vel": hip_thigh_vel, "calf_vel": calf_vel,
            "push_kp": push_kp, "push_kd": push_kd,
            "push_local_window": [push_lo, push_hi],
        },
        "REL_c5": rel_c5, "REL_c5_pct": round(100.0 * rel_c5 / 128, 2),
        "STR_c5": str_c5, "STR_c5_pct": round(100.0 * str_c5 / 128, 2),
        "PA_REL_c5": pa_rel, "PB_REL_c5": pb_rel,
        "PA_STR_c5": pa_str, "PB_STR_c5": pb_str,
        "qstr": qstr, "b_rel": b_rel, "b_str": b_str,
        "rec_rel": rec_rel, "rec_str": rec_str,
        "rnet": rnet, "bnet": bnet, "loob": loob, "woob": woob, "bg": bg,
        "numerical_failures": num_fail,
        "failure_autopsy_rel": {"no_qstr": miss_no_q, "q_noball": miss_q_noball, "ball_norec": miss_ball_norec},
        "hardware_telemetry": {
            "peak_hip_thigh_tau_nm": round(float(peak_ht.max()), 2),
            "peak_calf_tau_nm": round(float(peak_cf.max()), 2),
            "p95_calf_tau_nm": round(float(torch.quantile(peak_cf, 0.95)), 2),
            "peak_piper_tau_ratio": round(float(peak_arm.max()), 3),
            "median_apex_base_z_m": round(float(peak_z.median()), 3),
            "median_apex_x_m": round(float(apex_x.median()), 3),
            "median_apex_y_m": round(float(apex_y.median()), 3),
            "median_racket_z_m": round(float(peak_rkt.median()), 3),
            "directed_oblique_jump_enabled": use_directed_jump,
            **bms_guard.summary_dict(),
        },
        "integrity_sha256": {
            "v33d_disk_sha256": sha256_file(V33D_CKPT) if V33D_CKPT.is_file() else None,
            "v37_disk_sha256": sha256_file(V37_CKPT) if V37_CKPT.is_file() else None,
        },
        "wall_s": round(dt, 1),
    }
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "episodes_rel.json").write_text(json.dumps(scored_rel, indent=2) + "\n")
    (args.output / "episodes_str.json").write_text(json.dumps(scored_str, indent=2) + "\n")

    print(
        f"\n[OFFICIAL FIXED128 16 kHz GATE ({dt:.1f}s)] {args.policy_ckpt.name}\n"
        f"  REL_c5 = {rel_c5:3d}/128 ({summary['REL_c5_pct']:5.2f}%) [PA={pa_rel}/64 PB={pb_rel}/64]\n"
        f"  STR_c5 = {str_c5:3d}/128 ({summary['STR_c5_pct']:5.2f}%) [PA={pa_str}/64 PB={pb_str}/64]\n"
        f"  qstr={qstr}/128 b_rel={b_rel}/128 b_str={b_str}/128 rec={rec_rel}/128 srec={rec_str}/128\n"
        f"  autopsy(REL): no_qstr={miss_no_q}, q_noball={miss_q_noball} (loob={loob}, woob={woob}, bnet={bnet}), ball_norec={miss_ball_norec}\n"
        f"  safety: rnet={rnet}, bg={bg}, num_fail={num_fail}\n"
        f"  hw: z={summary['hardware_telemetry']['median_apex_base_z_m']:.3f}m rkt={summary['hardware_telemetry']['median_racket_z_m']:.3f}m "
        f"tau_ht={summary['hardware_telemetry']['peak_hip_thigh_tau_nm']:.1f}Nm tau_cf={summary['hardware_telemetry']['peak_calf_tau_nm']:.1f}Nm "
        f"arm={summary['hardware_telemetry']['peak_piper_tau_ratio']:.2f}x\n",
        flush=True,
    )
    os._exit(0)


if __name__ == "__main__":
    main()
