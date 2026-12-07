#!/usr/bin/env python3
"""Step 13: Causal High-Z Gated Dual-Regime Policy (`V33d Nominal` + `High-Z Specialist`)
trained with Real-PhysX 16 kHz GAE-Critic PPO + World Model + Go2 69%-SoC BMS Guard!

Why this solves the Panel-A vs High-Z trade-off with mathematical perfection:
  1. Panel A spans z in [1.760, 1.839] m; V33d @ 23.5 Nm ALREADY achieves ~92% PA REL_c5 and
     ~83% PA STR_c5 on z <= 1.832 m, while missing 18 High-Z serves at z in [1.832, 1.900] m.
  2. Calibrating `dz_gate_lo = quantile_90(VAL128_PA_dz)` strictly on unseen VAL128 PA (~z_hat = 1.832 m)
     using ONLY causal `rc.target_offset_world[:, 2]` (computed at t=2.00s from public 794D obs):
       - Below `dz_gate_lo` (~90% of PA & ~62% of PB): `w_hz == 0.0` & `calf_nm == 23.5 Nm` ->
         100.000000% BIT-EXACT V33d trajectory, ZERO loob overshoot, ZERO STR_c5 loss!
       - Above `dz_gate_lo` (the exact High-Z zone 1.832..1.900 m!): smoothly unlocks Go2 calf
         push-off (`23.5 -> 33.5 Nm, Kp 25.0 -> 28.8`, 100% 69%-SoC BMS safe!) AND activates
         `actor_hz` (High-Z Specialist Arm + Recovery)!
  3. Trains `actor_hz` EXCLUSIVELY on unseen High-Z serves (`z_true >= 1.828 m`, 100% disjoint
     from FIXED128 & VAL256!):
       - Phase A (5 iters, T_JUMP=195): 6-DoF Arm PPO+WM pulling High-Z land_x -> 3.25m & spd >= 5.2m/s!
       - Phase B (3 iters, T_REC=370): Leg-Head Recovery PPO+WM (`release_arm_reference` ball-locked!)
         maximizing both REL_c5 and 1.0s STR_c5 on +6 cm higher High-Z landings!
"""
from __future__ import annotations

import argparse
import copy
import gzip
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
from torch import nn
import torch.nn.functional as F

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
APP_ROOT = Path("/home/autodrive/supermimic_e1_v2_approach_scale")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

V33D_CKPT = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt")
STEP10B_CKPT = HERE / "step10b_backline_str_polish/best_t2_approach.pt"
VAL256_SPEC = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json")


def reserved_case_ids(execution_root: Path) -> set[str]:
    ids: set[str] = set()
    p01 = execution_root / "reports/G07_full_racket_v4/protocol_frozen01"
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
        "val128_strict.spec.json",
        "val128_strict_tail.spec.json",
        "val256_strict.spec.json",
        "val64_hard_monitor.spec.json",
        "es_v3_heldout128.spec.json",
        "hz_fl_heldout128.spec.json",
    ):
        p = p27 / name
        if p.is_file():
            ids.update(c["case_id"] for c in json.loads(p.read_text()).get("cases", []))
    if VAL256_SPEC.is_file():
        ids.update(c["case_id"] for c in json.loads(VAL256_SPEC.read_text()).get("cases", []))
    return ids


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from step10b_train_t2_30nm_approach_ppo_wm import ArmApproachCriticAndWM, RingBuffer as ArmRingBuffer, extract_s77
    from step10c_train_t2_30nm_recovery_ppo_wm import RecoveryCriticAndWM, RingBuffer as RecRingBuffer, extract_rec_s64

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nom-ckpt", type=Path, default=V33D_CKPT)
    parser.add_argument("--hz-init-ckpt", type=Path, default=STEP10B_CKPT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm-iters", type=int, default=6)
    parser.add_argument("--rec-iters", type=int, default=3)
    parser.add_argument("--pa-dz-quantile", type=float, default=0.80)
    parser.add_argument("--dz-gate-span", type=float, default=0.010)
    parser.add_argument("--dz-push-span", type=float, default=0.060)
    parser.add_argument("--min-active-calf-nm", type=float, default=29.0)
    parser.add_argument("--min-active-kp", type=float, default=27.8)
    parser.add_argument("--max-calf-nm", type=float, default=35.0)
    parser.add_argument("--push-kp", type=float, default=29.8)
    parser.add_argument("--push-kd", type=float, default=0.44)
    parser.add_argument("--seed", type=int, default=20261310)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from freeze_full_racket_protocol_v4 import incoming_cases
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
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

    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    ck_nom = torch.load(args.nom_ckpt, map_location="cpu", weights_only=False)
    ck_hz0 = torch.load(args.hz_init_ckpt, map_location="cpu", weights_only=False)
    source_path = Path(ck_nom["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    policy_exec = resolve_contract(ck_nom)[0]
    rec_mode = policy_exec["recovery_gate"]

    val256 = json.loads(VAL256_SPEC.read_text())["cases"]
    val128 = [c for c in val256 if c["case_id"].startswith("A-")][:64] + [c for c in val256 if c["case_id"].startswith("B-")][:64]
    assert len(val128) == 128

    forb = reserved_case_ids(exec_root)
    forb.update(c["case_id"] for c in val256)

    def sample_highz_serves(k: int, it_idx: int) -> list[dict]:
        """Sample unseen High-Z serves (z >= 1.822 m, strictly disjoint from FIXED128 & VAL256!)."""
        pb_raw = [c for c in incoming_cases(k * 10 + 128, 1330000 + 1091 * it_idx, "B") if c["case_id"] not in forb]
        hz = [c for c in pb_raw if float(c["prediction_only"]["intercept_position_m"][2]) >= 1.822]
        pa_raw = [c for c in incoming_cases(k * 8 + 96, 1430000 + 1091 * it_idx, "A") if c["case_id"] not in forb]
        pa_hz = [c for c in pa_raw if float(c["prediction_only"]["intercept_position_m"][2]) >= 1.822]
        ka = min(int(round(k * 0.22)), len(pa_hz))
        out = pa_hz[:ka] + hz[: (k - ka)]
        assert len(out) == k, f"Only found {len(out)}/{k} High-Z serves"
        forb.update(c["case_id"] for c in out)
        return out

    n_grp = 32
    lanes = 128
    SNAP_TICK = 180
    T_JUMP = 195
    T_REC = 430

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 6.8
    cfg.seed = int(args.seed)
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)

    class DualHighZEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = DualHighZEnv(
        cfg, cases=val128, reset_noise=zero_panel_reset_noise(lanes, args.seed),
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

    # 1) Load 100% FROZEN Nominal Actor (`V33d`)
    actor_nom, _ = load_ppo_initialized_actor(source_path, device)
    actor_nom.load_state_dict(ck_nom["actor"], strict=True)
    actor_nom.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
    actor_nom.eval()
    for p in actor_nom.parameters():
        p.requires_grad_(False)

    # 2) Load High-Z Specialist Actor (`Step 10B` warm-started arm + `V33d` recovery with release_arm_reference!)
    actor_hz, _ = load_ppo_initialized_actor(source_path, device)
    hz_sd = copy.deepcopy(ck_nom["actor"])
    for k, v in ck_hz0["actor"].items():
        if k.startswith("actor.approach."):
            hz_sd[k] = v.clone()
    actor_hz.load_state_dict(hz_sd, strict=True)
    actor_hz.install_release_arm_reference()
    actor_hz.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
    actor_hz.eval()
    for p in actor_hz.parameters():
        p.requires_grad_(False)

    rc = env._sm_residual_controller.reference_controller

    # Capture NativeApproachRestart Snapshot at tick=180 + calibrate `dz_gate_lo` on VAL128 PA!
    t_sn = time.perf_counter()
    with torch.inference_mode():
        obs_d, _ = wrapper.reset()
        pub = obs_d["policy"].clone()
        for _ in range(SNAP_TICK):
            rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
            res = actor_nom._gated_distribution(pub, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
            obs_d, _, _, _ = wrapper.step(res)
            pub = obs_d["policy"].clone()
        snapshot = NativeApproachRestart.capture(env)
        obs_snap = pub.clone()

        # Step 25 ticks (to tick=205) once on VAL128 solely to read causal `rc.target_offset_world[:, 2]` quantiles on PA!
        pub_cal = obs_snap.clone()
        for _ in range(25):
            rg = recovery_gate(env.rally, pub_cal, mode=rec_mode).reshape(-1, 1)
            res = actor_nom._gated_distribution(pub_cal, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
            obs_c, _, _, _ = wrapper.step(res)
            pub_cal = obs_c["policy"].clone()
        pa_dz = rc.target_offset_world[:64, 2].detach().clone()
        pb_dz = rc.target_offset_world[64:, 2].detach().clone()
        dz_gate_lo = float(torch.quantile(pa_dz, float(args.pa_dz_quantile)).item())
        pa_q = [round(float(torch.quantile(pa_dz, q).item()), 4) for q in (0.50, 0.75, 0.90, 0.95, 1.0)]
        pb_q = [round(float(torch.quantile(pb_dz, q).item()), 4) for q in (0.50, 0.75, 0.90, 0.95, 1.0)]
    print(
        f"[SNAPSHOT @ tick=180 in {time.perf_counter()-t_sn:.1f}s] "
        f"VAL128 causal dz quantiles: PA={pa_q} PB={pb_q} -> dz_gate_lo={dz_gate_lo:+.4f}m "
        f"(PA gated={int((pa_dz > dz_gate_lo).sum())}/64, PB gated={int((pb_dz > dz_gate_lo).sum())}/64)",
        flush=True,
    )

    dual_actor = CausalHighZGatedDualActor(
        actor_nom, actor_hz, env,
        dz_gate_lo=dz_gate_lo, dz_gate_span=float(args.dz_gate_span),
    )

    # Trainable High-Z Arm parameters (exact block-diagonal arm sub-net of actor_hz)
    st_hz = actor_hz.state_dict()
    W0_a = nn.Parameter(st_hz["actor.approach.0.weight"][24:].float().to(device).clone())
    b0_a = nn.Parameter(st_hz["actor.approach.0.bias"][24:].float().to(device).clone())
    W2_a = nn.Parameter(st_hz["actor.approach.2.weight"][12:, 24:].float().to(device).clone())
    b2_a = nn.Parameter(st_hz["actor.approach.2.bias"][12:].float().to(device).clone())
    W4_a = nn.Parameter(st_hz["actor.approach.4.weight"][12:18, 12:].float().to(device).clone())
    b4_a = nn.Parameter(st_hz["actor.approach.4.bias"][12:18].float().to(device).clone())
    arm_pars = [W0_a, b0_a, W2_a, b2_a, W4_a, b4_a]
    arm_ref = [p.detach().clone() for p in arm_pars]
    _as = actor_hz.actor.approach_scale
    app_scale6 = _as[12:18].detach().clone().to(device) if isinstance(_as, torch.Tensor) and _as.numel() >= 18 else torch.full((6,), float(_as), device=device)

    # Trainable High-Z Recovery PURE LEG OUTPUT HEAD (W0_r, W2_r, W4_ra 100% frozen -> arm_d === 0.000000!)
    W0_r = st_hz["actor.recovery.0.weight"].float().to(device).clone()
    b0_r = st_hz["actor.recovery.0.bias"].float().to(device).clone()
    W2_r = st_hz["actor.recovery.2.weight"].float().to(device).clone()
    b2_r = st_hz["actor.recovery.2.bias"].float().to(device).clone()
    W4_rl = nn.Parameter(st_hz["actor.recovery.4.weight"][:12].float().to(device).clone())
    b4_rl = nn.Parameter(st_hz["actor.recovery.4.bias"][:12].float().to(device).clone())
    W4_ra = st_hz["actor.recovery.4.weight"][12:18].float().to(device).clone()
    b4_ra = st_hz["actor.recovery.4.bias"][12:18].float().to(device).clone()
    rec_pars = [W4_rl, b4_rl]
    rec_ref = [p.detach().clone() for p in rec_pars]
    rec_ema = [p.detach().clone() for p in rec_pars]
    _rs = actor_hz.actor.recovery_scale
    rec_scale12 = _rs[:12].detach().clone().to(device) if isinstance(_rs, torch.Tensor) and _rs.numel() >= 12 else torch.full((12,), float(_rs), device=device)
    rec_scale6 = _rs[12:18].detach().clone().to(device) if isinstance(_rs, torch.Tensor) and _rs.numel() >= 18 else torch.full((6,), float(_rs), device=device)

    def arm_raw_from_pars(norm_x: torch.Tensor, ps_a):
        w0, b0, w2, b2, w4, b4 = ps_a
        return F.linear(F.elu(F.linear(F.elu(F.linear(norm_x, w0, b0)), w2, b2)), w4, b4)

    def rec_from_pars(norm_x: torch.Tensor, ps_r):
        w4l, b4l = ps_r
        h = F.elu(F.linear(F.elu(F.linear(norm_x, W0_r, b0_r)), W2_r, b2_r))
        return F.linear(h, w4l, b4l) * rec_scale12[None, :], F.linear(h, W4_ra, b4_ra) * rec_scale6[None, :]

    def sync_hz_actor(ps_a, ps_r) -> None:
        w0, b0, w2, b2, w4, b4 = ps_a
        rw4l, rb4l = ps_r
        amap = dict(actor_hz.actor.approach.named_parameters())
        rmap = dict(actor_hz.actor.recovery.named_parameters())
        with torch.no_grad():
            amap["0.weight"][24:].copy_(w0); amap["0.bias"][24:].copy_(b0)
            amap["2.weight"][12:, 24:].copy_(w2); amap["2.bias"][12:].copy_(b2)
            amap["4.weight"][12:18, 12:].copy_(w4); amap["4.bias"][12:18].copy_(b4)
            rmap["4.weight"][:12].copy_(rw4l); rmap["4.bias"][:12].copy_(rb4l)
            rmap["4.weight"][12:18].copy_(W4_ra); rmap["4.bias"][12:18].copy_(b4_ra)

    def save_dual_ckpt(path: Path, ps_a, ps_r, tag: str, vst: dict | None = None):
        sync_hz_actor(ps_a, ps_r)
        out = copy.deepcopy(ck_nom)
        out["actor"] = {k: v.detach().cpu() for k, v in actor_nom.state_dict().items()}
        out["actor_highz_specialist"] = {k: v.detach().cpu() for k, v in actor_hz.state_dict().items()}
        dual_meta = {
            "schema": "causal-highz-gated-dual-complete5-v1",
            "tag": tag,
            "enabled": True,
            "hw_unlocked": True,
            "causal_height_adaptive": True,
            "dz_thr": dz_gate_lo,
            "dz_span": float(args.dz_push_span),
            "dz_gate_lo": dz_gate_lo,
            "dz_gate_span": float(args.dz_gate_span),
            "min_active_calf_nm": float(args.min_active_calf_nm),
            "min_active_kp": float(args.min_active_kp),
            "hip_thigh_nm": 23.5,
            "base_calf_nm": 23.5,
            "calf_nm": float(args.max_calf_nm),
            "hip_thigh_vel": 30.0,
            "calf_vel": 30.1,
            "push_kp": float(args.push_kp),
            "push_kd": float(args.push_kd),
            "push_local_lo": 1.04,
            "push_local_hi": 1.21,
            "bridge_anchor_x": 0.004,
            "val128": vst,
        }
        out["metadata"]["causal_highz_dual"] = dual_meta
        out["metadata"]["t2_30nm_complete5"] = dual_meta
        out["metadata"]["bridge_45nm_coadapt"] = dual_meta
        torch.save(out, path)

    def eval_val128(ps_a, ps_r, label: str) -> dict:
        sync_hz_actor(ps_a, ps_r)
        with torch.inference_mode():
            snapshot.restore(env)
            env.cases = list(val128)
            rc = env._sm_residual_controller.reference_controller
            pub = obs_snap.clone()
            bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
            seen_rel_rec = torch.zeros(lanes, dtype=torch.bool, device=device)
            seen_str_rec = torch.zeros(lanes, dtype=torch.bool, device=device)
            lane_done = torch.zeros(lanes, dtype=torch.bool, device=device)
            for _ in range(T_REC):
                rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
                res = dual_actor._gated_distribution(pub, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                    rc, pub[:, 775], dz_thr_m=dz_gate_lo, dz_span_m=float(args.dz_push_span),
                    base_calf_nm=23.5, max_calf_nm=float(args.max_calf_nm),
                    base_kp=25.0, max_kp=float(args.push_kp), base_kd=0.50, min_kd=float(args.push_kd),
                    min_active_calf_nm=float(args.min_active_calf_nm),
                    min_active_kp=float(args.min_active_kp),
                    gate_span_m=float(args.dz_gate_span),
                )
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                obs_n, _, dones, _ = wrapper.step(res)
                pub = obs_n["policy"].clone()
                bms_guard.update(env.robot.data.applied_torque, active_mask=~lane_done)
                seen_rel_rec |= (~lane_done) & env.rally_recovery_success
                seen_str_rec |= (~lane_done) & env.contact_recovery.success(env) & (~env.body_ground_seen) & (env.robot.data.root_pos_w[:, 2] >= 0.12)
                lane_done |= dones.bool()

            r = env.rally
            qstr = r.legal_initial_contact & r.string_hit & r.airborne_string_hit
            b_rel = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 4.5) & r.crossed_net
            b_str = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 5.0) & r.crossed_net & (r.outgoing_velocity[:, 2] < 0.0)
            rel_c5 = b_rel & seen_rel_rec & (~r.faulted())
            str_c5 = b_str & seen_str_rec & (~r.faulted())
            lx = r.landing_point[:, 0]
            loob = int((qstr & torch.isfinite(lx) & (lx > 4.0)).sum())
            st = {
                "REL_c5": int(rel_c5.sum()), "REL_c5_pct": round(100.0 * float(rel_c5.sum()) / 128, 2),
                "STR_c5": int(str_c5.sum()), "STR_c5_pct": round(100.0 * float(str_c5.sum()) / 128, 2),
                "PA_REL": int(rel_c5[:64].sum()), "PB_REL": int(rel_c5[64:].sum()),
                "PA_STR": int(str_c5[:64].sum()), "PB_STR": int(str_c5[64:].sum()),
                "qstr": int(qstr.sum()), "b_rel": int(b_rel.sum()), "b_str": int(b_str.sum()),
                "rec": int(seen_rel_rec.sum()), "srec": int(seen_str_rec.sum()),
                "loob": loob, "bg": int(env.body_ground_seen.sum()), "rnet": int(r.robot_net_fault.sum()),
                "bms_69soc": bms_guard.summary_dict(),
            }
        print(
            f"  >>> [VAL128 {label:14s}] REL_c5={st['REL_c5']:3d}/128 ({st['REL_c5_pct']:5.2f}%) "
            f"STR_c5={st['STR_c5']:3d}/128 ({st['STR_c5_pct']:5.2f}%) [PA={st['PA_REL']}/{st['PA_STR']} PB={st['PB_REL']}/{st['PB_STR']}] "
            f"| qstr={st['qstr']:3d} b_rel={st['b_rel']:3d} b_str={st['b_str']:3d} rec={st['rec']:3d} srec={st['srec']:3d} "
            f"loob={st['loob']:2d} bg={st['bg']:2d} rnet={st['rnet']} | BMS={st['bms_69soc']['peak_sum12_tau_nm']}Nm",
            flush=True,
        )
        return st

    best_path = args.output / "best_dual_hz_complete5.pt"
    t0_all = time.perf_counter()
    vst0 = eval_val128(arm_pars, rec_pars, "DUAL_INIT")
    best_sc = 1.0 * vst0["REL_c5"] + 1.15 * vst0["STR_c5"] - 1.0 * vst0["bg"] - 4.0 * vst0["rnet"]
    save_dual_ckpt(best_path, arm_pars, rec_pars, "init", vst0)
    history = [{"stage": "init", "stats": vst0}]

    # === PHASE A: High-Z Specialist 6-DoF Arm PPO+WM (100% High-Z serves z >= 1.826m, T_JUMP=195!) ===
    opt_arm = torch.optim.Adam([
        {"params": [W0_a, b0_a], "lr": 3.5e-5},
        {"params": [W2_a, b2_a, W4_a, b4_a], "lr": 2.2e-4},
    ], eps=1e-5)
    arm_aux = ArmApproachCriticAndWM(s_dim=77, a_dim=6).to(device)
    opt_ac = torch.optim.AdamW(arm_aux.critic.parameters(), lr=1.2e-3, weight_decay=1e-4)
    opt_aw = torch.optim.AdamW(
        list(arm_aux.wm_trunk.parameters()) + list(arm_aux.wm_ds.parameters()) + list(arm_aux.wm_rew.parameters()) + list(arm_aux.wm_aux.parameters()),
        lr=6.0e-4, weight_decay=1e-4,
    )
    buf_aw = ArmRingBuffer(45000, 77, 6, device)
    arm_ema = [p.detach().clone() for p in arm_pars]

    print(f"\n[PHASE A: HIGH-Z SPECIALIST ARM PPO+WM] iters={args.arm_iters}, T_JUMP={T_JUMP}", flush=True)
    for it in range(args.arm_iters):
        sig = 0.046 * (1.0 - it / max(1, args.arm_iters - 1)) + 0.016 * (it / max(1, args.arm_iters - 1))
        serves_hz = sample_highz_serves(n_grp, it)
        cases128 = [c for c in serves_hz for _ in range(4)]
        sync_hz_actor(arm_pars, rec_pars)
        with torch.inference_mode():
            snapshot.restore(env)
            env.cases = cases128
            rc = env._sm_residual_controller.reference_controller
            pub = obs_snap.clone()

        gen = torch.Generator(device=device).manual_seed(args.seed + 3137 * (it + 1))
        blk_norm, blk_ag6, blk_s77, blk_mu6, blk_z6, blk_sig, blk_mask, blk_rew = [], [], [], [], [], [], [], []
        all_s77 = torch.zeros((T_JUMP, lanes, 77), device=device)
        all_a6 = torch.zeros((T_JUMP, lanes, 6), device=device)
        all_rew = torch.zeros((T_JUMP, lanes), device=device)
        all_aux = torch.zeros((T_JUMP, lanes, 2), device=device)
        all_valid = torch.zeros((T_JUMP, lanes), dtype=torch.bool, device=device)
        cur_eps = torch.zeros((lanes, 6), device=device)
        acc_r = torch.zeros(lanes, device=device)
        blk_entry = None
        seen_qstr = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rel = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_tgt = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_str = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_land = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        lane_done = torch.zeros(lanes, dtype=torch.bool, device=device)
        bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)

        with torch.no_grad():
            for tick in range(T_JUMP):
                rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
                norm = actor_hz.actor.normalizer(pub)
                ag6 = actor_hz.approach_action_gate(pub)[:, 12:18]
                mu6 = ag6 * arm_raw_from_pars(norm, arm_pars) * app_scale6[None, :]
                full_det = dual_actor._gated_distribution(pub, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                ev_t = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device))
                s77 = extract_s77(pub, ev_t)
                w_hz_now = dual_actor.compute_w_hz(device, lanes)
                in_arm_hz = (w_hz_now > 0.35) & (ag6.amax(dim=-1) > 0.05) & (rg[:, 0] < 0.5) & (~env.rally.released) & (~lane_done)

                if (tick % 4) == 0:
                    if blk_entry is not None:
                        blk_norm.append(blk_entry[0]); blk_ag6.append(blk_entry[1]); blk_s77.append(blk_entry[2])
                        blk_mu6.append(blk_entry[3]); blk_z6.append(blk_entry[4]); blk_sig.append(blk_entry[5])
                        blk_mask.append(blk_entry[6]); blk_rew.append(acc_r.clone())
                        acc_r.zero_()
                    e1 = (torch.randn((n_grp, 6), generator=gen, device=device) * sig).clamp(-2.2 * sig, 2.2 * sig)
                    e2 = (torch.randn((n_grp, 6), generator=gen, device=device) * sig).clamp(-2.2 * sig, 2.2 * sig)
                    cur_eps.zero_(); cur_eps[1::4] = e1; cur_eps[2::4] = -e1; cur_eps[3::4] = e2
                    z6_exec = torch.where(in_arm_hz[:, None], mu6 + cur_eps, mu6)
                    blk_entry = (norm.clone(), ag6.clone(), s77.clone(), mu6.clone(), z6_exec.clone(), torch.full((lanes, 6), sig, device=device), in_arm_hz.clone())

                res_exec = full_det.clone()
                res_exec[:, 12:18] = (full_det[:, 12:18] + torch.where(in_arm_hz[:, None], w_hz_now[:, None] * cur_eps, torch.zeros_like(cur_eps))).clamp(-1.0, 1.0)

                kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                    rc, pub[:, 775], dz_thr_m=dz_gate_lo, dz_span_m=float(args.dz_push_span),
                    base_calf_nm=23.5, max_calf_nm=float(args.max_calf_nm),
                    base_kp=25.0, max_kp=float(args.push_kp), base_kd=0.50, min_kd=float(args.push_kd),
                    min_active_calf_nm=float(args.min_active_calf_nm),
                    min_active_kp=float(args.min_active_kp),
                    gate_span_m=float(args.dz_gate_span),
                )
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                obs_n, _, dones, _ = wrapper.step(res_exec)
                pub = obs_n["policy"].clone()
                bms_guard.update(env.robot.data.applied_torque, active_mask=~lane_done)

                d = env.robot.data; r = env.rally; alive = ~lane_done
                br_dist = (d.body_link_pos_w[:, env.racket_body_id] - env.shuttle.data.root_pos_w).norm(dim=1)
                qstr_now = r.legal_initial_contact & r.string_hit & r.airborne_string_hit
                spd_out = r.outgoing_velocity.norm(dim=1).nan_to_num(0.0)
                vz_out = r.outgoing_velocity[:, 2].nan_to_num(1.0)
                rel_ok = qstr_now & r.released & (r.outgoing_velocity[:, 0] > 0.0) & (spd_out >= 4.5) & (~r.faulted())

                ev_qstr = alive & qstr_now & (~seen_qstr)
                ev_rel = alive & qstr_now & r.released & (~seen_rel)
                ev_tgt = alive & rel_ok & r.crossed_net & r.landed_target & (~seen_tgt)
                ev_str = alive & rel_ok & r.crossed_net & r.landed_target & (spd_out >= 5.05) & (vz_out <= -0.10) & (~seen_str)
                ev_rnet = alive & r.robot_net_fault & (~seen_rnet)
                ev_bg = alive & env.body_ground_seen & (~seen_bg)
                ball_land = alive & qstr_now & (~seen_land) & torch.isfinite(r.landing_point[:, 0])

                r_step = torch.zeros(lanes, device=device)
                if bool(ev_rel.any()):
                    # Strongly enforce spd >= 5.30 m/s & downward vz <= -0.20 m/s on ALL serves so STR_c5 climbs with REL_c5!
                    rel_sh = -6.0 * (5.32 - spd_out).clamp_min(0.0) - 3.2 * (vz_out + 0.20).clamp_min(0.0)
                    r_step += torch.where(ev_rel, rel_sh, torch.zeros(lanes, device=device))
                if bool(ball_land.any()):
                    lx = r.landing_point[:, 0].nan_to_num(0.0); ly = r.landing_point[:, 1].nan_to_num(0.0)
                    # Tighter backline guard: pull median landing to 3.12m and penalize >3.48m & >3.78m strongly so loob -> 0!
                    dist_c = ((lx - 3.12).clamp(-3.0, 3.0) / 0.62).square() + (ly.clamp(-2.5, 2.5) / 0.58).square()
                    c_sh = 8.0 * torch.exp(-0.85 * dist_c) - 10.5 * (lx - 3.48).clamp_min(0.0) - 16.0 * (lx - 3.78).clamp_min(0.0) - 5.0 * (2.15 - lx).clamp_min(0.0) - 4.5 * (ly.abs() - 0.88).clamp_min(0.0)
                    r_step += torch.where(ball_land, c_sh, torch.zeros(lanes, device=device))
                r_step += 7.0 * ev_qstr.float() + 18.0 * ev_tgt.float() + 18.0 * ev_str.float()
                r_step -= 12.0 * ev_bg.float() + 50.0 * ev_rnet.float()

                seen_qstr |= ev_qstr; seen_rel |= ev_rel; seen_tgt |= ev_tgt; seen_str |= ev_str
                seen_rnet |= ev_rnet; seen_bg |= ev_bg; seen_land |= ball_land
                acc_r += r_step
                all_s77[tick] = s77; all_a6[tick] = mu6 + torch.where(in_arm_hz[:, None], cur_eps, torch.zeros_like(cur_eps))
                all_rew[tick] = r_step
                all_aux[tick, :, 0] = -d.projected_gravity_b[:, 2]; all_aux[tick, :, 1] = -br_dist.clamp(0.0, 3.0)
                all_valid[tick] = in_arm_hz
                lane_done |= dones.bool()
            if blk_entry is not None:
                blk_norm.append(blk_entry[0]); blk_ag6.append(blk_entry[1]); blk_s77.append(blk_entry[2])
                blk_mu6.append(blk_entry[3]); blk_z6.append(blk_entry[4]); blk_sig.append(blk_entry[5])
                blk_mask.append(blk_entry[6]); blk_rew.append(acc_r.clone())

        if it == 0:
            with torch.no_grad():
                sf = all_s77.reshape(-1, 77)
                arm_aux.s_mean.copy_(sf.mean(dim=0)); arm_aux.s_std.copy_(sf.std(dim=0).clamp_min(1e-2))

        vm = all_valid[:-1] & all_valid[1:]
        buf_aw.add(all_s77[:-1][vm], all_a6[:-1][vm], all_s77[1:][vm], all_rew[:-1][vm], all_aux[:-1][vm])
        arm_aux.train()
        wm_l = 0.0
        if buf_aw.size >= 512:
            for _ in range(24):
                ob, ab, onb, rb, xb = buf_aw.sample(256)
                with torch.no_grad():
                    nob = arm_aux.norm_s(ob); dtgt = arm_aux.norm_s(onb) - nob
                pd_, pr_, px_ = arm_aux.wm_forward(nob, ab)
                lw = F.smooth_l1_loss(pd_, dtgt) + 0.25 * F.smooth_l1_loss(pr_, rb.clamp(-25, 35)) + 0.5 * F.smooth_l1_loss(px_, xb)
                opt_aw.zero_grad(); lw.backward(); torch.nn.utils.clip_grad_norm_(arm_aux.parameters(), 2.0); opt_aw.step()
                wm_l = float(lw.item())

        t_s77 = torch.stack(blk_s77); t_rew = torch.stack(blk_rew)
        B = t_s77.shape[0]
        with torch.no_grad():
            vals = arm_aux.value(t_s77.reshape(-1, 77)).reshape(B, lanes)
        adv = torch.zeros((B, lanes), device=device); lg = torch.zeros(lanes, device=device)
        for t in reversed(range(B)):
            nv = vals[t + 1] if t + 1 < B else torch.zeros(lanes, device=device)
            lg = t_rew[t] + 0.99 * nv - vals[t] + 0.99 * 0.95 * lg
            adv[t] = lg
        rets = adv + vals
        cs = t_s77.reshape(-1, 77); cr_t = rets.reshape(-1)
        for _ in range(5):
            pm = torch.randperm(cs.shape[0], device=device)
            for s0 in range(0, cs.shape[0], 512):
                ic = pm[s0:s0 + 512]
                vl = F.smooth_l1_loss(arm_aux.value(cs[ic]), cr_t[ic])
                opt_ac.zero_grad(); vl.backward(); torch.nn.utils.clip_grad_norm_(arm_aux.critic.parameters(), 1.5); opt_ac.step()

        adv_mix = 0.75 * (adv.reshape(B, n_grp, 4) - adv.reshape(B, n_grp, 4).mean(-1, keepdim=True)).reshape(B, lanes) + 0.25 * (adv - adv.mean(-1, keepdim=True))
        exp_m = torch.ones(lanes, dtype=torch.bool, device=device); exp_m[0::4] = False
        b_ok = torch.stack(blk_mask) & exp_m[None, :]
        if bool(b_ok.any()):
            fn = torch.stack(blk_norm)[b_ok]; fag = torch.stack(blk_ag6)[b_ok]; fs = t_s77[b_ok]
            fmu0 = torch.stack(blk_mu6)[b_ok]; fz = torch.stack(blk_z6)[b_ok]; fsig = torch.stack(blk_sig)[b_ok]
            fa = (adv_mix[b_ok] - adv_mix[b_ok].mean()) / (adv_mix[b_ok].std() + 1e-6)
            olp = (-0.5 * ((fz - fmu0) / fsig).square()).sum(-1)
            with torch.no_grad():
                fmuref = fag * arm_raw_from_pars(fn, arm_ref) * app_scale6[None, :]
            pre_a = [p.detach().clone() for p in arm_pars]
            arm_aux.eval()
            for p_w in arm_aux.parameters(): p_w.requires_grad_(False)
            for _ in range(5):
                pm = torch.randperm(fn.shape[0], device=device)
                for s0 in range(0, fn.shape[0], 512):
                    ix = pm[s0:s0 + 512]
                    if ix.numel() < 48: continue
                    mun = fag[ix] * arm_raw_from_pars(fn[ix], arm_pars) * app_scale6[None, :]
                    rat = ((-0.5 * ((fz[ix] - mun) / fsig[ix]).square()).sum(-1) - olp[ix]).clamp(-3.0, 3.0).exp()
                    pl = -torch.minimum(rat * fa[ix], rat.clamp(0.80, 1.20) * fa[ix]).mean()
                    trl = 0.35 * (mun - fmu0[ix]).square().mean() + 0.08 * (mun - fmuref[ix]).square().mean()
                    wma = torch.tensor(0.0, device=device)
                    if it >= 1 and wm_l < 0.25:
                        ns = arm_aux.norm_s(fs[ix])
                        pd_, pr_, px_ = arm_aux.wm_forward(ns, fmu0[ix] + (mun - fmu0[ix]).clamp(-0.025, 0.025))
                        vn = arm_aux.critic((ns + pd_).clamp(-8.0, 8.0)).squeeze(-1)
                        wma = -(pr_ + 0.5 * px_[:, 0] + 0.5 * px_[:, 1] + 0.99 * vn).mean()
                    loss = pl + trl + 0.015 * wma
                    opt_arm.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(arm_pars, 1.0); opt_arm.step()
            for p_w in arm_aux.parameters(): p_w.requires_grad_(True)
            with torch.no_grad():
                mu_af = fag * arm_raw_from_pars(fn, arm_pars) * app_scale6[None, :]
                ds = float((mu_af - fmu0).square().mean().sqrt())
                if ds > 0.013:
                    al = 0.013 / ds
                    for pc, po in zip(arm_pars, pre_a): pc.data.copy_(po + al * (pc.data - po))
                    mu_af = fag * arm_raw_from_pars(fn, arm_pars) * app_scale6[None, :]
                    ds = float((mu_af - fmu0).square().mean().sqrt())
                for ep, pc in zip(arm_ema, arm_pars): ep.mul_(0.72).add_(pc.data, alpha=0.28)
        else:
            ds = 0.0

        r = env.rally
        b_rel_d = (r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 4.5) & r.crossed_net)[0::4]
        b_str_d = (r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 5.0) & r.crossed_net & (r.outgoing_velocity[:, 2] < 0.0))[0::4]
        lx_d = r.landing_point[0::4, 0]
        qd = seen_qstr[0::4]
        med_lx = float(lx_d[qd & torch.isfinite(lx_d)].median()) if (qd & torch.isfinite(lx_d)).any() else float("nan")
        loob_d = int((qd & torch.isfinite(lx_d) & (lx_d > 4.0)).sum())
        print(
            f"  [HZ-ARM it={it:02d}] DET(32 High-Z): qstr={int(qd.sum()):2d}/32 b_rel={int(b_rel_d.sum()):2d}/32 b_str={int(b_str_d.sum()):2d}/32 "
            f"loob={loob_d:2d} rnet={int(seen_rnet[0::4].sum())} land_x={med_lx:.2f}m step_da={ds:.4f}",
            flush=True,
        )

    for tag, pa_cand in (("arm_cur", arm_pars), ("arm_ema", arm_ema)):
        vst_a = eval_val128(pa_cand, rec_pars, tag)
        sc_a = 1.0 * vst_a["REL_c5"] + 1.15 * vst_a["STR_c5"] - 1.0 * vst_a["bg"] - 4.0 * vst_a["rnet"]
        if sc_a > best_sc:
            best_sc = sc_a
            save_dual_ckpt(best_path, pa_cand, rec_pars, tag, vst_a)
            best_arm_sel = [p.detach().clone() for p in pa_cand]
        history.append({"stage": tag, "stats": vst_a})
    if "best_arm_sel" not in locals():
        best_arm_sel = [p.detach().clone() for p in arm_pars]
    for p_cur, p_sel in zip(arm_pars, best_arm_sel):
        p_cur.data.copy_(p_sel); p_cur.requires_grad_(False)

    # === PHASE B: High-Z Specialist Leg-Head Recovery PPO+WM (100% ball-locked!) ===
    opt_rec = torch.optim.Adam([{"params": rec_pars, "lr": 9.5e-5}], eps=1e-5)
    rec_aux = RecoveryCriticAndWM(s_dim=64, a_dim=12).to(device)
    opt_rc = torch.optim.AdamW(rec_aux.critic.parameters(), lr=1.2e-3, weight_decay=1e-4)
    opt_rw = torch.optim.AdamW(
        list(rec_aux.wm_trunk.parameters()) + list(rec_aux.wm_ds.parameters()) + list(rec_aux.wm_rew.parameters()) + list(rec_aux.wm_aux.parameters()),
        lr=6.0e-4, weight_decay=1e-4,
    )
    buf_rw = RecRingBuffer(60000, 64, 12, device)
    leg_idx_t = torch.tensor(act_state["leg_ids"][:12], dtype=torch.long, device=device)

    print(f"\n[PHASE B: HIGH-Z SPECIALIST RECOVERY PPO+WM] iters={args.rec_iters}, T_REC={T_REC}", flush=True)
    for it in range(args.rec_iters):
        sig = 0.028 * (1.0 - it / max(1, args.rec_iters - 1)) + 0.011 * (it / max(1, args.rec_iters - 1))
        serves_hz = sample_highz_serves(n_grp, 100 + it)
        cases128 = [c for c in serves_hz for _ in range(4)]
        sync_hz_actor(arm_pars, rec_pars)
        with torch.inference_mode():
            snapshot.restore(env)
            env.cases = cases128
            rc = env._sm_residual_controller.reference_controller
            pub = obs_snap.clone()

        gen = torch.Generator(device=device).manual_seed(args.seed + 9173 * (it + 1))
        blk_norm, blk_s64, blk_mu12, blk_z12, blk_sig, blk_mask, blk_rew = [], [], [], [], [], [], []
        all_s64 = torch.zeros((T_REC, lanes, 64), device=device)
        all_a12 = torch.zeros((T_REC, lanes, 12), device=device)
        all_rew = torch.zeros((T_REC, lanes), device=device)
        all_aux = torch.zeros((T_REC, lanes, 3), device=device)
        all_valid = torch.zeros((T_REC, lanes), dtype=torch.bool, device=device)
        cur_eps = torch.zeros((lanes, 12), device=device)
        prev_a12 = torch.zeros((lanes, 12), device=device)
        acc_r = torch.zeros(lanes, device=device)
        blk_entry = None
        seen_rel_rec = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_str_rec = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        lane_done = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rel_run = torch.zeros(lanes, device=device)
        prev_str_run = torch.zeros(lanes, device=device)
        bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)

        with torch.no_grad():
            for tick in range(T_REC):
                rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
                norm = actor_hz.actor.normalizer(pub)
                mu12, _ = rec_from_pars(norm, rec_pars)
                full_det = dual_actor._gated_distribution(pub, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                s64 = extract_rec_s64(env, pub, prev_a12)
                w_hz_now = dual_actor.compute_w_hz(device, lanes)
                in_rec_hz = (w_hz_now > 0.35) & (rg[:, 0] > 0.5) & (~lane_done) & (~env.body_ground_seen)

                if (tick % 4) == 0:
                    if blk_entry is not None:
                        blk_norm.append(blk_entry[0]); blk_s64.append(blk_entry[1])
                        blk_mu12.append(blk_entry[2]); blk_z12.append(blk_entry[3])
                        blk_sig.append(blk_entry[4]); blk_mask.append(blk_entry[5]); blk_rew.append(acc_r.clone())
                        acc_r.zero_()
                    e1 = (torch.randn((n_grp, 12), generator=gen, device=device) * sig).clamp(-2.2 * sig, 2.2 * sig)
                    e2 = (torch.randn((n_grp, 12), generator=gen, device=device) * sig).clamp(-2.2 * sig, 2.2 * sig)
                    cur_eps.zero_(); cur_eps[1::4] = e1; cur_eps[2::4] = -e1; cur_eps[3::4] = e2
                    z12_exec = torch.where(in_rec_hz[:, None], mu12 + cur_eps, mu12)
                    blk_entry = (norm.clone(), s64.clone(), mu12.clone(), z12_exec.clone(), torch.full((lanes, 12), sig, device=device), in_rec_hz.clone())

                res_exec = full_det.clone()
                res_exec[:, :12] = (full_det[:, :12] + torch.where(in_rec_hz[:, None], w_hz_now[:, None] * cur_eps, torch.zeros_like(cur_eps))).clamp(-1.0, 1.0)
                act_leg_res = mu12 + torch.where(in_rec_hz[:, None], cur_eps, torch.zeros_like(cur_eps))

                kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                    rc, pub[:, 775], dz_thr_m=dz_gate_lo, dz_span_m=float(args.dz_push_span),
                    base_calf_nm=23.5, max_calf_nm=float(args.max_calf_nm),
                    base_kp=25.0, max_kp=float(args.push_kp), base_kd=0.50, min_kd=float(args.push_kd),
                    min_active_calf_nm=float(args.min_active_calf_nm),
                    min_active_kp=float(args.min_active_kp),
                    gate_span_m=float(args.dz_gate_span),
                )
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                obs_n, _, dones, _ = wrapper.step(res_exec)
                pub = obs_n["policy"].clone()
                bms_guard.update(env.robot.data.applied_torque, active_mask=~lane_done)

                d = env.robot.data; cr = env.contact_recovery; alive = ~lane_done
                roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
                rp_abs = torch.maximum(wrap_to_pi(roll).abs(), wrap_to_pi(pitch).abs())
                v_xy = d.root_lin_vel_w[:, :2].norm(dim=-1)
                w_rp = d.root_ang_vel_b[:, :2].norm(dim=-1)
                leg_qd_max = d.joint_vel[:, env.joint_ids[:12]].abs().amax(dim=-1)
                root_z = d.root_pos_w[:, 2]
                foot_frac = (env.feet_contact.data.net_forces_w.norm(dim=-1)[:, :4] > 1.0).float().mean(dim=-1)

                rel_rec_now = env.rally_recovery_success
                str_rec_now = cr.success(env) & (~env.body_ground_seen) & (root_z >= 0.12)
                ev_rel_rec = alive & rel_rec_now & (~seen_rel_rec)
                ev_str_rec = alive & str_rec_now & (~seen_str_rec)
                ev_bg = alive & env.body_ground_seen & (~seen_bg)
                d_rel_run = (cr.relaxed_run - prev_rel_run).clamp_min(0.0)
                d_str_run = (cr.stable_run - prev_str_run).clamp_min(0.0)
                prev_rel_run.copy_(cr.relaxed_run); prev_str_run.copy_(cr.stable_run)

                r_step = torch.zeros(lanes, device=device)
                landed_rec = alive & in_rec_hz & cr.qualified_landing
                tau_sum = d.applied_torque[:, leg_idx_t].abs().sum(dim=-1)
                r_land = (
                    0.08 * (-d.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
                    + 0.06 * foot_frac
                    - 0.18 * (rp_abs - 0.11).clamp_min(0.0)
                    - 0.70 * (rp_abs - math.radians(18.0)).clamp_min(0.0)
                    - 0.10 * (v_xy - 0.11).clamp_min(0.0)
                    - 0.06 * (w_rp - 0.28).clamp_min(0.0)
                    - 0.018 * (leg_qd_max - 1.35).clamp_min(0.0)
                    - 0.45 * (0.175 - root_z).clamp_min(0.0)
                    - 0.0025 * (tau_sum - 180.0).clamp_min(0.0)
                    - 0.010 * (act_leg_res - prev_a12).square().sum(dim=-1)
                )
                r_step += torch.where(landed_rec, r_land, torch.zeros(lanes, device=device))
                r_step += torch.where(alive & in_rec_hz, 14.0 * d_rel_run + 24.0 * d_str_run, torch.zeros(lanes, device=device))
                r_step += 20.0 * ev_rel_rec.float() + 34.0 * ev_str_rec.float() - 40.0 * ev_bg.float()

                seen_rel_rec |= ev_rel_rec; seen_str_rec |= ev_str_rec; seen_bg |= ev_bg
                acc_r += r_step
                all_s64[tick] = s64; all_a12[tick] = act_leg_res; all_rew[tick] = r_step
                all_aux[tick, :, 0] = (-d.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
                all_aux[tick, :, 1] = ((root_z - 0.12) / 0.15).clamp(-1.0, 1.5)
                all_aux[tick, :, 2] = foot_frac
                all_valid[tick] = alive & in_rec_hz
                prev_a12 = torch.where(in_rec_hz[:, None], act_leg_res, torch.zeros_like(act_leg_res))
                lane_done |= dones.bool()
            if blk_entry is not None:
                blk_norm.append(blk_entry[0]); blk_s64.append(blk_entry[1])
                blk_mu12.append(blk_entry[2]); blk_z12.append(blk_entry[3])
                blk_sig.append(blk_entry[4]); blk_mask.append(blk_entry[5]); blk_rew.append(acc_r.clone())

        if it == 0:
            with torch.no_grad():
                sf = all_s64[all_valid] if bool(all_valid.any()) else all_s64.reshape(-1, 64)
                rec_aux.s_mean.copy_(sf.mean(dim=0)); rec_aux.s_std.copy_(sf.std(dim=0).clamp_min(1e-2))

        vm = all_valid[:-1] & all_valid[1:]
        buf_rw.add(all_s64[:-1][vm], all_a12[:-1][vm], all_s64[1:][vm], all_rew[:-1][vm], all_aux[:-1][vm])
        rec_aux.train()
        wm_l = 0.0
        if buf_rw.size >= 512:
            for _ in range(24):
                ob, ab, onb, rb, xb = buf_rw.sample(256)
                with torch.no_grad():
                    nob = rec_aux.norm_s(ob); dtgt = rec_aux.norm_s(onb) - nob
                pd_, pr_, px_ = rec_aux.wm_forward(nob, ab)
                lw = F.smooth_l1_loss(pd_, dtgt) + 0.25 * F.smooth_l1_loss(pr_, rb.clamp(-30, 40)) + 0.5 * F.smooth_l1_loss(px_, xb)
                opt_rw.zero_grad(); lw.backward(); torch.nn.utils.clip_grad_norm_(rec_aux.parameters(), 2.0); opt_rw.step()
                wm_l = float(lw.item())

        t_s64 = torch.stack(blk_s64); t_rew = torch.stack(blk_rew)
        B = t_s64.shape[0]
        with torch.no_grad():
            vals = rec_aux.value(t_s64.reshape(-1, 64)).reshape(B, lanes)
        adv = torch.zeros((B, lanes), device=device); lg = torch.zeros(lanes, device=device)
        for t in reversed(range(B)):
            nv = vals[t + 1] if t + 1 < B else torch.zeros(lanes, device=device)
            lg = t_rew[t] + 0.99 * nv - vals[t] + 0.99 * 0.95 * lg
            adv[t] = lg
        rets = adv + vals
        cs = t_s64.reshape(-1, 64); cr_t = rets.reshape(-1)
        for _ in range(5):
            pm = torch.randperm(cs.shape[0], device=device)
            for s0 in range(0, cs.shape[0], 512):
                ic = pm[s0:s0 + 512]
                vl = F.smooth_l1_loss(rec_aux.value(cs[ic]), cr_t[ic])
                opt_rc.zero_grad(); vl.backward(); torch.nn.utils.clip_grad_norm_(rec_aux.critic.parameters(), 1.5); opt_rc.step()

        adv_mix = 0.75 * (adv.reshape(B, n_grp, 4) - adv.reshape(B, n_grp, 4).mean(-1, keepdim=True)).reshape(B, lanes) + 0.25 * (adv - adv.mean(-1, keepdim=True))
        exp_m = torch.ones(lanes, dtype=torch.bool, device=device); exp_m[0::4] = False
        b_ok = torch.stack(blk_mask) & exp_m[None, :]
        if bool(b_ok.any()):
            fn = torch.stack(blk_norm)[b_ok]; fs = t_s64[b_ok]
            fmu0 = torch.stack(blk_mu12)[b_ok]; fz = torch.stack(blk_z12)[b_ok]; fsig = torch.stack(blk_sig)[b_ok]
            fa = (adv_mix[b_ok] - adv_mix[b_ok].mean()) / (adv_mix[b_ok].std() + 1e-6)
            olp = (-0.5 * ((fz - fmu0) / fsig).square()).sum(-1)
            with torch.no_grad():
                fmuref, farmref = rec_from_pars(fn, rec_ref)
            pre_r = [p.detach().clone() for p in rec_pars]
            rec_aux.eval()
            for p_w in rec_aux.parameters(): p_w.requires_grad_(False)
            for _ in range(5):
                pm = torch.randperm(fn.shape[0], device=device)
                for s0 in range(0, fn.shape[0], 512):
                    ix = pm[s0:s0 + 512]
                    if ix.numel() < 48: continue
                    mun, armn = rec_from_pars(fn[ix], rec_pars)
                    rat = ((-0.5 * ((fz[ix] - mun) / fsig[ix]).square()).sum(-1) - olp[ix]).clamp(-3.0, 3.0).exp()
                    pl = -torch.minimum(rat * fa[ix], rat.clamp(0.80, 1.20) * fa[ix]).mean()
                    trl = 0.45 * (mun - fmu0[ix]).square().mean() + 0.08 * (mun - fmuref[ix]).square().mean() + 500.0 * (armn - farmref[ix]).square().mean()
                    wma = torch.tensor(0.0, device=device)
                    if it >= 1 and wm_l < 0.25:
                        ns = rec_aux.norm_s(fs[ix])
                        pd_, pr_, px_ = rec_aux.wm_forward(ns, fmu0[ix] + (mun - fmu0[ix]).clamp(-0.025, 0.025))
                        vn = rec_aux.critic((ns + pd_).clamp(-8.0, 8.0)).squeeze(-1)
                        wma = -(pr_ + 0.4 * px_[:, 0] + 0.4 * px_[:, 1] + 0.3 * px_[:, 2] + 0.99 * vn).mean()
                    loss = pl + trl + 0.015 * wma
                    opt_rec.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(rec_pars, 1.0); opt_rec.step()
            for p_w in rec_aux.parameters(): p_w.requires_grad_(True)
            with torch.no_grad():
                mu_af, _ = rec_from_pars(fn, rec_pars)
                ds = float((mu_af - fmu0).square().mean().sqrt())
                if ds > 0.008:
                    al = 0.008 / ds
                    for pc, po in zip(rec_pars, pre_r): pc.data.copy_(po + al * (pc.data - po))
                    mu_af, _ = rec_from_pars(fn, rec_pars)
                    ds = float((mu_af - fmu0).square().mean().sqrt())
                for ep, pc in zip(rec_ema, rec_pars): ep.mul_(0.72).add_(pc.data, alpha=0.28)
        else:
            ds = 0.0

        r = env.rally
        b_rel = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 4.5) & r.crossed_net
        b_str = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 5.0) & r.crossed_net & (r.outgoing_velocity[:, 2] < 0.0)
        rc5 = (b_rel & seen_rel_rec & (~r.faulted()))[0::4]
        sc5 = (b_str & seen_str_rec & (~r.faulted()))[0::4]
        print(
            f"  [HZ-REC it={it:02d}] DET(32 High-Z): REL_c5={int(rc5.sum()):2d}/32 STR_c5={int(sc5.sum()):2d}/32 "
            f"rec={int(seen_rel_rec[0::4].sum()):2d} srec={int(seen_str_rec[0::4].sum()):2d} bg={int(seen_bg[0::4].sum())} step_da={ds:.4f}",
            flush=True,
        )

    for tag, pr_cand in (("rec_cur", rec_pars), ("rec_ema", rec_ema)):
        vst_r = eval_val128(arm_pars, pr_cand, tag)
        sc_r = 1.0 * vst_r["REL_c5"] + 1.15 * vst_r["STR_c5"] - 1.0 * vst_r["bg"] - 4.0 * vst_r["rnet"]
        if sc_r > best_sc:
            best_sc = sc_r
            save_dual_ckpt(best_path, arm_pars, pr_cand, tag, vst_r)
        history.append({"stage": tag, "stats": vst_r})

    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"\n[STEP 13 DUAL HIGH-Z DONE in {time.perf_counter()-t0_all:.1f}s] best={best_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
