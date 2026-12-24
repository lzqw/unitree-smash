#!/usr/bin/env python3
"""Step 29B: Stage-2 Exact 16 kHz (62.5 us) Complete5 PPO for Zero-Wait Simultaneous Move + Jump-Smash.

Optimizes `SimultaneousLungeTakeoffNet` (initialized from Stage 1 `step29a_best_zonea.pt`) directly on
exact 16 kHz PhysX shuttle-string collision & terminal `REL_c5` / `STR_c5` / `BMS` rewards:
  - True zero-wait simultaneous launch (`t_launch = 0.00 s`, ZERO 2.00 s bridge wait!).
  - Jointly trains across `d = 0.00 m` (zero-offset upright standing) AND Zone A `d in [0.02, 0.30] m`
    (all 4 orthogonal directions + isotropic angles) so a SINGLE causal policy achieves REL_c5 >= 80%
    at exact 16 kHz both at d=0 and across Zone A simultaneous offsets!
  - Strictly zero FIXED128 / INDEPENDENT512 / val256_strict training leakage (asserted via reserved_case_ids).
  - Model selection strictly on non-FIXED128 `val256_strict` at exact 16 kHz (128 d=0 + 128 Zone A).
"""
from __future__ import annotations

import argparse
import builtins
import faulthandler
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
APP_ROOT = Path("/home/autodrive/supermimic_e1_v2_approach_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
for _p in (str(APP_ROOT / "scripts"), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)


def print(*args, **kwargs):
    try:
        builtins.print(*args, **kwargs)
    except BrokenPipeError:
        pass


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def build_sim_block_starts(t_end: int = 260) -> set[int]:
    starts = set()
    t = 0
    while t < t_end:
        starts.add(t)
        t += 5 if t < 100 else 10
    return starts


def main() -> None:
    from isaaclab.app import AppLauncher
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-sim-ckpt", type=Path, default=HERE / "step29a_simultaneous_supermimic_2khz/step29a_best_zonea.pt")
    ap.add_argument("--v33d-ckpt", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt"))
    ap.add_argument("--v37-ckpt", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt"))
    ap.add_argument("--output", type=Path, default=HERE / "step29b_simultaneous_complete5_16khz")
    ap.add_argument("--physics-dt", type=float, default=6.25e-5)
    ap.add_argument("--lanes", type=int, default=128)
    ap.add_argument("--iterations", type=int, default=21)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--max-radius", type=float, default=0.16)
    ap.add_argument("--zero-frac", type=float, default=0.60)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--kl-target", type=float, default=0.025)
    ap.add_argument("--kl-hard", type=float, default=0.080)
    ap.add_argument("--seed", type=int, default=992950)
    ap.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    faulthandler.enable()
    stop_req = {"sig": None}
    for _s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(_s, lambda s, _f: stop_req.__setitem__("sig", int(s)))

    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from freeze_full_racket_protocol_v4 import incoming_cases
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, validate_sweep_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_robot_usd_override,
        configure_env_actuators, decode_norm_to_q, encode_q_to_norm,
        resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from simultaneous_jump_controller import (
        DEFAULT_READY_X_M, DEFAULT_READY_Y_M, SIM_OBS_DIM,
        SimTemporalCritic, SimultaneousLungeTakeoffNet,
        apply_zero_wait_pd_and_bms, build_zero_wait_env_class,
        compute_standing_prior_q_base, extract_sim_obs58, sample_zone_a_offsets,
    )

    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    assert sha256_file(args.v33d_ckpt) == "a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b"
    assert sha256_file(args.v37_ckpt) == "db542764bf76cfb9038386f20d21ebf6512efe035a2aade986b322263239944d"

    init_ck = torch.load(args.init_sim_ckpt, map_location="cpu", weights_only=False)
    base_ckpt_p = Path(init_ck["base_step28_ckpt"])
    ck_base = torch.load(base_ckpt_p, map_location="cpu", weights_only=False)
    meta_c = ck_base.get("metadata", {}).get("causal_highz_dual") or {}
    source_path = Path(ck_base["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop("approach_ball_scoring", None)
    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    forb = reserved_case_ids(exec_root)
    # Build large 1,024-serve strictly disjoint training pool (40% PA + 60% PB for strong PB robustness!)
    pa_pool = [c for c in incoming_cases(700, args.seed + 101, "A") if c["case_id"] not in forb][:410]
    pb_pool = [c for c in incoming_cases(900, args.seed + 202, "B") if c["case_id"] not in forb][:614]
    train_pool = pa_pool + pb_pool
    assert len(train_pool) == 1024 and not (set(c["case_id"] for c in train_pool) & forb)

    lanes = int(args.lanes)
    assert lanes % 4 == 0 and lanes <= 256
    n_groups = lanes // 4
    half_v = lanes // 2

    val_cases_all = json.loads(Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json").read_text())["cases"]
    assert len(val_cases_all) == 256
    # Balanced PA/PB validation subset of size `lanes`: first half d=0, second half simultaneous offset [0.03, max_radius]
    pa_v = [c for c in val_cases_all if c["panel"] == "A"]
    pb_v = [c for c in val_cases_all if c["panel"] == "B"]
    q_h = half_v // 2
    val_cases = pa_v[:q_h] + pb_v[:q_h] + pa_v[q_h:2*q_h] + pb_v[q_h:2*q_h]
    assert len(val_cases) == lanes
    rng_val = np.random.default_rng(20261208)
    val_dx = np.zeros(lanes, dtype=np.float32)
    val_dy = np.zeros(lanes, dtype=np.float32)
    for k in range(half_v):
        ln = half_v + k
        r_m = float(rng_val.uniform(0.03, max(0.04, args.max_radius)))
        ang = [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi][k % 4]
        val_dx[ln] = r_m * math.cos(ang)
        val_dy[ln] = r_m * math.sin(ang)

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 3.20
    cfg.seed = args.seed
    cfg.sim.device = args.physics_device
    if abs(cfg.sim.dt - 6.25e-5) < 1e-9:
        validate_sweep_contract(cfg, run_contract, None)
    active_usd = apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    ZeroWaitEnv = build_zero_wait_env_class()
    env = ZeroWaitEnv(
        cfg, cases=val_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    assert abs(phys_mass_kg - 21.47) < 0.05
    print(f"[Step29B Exact {1.0/cfg.sim.dt/1000:.1f}kHz Complete5 PPO] init={args.init_sim_ckpt.name} | mass={phys_mass_kg:.4f} kg | max_r={args.max_radius}m", flush=True)

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    pe = resolve_contract(ck_base)[0]
    rec_mode = pe["recovery_gate"]

    def load_frozen_act(key: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck_base[key], strict=True)
        a.configure_approach_gate(pe["arm_preparation_seconds"])
        a.eval()
        for prm in a.parameters():
            prm.requires_grad_(False)
        return a

    exec_actor = CausalHighZGatedDualActor(
        load_frozen_act("actor"), load_frozen_act("actor_highz_specialist"), env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
        actor_ext_hz=load_frozen_act("actor_ext_highz_specialist"),
        dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
        actor_lf=load_frozen_act("actor_lf_specialist"),
        dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )

    snc = init_ck["sim_net_cfg"]
    sim_net = SimultaneousLungeTakeoffNet(**snc).to(device)
    sim_net.load_state_dict(init_ck["sim_net"], strict=True)
    # Keep Stage 1 obs_norm frozen so observation distribution stays rock-steady!
    critic = SimTemporalCritic().to(device)
    opt_actor = torch.optim.Adam(sim_net.parameters(), lr=args.lr, eps=1e-5)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=1.0e-3, weight_decay=1e-4)

    def reset_with_poses(cases256: list[dict], dx256: np.ndarray, dy256: np.ndarray, dyaw256: np.ndarray):
        with torch.inference_mode():
            env.cases = list(cases256)
            noise = zero_panel_reset_noise(lanes, args.seed)
            noise["root_xy_m"][:, 0] = DEFAULT_READY_X_M + dx256
            noise["root_xy_m"][:, 1] = DEFAULT_READY_Y_M + dy256
            noise["root_yaw_rad"][:] = dyaw256
            env.reset_noise = noise
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs0, _ = wrapper.reset()
            bms_guard.reset()
            return env._sm_residual_controller.reference_controller, obs0["policy"].clone()

    def flush_ep0_records(first_rec: dict[int, dict], cursor_rec: int):
        with torch.inference_mode():
            rem_ids = torch.tensor([i for i in range(lanes) if i not in first_rec], dtype=torch.long, device=device)
            if rem_ids.numel() > 0:
                env._inside_step = True
                try:
                    env.reset_time_outs[rem_ids] = True
                    env._reset_idx(rem_ids)
                finally:
                    env._inside_step = False
            else:
                env._flush_contact_log()
        for rec in env.rally_records[cursor_rec:]:
            ln = int(rec["env_id"])
            if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                first_rec[ln] = rec
        assert len(first_rec) == lanes
        return [first_rec[i] for i in range(lanes)]

    def save_ckpt(path: Path, stage_meta: dict):
        torch.save({
            "schema": "step29-simultaneous-zero-wait-v1",
            "base_step28_ckpt": str(base_ckpt_p.resolve()),
            "base_step28_sha256": sha256_file(base_ckpt_p),
            "ready_xy_m": [DEFAULT_READY_X_M, DEFAULT_READY_Y_M],
            "sim_net_cfg": snc,
            "sim_net": {k: v.detach().cpu().clone() for k, v in sim_net.state_dict().items()},
            "stage_meta": stage_meta,
            "robot_usd": active_usd,
            "robot_mass_kg": round(phys_mass_kg, 4),
        }, path)

    def score_batch_slices(ordered: list[dict], sl: slice) -> dict:
        idxs = list(range(sl.start, sl.stop))
        n = len(idxs)
        ahr = br = bs = rr = rs = rel = st = bg = rn = bnet = loob = woob = bms_ok_n = 0
        for i in idxs:
            raw = ordered[i]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            pk = float(bms_guard.peak_sum12_nm[i].item())
            gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
            bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
            bms_ok_n += int(bok)
            q = bool(sr["qualified_airborne_string_contact"])
            ahr += int(q)
            br += int(sr["ball_side_complete_except_recovery"])
            bs += int(ss["ball_side_complete_except_recovery"])
            rr += int(sr["recovery_success"] and bok)
            rs += int(ss["recovery_success"] and bok)
            rel += int(sr["complete5"] and bok)
            st += int(ss["complete5"] and bok)
            bg += int(bool(raw["jump"].get("body_landing", False)))
            rn += int(bool(raw.get("robot_net_fault", False)))
            bn = bool(raw.get("shuttle_net_contact", False))
            bnet += int(q and bn)
            land = raw.get("first_landing_m") or [float("nan"), float("nan")]
            if q and (not bn) and math.isfinite(float(land[0])) and math.isfinite(float(land[1])):
                loob += int(float(land[0]) > 4.0)
                woob += int(abs(float(land[1])) > 1.0)
        return dict(
            n=n, ahr=ahr, b_rel=br, b_str=bs, rec_r=rr, rec_s=rs,
            rel_c5=rel, rel_pct=round(100.0 * rel / n, 2),
            str_c5=st, str_pct=round(100.0 * st / n, 2),
            bg=bg, rnet=rn, bnet=bnet, loob=loob, woob=woob, bms_ok=bms_ok_n,
        )

    def eval_val256_16khz(tag: str) -> dict:
        t_ev = time.perf_counter()
        sim_net.eval()
        rc_live, p_obs = reset_with_poses(val_cases, val_dx, val_dy, np.zeros(lanes, dtype=np.float32))
        cursor_rec = len(env.rally_records)
        first_rec_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)

        with torch.inference_mode():
            for _tick in range(325):
                t_sim = env.episode_length_buf.float() * env.step_dt
                jc = t_sim + 2.00
                jobs = p_obs.clone()
                jobs[:, 775] = jc
                jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
                rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
                lrt = env.rally.release_time + 2.00
                res_s28 = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                res_s28 = apply_zero_wait_pd_and_bms(
                    env, act_state, bms_guard, rc_live, jobs, t_sim, jc, rg, lrt, res_s28, meta_c, ep0_v
                )
                act_s28 = env._sm_residual_controller.apply_residual({"policy": jobs}, res_s28, default_q, limits).detach()
                q_base = compute_standing_prior_q_base(decode_norm_to_q(act_s28, limits), default_q, t_sim, public_obs=jobs)
                obs58 = extract_sim_obs58(jobs, t_sim=t_sim, j_clock=jc, rc=rc_live)
                dq = sim_net.rad_delta(sim_net.raw_mean(obs58), t_sim, env.rally.released)
                act = encode_q_to_norm(q_base + dq, limits)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"].clone()
                bms_guard.update(env.step_snap["applied_torque"], active_mask=ep0_v)
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw["env_id"])
                    if raw.get("episode_index", 0) == 0 and ln not in first_rec_v:
                        first_rec_v[ln] = raw; ep0_v[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec_v) == lanes:
                    break

        ordered = flush_ep0_records(first_rec_v, cursor_rec)
        s_d0 = score_batch_slices(ordered, slice(0, half_v))
        s_za = score_batch_slices(ordered, slice(half_v, lanes))
        bms_v = bms_guard.summary_dict()
        dt_s = round(time.perf_counter() - t_ev, 1)
        print(
            f"\n[Step29B VAL{lanes}_16kHz {tag:6s}] ({dt_s:.1f}s) BMS={bms_v['bms_69soc_safe_count']}/{lanes}({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)\n"
            f"  d=0   ({half_v:3d}): AHR={s_d0['ahr']:3d} b_rel={s_d0['b_rel']:3d} rec={s_d0['rec_r']:3d} | REL_c5={s_d0['rel_c5']:3d}/{half_v}({s_d0['rel_pct']:5.2f}%) STR_c5={s_d0['str_c5']:3d}/{half_v}({s_d0['str_pct']:5.2f}%) | bg={s_d0['bg']:2d} rn={s_d0['rnet']} bnet={s_d0['bnet']} loob={s_d0['loob']} woob={s_d0['woob']}\n"
            f"  Offs  ({half_v:3d}): AHR={s_za['ahr']:3d} b_rel={s_za['b_rel']:3d} rec={s_za['rec_r']:3d} | REL_c5={s_za['rel_c5']:3d}/{half_v}({s_za['rel_pct']:5.2f}%) STR_c5={s_za['str_c5']:3d}/{half_v}({s_za['str_pct']:5.2f}%) | bg={s_za['bg']:2d} rn={s_za['rnet']} bnet={s_za['bnet']} loob={s_za['loob']} woob={s_za['woob']}",
            flush=True,
        )
        sim_net.train()
        return {"tag": tag, "dt_s": dt_s, "d0": s_d0, "zone_a": s_za, "bms": bms_v}

    T_END = 265
    blk_starts = build_sim_block_starts(T_END)
    rng_np = np.random.default_rng(args.seed + 29501)

    v0 = eval_val256_16khz("init00")
    val_hist = [v0]
    best_comb = v0["d0"]["rel_c5"] + v0["zone_a"]["rel_c5"] + 0.35 * (v0["d0"]["str_c5"] + v0["zone_a"]["str_c5"])
    best_d0 = v0["d0"]["rel_c5"] + 0.35 * v0["d0"]["str_c5"]
    best_za = v0["zone_a"]["rel_c5"] + 0.35 * v0["zone_a"]["str_c5"]
    save_ckpt(args.output / "step29b_best_combined.pt", {"it": 0, "val": v0})
    iter_logs = []

    for it in range(args.iterations):
        if stop_req["sig"]:
            break
        t_it = time.perf_counter()
        pick_g = rng_np.choice(len(train_pool), size=n_groups, replace=False)
        pick_all = [int(idx) for idx in pick_g for _ in range(4)]
        cases_all = [train_pool[idx] for idx in pick_all]
        dx_g, dy_g, dyaw_g = sample_zone_a_offsets(n_groups, rng_np, max_radius_m=args.max_radius, zero_frac=args.zero_frac, yaw_deg_max=3.0)
        dx_all = np.repeat(dx_g, 4); dy_all = np.repeat(dy_g, 4); dyaw_all = np.repeat(dyaw_g, 4)

        frac = it / max(1, args.iterations - 1)
        opt_actor.param_groups[0]["lr"] = args.lr * (0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        sig_scale = 1.0 - 0.50 * frac
        sig_takeoff = torch.tensor([0.095] * 12 + [0.075] * 6, device=device) * sig_scale
        sig_strike = torch.tensor([0.065] * 12 + [0.115] * 6, device=device) * sig_scale
        sig_recov = torch.tensor([0.075] * 12 + [0.100] * 6, device=device) * sig_scale

        rc_live, p_obs = reset_with_poses(cases_all, dx_all, dy_all, dyaw_all)
        cursor_rec = len(env.rally_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rn = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_lr = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_strict_s = torch.zeros(lanes, device=device)
        prev_relaxed_s = torch.zeros(lanes, device=device)

        rng_t = torch.Generator(device=device).manual_seed(args.seed + 917311 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)
        blk_obs, blk_meta, blk_mu0, blk_actz, blk_sig, blk_rew, blk_mask = [], [], [], [], [], [], []
        blk_rew_acc = torch.zeros(lanes, device=device)
        blk_open = False
        b_obs_s = b_meta_s = b_mu_s = b_actz_s = b_sig_s = b_mask_s = None

        sim_net.eval()
        with torch.inference_mode():
            for tick in range(T_END):
                t_sim = env.episode_length_buf.float() * env.step_dt
                jc = t_sim + 2.00
                jobs = p_obs.clone()
                jobs[:, 775] = jc
                jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
                rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
                lrt = env.rally.release_time + 2.00
                res_s28 = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                res_s28 = apply_zero_wait_pd_and_bms(
                    env, act_state, bms_guard, rc_live, jobs, t_sim, jc, rg, lrt, res_s28, meta_c, ep0_active
                )
                act_s28 = env._sm_residual_controller.apply_residual({"policy": jobs}, res_s28, default_q, limits).detach()
                q_base = compute_standing_prior_q_base(decode_norm_to_q(act_s28, limits), default_q, t_sim, public_obs=jobs)
                obs58 = extract_sim_obs58(jobs, t_sim=t_sim, j_clock=jc, rc=rc_live)
                mu_raw = sim_net.raw_mean(obs58)
                is_rec = rg.reshape(-1) > 0.5
                is_str_win = (~is_rec) & (tick >= 52) & (tick <= 96)

                if tick in blk_starts:
                    if blk_open:
                        blk_obs.append(b_obs_s.cpu()); blk_meta.append(b_meta_s.cpu())
                        blk_mu0.append(b_mu_s.cpu()); blk_actz.append(b_actz_s.cpu())
                        blk_sig.append(b_sig_s.cpu()); blk_rew.append(blk_rew_acc.cpu())
                        blk_mask.append(b_mask_s.cpu())
                        blk_rew_acc.zero_()
                    cur_sig = torch.where(
                        is_rec[:, None], sig_recov[None, :],
                        torch.where(is_str_win[:, None], sig_strike[None, :], sig_takeoff[None, :]),
                    )
                    z1 = torch.randn((n_groups, 18), generator=rng_t, device=device).clamp(-2.3, 2.3)
                    z2 = torch.randn((n_groups, 18), generator=rng_t, device=device).clamp(-2.3, 2.3)
                    cur_eps.zero_()
                    cur_eps[1::4] = z1 * cur_sig[1::4]
                    cur_eps[2::4] = -z1 * cur_sig[2::4]
                    cur_eps[3::4] = z2 * cur_sig[3::4]
                    alive_now = ep0_active & (~prev_bg) & (~prev_rn) & (~prev_lr)
                    b_obs_s = obs58.clone()
                    b_meta_s = torch.stack((
                        torch.full((lanes,), tick / float(T_END), device=device),
                        is_rec.float(), is_str_win.float(), env.rally.had_contact.float(),
                    ), dim=-1)
                    b_mu_s = mu_raw.clone(); b_actz_s = (mu_raw + cur_eps).clone()
                    b_sig_s = cur_sig.clone(); b_mask_s = alive_now.clone()
                    blk_open = True

                alive_step = ep0_active & (~prev_bg) & (~prev_rn) & (~prev_lr)
                raw_step = (mu_raw + cur_eps * alive_step[:, None].float()).clamp(-1.0, 1.0)
                dq = sim_net.rad_delta(raw_step, t_sim, env.rally.released)
                act = encode_q_to_norm(q_base + dq, limits)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"].clone()
                sn = env.step_snap
                bms_guard.update(sn["applied_torque"], active_mask=ep0_active)

                # Step shaping: ball proximity + landing stability + safety penalties
                ball_p = env.shuttle.data.root_pos_w - env.scene.env_origins
                rkt_p = sn["rkt_p"]
                dist_br = (ball_p - rkt_p).norm(dim=-1)
                r_prox = torch.where((~env.rally.had_contact) & (tick >= 50) & (tick <= 95), 0.35 * torch.exp(-(dist_br / 0.22).square()), torch.zeros(lanes, device=device))

                r_rec = torch.zeros(lanes, device=device)
                rec_m = alive_step & is_rec
                if rec_m.any():
                    strict_s = sn["strict_s"]; relaxed_s = sn["relaxed_s"]
                    d_str = (strict_s - prev_strict_s).clamp_min(0.0)
                    d_rel = (relaxed_s - prev_relaxed_s).clamp_min(0.0)
                    prev_strict_s = torch.maximum(prev_strict_s, strict_s)
                    prev_relaxed_s = torch.maximum(prev_relaxed_s, relaxed_s)
                    r_rec = torch.where(rec_m, 4.5 * (d_str / 0.80) + 3.0 * (d_rel / 0.40) + 0.05 * (sn["n_feet"].float() / 4.0), r_rec)

                cur_bg = sn["body"] & ep0_active
                cur_lr = sn["low_root"] & ep0_active
                cur_rn = sn["net"] & ep0_active
                r_tick = (
                    0.08 + r_prox + r_rec
                    - 0.015 * raw_step.square().mean(dim=-1)
                    - 35.0 * (cur_bg & (~prev_bg)).float()
                    - 30.0 * (cur_lr & (~prev_lr)).float()
                    - 45.0 * (cur_rn & (~prev_rn)).float()
                )
                prev_bg |= cur_bg; prev_lr |= cur_lr; prev_rn |= cur_rn
                blk_rew_acc += r_tick * alive_step.float()

                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw["env_id"])
                    if raw.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw; ep0_active[ln] = False
                cursor_rec = len(env.rally_records)

            if blk_open:
                blk_obs.append(b_obs_s.cpu()); blk_meta.append(b_meta_s.cpu())
                blk_mu0.append(b_mu_s.cpu()); blk_actz.append(b_actz_s.cpu())
                blk_sig.append(b_sig_s.cpu()); blk_rew.append(blk_rew_acc.cpu())
                blk_mask.append(b_mask_s.cpu())

        ordered_raw = flush_ep0_records(first_rec, cursor_rec)
        term_rews = torch.zeros(lanes, device=device)
        det_rel = det_str = det_q = det_bg = 0
        for ln in range(lanes):
            raw = ordered_raw[ln]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            pk = float(bms_guard.peak_sum12_nm[ln].item())
            gt = float(bms_guard.max_gt230_s[ln].item()) * 1000.0
            bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
            q = 1.0 if sr["qualified_airborne_string_contact"] else 0.0
            br = 1.0 if sr["ball_side_complete_except_recovery"] else 0.0
            bs = 1.0 if ss["ball_side_complete_except_recovery"] else 0.0
            rr = 1.0 if (sr["recovery_success"] and bok) else 0.0
            rs = 1.0 if (ss["recovery_success"] and bok) else 0.0
            rc5 = 1.0 if (sr["complete5"] and bok) else 0.0
            sc5 = 1.0 if (ss["complete5"] and bok) else 0.0
            bn = 1.0 if (q > 0.5 and raw.get("shuttle_net_contact", False)) else 0.0
            rn = 1.0 if raw.get("robot_net_fault", False) else 0.0
            # Dense landing-box shaping on hits to eliminate loob/woob cleanly!
            box_pen = 0.0
            land = raw.get("first_landing_m") or [float("nan"), float("nan")]
            if q > 0.5 and bn < 0.5 and math.isfinite(float(land[0])) and math.isfinite(float(land[1])):
                lx, ly = float(land[0]), float(land[1])
                box_pen = -4.0 * max(0.0, lx - 4.0) - 4.0 * max(0.0, 2.0 - lx) - 5.0 * max(0.0, abs(ly) - 1.0)
            term_rews[ln] = (
                32.0 * rc5 + 18.0 * sc5 + 14.0 * br + 8.0 * bs + 8.0 * q + 10.0 * rr + 6.0 * rs
                + box_pen - 18.0 * bn - 45.0 * rn - (0.0 if bok else 15.0)
            )
            if ln % 4 == 0:
                det_rel += int(rc5); det_str += int(sc5); det_q += int(q)
                det_bg += int(bool(raw["jump"].get("body_landing", False)))

        B_steps = len(blk_obs)
        t_obs = torch.stack(blk_obs, 0).to(device)
        t_meta = torch.stack(blk_meta, 0).to(device)
        t_mu0 = torch.stack(blk_mu0, 0).to(device)
        t_actz = torch.stack(blk_actz, 0).to(device)
        t_sig = torch.stack(blk_sig, 0).to(device)
        t_rews = torch.stack(blk_rew, 0).to(device)
        t_mask = torch.stack(blk_mask, 0).to(device)

        last_idx = torch.zeros(lanes, dtype=torch.long, device=device)
        has_any = t_mask.any(dim=0)
        for t in range(B_steps):
            last_idx = torch.where(t_mask[t], torch.full_like(last_idx, t), last_idx)
        t_rews[last_idx, torch.arange(lanes, device=device)] += torch.where(has_any, term_rews, torch.zeros_like(term_rews))

        gamma, gae_lam = 0.99, 0.95
        rets = torch.zeros((B_steps, lanes), device=device)
        running = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            running = torch.where(t_mask[t], t_rews[t] + gamma * running, running)
            rets[t] = running
        g_base = rets.view(B_steps, n_groups, 4).mean(dim=2, keepdim=True).expand(B_steps, n_groups, 4).reshape(B_steps, lanes)
        res_tgt = rets - g_base

        with torch.no_grad():
            t_norm = sim_net.obs_norm(t_obs.reshape(-1, SIM_OBS_DIM)).view(B_steps, lanes, SIM_OBS_DIM)
            vals = critic(t_norm.reshape(-1, SIM_OBS_DIM), t_meta.reshape(-1, 4)).view(B_steps, lanes) * t_mask.float()
        adv = torch.zeros((B_steps, lanes), device=device)
        gae = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            v_next = vals[t + 1] if (t + 1 < B_steps) else torch.zeros(lanes, device=device)
            r_cent = t_rews[t] - t_rews[t].view(n_groups, 4).mean(dim=1, keepdim=True).expand(n_groups, 4).reshape(lanes)
            delta = r_cent + gamma * v_next * (t_mask[t + 1].float() if t + 1 < B_steps else 0.0) - vals[t]
            gae = torch.where(t_mask[t], delta + gamma * gae_lam * gae, torch.zeros_like(gae))
            adv[t] = gae

        c_idx = t_mask.reshape(-1)
        cn, cm, ct = t_norm.reshape(-1, SIM_OBS_DIM)[c_idx], t_meta.reshape(-1, 4)[c_idx], res_tgt.reshape(-1)[c_idx]
        for _ in range(4):
            pc = torch.randperm(len(cn), device=device)
            for s_i in range(0, len(cn), 512):
                mb = pc[s_i:s_i + 512]
                opt_critic.zero_grad(set_to_none=True)
                F.smooth_l1_loss(critic(cn[mb], cm[mb]), ct[mb]).backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
                opt_critic.step()

        exp_mask = t_mask.clone()
        exp_mask[:, 0::4] = False
        f_idx = exp_mask.reshape(-1)
        f_obs = t_obs.reshape(-1, SIM_OBS_DIM)[f_idx]
        f_meta_rec = (t_meta.reshape(-1, 4)[f_idx, 1] > 0.5)
        f_mu0 = t_mu0.reshape(-1, 18)[f_idx]
        f_z = t_actz.reshape(-1, 18)[f_idx]
        f_sig = t_sig.reshape(-1, 18)[f_idx]
        f_adv = adv.reshape(-1)[f_idx]
        f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)
        # Mask out unused post-release arm dims (where rad_delta zeroes arm delta) from logp & KL!
        f_dim_w = torch.ones((len(f_obs), 18), device=device)
        f_dim_w[f_meta_rec, 12:] = 0.0

        with torch.no_grad():
            logp_old = -0.5 * (((f_z - f_mu0) / f_sig).square() * f_dim_w).sum(-1)

        sim_net.train()
        kl_last = 0.0
        n_upd = 0
        for _ep in range(4):
            perm = torch.randperm(len(f_obs), device=device)
            early_stop = False
            for s_i in range(0, len(f_obs), 512):
                mb = perm[s_i:s_i + 512]
                sd_prev_mb = {k: v.detach().clone() for k, v in sim_net.state_dict().items()}
                mu_new = sim_net.raw_mean(f_obs[mb])
                logp_new = -0.5 * (((f_z[mb] - mu_new) / f_sig[mb]).square() * f_dim_w[mb]).sum(-1)
                ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                loss = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.85, 1.15) * f_adv[mb]).mean()
                opt_actor.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sim_net.parameters(), 1.0)
                opt_actor.step()
                with torch.no_grad():
                    mu_post = sim_net.raw_mean(f_obs[mb])
                    kl_post = float((0.5 * (((mu_post - f_mu0[mb]) / f_sig[mb]).square() * f_dim_w[mb]).sum(-1)).mean().item())
                if kl_post > args.kl_hard:
                    sim_net.load_state_dict(sd_prev_mb)
                    early_stop = True
                    break
                n_upd += 1; kl_last = kl_post
                if kl_post > args.kl_target:
                    early_stop = True
                    break
            if early_stop:
                break
        with torch.no_grad():
            sim_net.eval()
            mu_all = sim_net.raw_mean(f_obs)
            kl_last = float((0.5 * (((mu_all - f_mu0) / f_sig).square() * f_dim_w).sum(-1)).mean().item())

        dt_it = time.perf_counter() - t_it
        print(
            f"it={it:02d}/{args.iterations-1:02d} ({dt_it:5.1f}s) | det AHR={det_q:2d}/{n_groups} REL_c5={det_rel:2d}/{n_groups}({100*det_rel/n_groups:5.1f}%) STR_c5={det_str:2d}/{n_groups} bg={det_bg:2d} | kl={kl_last:.4f} upd={n_upd}",
            flush=True,
        )
        iter_logs.append(dict(it=it, det_q=det_q, det_rel=det_rel, det_str=det_str, det_bg=det_bg, kl=round(kl_last, 4)))

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            save_ckpt(args.output / "step29b_latest.pt", {"it": it + 1})
            vr = eval_val256_16khz(f"it{it+1:02d}")
            val_hist.append(vr)
            sc_c = vr["d0"]["rel_c5"] + vr["zone_a"]["rel_c5"] + 0.35 * (vr["d0"]["str_c5"] + vr["zone_a"]["str_c5"])
            sc_0 = vr["d0"]["rel_c5"] + 0.35 * vr["d0"]["str_c5"]
            sc_a = vr["zone_a"]["rel_c5"] + 0.35 * vr["zone_a"]["str_c5"]
            if sc_c > best_comb:
                best_comb = sc_c
                save_ckpt(args.output / "step29b_best_combined.pt", {"it": it + 1, "val": vr})
                print(f"  >>> NEW BEST COMBINED ({vr['d0']['rel_pct']}% d0 / {vr['zone_a']['rel_pct']}% ZoneA) saved!", flush=True)
            if sc_0 > best_d0:
                best_d0 = sc_0
                save_ckpt(args.output / "step29b_best_d0.pt", {"it": it + 1, "val": vr})
            if sc_a > best_za:
                best_za = sc_a
                save_ckpt(args.output / "step29b_best_zonea.pt", {"it": it + 1, "val": vr})
            write_json(args.output / "progress_summary.json", {"iter_logs": iter_logs, "val_history": val_hist})

    write_json(args.output / "progress_summary.json", {"iter_logs": iter_logs, "val_history": val_hist})
    print(f"[Step29B COMPLETE] Output -> {args.output}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
