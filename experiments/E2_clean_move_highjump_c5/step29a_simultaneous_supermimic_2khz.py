#!/usr/bin/env python3
"""Step 29A: Stage-1 2 kHz SuperMimic Kinematic Transfer for Zero-Wait Simultaneous Move + Jump-Smash.

Trains `SimultaneousLungeTakeoffNet` (58D strictly-causal obs -> 18D joint-angle delta) on top of
the non-slamming standing prior + frozen Step 28 4-regime `CausalHighZGatedDualActor`:
  - Ball launches AT `t_sim = 0.00 s` (`rally_preparation_seconds = 0.0`, ZERO 2.00 s bridge wait!).
  - Robot starts upright standing (`default_q`, `z = 0.323 m`, `v = 0`) at `(0.642 + dx, 0.006 + dy)`.
  - Progressive offset curriculum over 48 iterations (~40 min at 2 kHz):
      * it 00..13: d <= 0.04 m (master standing crouch -> level explosive takeoff -> Step 28 apex/landing)
      * it 14..25: d <= 0.16 m (directional oblique lunge + takeoff)
      * it 26..47: d <= 0.30 m (full Zone A simultaneous move + oblique jump-smash across all 4 directions!)
  - Evaluates every 6 iters on non-FIXED128 `val256_strict` (128 lanes d=0 + 128 lanes Zone A [0.02,0.30]m).
  - STRICT ZERO DATA LEAKAGE: trains ONLY on disjoint `step29_simultaneous_ref_2147kg.pt` (512 non-FIXED128 serves).
"""
from __future__ import annotations

import argparse
import builtins
import copy
import faulthandler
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
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
APP_SCRIPTS = Path("/home/autodrive/supermimic_e1_v2_approach_scale/scripts")
for _p in (str(APP_SCRIPTS), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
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


def build_sim_block_starts(t_end: int = 240) -> set[int]:
    """40 ms blocks during crouch/lunge/takeoff/strike [0..96), 100 ms blocks during recovery [96..240)."""
    starts = set()
    t = 0
    while t < t_end:
        starts.add(t)
        t += 4 if t < 96 else 10
    return starts


def main() -> None:
    from isaaclab.app import AppLauncher
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref-path", type=Path, default=HERE / "step29_simultaneous_ref_2147kg.pt")
    ap.add_argument("--base-ckpt", type=Path, default=HERE / "final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt")
    ap.add_argument("--init-sim-ckpt", type=Path, default=None, help="Optional warm-start SimultaneousLungeTakeoffNet checkpoint")
    ap.add_argument("--full-zonea", action="store_true", help="Train full Zone A (r<=0.30m) + 40% d=0 from iter 0")
    ap.add_argument("--v33d-ckpt", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt"))
    ap.add_argument("--v37-ckpt", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt"))
    ap.add_argument("--output", type=Path, default=HERE / "step29a_simultaneous_supermimic_2khz")
    ap.add_argument("--iterations", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--kl-target", type=float, default=0.025)
    ap.add_argument("--kl-hard", type=float, default=0.055)
    ap.add_argument("--seed", type=int, default=992910)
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
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, zero_panel_reset_noise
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

    ref_db = torch.load(args.ref_path, map_location="cpu", weights_only=False)
    tr_raw = ref_db["train"]
    clean_ids = torch.where(tr_raw["clean_mask"])[0].tolist()
    assert len(clean_ids) >= 300, f"Expected >=300 clean train refs, got {len(clean_ids)}"
    tr_cases = [tr_raw["cases"][i] for i in clean_ids]
    tr_pos = tr_raw["pos"][:, clean_ids].float()
    tr_vel = tr_raw["vel"][:, clean_ids].float()
    tr_rp = tr_raw["rp"][:, clean_ids].float()
    tr_rktp = tr_raw["rkt_p"][:, clean_ids].float()
    tr_rktq = tr_raw["rkt_q"][:, clean_ids].float()
    tr_hit = tr_raw["hit_tick"][clean_ids].long()
    M_pool = len(tr_cases)

    val_raw = ref_db["val256_kin"]
    val_cases = val_raw["cases"]
    val_pos = val_raw["pos"].float().to(device)
    val_vel = val_raw["vel"].float().to(device)
    val_rp = val_raw["rp"].float().to(device)
    val_rktp = val_raw["rkt_p"].float().to(device)
    val_rktq = val_raw["rkt_q"].float().to(device)
    val_hit = val_raw["hit_tick"].long().to(device)
    val_clean = val_raw["clean_mask"].to(device)

    # Fixed Zone A validation offsets for lanes 128..255 of val256_strict (orthogonal 4-dir x [0.04, 0.30] m!)
    rng_val = np.random.default_rng(20261208)
    val_dx = np.zeros(256, dtype=np.float32)
    val_dy = np.zeros(256, dtype=np.float32)
    for k in range(128):
        ln = 128 + k
        r_m = float(rng_val.uniform(0.04, 0.30))
        d_idx = k % 4
        ang = [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi][d_idx]
        val_dx[ln] = r_m * math.cos(ang)
        val_dy[ln] = r_m * math.sin(ang)

    ck_base = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    meta_c = ck_base.get("metadata", {}).get("causal_highz_dual") or {}
    source_path = Path(ck_base["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop("approach_ball_scoring", None)
    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4  # 2 kHz
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.episode_length_s = 3.60
    cfg.seed = args.seed
    cfg.sim.device = args.physics_device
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
    print(f"[Step29A Zero-Wait 2kHz] usd={active_usd} | mass={phys_mass_kg:.4f} kg | clean_pool={M_pool}/512", flush=True)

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
        load_frozen_act("actor"),
        load_frozen_act("actor_highz_specialist"),
        env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
        actor_ext_hz=load_frozen_act("actor_ext_highz_specialist"),
        dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
        actor_lf=load_frozen_act("actor_lf_specialist"),
        dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )

    sim_net = SimultaneousLungeTakeoffNet().to(device)
    if args.init_sim_ckpt is not None:
        _ick = torch.load(args.init_sim_ckpt, map_location="cpu", weights_only=False)
        sim_net.load_state_dict(_ick["sim_net"], strict=True)
        print(f"[Step29A] Warm-started sim_net from {args.init_sim_ckpt}", flush=True)
    critic = SimTemporalCritic().to(device)
    opt_actor = torch.optim.Adam(sim_net.parameters(), lr=args.lr, eps=1e-5)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=1.2e-3, weight_decay=1e-4)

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
        payload = {
            "schema": "step29-simultaneous-zero-wait-v1",
            "base_step28_ckpt": str(args.base_ckpt.resolve()),
            "base_step28_sha256": sha256_file(args.base_ckpt),
            "ready_xy_m": [DEFAULT_READY_X_M, DEFAULT_READY_Y_M],
            "sim_net_cfg": {
                "obs_dim": sim_net.obs_dim,
                "leg_scale_takeoff_rad": sim_net.leg_scale_takeoff_rad,
                "arm_scale_takeoff_rad": sim_net.arm_scale_takeoff_rad,
                "leg_scale_post_rad": sim_net.leg_scale_post_rad,
                "arm_scale_post_rad": sim_net.arm_scale_post_rad,
            },
            "sim_net": {k: v.detach().cpu().clone() for k, v in sim_net.state_dict().items()},
            "stage_meta": stage_meta,
            "robot_usd": active_usd,
            "robot_mass_kg": round(phys_mass_kg, 4),
        }
        torch.save(payload, path)

    def eval_val256(tag: str) -> dict:
        """Evaluate 128 lanes d=0 + 128 lanes Zone A [0.04, 0.30]m on val256_strict at 2 kHz."""
        t_ev = time.perf_counter()
        sim_net.eval()
        rc_live, p_obs = reset_with_poses(val_cases, val_dx, val_dy, np.zeros(lanes, dtype=np.float32))
        cursor_rec = len(env.rally_records)
        first_rec_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)
        e_rkt_acc = torch.zeros(lanes, device=device)
        e_rkt_cnt = torch.zeros(lanes, device=device)
        e_pos_acc = torch.zeros(lanes, device=device)
        e_pos_cnt = torch.zeros(lanes, device=device)
        min_z = torch.full((lanes,), 1.0, device=device)
        max_z = torch.zeros(lanes, device=device)

        with torch.inference_mode():
            for tick in range(360):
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
                if tag == "init00" and args.init_sim_ckpt is None and (tick % 4 == 0) and tick < 240 and bool(ep0_v.any()):
                    sim_net.obs_norm.update(obs58[ep0_v])
                raw_a = sim_net.raw_mean(obs58)
                dq = sim_net.rad_delta(raw_a, t_sim, env.rally.released)
                act = encode_q_to_norm(q_base + dq, limits)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"].clone()
                sn = env.step_snap
                bms_guard.update(sn["applied_torque"], active_mask=ep0_v)
                min_z = torch.where(ep0_v, torch.minimum(min_z, sn["pos"][:, 2]), min_z)
                max_z = torch.where(ep0_v, torch.maximum(max_z, sn["pos"][:, 2]), max_z)

                if 35 <= tick <= 130:
                    m_cl = ep0_v & val_clean
                    ep_m = (sn["pos"] - val_pos[tick]).norm(dim=-1)
                    e_pos_acc += torch.where(m_cl, ep_m, torch.zeros_like(ep_m))
                    e_pos_cnt += m_cl.float()
                if tick < 250:
                    m_str = ep0_v & val_clean & (tick >= val_hit - 6) & (tick <= val_hit + 2)
                    if m_str.any():
                        erk = (sn["rkt_p"] - val_rktp[tick]).norm(dim=-1)
                        e_rkt_acc += torch.where(m_str, erk, torch.zeros_like(erk))
                        e_rkt_cnt += m_str.float()

                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw["env_id"])
                    if raw.get("episode_index", 0) == 0 and ln not in first_rec_v:
                        first_rec_v[ln] = raw; ep0_v[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec_v) == lanes:
                    break

        ordered = flush_ep0_records(first_rec_v, cursor_rec)
        bms_v = bms_guard.summary_dict()

        def slice_stats(sl: slice) -> dict:
            idxs = list(range(sl.start, sl.stop))
            qstr = rec_r = rec_s = bg = rn = 0
            for i in idxs:
                raw = ordered[i]
                sr = score_terminal_episode(raw, scoring_rel)
                ss = score_terminal_episode(raw, scoring_str)
                qstr += int(sr["qualified_airborne_string_contact"])
                rec_r += int(sr["recovery_success"])
                rec_s += int(ss["recovery_success"])
                bg += int(raw["jump"].get("body_landing", False))
                rn += int(raw.get("robot_net_fault", False))
            vc = val_clean[sl] & (e_pos_cnt[sl] > 0)
            rc_m = val_clean[sl] & (e_rkt_cnt[sl] > 0)
            pos_cm = round(100.0 * float((e_pos_acc[sl][vc] / e_pos_cnt[sl][vc]).mean()), 2) if vc.any() else 99.0
            rkt_cm = round(100.0 * float((e_rkt_acc[sl][rc_m] / e_rkt_cnt[sl][rc_m]).mean()), 2) if rc_m.any() else 99.0
            return dict(
                n=len(idxs), qstr=qstr, rec=rec_r, srec=rec_s, bg=bg, rnet=rn,
                pos_cm=pos_cm, rkt_cm=rkt_cm,
                min_z_med=round(float(min_z[sl].median()), 3),
                max_z_med=round(float(max_z[sl].median()), 3),
            )

        s_d0 = slice_stats(slice(0, 128))
        s_za = slice_stats(slice(128, 256))
        dt_s = round(time.perf_counter() - t_ev, 1)
        print(
            f"\n[Step29A VAL256 {tag:6s}] ({dt_s:.1f}s) BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)\n"
            f"  d=0   (128): qstr={s_d0['qstr']:3d}/128 rec={s_d0['rec']:3d} srec={s_d0['srec']:3d} bg={s_d0['bg']:3d} rnet={s_d0['rnet']} | pos={s_d0['pos_cm']:5.1f}cm rkt={s_d0['rkt_cm']:5.1f}cm z=[{s_d0['min_z_med']:.2f},{s_d0['max_z_med']:.2f}]\n"
            f"  ZoneA (128): qstr={s_za['qstr']:3d}/128 rec={s_za['rec']:3d} srec={s_za['srec']:3d} bg={s_za['bg']:3d} rnet={s_za['rnet']} | pos={s_za['pos_cm']:5.1f}cm rkt={s_za['rkt_cm']:5.1f}cm z=[{s_za['min_z_med']:.2f},{s_za['max_z_med']:.2f}]",
            flush=True,
        )
        sim_net.train()
        return {"tag": tag, "dt_s": dt_s, "d0": s_d0, "zone_a": s_za, "bms": bms_v}

    T_END = 240
    blk_starts = build_sim_block_starts(T_END)
    rng_np = np.random.default_rng(args.seed + 29001)

    v0 = eval_val256("init00")
    val_hist = [v0]
    best_za_score = -1e9
    best_d0_score = -1e9
    iter_logs = []

    for it in range(args.iterations):
        if stop_req["sig"]:
            break
        t_it = time.perf_counter()

        # Progressive simultaneous offset curriculum
        if args.full_zonea:
            max_r, z_frac, yaw_max = 0.30, 0.35, 3.0
        elif it < 10:
            max_r, z_frac, yaw_max = 0.04, 0.50, 0.0
        elif it < 22:
            max_r, z_frac, yaw_max = 0.16, 0.30, 3.0
        else:
            max_r, z_frac, yaw_max = 0.30, 0.25, 4.0

        pick64 = rng_np.choice(M_pool, size=64, replace=False)
        pick256 = [int(idx) for idx in pick64 for _ in range(4)]
        cases256 = [tr_cases[idx] for idx in pick256]
        dx64, dy64, dyaw64 = sample_zone_a_offsets(64, rng_np, max_radius_m=max_r, zero_frac=z_frac, yaw_deg_max=yaw_max)
        dx256 = np.repeat(dx64, 4)
        dy256 = np.repeat(dy64, 4)
        dyaw256 = np.repeat(dyaw64, 4)

        idx_t = torch.tensor(pick256, dtype=torch.long)
        ref_pos = tr_pos[:T_END, idx_t].to(device)
        ref_vel = tr_vel[:T_END, idx_t].to(device)
        ref_rp = tr_rp[:T_END, idx_t].to(device)
        ref_rktp = tr_rktp[:T_END, idx_t].to(device)
        ref_rktq = tr_rktq[:T_END, idx_t].to(device)
        ref_hit = tr_hit[idx_t].to(device)

        frac = it / max(1, args.iterations - 1)
        lr_now = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt_actor.param_groups[0]["lr"] = lr_now

        sig_scale = (0.75 - 0.40 * frac) if args.init_sim_ckpt is not None else (1.0 - 0.50 * frac)
        sig_takeoff = torch.tensor([0.15] * 12 + [0.08] * 6, device=device) * sig_scale
        sig_strike = torch.tensor([0.07] * 12 + [0.11] * 6, device=device) * sig_scale
        sig_recov = torch.tensor([0.09] * 12 + [0.02] * 6, device=device) * sig_scale

        rc_live, p_obs = reset_with_poses(cases256, dx256, dy256, dyaw256)
        cursor_rec = len(env.rally_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rn = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_lr = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_strict_s = torch.zeros(lanes, device=device)
        prev_relaxed_s = torch.zeros(lanes, device=device)
        e_rkt_sum = torch.zeros(lanes, device=device)
        e_rkt_cnt = torch.zeros(lanes, device=device)

        rng_t = torch.Generator(device=device).manual_seed(args.seed + 819127 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)
        cur_sig = sig_takeoff[None, :].expand(lanes, 18).clone()

        blk_obs, blk_meta, blk_mu0, blk_actz, blk_sig, blk_rew, blk_mask = [], [], [], [], [], [], []
        blk_rew_acc = torch.zeros(lanes, device=device)
        blk_open = False
        b_obs_s = b_meta_s = b_mu_s = b_actz_s = b_sig_s = b_mask_s = None
        obs_collect = []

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
                if args.init_sim_ckpt is None and it < 16 and (tick % 4 == 0):
                    obs_collect.append(obs58[ep0_active].cpu())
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
                    z1 = torch.randn((64, 18), generator=rng_t, device=device).clamp(-2.3, 2.3)
                    z2 = torch.randn((64, 18), generator=rng_t, device=device).clamp(-2.3, 2.3)
                    cur_eps.zero_()
                    cur_eps[1::4] = z1 * cur_sig[1::4]
                    cur_eps[2::4] = -z1 * cur_sig[2::4]
                    cur_eps[3::4] = z2 * cur_sig[3::4]

                    alive_now = ep0_active & (~prev_bg) & (~prev_rn) & (~prev_lr)
                    meta4 = torch.stack((
                        torch.full((lanes,), tick / float(T_END), device=device),
                        is_rec.float(),
                        is_str_win.float(),
                        env.rally.had_contact.float(),
                    ), dim=-1)
                    b_obs_s = obs58.clone()
                    b_meta_s = meta4
                    b_mu_s = mu_raw.clone()
                    b_actz_s = (mu_raw + cur_eps).clone()
                    b_sig_s = cur_sig.clone()
                    b_mask_s = alive_now.clone()
                    blk_open = True

                alive_step = ep0_active & (~prev_bg) & (~prev_rn) & (~prev_lr)
                raw_step = (mu_raw + cur_eps * alive_step[:, None].float()).clamp(-1.0, 1.0)
                dq = sim_net.rad_delta(raw_step, t_sim, env.rally.released)
                act = encode_q_to_norm(q_base + dq, limits)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"].clone()
                sn = env.step_snap
                bms_guard.update(sn["applied_torque"], active_mask=ep0_active)

                pos = sn["pos"]; vel = sn["vel"]; roll = sn["roll"]; pitch = sn["pitch"]
                rkt_p = sn["rkt_p"]; rkt_q = sn["rkt_q"]

                # === Strictly Non-Negative SuperMimic Kinematic Reward (ZERO suicide incentive!) ===
                # Every tracking component is >= 0 plus +0.30 alive bonus, so surviving all 240 ticks
                # ALWAYS vastly outperforms early crash/termination.
                w_xy = min(1.0, 0.20 + 0.80 * (tick / 35.0))
                w_vz = 1.0 if tick >= 28 else 0.35
                e_xy = (pos[:, :2] - ref_pos[tick, :, :2]).norm(dim=-1)
                e_z = (pos[:, 2] - ref_pos[tick, :, 2]).abs()
                e_vel = (vel - ref_vel[tick]).norm(dim=-1)
                e_roll = (roll - ref_rp[tick, :, 0]).abs()
                e_pitch = (pitch - ref_rp[tick, :, 1]).abs()

                # Smooth upright/height cushion (bounded small bonus when above 0.145 m)
                r_floor = 0.25 * ((pos[:, 2] - 0.125) / 0.040).clamp(0.0, 1.0) if tick < 45 else 0.0

                r_body = (
                    0.30
                    + w_xy * (0.65 * torch.exp(-(e_xy / 0.14).square()) + 0.35 * torch.exp(-(e_xy / 0.35).square()))
                    + (0.55 * torch.exp(-(e_z / 0.08).square()) + 0.25 * torch.exp(-(e_z / 0.20).square()))
                    + w_vz * (0.45 * torch.exp(-(e_vel / 0.42).square()) + 0.20 * torch.exp(-(e_vel / 1.00).square()))
                    + 0.40 * torch.exp(-(e_roll / math.radians(12.0)).square())
                    + 0.55 * torch.exp(-(e_pitch / math.radians(14.0)).square())
                    + r_floor
                    - 0.015 * raw_step.square().mean(dim=-1)
                )

                # Strike window: multi-scale non-negative 6-DoF racket pose mimic around Step 28 winning hit!
                in_str = (tick >= ref_hit - 12) & (tick <= ref_hit + 4)
                near_hit = (tick >= ref_hit - 3) & (tick <= ref_hit + 2)
                r_rkt = torch.zeros(lanes, device=device)
                if in_str.any():
                    e_rp = (rkt_p - ref_rktp[tick]).norm(dim=-1)
                    qdot = (rkt_q * ref_rktq[tick]).sum(dim=-1).abs().clamp(0.0, 0.99999)
                    e_ra = 2.0 * torch.acos(qdot)
                    w_pk = torch.where(near_hit, torch.full_like(e_rp, 2.5), torch.ones_like(e_rp))
                    r_rkt = torch.where(
                        in_str,
                        w_pk * (
                            1.60 * torch.exp(-(e_rp / 0.14).square())
                            + 1.60 * torch.exp(-(e_rp / 0.050).square())
                            + 0.85 * torch.exp(-(e_ra / math.radians(18.0)).square())
                        ),
                        r_rkt,
                    )
                    m_diag = ep0_active & near_hit
                    e_rkt_sum += torch.where(m_diag, e_rp, torch.zeros_like(e_rp))
                    e_rkt_cnt += m_diag.float()

                # Post-hit landing catch & stable recovery (strictly non-negative!)
                r_rec = torch.zeros(lanes, device=device)
                rec_m = alive_step & is_rec
                if rec_m.any():
                    strict_s = sn["strict_s"]
                    relaxed_s = sn["relaxed_s"]
                    d_str = (strict_s - prev_strict_s).clamp_min(0.0)
                    d_rel = (relaxed_s - prev_relaxed_s).clamp_min(0.0)
                    prev_strict_s = torch.maximum(prev_strict_s, strict_s)
                    prev_relaxed_s = torch.maximum(prev_relaxed_s, relaxed_s)
                    r_rec = torch.where(
                        rec_m,
                        0.30 * ((pos[:, 2] - 0.140) / 0.130).clamp(0.0, 1.0)
                        + 0.15 * (sn["n_feet"].float() / 4.0)
                        + 0.15 * torch.exp(-(sn["jvel_all"] / 0.70).square())
                        + 10.0 * (d_str / 0.80)
                        + 6.0 * (d_rel / 0.40),
                        r_rec,
                    )

                cur_bg = sn["body"] & ep0_active
                cur_lr = sn["low_root"] & ep0_active
                cur_rn = sn["net"] & ep0_active
                r_tick = (
                    r_body + r_rkt + r_rec
                    - 25.0 * (cur_bg & (~prev_bg)).float()
                    - 25.0 * (cur_lr & (~prev_lr)).float()
                    - 35.0 * (cur_rn & (~prev_rn)).float()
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
        det_q = det_r = det_bg = det_rn = 0
        for ln in range(lanes):
            raw = ordered_raw[ln]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            qstr = 1.0 if sr["qualified_airborne_string_contact"] else 0.0
            b_rel = 1.0 if sr["ball_side_complete_except_recovery"] else 0.0
            rec_r = 1.0 if sr["recovery_success"] else 0.0
            rec_s = 1.0 if ss["recovery_success"] else 0.0
            rc5 = 1.0 if sr["complete5"] else 0.0
            sc5 = 1.0 if ss["complete5"] else 0.0
            rnet = 1.0 if raw.get("robot_net_fault") else 0.0
            term_rews[ln] = 16.0 * qstr + 14.0 * b_rel + 18.0 * rec_r + 12.0 * rec_s + 30.0 * rc5 + 15.0 * sc5 - 40.0 * rnet
            if ln % 4 == 0:
                det_q += int(qstr); det_r += int(rec_r)
                det_bg += int(bool(raw["jump"].get("body_landing", False)))
                det_rn += int(rnet)

        # Group-centered hybrid temporal GAE + trust-region PPO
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

        gamma, gae_lam = 0.985, 0.95
        rets = torch.zeros((B_steps, lanes), device=device)
        running = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            running = torch.where(t_mask[t], t_rews[t] + gamma * running, running)
            rets[t] = running
        g_base = rets.view(B_steps, 64, 4).mean(dim=2, keepdim=True).expand(B_steps, 64, 4).reshape(B_steps, lanes)
        res_tgt = rets - g_base

        with torch.no_grad():
            t_norm = sim_net.obs_norm(t_obs.reshape(-1, SIM_OBS_DIM)).view(B_steps, lanes, SIM_OBS_DIM)
            vals = critic(t_norm.reshape(-1, SIM_OBS_DIM), t_meta.reshape(-1, 4)).view(B_steps, lanes) * t_mask.float()
        adv = torch.zeros((B_steps, lanes), device=device)
        gae = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            v_next = vals[t + 1] if (t + 1 < B_steps) else torch.zeros(lanes, device=device)
            r_cent = t_rews[t] - t_rews[t].view(64, 4).mean(dim=1, keepdim=True).expand(64, 4).reshape(lanes)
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
        f_mu0 = t_mu0.reshape(-1, 18)[f_idx]
        f_z = t_actz.reshape(-1, 18)[f_idx]
        f_sig = t_sig.reshape(-1, 18)[f_idx]
        f_adv = adv.reshape(-1)[f_idx]
        f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)

        with torch.no_grad():
            logp_old = -0.5 * ((f_z - f_mu0) / f_sig).square().sum(-1)

        sim_net.train()
        sd_before = {k: v.detach().clone() for k, v in sim_net.state_dict().items()}
        kl_last = 0.0
        n_upd = 0
        for _ep in range(5):
            perm = torch.randperm(len(f_obs), device=device)
            early_stop = False
            for s_i in range(0, len(f_obs), 512):
                mb = perm[s_i:s_i + 512]
                mu_new = sim_net.raw_mean(f_obs[mb])
                logp_new = -0.5 * ((f_z[mb] - mu_new) / f_sig[mb]).square().sum(-1)
                ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                surr1 = ratio * f_adv[mb]
                surr2 = ratio.clamp(0.84, 1.16) * f_adv[mb]
                loss = -torch.minimum(surr1, surr2).mean()
                kl_mb = float((0.5 * ((mu_new - f_mu0[mb]) / f_sig[mb]).square().sum(-1)).mean().item())
                if kl_mb > args.kl_hard:
                    sim_net.load_state_dict(sd_before)
                    early_stop = True
                    break
                opt_actor.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sim_net.parameters(), 1.0)
                opt_actor.step()
                n_upd += 1
                kl_last = kl_mb
                if kl_mb > args.kl_target:
                    early_stop = True
                    break
            if early_stop:
                break

        if obs_collect:
            sim_net.obs_norm.update(torch.cat(obs_collect, dim=0).to(device))

        rkt_cm_tr = round(100.0 * float((e_rkt_sum[e_rkt_cnt > 0] / e_rkt_cnt[e_rkt_cnt > 0]).mean()), 2) if (e_rkt_cnt > 0).any() else 99.0
        dt_it = time.perf_counter() - t_it
        print(
            f"it={it:02d}/{args.iterations-1:02d} ({dt_it:4.1f}s) r<={max_r:.2f}m | det qstr={det_q:2d}/64 rec={det_r:2d}/64 bg={det_bg:2d} rn={det_rn} "
            f"| rkt={rkt_cm_tr:5.1f}cm ret={float(rets[0, 0::4].mean()):+6.1f} | kl={kl_last:.4f} upd={n_upd}",
            flush=True,
        )
        iter_logs.append(dict(it=it, max_r=max_r, det_q=det_q, det_r=det_r, det_bg=det_bg, det_rn=det_rn, rkt_cm=rkt_cm_tr, kl=round(kl_last, 4)))

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            save_ckpt(args.output / "step29a_latest.pt", {"it": it, "max_r": max_r})
            vr = eval_val256(f"it{it+1:02d}")
            val_hist.append(vr)
            sc_d0 = vr["d0"]["qstr"] + 1.4 * vr["d0"]["rec"] - 2.0 * vr["d0"]["rkt_cm"] - 1.5 * vr["d0"]["bg"]
            sc_za = (
                vr["zone_a"]["qstr"] + 1.5 * vr["zone_a"]["rec"] - 2.0 * vr["zone_a"]["rkt_cm"] - 1.5 * vr["zone_a"]["bg"]
                + 0.6 * (vr["d0"]["qstr"] + 1.4 * vr["d0"]["rec"])
            )
            if sc_d0 > best_d0_score:
                best_d0_score = sc_d0
                save_ckpt(args.output / "step29a_best_d0.pt", {"it": it + 1, "val": vr})
                print(f"  >>> NEW BEST d=0 (score={sc_d0:.1f}) saved to step29a_best_d0.pt", flush=True)
            if sc_za > best_za_score:
                best_za_score = sc_za
                save_ckpt(args.output / "step29a_best_zonea.pt", {"it": it + 1, "val": vr})
                print(f"  >>> NEW BEST ZoneA+d=0 (score={sc_za:.1f}) saved to step29a_best_zonea.pt", flush=True)
            write_json(args.output / "progress_summary.json", {"iter_logs": iter_logs, "val_history": val_hist})

    write_json(args.output / "progress_summary.json", {"iter_logs": iter_logs, "val_history": val_hist})
    print(f"[Step29A COMPLETE] Output -> {args.output}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
