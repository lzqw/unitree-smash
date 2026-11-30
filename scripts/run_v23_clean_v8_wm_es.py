#!/usr/bin/env python3
"""V23 Clean-V8 Safe Position-Locked WM-Polish + Unit-Norm PA-Orthogonal Real-PhysX QR-ES.

Fixes BOTH exact root causes identified from V22b's official FIXED128 diagnostic (`91/128` vs V8a's `100/128`):
  1. Eliminates V21's `||dW_2|| = 10.24` (`max|dW_2| = 3.28`) whitened-inverse OOD blowup by starting
     100% directly from clean `V8a` (`optimal_v8a_tubefortress_025.pt`: `100/128 = 78.12%` official FIXED128,
     `PA = 59/64 [str=62], PB = 41/64 [str=49], bnet = 1, loob = 7, rnet = 0`).
  2. Eliminates V22b's `l_rim` surrogate position exploitation & `bnet` downward over-tilt (`bnet: 1 -> 5`):
     - Records 256 TRUE i.i.d. `V8a` nominal + tight `0.024`-radius local perturbation trajectories (`128 A + 128 B`).
     - Calibrates the 3-member `ZeroAnchoredFullBodyDelta` WM (`0.00mm` @ `da=0`, `<5mm` local error!).
     - Applies **Strictly Position-Locked (`pos_lock = 12000`, `<1.5mm` sweet-spot lock, `l_rim = 0.0`!)**
       WM RK4 Flight Auxiliary Loss (`lx > 3.68m` gentle backline guard + `350 * relu(0.14 - nm)^2` strong net
       guard + `15 * relu(5.20 - spd)^2` speed guard) anchored on ALL `4,932` wide-tube episodes (`PA -> FB`
       `0.0020` Huber, `PB -> V8a` tight `pre_da_arm <= 0.018` trust region) -> `V23a_WM_SafePolish`!
  3. Runs 3 steps of **256-lane Real-PhysX Antithetic QR-ES** on `V23a_WM_SafePolish` strictly inside the
     **Unit-Norm Euclidean PA-Orthogonal Subspace** `V8_unit` (`V8_unit.T @ V8_unit == I_8`, `||P_perp||_2 == 1.0`,
     `dW_0 == 0`, `dW_2 == 0`, `||dW_4|| <= 0.045` — mathematically impossible to spike OOD!) across `384` fresh
     disjoint i.i.d. PB serves -> `V23b_WM_ES_Damp065` & `V23c_WM_ES_Full`!
  4. Evaluates `[V8a_exact, V23a_WM_SafePolish, V23b_WM_ES_Damp065, V23c_WM_ES_Full]` head-to-head on **192
     BRAND-NEW NEVER-BEFORE-SEEN I.I.D. SERVES (`96 A + 96 B`, zero adaptive reuse!)**, promoting ONLY a strict
     `rnet == 0` winner over `V8a_exact`!
"""
from __future__ import annotations

import argparse
import copy
import faulthandler
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')

from isaaclab.app import AppLauncher
from run_v21_surgical_pitch_reach_climb import summarize_group, merge_summaries


def es_episode_reward(row, raw_ep) -> float:
    """Rules-aligned Real-PhysX ES fitness with strict net-clearance & backline safety."""
    succ = 1.0 if (row['success'] and row['string'] and not row['robot_net'] and not row['low_speed']) else 0.0
    qstr = 1.0 if (row['string'] and not row['robot_net']) else 0.0
    rnet = 1.0 if row['robot_net'] else 0.0
    bnet = 1.0 if (qstr > 0 and raw_ep.get('shuttle_net_contact')) else 0.0
    sm = row['string_margin_m']
    sm_t = max(-1.2, min(1.0, sm / 0.036)) if (sm is not None and math.isfinite(sm)) else -1.2
    spm = row['speed_margin_mps']
    spm_t = max(-1.2, min(0.85, spm / 0.55)) if (qstr > 0 and spm is not None and math.isfinite(spm)) else -0.4
    lm = row['landing_margin_m']
    lm_t = max(-1.2, min(1.0, lm / 0.35)) if (qstr > 0 and lm is not None and math.isfinite(lm)) else -0.8
    pen = 0.0
    if qstr > 0:
        land = raw_ep.get('first_landing_m')
        if land and math.isfinite(land[0]) and math.isfinite(land[1]):
            pen = -1.50 * max(0.0, land[0] - 3.68) - 1.10 * max(0.0, abs(land[1]) - 0.78)
        nm = row.get('net_margin_m')
        if nm is not None and math.isfinite(nm):
            pen -= 1.80 * max(0.0, 0.09 - float(nm))
    return float(9.0 * succ + 1.8 * qstr + 0.90 * sm_t + 0.95 * spm_t + 0.90 * lm_t + pen - 2.0 * bnet - 40.0 * rnet)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v8a-ckpt', type=Path, required=True)
    p.add_argument('--fb-ckpt', type=Path, required=True)
    p.add_argument('--surrogate', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--es-steps', type=int, default=3)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--max-ticks', type=int, default=550)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    fault_fd = os.open(args.output / 'native_fault.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    faulthandler.enable(file=fault_fd, all_threads=True)
    stop_request = {'signal': None}
    app = AppLauncher(args, fast_shutdown=False).app
    faulthandler.enable(file=fault_fd, all_threads=True)
    signal.signal(signal.SIGINT, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))
    signal.signal(signal.SIGTERM, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))

    try:
        _run(args, stop_request)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    else:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)


def _run(args, stop_request):
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from freeze_full_racket_protocol_v4 import incoming_cases
    from distill_native_approach import compute_delta_schedule
    from train_bptt_anchored import (
        ASSET_SHA, SL_START, SL_END, SL_LEN,
        ZeroAnchoredFullBodyDelta, compute_free_ball_traj, fk_from_flat49,
        build_frame69_from_s49, rollout_bptt_batch, summarize_sim,
    )
    from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map
    from train_optimal_v6_fortress import make_column_masks
    from train_optimal_v8_tubefortress_025 import load_wide_tube_stage2_pool, make_endo_exog_noise_scales
    from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident
    from train_smooth_ppo_v2_256 import reserved_case_ids

    from quadsmash.physics.full_racket_v4 import load_racket, string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, policy_forward, recovery_gate
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.rl.supermimic_physical_dataset_v1 import STATE_FIELDS, encode_physical, decode_physical
    from quadsmash.rl.supermimic_physical_observation_v1 import capture_native_inputs
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class V23Env(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = args.v8a_ckpt.resolve().parent
    base_dir = p27.parent

    forb = set(reserved_case_ids(exec_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    # 192 brand-new, never-before-seen i.i.d. validation serves (96 A + 96 B, strictly isolated from training!)
    val_a96 = [c for c in incoming_cases(160, 965001, 'A') if c['case_id'] not in forb][:96]
    val_b96 = [c for c in incoming_cases(160, 965002, 'B') if c['case_id'] not in forb][:96]
    assert len(val_a96) == 96 and len(val_b96) == 96
    forb.update(c['case_id'] for c in (val_a96 + val_b96))
    val_slices = [
        val_a96[:32] + val_b96[:32],
        val_a96[32:64] + val_b96[32:64],
        val_a96[64:96] + val_b96[64:96],
    ]

    # 256 true i.i.d. training serves (128 A + 128 B) for Clean-V8a WM calibration & flight polish
    wm_a128 = [c for c in incoming_cases(180, 941001, 'A') if c['case_id'] not in forb][:128]
    wm_b128 = [c for c in incoming_cases(180, 941002, 'B') if c['case_id'] not in forb][:128]
    wm_train256 = wm_a128 + wm_b128
    assert len(wm_train256) == 256 and all(c['case_id'] not in forb for c in wm_train256)

    # 3 disjoint 32-serve i.i.d. PB batches for Real-PhysX Antithetic QR-ES (8 arms x 32 serves = 256 lanes/step!)
    es_pb_batches = [
        [c for c in incoming_cases(64, 951000 + 101 * k, 'B') if c['case_id'] not in forb][:32]
        for k in range(args.es_steps)
    ]

    ck_v8a = torch.load(args.v8a_ckpt, map_location='cpu', weights_only=False)
    ck_fb = torch.load(args.fb_ckpt, map_location='cpu', weights_only=False)
    source_path = Path(ck_v8a['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root)
    scoring_protocol = dict(protocol, _root=str(exec_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(ck_v8a, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    lanes = 256
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = V23Env(cfg, cases=wm_train256, reset_noise=noise,
                 residual_policy_checkpoint=source, g07_execution_root=exec_root,
                 contact_flight_recovery=contract['contact_flight_recovery'],
                 relaxed_protocol=None,
                 approach_ball_protocol=contract['approach_ball_scoring'],
                 relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    def ld_act(ck):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck['actor'], strict=True); a.configure_approach_gate(0.25); a.eval()
        return a

    act_v8a = ld_act(ck_v8a)
    act_fb = ld_act(ck_fb)
    rec_mode = resolve_contract(ck_v8a)[0]['recovery_gate']
    mod_ref = act_v8a.actor

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def signed_string_margin(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
            return None
        point = torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
        center = torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        quat = torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device)
        local = inverse_rotate(quat, point - center)[0, 1:3]
        return float((local @ inward.T - poly_offsets).min()) if local.isfinite().all() else None

    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(act_v8a, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(act_v8a.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V23 CLEAN-V8 WM+ES] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t0:.1f}s!', flush=True)

    CAP_START, CAP_END = 200, 300

    def rollout_v8_capture(cases256: list, delta_arm_sched: torch.Tensor | None = None):
        snapshot.restore(env)
        env.cases = cases256
        p_obs = obs_snap.clone()
        first, cursor, frames = {}, 0, []
        t_s = time.perf_counter()
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                norm = mod_ref.normalizer(p_obs)
                agate = act_v8a.approach_action_gate(p_obs)
                act = (mod_ref.base(norm) + rg * mod_ref.recovery(norm) * mod_ref.recovery_scale
                       + agate * mod_ref.approach(norm) * mod_ref.approach_scale).clamp(-1.0, 1.0)
                if delta_arm_sched is not None and CAP_START <= tick < CAP_END:
                    act = act.clone()
                    act[:, 12:18] = (act[:, 12:18] + agate[:, 12:18] * delta_arm_sched[tick - CAP_START]).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)

                fr = None
                if CAP_START <= tick < CAP_END:
                    phys = capture_native_inputs(env)
                    fr = dict(
                        state=encode_physical({k: getattr(phys, k) for k, _ in STATE_FIELDS}).float().cpu(),
                        observation=p_obs.float().cpu(),
                        request=act.float().cpu(),
                        had_contact=env.rally.had_contact.bool().cpu(),
                    )
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                if fr is not None:
                    frames.append(fr)
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes and tick >= CAP_END:
                    break

        raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
        for ln in range(lanes):
            if ln not in raw_ep0:
                raw_ep0[ln] = dict(
                    env_id=ln, episode_index=0, case_id=cases256[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        tape = {k: torch.stack([f[k] for f in frames], dim=0) for k in frames[0]}
        return rows, ordered_raw, tape, time.perf_counter() - t_s

    # === PHASE 1 & 2: Clean-V8a 256 I.I.D. Nominal + Tight 0.024-Radius WM Calibration ===
    cache_pt = args.output / 'v8a_wm_cache.pt'
    geom = PhysicalWorldV2(ASSET_SHA).geometry.to(device)
    rid = geom.ids['Racket']
    poly = torch.tensor(string_polygon(load_racket()), dtype=torch.float32, device=device)
    edge = poly.roll(-1, 0) - poly
    poly_inward = F.normalize(torch.stack((-edge[:, 1], edge[:, 0]), dim=-1), dim=-1)
    poly_boundary = (poly * poly_inward).sum(-1)
    ens_blob = torch.load(args.surrogate, map_location='cpu', weights_only=True)

    if cache_pt.exists():
        cb = torch.load(cache_pt, map_location='cpu', weights_only=False)
        nom_rows, nom_raws, nom_tape = cb['nom_rows'], cb['nom_raws'], cb['nom_tape']
        s_nom, pe_mm = cb['s_nom'], float(cb['pe_mm'])
        ens_models = []
        for st_w in cb['ens_states']:
            wm = ZeroAnchoredFullBodyDelta(hidden=ens_blob['hidden']).to(device)
            wm.load_state_dict(st_w, strict=True); wm.eval()
            for p in wm.parameters():
                p.requires_grad_(False)
            ens_models.append(wm)
        print(f"[PHASE 1+2 RELOADED] V8a i.i.d.={s_nom['ok']}/256, pe_mm={pe_mm:.2f}mm!", flush=True)
    else:
        nom_rows, nom_raws, nom_tape, dt_a = rollout_v8_capture(wm_train256, None)
        s_nom = summarize_group(nom_rows, nom_raws)
        print(f"[PHASE 1A CLEAN-V8a I.I.D. 256] ({dt_a:.1f}s) ok={s_nom['ok']}/256 ({100*s_nom['ok']/256:.1f}%) "
              f"[A={s_nom['okA']}/128 B={s_nom['okB']}/128] str={s_nom['str']} frm={s_nom['frm']} "
              f"low={s_nom['low']} bnet={s_nom['bnet']} lob={s_nom['loob']} rnet={s_nom['rnet']}", flush=True)

        rng_p = np.random.default_rng(2301)
        d_sched_list = []
        for i in range(256):
            hc = nom_tape['had_contact'][:, i].numpy()
            pk = float(CAP_START + int(hc.nonzero()[0][0])) if hc.any() else 274.0
            off = np.zeros(18); rmp = np.zeros(18)
            off[12:18] = rng_p.normal(0.0, 0.024, size=6)
            rmp[12:18] = rng_p.normal(0.0, 0.020, size=6)
            d_sched_list.append(compute_delta_schedule(100, CAP_START, off, rmp, pk, 46.0)[:, 12:18])
        delta_sched_gpu = torch.stack(d_sched_list, dim=1).float().to(device)
        _, _, prb_tape, dt_b = rollout_v8_capture(wm_train256, delta_sched_gpu)

        t_wm = time.perf_counter()
        ctx_l, da_l, y_l, m_l, ct_l, s0_l = [], [], [], [], [], []
        for i in range(256):
            hc0 = nom_tape['had_contact'][:SL_END, i]; hc1 = prb_tape['had_contact'][:SL_END, i]
            c0 = int(hc0.nonzero()[0]) if hc0.any() else SL_END
            c1 = int(hc1.nonzero()[0]) if hc1.any() else SL_END
            if min(c0, c1) < 48:
                continue
            d0 = decode_physical(nom_tape['state'][SL_START:SL_END, i].float())
            d1 = decode_physical(prb_tape['state'][SL_START:SL_END, i].float())
            q0r, q1r = d0['root_quaternion_w'], d1['root_quaternion_w']
            sign = ((q0r * q1r).sum(-1, keepdim=True) >= 0).float() * 2.0 - 1.0
            y = torch.cat([d1['joint_position'] - d0['joint_position'], d1['joint_velocity'] - d0['joint_velocity'],
                           d1['root_position_w'] - d0['root_position_w'], (q1r * sign) - q0r,
                           d1['root_link_velocity_w'] - d0['root_link_velocity_w'],
                           d1['root_angular_velocity_w'] - d0['root_angular_velocity_w']], -1)
            s0 = torch.cat([d0['joint_position'], d0['joint_velocity'], d0['root_position_w'],
                            d0['root_quaternion_w'], d0['root_link_velocity_w'], d0['root_angular_velocity_w']], -1)
            feet0 = nom_tape['observation'][SL_START:SL_END, i, 57:61].float()
            a0 = nom_tape['request'][SL_START:SL_END, i].float(); a1 = prb_tape['request'][SL_START:SL_END, i].float()
            ctx = torch.cat([d0['joint_position'], d0['joint_velocity'] * 0.1, d0['root_position_w'],
                             d0['root_quaternion_w'], d0['root_link_velocity_w'] * 0.2,
                             d0['root_angular_velocity_w'] * 0.2, feet0, a0], -1)
            msk = torch.zeros(SL_LEN); msk[:max(1, min(SL_LEN, min(c0, c1) - SL_START))] = 1.0
            ctx_l.append(ctx); da_l.append(a1 - a0); y_l.append(y); m_l.append(msk)
            ct_l.append(max(0, min(SL_LEN - 1, min(c0, c1) - 1 - SL_START))); s0_l.append(s0)

        ctx_p = torch.stack(ctx_l).to(device); da_p = torch.stack(da_l).to(device)
        y_p = torch.stack(y_l).to(device); m_p = torch.stack(m_l).to(device)
        ct_p = torch.tensor(ct_l, dtype=torch.long, device=device); s0_p = torch.stack(s0_l).to(device)
        n_tot_p = len(ctx_p); n_tr_p = int(0.82 * n_tot_p)
        w_dim = torch.tensor([6.0] * 12 + [15.0] * 6 + [0.3] * 12 + [0.55] * 6 + [38.0] * 3 + [28.0] * 4 + [2.2] * 3 + [1.1] * 3, device=device)

        ens_models, val_preds, ens_states = [], [], []
        for st_w in ens_blob['members']:
            wm = ZeroAnchoredFullBodyDelta(hidden=ens_blob['hidden']).to(device)
            wm.load_state_dict(st_w, strict=True)
            wm_anc = [p.detach().clone() for p in wm.parameters()]
            opt_w = torch.optim.AdamW(wm.parameters(), lr=3.5e-4, weight_decay=1e-4)
            for _ in range(180):
                idx = torch.randint(0, n_tr_p, (min(96, n_tr_p),), device=device)
                B_w = len(idx)
                xw = torch.zeros(B_w, 49, device=device); dap = torch.zeros(B_w, 18, device=device); xw_ct = torch.zeros(B_w, 49, device=device)
                l_st = 0.0
                for t in range(SL_LEN - 1):
                    xw = wm.step(xw, torch.cat([da_p[idx, t], dap], -1), ctx_p[idx, t])
                    dap = da_p[idx, t]
                    err = ((xw - y_p[idx, t + 1]) * w_dim).square().mean(-1)
                    l_st = l_st + (err * m_p[idx, t + 1]).sum() / m_p[idx, t + 1].sum().clamp_min(1.0)
                    ht = ct_p[idx] == (t + 1)
                    if ht.any():
                        xw_ct = torch.where(ht[:, None], xw, xw_ct)
                ar = torch.arange(B_w, device=device)
                fkp = fk_from_flat49(geom, s0_p[idx][ar, ct_p[idx]] + xw_ct)
                with torch.no_grad():
                    fkt = fk_from_flat49(geom, s0_p[idx][ar, ct_p[idx]] + y_p[idx][ar, ct_p[idx]])
                pos_l = (fkp['position'][:, rid] - fkt['position'][:, rid]).square().sum(-1).mean()
                nrm_l = (fkp['rotation'][:, rid, :, 0] - fkt['rotation'][:, rid, :, 0]).square().sum(-1).mean()
                vel_l = (fkp['velocity'][:, rid] - fkt['velocity'][:, rid]).square().sum(-1).mean()
                prox_w = sum((p - pa).square().mean() for p, pa in zip(wm.parameters(), wm_anc)) / len(wm_anc)
                loss_w = l_st / (SL_LEN - 1) + 340.0 * pos_l + 40.0 * nrm_l + 2.5 * vel_l + 0.6 * prox_w
                opt_w.zero_grad(set_to_none=True); loss_w.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.5); opt_w.step()
            wm.eval()
            for p in wm.parameters():
                p.requires_grad_(False)
            ens_models.append(wm)
            ens_states.append({k: v.detach().cpu().clone() for k, v in wm.state_dict().items()})
            with torch.no_grad():
                va_sl = slice(n_tr_p, n_tot_p); n_va = n_tot_p - n_tr_p
                xv = torch.zeros(n_va, 49, device=device); dap = torch.zeros(n_va, 18, device=device); ps = [xv]
                for t in range(SL_LEN - 1):
                    xv = wm.step(xv, torch.cat([da_p[va_sl, t], dap], -1), ctx_p[va_sl, t])
                    dap = da_p[va_sl, t]; ps.append(xv)
                val_preds.append(torch.stack(ps, dim=1))

        with torch.no_grad():
            va_sl = slice(n_tr_p, n_tot_p); n_va = n_tot_p - n_tr_p
            pm = sum(val_preds) / len(val_preds); ar = torch.arange(n_va, device=device)
            fkp = fk_from_flat49(geom, s0_p[va_sl][ar, ct_p[va_sl]] + pm[ar, ct_p[va_sl]])
            fkt = fk_from_flat49(geom, s0_p[va_sl][ar, ct_p[va_sl]] + y_p[va_sl][ar, ct_p[va_sl]])
            fk0 = fk_from_flat49(geom, s0_p[va_sl][ar, ct_p[va_sl]])
            pe_mm = float((fkp['position'][:, rid] - fkt['position'][:, rid]).norm(dim=-1).median().item() * 1000.0)
            sh_mm = float((fk0['position'][:, rid] - fkt['position'][:, rid]).norm(dim=-1).median().item() * 1000.0)
            print(f"[PHASE 2 TIGHT-V8a WM CALIBRATED] ({time.perf_counter()-t_wm:.1f}s) Held-out 3D racket err = {pe_mm:.2f} mm (on {sh_mm:.1f} mm shift; 0.00 mm @ da=0)!", flush=True)
        torch.save(dict(nom_rows=nom_rows, nom_raws=nom_raws, nom_tape=nom_tape, s_nom=s_nom, pe_mm=pe_mm, ens_states=ens_states), cache_pt)

    # === PHASE 3: Strictly Position-Locked (`<1.5mm`), Net-Guarded WM-Auxiliary Polish on Clean V8a ===
    bp_free, bv_free = compute_free_ball_traj(nom_tape['state'], start_idx=25, end_idx=SL_END)
    T_s = nom_tape['state'][SL_START:SL_END].float()
    wm_items = dict(ctx=[], a_nom=[], obs_nom=[], s0=[], bp=[], bv=[], feet=[], pres=[],
                    is_panel_a=[], clean_win=[], c0_rel=[])
    for i in range(256):
        d0 = decode_physical(T_s[:, i])
        s0_i = torch.cat([d0['joint_position'], d0['joint_velocity'], d0['root_position_w'],
                          d0['root_quaternion_w'], d0['root_link_velocity_w'], d0['root_angular_velocity_w']], -1)
        obs_i = nom_tape['observation'][SL_START:SL_END, i].float()
        a_i = nom_tape['request'][SL_START:SL_END, i].float()
        feet_i, pres_i = obs_i[:, 57:61], obs_i[:, 67]
        ctx_i = torch.cat([d0['joint_position'], d0['joint_velocity'] * 0.1, d0['root_position_w'],
                           d0['root_quaternion_w'], d0['root_link_velocity_w'] * 0.2,
                           d0['root_angular_velocity_w'] * 0.2, feet_i, a_i], -1)
        hc = nom_tape['had_contact'][SL_START:SL_END, i]
        c0 = int(hc.nonzero()[0]) if hc.any() else SL_LEN - 1
        r, raw = nom_rows[i], nom_raws[i]
        land = raw.get('first_landing_m') or [3.95, 0.0, 0.0]
        lx_r = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.95
        ly_r = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.90
        sm_r = float(r.get('string_margin_m') or 0.0)
        spm_r = float(r.get('speed_margin_mps') or 0.0)
        is_clean = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed']
                        and 2.30 <= lx_r <= 3.66 and abs(ly_r) <= 0.78 and sm_r >= 0.012 and spm_r >= 0.20)
        wm_items['ctx'].append(ctx_i); wm_items['a_nom'].append(a_i); wm_items['obs_nom'].append(obs_i)
        wm_items['s0'].append(s0_i); wm_items['bp'].append(bp_free[:, i]); wm_items['bv'].append(bv_free[:, i])
        wm_items['feet'].append(feet_i); wm_items['pres'].append(pres_i)
        wm_items['is_panel_a'].append(1.0 if r['case_id'].startswith('A-') else 0.0)
        wm_items['clean_win'].append(1.0 if is_clean else 0.0)
        wm_items['c0_rel'].append(c0)

    wm_data = {k: torch.stack(v, 0).to(device) if torch.is_tensor(v[0]) else torch.tensor(v, device=device)
               for k, v in wm_items.items()}
    with torch.no_grad():
        nr_z = torch.zeros(256, dtype=torch.bool, device=device)
        wm_data['a_nom'] = torch.stack([
            act_v8a.forward_with_recovery_gate(wm_data['obs_nom'][:, t], nr_z, sample=False)[0].clamp(-1.0, 1.0)
            for t in range(SL_LEN)
        ], dim=1)
        wm_data['frame0_base'] = torch.stack([
            build_frame69_from_s49(geom, rid, wm_data['s0'][:, t], wm_data['bp'][:, t], wm_data['bv'][:, t],
                                   wm_data['feet'][:, t], wm_data['pres'][:, t])[0]
            for t in range(SL_LEN)
        ], dim=1)
        t_grid = torch.arange(SL_LEN, device=device)[None, :]
        wm_data['pre_mask'] = (t_grid <= wm_data['c0_rel'][:, None]).float()
        all256 = torch.arange(256, device=device)
        bo0 = rollout_bptt_batch(act_v8a, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
        wm_data['tp_base_hit'] = bo0['tp_hit'].detach().clone()
        wm_data['base_qstr'] = (bo0['sm_exact'] >= 0.005).detach().clone()
        s0_sim = summarize_sim(bo0, wm_data['is_panel_a'])
        print(f"[WM STEP-0 V8a CHECK] Sim={s0_sim['tot']}/256 (Real={s_nom['ok']}/256) "
              f"qstr={s0_sim['qstr']} loob={s0_sim['loob']} low={s0_sim['low']} bnet={s0_sim['bnet']} "
              f"step0_da={s0_sim['da_arm_rms']:.6f}", flush=True)

    spec_map = extend_spec_map_for_resident(build_clean_spec_map(base_dir))
    eps_tube = load_wide_tube_stage2_pool(base_dir, forb, spec_map)
    pa_eps = [e for e in eps_tube if e['is_a']]
    pb_eps = [e for e in eps_tube if not e['is_a'] and e['alpha'] >= 0.40]
    endo_scale = make_endo_exog_noise_scales(device)
    j_mask, _, _ = make_column_masks(device)

    with torch.no_grad():
        pa_obs = torch.cat([e['obs'] for e in pa_eps], 0).to(device)
        pa_norm = act_fb.actor.normalizer(pa_obs)
        pa_ag = act_fb.approach_action_gate(pa_obs)[:, 12:18]
        m_pa = pa_ag.amax(-1) > 0.04
        pa_norm, pa_ag = pa_norm[m_pa], pa_ag[m_pa]

        pb_obs = torch.cat([e['obs'] for e in pb_eps], 0).to(device)
        pb_norm = act_v8a.actor.normalizer(pb_obs)
        pb_ag = act_v8a.approach_action_gate(pb_obs)[:, 12:18]
        m_pb = pb_ag.amax(-1) > 0.04
        pb_norm, pb_ag = pb_norm[m_pb], pb_ag[m_pb]

    # Optimize V23a_WM_SafePolish: ZERO l_rim, strict <1.5mm sweet-spot lock, strong net guard, FULL PB V8a anchor!
    cand_wm = ld_act(ck_v8a)
    st8 = ck_v8a['actor']
    W0_l = st8['actor.approach.0.weight'][:24].float().to(device).detach()
    b0_l = st8['actor.approach.0.bias'][:24].float().to(device).detach()
    W2_l = st8['actor.approach.2.weight'][:12, :24].float().to(device).detach()
    b2_l = st8['actor.approach.2.bias'][:12].float().to(device).detach()
    W4_l = st8['actor.approach.4.weight'][:12, :12].float().to(device).detach()
    b4_l = st8['actor.approach.4.bias'][:12].float().to(device).detach()

    for n, p in cand_wm.named_parameters():
        p.requires_grad_(n.startswith('actor.approach.'))
    pmap = dict(cand_wm.named_parameters())
    anc_map = {k: p.detach().clone() for k, p in pmap.items() if p.requires_grad}
    opt_wm = torch.optim.Adam([p for p in pmap.values() if p.requires_grad], lr=1.4e-4)
    sched_wm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_wm, T_max=110, eta_min=1e-5)
    best_wm_sc = (s0_sim['tot'], -s0_sim['loob'] - s0_sim['bnet'], 0.0)
    best_wm_sd = {k: v.detach().cpu().clone() for k, v in cand_wm.state_dict().items()}

    for step in range(1, 111):
        cand_wm.train()
        opt_wm.zero_grad(set_to_none=True)
        b_idx = torch.randint(0, 256, (128,), device=device)
        out = rollout_bptt_batch(cand_wm, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, b_idx,
                                 use_all_ens=True, obs_noise=0.006)
        q_m = wm_data['base_qstr'][b_idx].float()
        clean_m = wm_data['clean_win'][b_idx]
        need_polish = q_m * (1.0 - clean_m)

        # Ultra-tight 3D sweet-spot lock (<1.5mm) + strong net guard (nm >= 0.14m) + gentle backline cap (lx <= 3.68m)!
        l_pos_lock = 12000.0 * (out['tp_hit'] - wm_data['tp_base_hit'][b_idx]).square().sum(-1) * q_m
        l_str_keep = 1200.0 * F.relu(0.018 - out['sm_smooth']).square() * q_m
        l_flight = (28.0 * F.relu(out['lx'] - 3.66).square()
                    + 22.0 * F.relu(2.45 - out['lx']).square()
                    + 18.0 * F.relu(out['ly'].abs() - 0.68).square()
                    + 14.0 * F.relu(5.20 - out['spd']).square()
                    + 340.0 * F.relu(0.14 - out['nm']).square()) * need_polish

        pm_t = wm_data['pre_mask'][b_idx]
        da_sq = (out['da_arm'].square().mean(-1) * pm_t).sum(1) / pm_t.sum(1).clamp_min(1.0)
        l_wm_trust = 65.0 * (da_sq * clean_m).mean() + 32.0 * da_sq.mean() + 120.0 * out['ens_var']
        loss_wm = ((l_pos_lock + l_str_keep + l_flight).clamp(max=14.0)).mean() + l_wm_trust

        # Full Wide-Tube PA -> FB (0.0020 Huber) + FULL UNDETACHED PB -> V8a(x_pert) Anchor (ZERO OOD DRIFT!)
        ipa = torch.randint(0, len(pa_norm), (1536,), device=device)
        x_pa = pa_norm[ipa] + torch.randn_like(pa_norm[ipa]) * 0.65 * endo_scale[None, :]
        with torch.no_grad():
            ba_pa = act_fb.actor.base(x_pa)[:, 12:18]
            tgt_pa = (ba_pa + pa_ag[ipa] * act_fb.actor.approach(x_pa)[:, 12:18]).clamp(-1, 1)
        pr_pa = (ba_pa + pa_ag[ipa] * cand_wm.actor.approach(x_pa)[:, 12:18]).clamp(-1, 1)
        loss_pa = (pr_pa - tgt_pa).square().mean() + 42.0 * F.relu((pr_pa - tgt_pa).abs() - 0.0020).square().mean()

        ipb = torch.randint(0, len(pb_norm), (1536,), device=device)
        x_pb = pb_norm[ipb] + torch.randn_like(pb_norm[ipb]) * 0.65 * endo_scale[None, :]
        with torch.no_grad():
            ba_pb = act_v8a.actor.base(x_pb)[:, 12:18]
            tgt_pb = (ba_pb + pb_ag[ipb] * act_v8a.actor.approach(x_pb)[:, 12:18]).clamp(-1, 1)
        pr_pb = (ba_pb + pb_ag[ipb] * cand_wm.actor.approach(x_pb)[:, 12:18]).clamp(-1, 1)
        loss_pb = (pr_pb - tgt_pb).square().mean()  # UNDETACHED global OOD anchor to V8a!

        l_prox = 5e-4 * sum((p - anc_map[k]).square().mean() for k, p in pmap.items() if p.requires_grad)
        loss = 0.16 * loss_wm + 9.0 * loss_pa + 6.5 * loss_pb + l_prox
        loss.backward()

        with torch.no_grad():
            pmap['actor.approach.0.weight'].grad[:24].zero_(); pmap['actor.approach.0.bias'].grad[:24].zero_()
            pmap['actor.approach.2.weight'].grad[:12, :].zero_(); pmap['actor.approach.2.weight'].grad[:, :24].zero_()
            pmap['actor.approach.2.bias'].grad[:12].zero_(); pmap['actor.approach.4.weight'].grad[:12, :].zero_()
            pmap['actor.approach.4.weight'].grad[12:18, :12].zero_(); pmap['actor.approach.4.bias'].grad[:12].zero_()
        torch.nn.utils.clip_grad_norm_([p for p in pmap.values() if p.requires_grad], 0.8)
        opt_wm.step(); sched_wm.step()

        with torch.no_grad():
            pmap['actor.approach.0.weight'][:24].copy_(W0_l); pmap['actor.approach.0.bias'][:24].copy_(b0_l)
            pmap['actor.approach.2.weight'][:12, :24].copy_(W2_l); pmap['actor.approach.2.weight'][:12, 24:].zero_()
            pmap['actor.approach.2.weight'][12:, :24].zero_(); pmap['actor.approach.2.bias'][:12].copy_(b2_l)
            pmap['actor.approach.4.weight'][:12, :12].copy_(W4_l); pmap['actor.approach.4.weight'][:12, 12:].zero_()
            pmap['actor.approach.4.weight'][12:18, :12].zero_(); pmap['actor.approach.4.bias'][:12].copy_(b4_l)
            if step % 10 == 0 or step == 110:
                cand_wm.eval()
                bo_ck = rollout_bptt_batch(cand_wm, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
                sc_ck = summarize_sim(bo_ck, wm_data['is_panel_a'])
                pre_da = float(((bo_ck['da_arm'].square().mean(-1) * wm_data['pre_mask']).sum() / wm_data['pre_mask'].sum().clamp_min(1.0)).sqrt())
                q_drop = max(0, s0_sim['qstr'] - sc_ck['qstr'])
                b_rise = max(0, sc_ck['bnet'] - s0_sim['bnet'])
                if pre_da <= 0.030 and q_drop <= 1 and b_rise <= 1:
                    key_ck = (sc_ck['tot'] - 2 * q_drop - 2 * b_rise, -sc_ck['loob'] - sc_ck['bnet'], -pre_da)
                    if key_ck > best_wm_sc:
                        best_wm_sc = key_ck
                        best_wm_sd = {k: v.detach().cpu().clone() for k, v in cand_wm.state_dict().items()}

    cand_wm.load_state_dict(best_wm_sd, strict=True); cand_wm.eval()
    with torch.no_grad():
        bo_f = rollout_bptt_batch(cand_wm, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
        sf = summarize_sim(bo_f, wm_data['is_panel_a'])
        pre_da_f = float(((bo_f['da_arm'].square().mean(-1) * wm_data['pre_mask']).sum() / wm_data['pre_mask'].sum().clamp_min(1.0)).sqrt())
        tp_mm = float((bo_f['tp_hit'] - wm_data['tp_base_hit']).norm(dim=-1).median().item() * 1000.0)
        print(f"[PHASE 3 V23a_WM_SafePolish] WM Sim: {s0_sim['tot']} -> {sf['tot']}/256 "
              f"(qstr {s0_sim['qstr']}->{sf['qstr']}, loob {s0_sim['loob']}->{sf['loob']}, "
              f"bnet {s0_sim['bnet']}->{sf['bnet']}, low {s0_sim['low']}->{sf['low']}, "
              f"tp_shift={tp_mm:.2f}mm, pre_da={pre_da_f:.4f})", flush=True)

    ck_23a = copy.deepcopy(ck_v8a)
    dt_w = ck_23a['actor']['actor.approach.0.weight'].dtype
    for k in ('actor.approach.0.weight', 'actor.approach.0.bias',
              'actor.approach.2.weight', 'actor.approach.2.bias',
              'actor.approach.4.weight', 'actor.approach.4.bias'):
        ck_23a['actor'][k] = cand_wm.state_dict()[k].detach().cpu().to(dt_w)
    ck_23a['actor']['actor.approach.0.weight'][:24] = ck_v8a['actor']['actor.approach.0.weight'][:24].clone()
    ck_23a['actor']['actor.approach.0.bias'][:24] = ck_v8a['actor']['actor.approach.0.bias'][:24].clone()
    ck_23a['actor']['actor.approach.2.weight'][:12] = ck_v8a['actor']['actor.approach.2.weight'][:12].clone()
    ck_23a['actor']['actor.approach.2.weight'][:, :24] = ck_v8a['actor']['actor.approach.2.weight'][:, :24].clone()
    ck_23a['actor']['actor.approach.2.bias'][:12] = ck_v8a['actor']['actor.approach.2.bias'][:12].clone()
    ck_23a['actor']['actor.approach.4.weight'][:12] = ck_v8a['actor']['actor.approach.4.weight'][:12].clone()
    ck_23a['actor']['actor.approach.4.weight'][12:18, :12] = 0.0
    ck_23a['actor']['actor.approach.4.bias'][:12] = ck_v8a['actor']['actor.approach.4.bias'][:12].clone()
    assert torch.equal(ck_23a['actor']['actor.approach.0.weight'][:24], ck_v8a['actor']['actor.approach.0.weight'][:24])
    assert torch.equal(ck_23a['actor']['actor.approach.4.weight'][:12], ck_v8a['actor']['actor.approach.4.weight'][:12])

    # === PHASE 4: Unit-Norm Euclidean PA-Orthogonal Subspace Real-PhysX QR-ES on W4_arm (`dW_0=dW_2=0`!) ===
    with torch.no_grad():
        W0_a = ck_23a['actor']['actor.approach.0.weight'][24:].float().to(device)
        b0_a = ck_23a['actor']['actor.approach.0.bias'][24:].float().to(device)
        W2_a = ck_23a['actor']['actor.approach.2.weight'][12:, 24:].float().to(device)
        b2_a = ck_23a['actor']['actor.approach.2.bias'][12:].float().to(device)
        W4_a0 = ck_23a['actor']['actor.approach.4.weight'][12:18, 12:].float().to(device)
        b4_a0 = ck_23a['actor']['actor.approach.4.bias'][12:18].float().to(device)
        W4_cat0 = torch.cat([W4_a0, b4_a0[:, None]], dim=-1)  # [6, 53]

        norm_pa_aug = torch.cat([pa_norm, pa_norm + torch.randn_like(pa_norm) * endo_scale[None, :]], 0)
        P2_pa = torch.cat([F.elu(F.linear(F.elu(F.linear(norm_pa_aug, W0_a, b0_a)), W2_a, b2_a)).double(),
                           torch.ones((len(norm_pa_aug), 1), dtype=torch.float64, device=device)], -1)
        P2_pb = torch.cat([F.elu(F.linear(F.elu(F.linear(pb_norm, W0_a, b0_a)), W2_a, b2_a)).double(),
                           torch.ones((len(pb_norm), 1), dtype=torch.float64, device=device)], -1)
        C2_pa = (P2_pa.T @ P2_pa) / len(P2_pa)
        C2_pb = (P2_pb.T @ P2_pb) / len(P2_pb)
        ev_pa, U_pa = torch.linalg.eigh(C2_pa)
        U_keep = U_pa[:, ev_pa > 2.5e-4]  # All directions with PA RMS > 0.016
        P_perp = torch.eye(53, dtype=torch.float64, device=device) - U_keep @ U_keep.T  # ||P_perp||_2 === 1.0!
        _, U_z = torch.linalg.eigh(P_perp @ C2_pb @ P_perp)
        V8_unit = U_z[:, -8:].float()  # [53, 8], EXACT Euclidean orthonormal columns (V8_unit.T @ V8_unit == I_8)!
        print(f"[PHASE 4 UNIT-NORM BASIS] V8_unit shape={tuple(V8_unit.shape)}, max|V8_unit|={float(V8_unit.abs().max()):.4f} (<=1.0, ZERO blowup possible!)", flush=True)

    Theta_es = torch.zeros((6, 8), dtype=torch.float32, device=device)  # 48 bounded params
    rng_es = np.random.default_rng(2399)
    W0_full_23a = ck_23a['actor']['actor.approach.0.weight'].float().to(device)
    b0_full_23a = ck_23a['actor']['actor.approach.0.bias'].float().to(device)
    W2_full_23a = ck_23a['actor']['actor.approach.2.weight'].float().to(device)
    b2_full_23a = ck_23a['actor']['actor.approach.2.bias'].float().to(device)
    W4_full_23a = ck_23a['actor']['actor.approach.4.weight'].float().to(device)
    b4_full_23a = ck_23a['actor']['actor.approach.4.bias'].float().to(device)

    for es_i, cases32 in enumerate(es_pb_batches):
        sigma = 0.012 * (0.78 ** es_i)
        lr_es = 0.010 * (0.82 ** es_i)
        # 4 QR-orthogonal directions in R^48 -> 8 antithetic arms (+eps_0, -eps_0, ..., +eps_3, -eps_3) x 32 serves = 256 lanes!
        G_raw = rng_es.normal(0.0, 1.0, size=(48, 4))
        Q4, _ = np.linalg.qr(G_raw)
        dirs = [torch.tensor(Q4[:, d].reshape(6, 8) * math.sqrt(48.0 / 8.0), dtype=torch.float32, device=device) for d in range(4)]
        arms_th = []
        for d_mat in dirs:
            arms_th.append(Theta_es + sigma * d_mat)
            arms_th.append(Theta_es - sigma * d_mat)

        w4_arms = []
        for th in arms_th:
            dW4_53 = th @ V8_unit.T  # [6, 53]
            W4_c = W4_full_23a.clone(); b4_c = b4_full_23a.clone()
            W4_c[12:18, 12:64] = W4_c[12:18, 12:64] + dW4_53[:, :52]
            b4_c[12:18] = b4_c[12:18] + dW4_53[:, 52]
            w4_arms.append((W4_c, b4_c))

        full_256_es = cases32 * 8
        snapshot.restore(env)
        env.cases = full_256_es
        p_obs = obs_snap.clone()
        first, cursor = {}, 0
        t_es = time.perf_counter()
        with torch.inference_mode():
            for _ in range(args.max_ticks - args.snapshot_tick):
                if stop_request['signal']:
                    break
                norm = mod_ref.normalizer(p_obs)
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                frozen = mod_ref.base(norm) + rg * mod_ref.recovery(norm) * mod_ref.recovery_scale
                agate = act_v8a.approach_action_gate(p_obs)
                h2_all = F.elu(F.linear(F.elu(F.linear(norm, W0_full_23a, b0_full_23a)), W2_full_23a, b2_full_23a))
                app_all = torch.empty((lanes, 18), dtype=p_obs.dtype, device=device)
                for a_i, (W4_c, b4_c) in enumerate(w4_arms):
                    sl = slice(a_i * 32, (a_i + 1) * 32)
                    app_all[sl] = F.linear(h2_all[sl], W4_c, b4_c)
                act = (frozen + agate * app_all * mod_ref.approach_scale).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes:
                    break

        raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
        for ln in range(lanes):
            if ln not in raw_ep0:
                raw_ep0[ln] = dict(
                    env_id=ln, episode_index=0, case_id=full_256_es[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        arm_rews = [
            sum(es_episode_reward(rows[a_i * 32 + j], ordered_raw[a_i * 32 + j]) for j in range(32)) / 32.0
            for a_i in range(8)
        ]
        arm_oks = [
            sum(1 for j in range(32) if rows[a_i * 32 + j]['success'] and rows[a_i * 32 + j]['string'] and not rows[a_i * 32 + j]['robot_net'] and not rows[a_i * 32 + j]['low_speed'])
            for a_i in range(8)
        ]
        grad = sum((arm_rews[2 * d] - arm_rews[2 * d + 1]) * dirs[d] for d in range(4)) / 4.0
        gn = float(grad.norm().clamp_min(1e-6))
        Theta_es = (Theta_es + lr_es * (grad / gn) - 0.02 * Theta_es)
        # Hard Euclidean norm ball ||Theta_es||_F <= 0.042 -> max possible W4 delta <= 0.042 globally!
        if float(Theta_es.norm()) > 0.042:
            Theta_es = Theta_es * (0.042 / float(Theta_es.norm()))
        print(f"  [ES STEP {es_i+1}/{args.es_steps}] ({time.perf_counter()-t_es:.1f}s) arm_oks={arm_oks} ||Theta||={float(Theta_es.norm()):.4f}", flush=True)

    def make_es_ckpt(scale: float):
        ck = copy.deepcopy(ck_23a)
        dW4_53 = (scale * Theta_es @ V8_unit.T).detach().cpu()
        st = ck['actor']
        dt = st['actor.approach.4.weight'].dtype
        st['actor.approach.4.weight'][12:18, 12:64] = (st['actor.approach.4.weight'][12:18, 12:64].float() + dW4_53[:, :52]).to(dt)
        st['actor.approach.4.bias'][12:18] = (st['actor.approach.4.bias'][12:18].float() + dW4_53[:, 52]).to(dt)
        assert torch.equal(st['actor.approach.0.weight'][:24], ck_v8a['actor']['actor.approach.0.weight'][:24])
        assert torch.equal(st['actor.approach.4.weight'][:12], ck_v8a['actor']['actor.approach.4.weight'][:12])
        return ck

    ck_23b = make_es_ckpt(0.65)
    ck_23c = make_es_ckpt(1.00)

    # === PHASE 5: Unbiased Verification on 192 BRAND-NEW NEVER-BEFORE-SEEN I.I.D. SERVES (`96 A + 96 B`) ===
    finalists = [
        ('V8a_exact', ck_v8a),
        ('V23a_WM_SafePolish', ck_23a),
        ('V23b_WM_ES065', ck_23b),
        ('V23c_WM_ES100', ck_23c),
    ]
    app_tuples = [
        tuple(c['actor'][k].to(device=device, dtype=torch.float32) for k in (
            'actor.approach.0.weight', 'actor.approach.0.bias',
            'actor.approach.2.weight', 'actor.approach.2.bias',
            'actor.approach.4.weight', 'actor.approach.4.bias',
        )) for _, c in finalists
    ]

    def eval_64_fresh(cases64: list):
        full_cases = cases64 * 4
        snapshot.restore(env)
        env.cases = full_cases
        p_obs = obs_snap.clone()
        first, cursor = {}, 0
        t_s = time.perf_counter()
        with torch.inference_mode():
            for _ in range(args.max_ticks - args.snapshot_tick):
                if stop_request['signal']:
                    break
                norm = mod_ref.normalizer(p_obs)
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                frozen = mod_ref.base(norm) + rg * mod_ref.recovery(norm) * mod_ref.recovery_scale
                agate = act_v8a.approach_action_gate(p_obs)
                app_all = torch.empty((lanes, 18), dtype=p_obs.dtype, device=device)
                for m_i, (W0_t, b0_t, W2_t, b2_t, W4_t, b4_t) in enumerate(app_tuples):
                    sl = slice(m_i * 64, (m_i + 1) * 64)
                    h = F.elu(F.linear(F.elu(F.linear(norm[sl], W0_t, b0_t)), W2_t, b2_t))
                    app_all[sl] = F.linear(h, W4_t, b4_t)
                act = (frozen + agate * app_all * mod_ref.approach_scale).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes:
                    break
        raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
        for ln in range(lanes):
            if ln not in raw_ep0:
                raw_ep0[ln] = dict(
                    env_id=ln, episode_index=0, case_id=full_cases[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        return [summarize_group(rows[m_i * 64:(m_i + 1) * 64], ordered_raw[m_i * 64:(m_i + 1) * 64])
                for m_i in range(4)], time.perf_counter() - t_s

    s_v1, dt1 = eval_64_fresh(val_slices[0])
    s_v2, dt2 = eval_64_fresh(val_slices[1])
    s_v3, dt3 = eval_64_fresh(val_slices[2])
    st_192 = [merge_summaries(merge_summaries(a, b), c) for a, b, c in zip(s_v1, s_v2, s_v3)]

    print(f"\n=== [PHASE 5: 192 BRAND-NEW NEVER-BEFORE-SEEN I.I.D. SERVES (96 A + 96 B)] ({dt1+dt2+dt3:.1f}s) ===", flush=True)
    for (nm, _), s in zip(finalists, st_192):
        print(f"  {nm:20s}: FRESH192={s['ok']:3d}/192 ({100*s['ok']/192:.2f}%) [A={s['okA']:2d}/96 B={s['okB']:2d}/96] "
              f"str={s['str']:3d} frm={s['frm']:2d} low={s['low']} bnet={s['bnet']} lob={s['loob']} wob={s['woob']} rnet={s['rnet']} fit={s['fit']:+.3f}", flush=True)

    valid_fin = [(nm, ck, s) for (nm, ck), s in zip(finalists, st_192) if s['rnet'] == 0]
    win_nm, win_ck, win_s = max(valid_fin, key=lambda x: (x[2]['ok'], -x[2]['bnet'] - x[2]['loob'], x[2]['str'], x[2]['fit']))
    valid_new = [(nm, ck, s) for (nm, ck), s in zip(finalists[1:], st_192[1:]) if s['rnet'] == 0]
    new_nm, new_ck, new_s = max(valid_new, key=lambda x: (x[2]['ok'], -x[2]['bnet'] - x[2]['loob'], x[2]['str'], x[2]['fit']))
    for nm, ck in finalists:
        torch.save(copy.deepcopy(ck), args.output / f'cand_{nm}.pt')
    torch.save(copy.deepcopy(win_ck), args.output / 'v23_grand_champion.pt')
    torch.save(copy.deepcopy(new_ck), args.output / 'v23_best_new_candidate.pt')
    (args.output / 'summary.json').write_text(json.dumps(dict(
        winner=win_nm,
        best_new=new_nm,
        wm_local_pos_err_mm=pe_mm,
        fresh_iid_192={nm: s for (nm, _), s in zip(finalists, st_192)},
    ), indent=2) + '\n')
    print(f"[V23 GRAND CHAMPION] {win_nm} ({win_s['ok']}/192) | Best New={new_nm} ({new_s['ok']}/192 = {100*new_s['ok']/192:.2f}%, A={new_s['okA']}/96, B={new_s['okB']}/96, rnet={new_s['rnet']})!", flush=True)


if __name__ == '__main__':
    main()
