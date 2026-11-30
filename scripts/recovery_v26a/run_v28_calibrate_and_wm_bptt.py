#!/usr/bin/env python3
"""V28 SuperMimic Approach-WM Re-Anchor on V26a + Differentiable 3-Member Strict-Speed & Court-Center BPTT.

Targets the #1 and #2 forensic `complete5` bottlenecks diagnosed on INDEP384 & FIXED128:
  1. 14.1% `speed < 5.0 m/s` strict misses (9/13 on Panel A in FIXED128 — previously trapped by FB lock!)
  2. 2.9–3.1% `long_oob (lx > 4.0 m)` and 8.3–10.2% `frame_hit`!

Pipeline (~25 min on RTX 5080):
  Phase 1: Capture 256 true i.i.d. disjoint `V26a` nominal + tight `0.024`-radius perturbation trajectories (128 PA + 128 PB).
  Phase 2: Calibrate 3-member `ZeroAnchoredFullBodyDelta` Approach WM directly around `V26a` (0.00 mm @ da=0!).
  Phase 3: Run 3-level Differentiable 3-Member Approach-WM BPTT from BIT-EXACT `ppo_run02_best.pt`
           (bit-freezing `actor.base.*`, `actor.normalizer.*`, `actor.recovery.*`, AND `actor.approach` legs -> `rnet == 0`!):
             - `V28a_StrictWM_Tight`  (pre_da <= 0.018, <1.5 mm 3D position lock, pure strict-speed + backline + net)
             - `V28b_StrictWM_Strong` (pre_da <= 0.028, <1.8 mm 3D position lock, aggressive strict-speed + backline + net)
             - `V28c_StrictWM_Sweet`  (pre_da <= 0.026, strict-speed + backline + net + bounded top-tip `loc_z` centering)
  Phase 4: Fast real 1600 Hz GPU-PhysX verification of ALL 4 `[Base, V28a, V28b, V28c]` on isolated `VAL256_REC`
           reporting exact `qstr`, `frm`, `ball_rel`, `ball_str (spd >= 5.0 & vz < 0)`, `low<5.0`, `loob`, `bnet`, `rnet == 0`!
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

APP_ROOT = Path('/home/autodrive/supermimic_e1_v2_approach_scale')
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(APP_ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-ckpt', type=Path, required=True, help='ppo_run02_best.pt (V26a Approach + ppo02 Recovery)')
    p.add_argument('--surrogate', type=Path, required=True, help='body_delta_ens3_v2.pt')
    p.add_argument('--val-spec', type=Path, required=True, help='Isolated VAL256_REC spec json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--max-ticks', type=int, default=500)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    fault_fd = os.open(args.output / 'native_fault.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    faulthandler.enable(file=fault_fd, all_threads=True)
    stop_request = {'signal': None}
    app = AppLauncher(args, fast_shutdown=False).app
    _ = app
    faulthandler.enable(file=fault_fd, all_threads=True)
    signal.signal(signal.SIGINT, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))
    signal.signal(signal.SIGTERM, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))

    try:
        _run(args, stop_request)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    else:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _run(args, stop_request):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from freeze_full_racket_protocol_v4 import incoming_cases
    from distill_native_approach import compute_delta_schedule
    from run_v21_surgical_pitch_reach_climb import summarize_group
    from train_bptt_anchored import (
        ASSET_SHA, SL_START, SL_END, SL_LEN,
        ZeroAnchoredFullBodyDelta, compute_free_ball_traj, fk_from_flat49,
        build_frame69_from_s49, rollout_bptt_batch, summarize_sim,
    )
    from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map
    from train_optimal_v8_tubefortress_025 import load_wide_tube_stage2_pool, make_endo_exog_noise_scales
    from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident
    from train_smooth_ppo_v2_256 import reserved_case_ids

    from quadsmash.physics.full_racket_v4 import load_racket, string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract,
    )
    from quadsmash.rl.supermimic_terminal_scoring import (
        score_terminal_episode, approach_ball_scoring_protocol, relaxed_scoring_protocol,
    )
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, policy_forward, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.rl.supermimic_physical_dataset_v1 import STATE_FIELDS, encode_physical, decode_physical
    from quadsmash.rl.supermimic_physical_observation_v1 import capture_native_inputs
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class V28Env(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
    base_dir = p27.parent

    # === 1. Strict Zero-Leakage Panel Construction ===
    forb = set(reserved_case_ids(exec_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    val256_cases = json.loads(args.val_spec.read_text())['cases']
    assert len(val256_cases) == 256
    forb.update(c['case_id'] for c in val256_cases)
    for seed_x, tag_x in ((965001, 'A'), (965002, 'B')):
        forb.update(c['case_id'] for c in incoming_cases(160, seed_x, tag_x)[:128])

    # 256 true i.i.d. training serves (128 PA + 128 PB) strictly disjoint from VAL256_REC, FIXED128, INDEPENDENT512
    wm_a128 = [c for c in incoming_cases(240, 945001, 'A') if c['case_id'] not in forb][:128]
    wm_b128 = [c for c in incoming_cases(240, 945002, 'B') if c['case_id'] not in forb][:128]
    wm_train256 = wm_a128 + wm_b128
    assert len(wm_train256) == 256 and all(c['case_id'] not in forb for c in wm_train256)
    print(f'[V28 Panels] 256 disjoint WM training serves (128 PA + 128 PB) + isolated VAL256_REC. Forbidden={len(forb)}', flush=True)

    # === 2. Load Initial Checkpoint (`ppo_run02_best.pt`) & Fast Approach-Ball Resident Environment ===
    ck_init = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
    source_path = Path(ck_init['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    check_contract = dict(contract)
    stored_tc = ck_init.get('metadata', {}).get('task_contract', {})
    if 'approach_ball_scoring' in stored_tc:
        check_contract['approach_ball_scoring'] = approach_ball_scoring_protocol()
    if 'relaxed_scoring' in stored_tc:
        check_contract['relaxed_scoring'] = relaxed_scoring_protocol()
    require_resume_contract(ck_init, check_contract)

    scoring_protocol = dict(protocol, _root=str(exec_root))
    ab_contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    scoring_protocol['approach_ball_scoring'] = ab_contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    lanes = 256
    cfg = make_task_cfg(lanes, ab_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, ab_contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = V28Env(
        cfg, cases=wm_train256, reset_noise=noise,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=ab_contract['contact_flight_recovery'],
        relaxed_protocol=None,
        approach_ball_protocol=ab_contract['approach_ball_scoring'],
        relaxed_survival_diagnostic=False,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    def ld_act(ck):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck['actor'], strict=True)
        a.configure_approach_gate(0.25)
        a.eval()
        return a

    act_init = ld_act(ck_init)
    rec_mode = resolve_contract(ck_init)[0]['recovery_gate']
    mod_ref = act_init.actor

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def signed_string_margin_and_locz(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
            return None, None
        point = torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
        center = torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        quat = torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device)
        local = inverse_rotate(quat, point - center)[0, 1:3]
        if not local.isfinite().all():
            return None, None
        return float((local @ inward.T - poly_offsets).min()), float(local[1])

    def signed_string_margin(motion):
        return signed_string_margin_and_locz(motion)[0]

    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(act_init, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(act_init.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V28 Snapshot] Captured tick {args.snapshot_tick} in {time.perf_counter()-t0:.1f}s!', flush=True)

    CAP_START, CAP_END = 200, 300

    def rollout_capture(actor_eval, cases256: list, delta_arm_sched: torch.Tensor | None = None, record_tape: bool = True):
        snapshot.restore(env)
        env.cases = cases256
        p_obs = obs_snap.clone()
        first, cursor, frames = {}, 0, []
        m_eval = actor_eval.actor
        t_s = time.perf_counter()
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                norm = m_eval.normalizer(p_obs)
                agate = actor_eval.approach_action_gate(p_obs)
                act = (m_eval.base(norm) + rg * m_eval.recovery(norm) * m_eval.recovery_scale
                       + agate * m_eval.approach(norm) * m_eval.approach_scale).clamp(-1.0, 1.0)
                if delta_arm_sched is not None and CAP_START <= tick < CAP_END:
                    act = act.clone()
                    act[:, 12:18] = (act[:, 12:18] + agate[:, 12:18] * delta_arm_sched[tick - CAP_START]).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)

                fr = None
                if record_tape and CAP_START <= tick < CAP_END:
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
                if len(first) >= lanes and (not record_tape or tick >= CAP_END):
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
        tape = {k: torch.stack([f[k] for f in frames], dim=0) for k in frames[0]} if frames else None
        return rows, ordered_raw, tape, time.perf_counter() - t_s

    def summarize_ball_strict(rows, raws):
        s = summarize_group(rows, raws)
        b_str, low5, pa_str, pb_str = 0, 0, 0, 0
        lzs = []
        for i, (r, raw) in enumerate(zip(rows, raws)):
            _, lz = signed_string_margin_and_locz(raw.get('first_approach_contact_motion'))
            if lz is not None:
                lzs.append(lz)
            ok_rel = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
            v = raw.get('outgoing_velocity_mps') or [float('nan')] * 3
            spd = math.hypot(*v) if all(map(math.isfinite, v)) else 0.0
            vz = v[2] if math.isfinite(v[2]) else 1.0
            if ok_rel:
                if spd >= 5.0 and vz < 0.0:
                    b_str += 1
                    if i < 128:
                        pa_str += 1
                    else:
                        pb_str += 1
                else:
                    low5 += 1
        s.update(
            b_str=b_str, low5=low5, pa_str=pa_str, pb_str=pb_str,
            med_lz_mm=round(float(np.median(lzs) * 1000.0), 1) if lzs else 0.0,
        )
        return s

    # === PHASE 1 & 2: Re-Anchor & Calibrate 3-Member Approach WM Directly Around V26a ===
    cache_pt = args.output / 'v26a_wm_cache.pt'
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
            wm.load_state_dict(st_w, strict=True)
            wm.eval()
            for p_w in wm.parameters():
                p_w.requires_grad_(False)
            ens_models.append(wm)
        print(f"[PHASE 1+2 RELOADED] V26a i.i.d. b_rel={s_nom['ok']}/256 b_str={s_nom['b_str']}/256 (low<5={s_nom['low5']}), pe_mm={pe_mm:.2f}mm!", flush=True)
    else:
        nom_rows, nom_raws, nom_tape, dt_a = rollout_capture(act_init, wm_train256, None, record_tape=True)
        s_nom = summarize_ball_strict(nom_rows, nom_raws)
        print(f"[PHASE 1A V26a I.I.D. 256] ({dt_a:.1f}s) b_rel={s_nom['ok']}/256 [A={s_nom['okA']}/128 B={s_nom['okB']}/128] "
              f"b_str={s_nom['b_str']}/256 [A={s_nom['pa_str']} B={s_nom['pb_str']}] low<5={s_nom['low5']} "
              f"str={s_nom['str']} frm={s_nom['frm']} lob={s_nom['loob']} bnet={s_nom['bnet']} rnet={s_nom['rnet']} lz={s_nom['med_lz_mm']:+.1f}mm", flush=True)

        rng_p = np.random.default_rng(2801)
        d_sched_list = []
        for i in range(256):
            hc = nom_tape['had_contact'][:, i].numpy()
            pk = float(CAP_START + int(hc.nonzero()[0][0])) if hc.any() else 274.0
            off = np.zeros(18); rmp = np.zeros(18)
            off[12:18] = rng_p.normal(0.0, 0.024, size=6)
            rmp[12:18] = rng_p.normal(0.0, 0.020, size=6)
            d_sched_list.append(compute_delta_schedule(100, CAP_START, off, rmp, pk, 46.0)[:, 12:18])
        delta_sched_gpu = torch.stack(d_sched_list, dim=1).float().to(device)
        _, _, prb_tape, dt_b = rollout_capture(act_init, wm_train256, delta_sched_gpu, record_tape=True)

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
            wm_anc = [p_w.detach().clone() for p_w in wm.parameters()]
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
                prox_w = sum((p_w - pa).square().mean() for p_w, pa in zip(wm.parameters(), wm_anc)) / len(wm_anc)
                loss_w = l_st / (SL_LEN - 1) + 340.0 * pos_l + 40.0 * nrm_l + 2.5 * vel_l + 0.6 * prox_w
                opt_w.zero_grad(set_to_none=True); loss_w.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.5); opt_w.step()
            wm.eval()
            for p_w in wm.parameters():
                p_w.requires_grad_(False)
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
            print(f"[PHASE 2 V26a WM CALIBRATED] ({time.perf_counter()-t_wm:.1f}s) Held-out 3D racket err = {pe_mm:.2f} mm (on {sh_mm:.1f} mm shift; 0.00 mm @ da=0)!", flush=True)
        torch.save(dict(nom_rows=nom_rows, nom_raws=nom_raws, nom_tape=nom_tape, s_nom=s_nom, pe_mm=pe_mm, ens_states=ens_states), cache_pt)

    # === PHASE 3: Differentiable 3-Member Approach-WM BPTT for Strict Speed (>=5.25 m/s) + Court Safety ===
    bp_free, bv_free = compute_free_ball_traj(nom_tape['state'], start_idx=25, end_idx=SL_END)
    T_s = nom_tape['state'][SL_START:SL_END].float()
    wm_items = dict(ctx=[], a_nom=[], obs_nom=[], s0=[], bp=[], bv=[], feet=[], pres=[],
                    is_panel_a=[], clean_strict=[], c0_rel=[])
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
        v_r = raw.get('outgoing_velocity_mps') or [0.0, 0.0, 0.0]
        spd_r = math.hypot(*v_r) if all(map(math.isfinite, v_r)) else 0.0
        # STRICT clean_win: ONLY lock trajectories that ALREADY beat 5.20 m/s AND land safely inside [2.35, 3.60]!
        is_clean_str = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed']
                            and 2.35 <= lx_r <= 3.60 and abs(ly_r) <= 0.72 and sm_r >= 0.014 and spd_r >= 5.20)
        wm_items['ctx'].append(ctx_i); wm_items['a_nom'].append(a_i); wm_items['obs_nom'].append(obs_i)
        wm_items['s0'].append(s0_i); wm_items['bp'].append(bp_free[:, i]); wm_items['bv'].append(bv_free[:, i])
        wm_items['feet'].append(feet_i); wm_items['pres'].append(pres_i)
        wm_items['is_panel_a'].append(1.0 if r['case_id'].startswith('A-') else 0.0)
        wm_items['clean_strict'].append(1.0 if is_clean_str else 0.0)
        wm_items['c0_rel'].append(c0)

    wm_data = {k: torch.stack(v, 0).to(device) if torch.is_tensor(v[0]) else torch.tensor(v, device=device)
               for k, v in wm_items.items()}
    with torch.no_grad():
        nr_z = torch.zeros(256, dtype=torch.bool, device=device)
        wm_data['a_nom'] = torch.stack([
            act_init.forward_with_recovery_gate(wm_data['obs_nom'][:, t], nr_z, sample=False)[0].clamp(-1.0, 1.0)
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
        bo0 = rollout_bptt_batch(act_init, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
        wm_data['tp_base_hit'] = bo0['tp_hit'].detach().clone()
        wm_data['base_qstr'] = (bo0['sm_exact'] >= 0.005).detach().clone()
        wm_data['base_near_rim'] = ((bo0['sm_exact'] >= -0.022) & (bo0['sm_exact'] < 0.008)).detach().clone()

    def sim_strict_summary(bo):
        s = summarize_sim(bo, wm_data['is_panel_a'])
        qstr = bo['sm_exact'] >= 0.005
        ok_str = qstr & (bo['lx'] >= 2.0) & (bo['lx'] <= 4.0) & (bo['ly'].abs() <= 1.0) & (bo['spd'] >= 5.0) & (bo['nm'] >= 0.0)
        low5 = qstr & (bo['spd'] < 5.0)
        pa = wm_data['is_panel_a'] > 0.5
        s['tot_str'] = int(ok_str.sum())
        s['a_str'] = int(ok_str[pa].sum())
        s['b_str'] = int(ok_str[~pa].sum())
        s['low5'] = int(low5.sum())
        s['med_lz_mm'] = round(float(bo['loc_z'][qstr].median().item() * 1000.0), 1) if qstr.any() else 0.0
        return s

    s0_sim = sim_strict_summary(bo0)
    print(f"[WM STEP-0 V26a] Sim b_rel={s0_sim['tot']}/256 b_str={s0_sim['tot_str']}/256 [A={s0_sim['a_str']} B={s0_sim['b_str']}] "
          f"qstr={s0_sim['qstr']} loob={s0_sim['loob']} low<4.5={s0_sim['low']} low<5.0={s0_sim['low5']} bnet={s0_sim['bnet']} lz={s0_sim['med_lz_mm']:+.1f}mm", flush=True)

    # Wide-tube OOD global anchor anchored to V26a itself (NO rigid FB Panel-A speed cap!)
    spec_map = extend_spec_map_for_resident(build_clean_spec_map(base_dir))
    eps_tube = load_wide_tube_stage2_pool(base_dir, forb, spec_map)
    endo_scale = make_endo_exog_noise_scales(device)
    with torch.no_grad():
        pa_obs = torch.cat([e['obs'] for e in eps_tube if e['is_a']], 0).to(device)
        pa_norm = act_init.actor.normalizer(pa_obs)
        pa_ag = act_init.approach_action_gate(pa_obs)[:, 12:18]
        m_pa = pa_ag.amax(-1) > 0.04
        pa_norm, pa_ag = pa_norm[m_pa], pa_ag[m_pa]

        pb_obs = torch.cat([e['obs'] for e in eps_tube if (not e['is_a']) and e['alpha'] >= 0.40], 0).to(device)
        pb_norm = act_init.actor.normalizer(pb_obs)
        pb_ag = act_init.approach_action_gate(pb_obs)[:, 12:18]
        m_pb = pb_ag.amax(-1) > 0.04
        pb_norm, pb_ag = pb_norm[m_pb], pb_ag[m_pb]

    st0 = ck_init['actor']
    W0_l = st0['actor.approach.0.weight'][:24].float().to(device).detach()
    b0_l = st0['actor.approach.0.bias'][:24].float().to(device).detach()
    W2_l = st0['actor.approach.2.weight'][:12, :24].float().to(device).detach()
    b2_l = st0['actor.approach.2.bias'][:12].float().to(device).detach()
    W4_l = st0['actor.approach.4.weight'][:12, :12].float().to(device).detach()
    b4_l = st0['actor.approach.4.bias'][:12].float().to(device).detach()

    def run_wm_bptt_variant(tag: str, *, pos_lock_w: float, max_pre_da: float, anchor_w: float,
                            sweet_w: float, rim_w: float, lr: float, steps: int):
        t_v = time.perf_counter()
        cand = ld_act(ck_init)
        for n, p_w in cand.named_parameters():
            p_w.requires_grad_(n.startswith('actor.approach.'))
        pmap = dict(cand.named_parameters())
        anc_map = {k: p_w.detach().clone() for k, p_w in pmap.items() if p_w.requires_grad}
        opt = torch.optim.Adam([p_w for p_w in pmap.values() if p_w.requires_grad], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

        best_sc = (s0_sim['tot'] + s0_sim['tot_str'], s0_sim['tot'], s0_sim['tot_str'], -s0_sim['loob'] - s0_sim['bnet'], 0.0)
        best_sd = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}

        for step in range(1, steps + 1):
            cand.train()
            opt.zero_grad(set_to_none=True)
            b_idx = torch.randint(0, 256, (128,), device=device)
            out = rollout_bptt_batch(cand, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, b_idx,
                                     use_all_ens=True, obs_noise=0.005)
            q_m = wm_data['base_qstr'][b_idx].float()
            clean_m = wm_data['clean_strict'][b_idx]
            need_pol = q_m * (1.0 - clean_m)

            # Ultra-tight 3D impact position lock + string safety margin
            l_pos = pos_lock_w * (out['tp_hit'] - wm_data['tp_base_hit'][b_idx]).square().sum(-1) * q_m
            l_str = 1400.0 * F.relu(0.018 - out['sm_smooth']).square() * q_m

            # Direct differentiable STRICT speed (>= 5.15 / 5.38 m/s) + court safety (lx <= 3.58, nm >= 0.14)!
            l_spd = (95.0 * F.relu(5.15 - out['spd']).square() + 32.0 * F.relu(5.38 - out['spd']).square()) * q_m
            l_flt = (55.0 * F.relu(out['lx'] - 3.58).square()
                     + 24.0 * F.relu(2.40 - out['lx']).square()
                     + 24.0 * F.relu(out['ly'].abs() - 0.68).square()
                     + 360.0 * F.relu(0.14 - out['nm']).square()) * (0.35 * q_m + 0.65 * need_pol)

            # Optional bounded top-tip sweet-spot centering & near-rim recovery
            l_sw = torch.zeros_like(q_m)
            if sweet_w > 0.0:
                l_sw = l_sw + sweet_w * F.relu(out['loc_z'] - 0.022).square() * q_m
            if rim_w > 0.0:
                nr_m = wm_data['base_near_rim'][b_idx].float()
                l_sw = l_sw + rim_w * F.relu(0.016 - out['sm_smooth']).square() * nr_m

            pm_t = wm_data['pre_mask'][b_idx]
            da_sq = (out['da_arm'].square().mean(-1) * pm_t).sum(1) / pm_t.sum(1).clamp_min(1.0)
            l_trust = 50.0 * (da_sq * clean_m).mean() + 24.0 * da_sq.mean() + 130.0 * out['ens_var']
            loss_wm = ((l_pos + l_str + l_spd + l_flt + l_sw).clamp(max=18.0)).mean() + l_trust

            # Symmetric OOD tube anchor to V26a (NOT FB! Allows PA speedups while preventing OOD blowup!)
            ipa = torch.randint(0, len(pa_norm), (1024,), device=device)
            x_pa = pa_norm[ipa] + torch.randn_like(pa_norm[ipa]) * 0.60 * endo_scale[None, :]
            with torch.no_grad():
                ba_pa = act_init.actor.base(x_pa)[:, 12:18]
                tgt_pa = (ba_pa + pa_ag[ipa] * act_init.actor.approach(x_pa)[:, 12:18]).clamp(-1, 1)
            pr_pa = (ba_pa + pa_ag[ipa] * cand.actor.approach(x_pa)[:, 12:18]).clamp(-1, 1)
            loss_pa = (pr_pa - tgt_pa).square().mean()

            ipb = torch.randint(0, len(pb_norm), (1024,), device=device)
            x_pb = pb_norm[ipb] + torch.randn_like(pb_norm[ipb]) * 0.60 * endo_scale[None, :]
            with torch.no_grad():
                ba_pb = act_init.actor.base(x_pb)[:, 12:18]
                tgt_pb = (ba_pb + pb_ag[ipb] * act_init.actor.approach(x_pb)[:, 12:18]).clamp(-1, 1)
            pr_pb = (ba_pb + pb_ag[ipb] * cand.actor.approach(x_pb)[:, 12:18]).clamp(-1, 1)
            loss_pb = (pr_pb - tgt_pb).square().mean()

            l_prox = 4e-4 * sum((p_w - anc_map[k]).square().mean() for k, p_w in pmap.items() if p_w.requires_grad)
            loss = 0.22 * loss_wm + anchor_w * (loss_pa + loss_pb) + l_prox
            loss.backward()

            with torch.no_grad():
                pmap['actor.approach.0.weight'].grad[:24].zero_(); pmap['actor.approach.0.bias'].grad[:24].zero_()
                pmap['actor.approach.2.weight'].grad[:12, :].zero_(); pmap['actor.approach.2.weight'].grad[:, :24].zero_()
                pmap['actor.approach.2.bias'].grad[:12].zero_(); pmap['actor.approach.4.weight'].grad[:12, :].zero_()
                pmap['actor.approach.4.weight'].grad[12:18, :12].zero_(); pmap['actor.approach.4.bias'].grad[:12].zero_()
            torch.nn.utils.clip_grad_norm_([p_w for p_w in pmap.values() if p_w.requires_grad], 0.8)
            opt.step(); sched.step()

            with torch.no_grad():
                pmap['actor.approach.0.weight'][:24].copy_(W0_l); pmap['actor.approach.0.bias'][:24].copy_(b0_l)
                pmap['actor.approach.2.weight'][:12, :24].copy_(W2_l); pmap['actor.approach.2.weight'][:12, 24:].zero_()
                pmap['actor.approach.2.weight'][12:, :24].zero_(); pmap['actor.approach.2.bias'][:12].copy_(b2_l)
                pmap['actor.approach.4.weight'][:12, :12].copy_(W4_l); pmap['actor.approach.4.weight'][:12, 12:].zero_()
                pmap['actor.approach.4.weight'][12:18, :12].zero_(); pmap['actor.approach.4.bias'][:12].copy_(b4_l)
                if step % 15 == 0 or step == steps:
                    cand.eval()
                    bo_ck = rollout_bptt_batch(cand, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
                    sc = sim_strict_summary(bo_ck)
                    pre_da = float(((bo_ck['da_arm'].square().mean(-1) * wm_data['pre_mask']).sum() / wm_data['pre_mask'].sum().clamp_min(1.0)).sqrt())
                    q_drop = max(0, s0_sim['qstr'] - sc['qstr'])
                    b_rise = max(0, sc['bnet'] - s0_sim['bnet'])
                    if pre_da <= max_pre_da and q_drop <= 1 and b_rise <= 1:
                        key = (sc['tot'] + sc['tot_str'] - 3 * q_drop - 3 * b_rise, sc['tot'], sc['tot_str'], -sc['loob'] - sc['bnet'], -pre_da)
                        if key > best_sc:
                            best_sc = key
                            best_sd = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}

        cand.load_state_dict(best_sd, strict=True); cand.eval()
        with torch.no_grad():
            bo_f = rollout_bptt_batch(cand, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
            sf = sim_strict_summary(bo_f)
            pre_da_f = float(((bo_f['da_arm'].square().mean(-1) * wm_data['pre_mask']).sum() / wm_data['pre_mask'].sum().clamp_min(1.0)).sqrt())
            tp_mm = float((bo_f['tp_hit'] - wm_data['tp_base_hit']).norm(dim=-1).median().item() * 1000.0)
            print(f"[PHASE 3 {tag:18s}] ({time.perf_counter()-t_v:.1f}s) WM Sim: "
                  f"b_rel {s0_sim['tot']}->{sf['tot']} | b_str {s0_sim['tot_str']}->{sf['tot_str']} [A:{s0_sim['a_str']}->{sf['a_str']} B:{s0_sim['b_str']}->{sf['b_str']}] | "
                  f"qstr {s0_sim['qstr']}->{sf['qstr']} loob {s0_sim['loob']}->{sf['loob']} low<5 {s0_sim['low5']}->{sf['low5']} bnet {s0_sim['bnet']}->{sf['bnet']} "
                  f"tp={tp_mm:.2f}mm pre_da={pre_da_f:.4f}", flush=True)

        ck_out = copy.deepcopy(ck_init)
        dt_w = ck_out['actor']['actor.approach.0.weight'].dtype
        for k in ('actor.approach.0.weight', 'actor.approach.0.bias',
                  'actor.approach.2.weight', 'actor.approach.2.bias',
                  'actor.approach.4.weight', 'actor.approach.4.bias'):
            ck_out['actor'][k] = best_sd[k].to(dt_w)
        # Bit-level invariant enforcement on legs, base, normalizer, recovery!
        ck_out['actor']['actor.approach.0.weight'][:24] = ck_init['actor']['actor.approach.0.weight'][:24].clone()
        ck_out['actor']['actor.approach.0.bias'][:24] = ck_init['actor']['actor.approach.0.bias'][:24].clone()
        ck_out['actor']['actor.approach.2.weight'][:12] = ck_init['actor']['actor.approach.2.weight'][:12].clone()
        ck_out['actor']['actor.approach.2.weight'][:, :24] = ck_init['actor']['actor.approach.2.weight'][:, :24].clone()
        ck_out['actor']['actor.approach.2.bias'][:12] = ck_init['actor']['actor.approach.2.bias'][:12].clone()
        ck_out['actor']['actor.approach.4.weight'][:12] = ck_init['actor']['actor.approach.4.weight'][:12].clone()
        ck_out['actor']['actor.approach.4.weight'][12:18, :12] = 0.0
        ck_out['actor']['actor.approach.4.bias'][:12] = ck_init['actor']['actor.approach.4.bias'][:12].clone()
        ck_out['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        ck_out['metadata']['v28_approach_wm_bptt'] = dict(tag=tag, wm_sim=sf, tp_mm=tp_mm, pre_da=pre_da_f)
        for k in ck_out['actor']:
            if not k.startswith('actor.approach.'):
                assert torch.equal(ck_out['actor'][k], ck_init['actor'][k]), f'Unexpected change on {k}'
        assert torch.equal(ck_out['actor']['actor.approach.0.weight'][:24], ck_init['actor']['actor.approach.0.weight'][:24])
        assert torch.equal(ck_out['actor']['actor.approach.4.weight'][:12], ck_init['actor']['actor.approach.4.weight'][:12])
        torch.save(ck_out, args.output / f'cand_{tag}.pt')
        return ck_out, sf

    ck_28a, _ = run_wm_bptt_variant('V28a_StrictWM_Tight',  pos_lock_w=14000.0, max_pre_da=0.018, anchor_w=4.5, sweet_w=0.0,   rim_w=0.0,   lr=1.5e-4, steps=120)
    ck_28b, _ = run_wm_bptt_variant('V28b_StrictWM_Strong', pos_lock_w=9000.0,  max_pre_da=0.028, anchor_w=2.5, sweet_w=0.0,   rim_w=0.0,   lr=1.8e-4, steps=135)
    ck_28c, _ = run_wm_bptt_variant('V28c_StrictWM_Sweet',  pos_lock_w=10000.0, max_pre_da=0.026, anchor_w=3.0, sweet_w=120.0, rim_w=220.0, lr=1.6e-4, steps=135)

    # === PHASE 4: Fast Real 1600 Hz GPU-PhysX Screening on Isolated VAL256_REC ===
    finalists = [
        ('Base_V26a_ppo02', ck_init),
        ('V28a_StrictWM_Tight', ck_28a),
        ('V28b_StrictWM_Strong', ck_28b),
        ('V28c_StrictWM_Sweet', ck_28c),
    ]
    physx_val = {}
    print('\n=== PHASE 4: REAL 1600 Hz GPU-PHYSX VAL256_REC BALL-STRICT + BALL-REL SCREENING ===', flush=True)
    for tag, ck in finalists:
        act_e = ld_act(ck)
        rows_v, raws_v, _, dt_v = rollout_capture(act_e, val256_cases, None, record_tape=False)
        sv = summarize_ball_strict(rows_v, raws_v)
        sv['elapsed_s'] = round(dt_v, 1)
        physx_val[tag] = sv
        print(f"[PHYSX VAL256 {tag:20s}] ({dt_v:.1f}s) b_rel={sv['ok']:3d}/256 [A={sv['okA']:3d} B={sv['okB']:3d}] | "
              f"b_str={sv['b_str']:3d}/256 [A={sv['pa_str']:3d} B={sv['pb_str']:3d}] (low<5={sv['low5']:2d}) | "
              f"qstr={sv['str']:3d} frm={sv['frm']:2d} lob={sv['loob']:2d} bnet={sv['bnet']} rnet={sv['rnet']} lz={sv['med_lz_mm']:+.1f}mm", flush=True)

    valid_fin = [(tag, ck, physx_val[tag]) for tag, ck in finalists if physx_val[tag]['rnet'] == 0]
    win_tag, win_ck, win_s = max(valid_fin, key=lambda x: (x[2]['ok'] + x[2]['b_str'], x[2]['b_str'], x[2]['ok'], -x[2]['loob'] - x[2]['bnet']))
    torch.save(win_ck, args.output / 'v28_approach_wm_champion.pt')
    write_json(args.output / 'summary.json', dict(winner=win_tag, physx_val256=physx_val, wm_step0=s0_sim, pe_mm=pe_mm))
    print(f"\n[V28 WINNER] {win_tag}: b_rel={win_s['ok']}/256, b_str={win_s['b_str']}/256 (low<5={win_s['low5']}), qstr={win_s['str']}, rnet={win_s['rnet']}", flush=True)


if __name__ == '__main__':
    main()
