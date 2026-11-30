#!/usr/bin/env python3
"""V17 Resident Calibration + 128-Serve Stratified Unseen Tournament (64 i.i.d. + 64 Hard Tail).

Schedule (~52 min total in ONE resident Isaac Sim scene):
  - Pass 1 (64 disjoint training serves): Calibrates `V8a + m * dW_pitch` (`m in {0.00, 0.40, 0.75, 1.10}`).
  - Pass 2 (64 disjoint training serves): Evaluates `[DAMP070_PA + 0.55*Pitch, V16a + 0.55*Pitch,
    V17_Consensus, V17_Consensus + 0.50*Pitch]` and selects Top-2 diverse contenders.
  - Passes 3 & 4 (128 completely unseen serves = `32A+32B` from `iid_mirror128` + `32A+32B` from
    `val128_strict_tail`, matching official `FIXED128`'s exact A/B split and tail difficulty!):
    Evaluates all 4 finalists `[V8a_exact, V8a_BestPitch, Pass2_Top1, Pass2_Top2]` head-to-head and
    saves the verified `rnet == 0` winner to `v17_champion_best.pt`!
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


def fit_score_true_legal(row, raw_ep, is_pa: bool) -> float:
    succ = 1.0 if (row['success'] and row['string'] and not row['robot_net'] and not row['low_speed']) else 0.0
    qstr = 1.0 if (row['string'] and not row['robot_net']) else 0.0
    rnet = 1.0 if row['robot_net'] else 0.0
    sm = row['string_margin_m']
    sm_t = max(-1.5, min(1.0, sm / 0.038)) if (sm is not None and math.isfinite(sm)) else -1.5
    spm = row['speed_margin_mps']
    spm_t = max(-1.5, min(0.95, spm / 0.55)) if (qstr > 0 and spm is not None and math.isfinite(spm)) else -0.5
    lm = row['landing_margin_m']
    lm_t = max(-1.5, min(1.0, lm / 0.35)) if (qstr > 0 and lm is not None and math.isfinite(lm)) else -1.0
    edge_pen = 0.0
    if qstr > 0:
        land = raw_ep.get('first_landing_m')
        if land and math.isfinite(land[0]) and math.isfinite(land[1]):
            edge_pen = -1.45 * max(0.0, land[0] - 3.74) - 1.10 * max(0.0, abs(land[1]) - 0.78)
    base_f = 8.00 * succ + 1.60 * qstr + 0.85 * sm_t + 1.05 * spm_t + 0.90 * lm_t + edge_pen - 30.0 * rnet
    return float(base_f * (1.35 if is_pa else 1.0))


def summarize_group(rows_c, raw_c):
    n = len(rows_c)
    ok = sum(1 for r in rows_c if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
    okA = sum(1 for r in rows_c if r['case_id'].startswith('A-') and r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
    okB = ok - okA
    nA = sum(1 for r in rows_c if r['case_id'].startswith('A-'))
    nB = n - nA
    qstr = sum(1 for r in rows_c if r['string'] and not r['robot_net'])
    frm = sum(1 for r in rows_c if r['frame'] and not r['string'])
    rnet = sum(1 for r in rows_c if r['robot_net'])
    low = sum(1 for r in rows_c if r['string'] and r['low_speed'])
    bnet = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and raw.get('shuttle_net_contact'))
    loob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and not raw.get('shuttle_net_contact') and (raw.get('first_landing_m') or [0, 0])[0] > 4.0)
    woob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and not raw.get('shuttle_net_contact') and abs((raw.get('first_landing_m') or [0, 0])[1]) > 1.0)
    fit = sum(fit_score_true_legal(r, raw, r['case_id'].startswith('A-')) for r, raw in zip(rows_c, raw_c)) / max(1, n)
    return dict(n=n, ok=ok, okA=okA, nA=nA, okB=okB, nB=nB, str=qstr, frm=frm,
                rnet=rnet, low=low, bnet=bnet, loob=loob, woob=woob, fit=fit)


def merge_summaries(s1: dict, s2: dict) -> dict:
    n = s1['n'] + s2['n']
    out = {k: s1[k] + s2[k] for k in ('n', 'ok', 'okA', 'nA', 'okB', 'nB', 'str', 'frm', 'rnet', 'low', 'bnet', 'loob', 'woob')}
    out['fit'] = (s1['fit'] * s1['n'] + s2['fit'] * s2['n']) / max(1, n)
    return out


def apply_pitch(ck_base: dict, dW_pitch, mult: float) -> dict:
    import torch
    ck = copy.deepcopy(ck_base)
    if abs(mult) < 1e-8:
        return ck
    st = ck['actor']
    dt = st['actor.approach.4.weight'].dtype
    st['actor.approach.4.weight'][12:18, 12:64] = (
        st['actor.approach.4.weight'][12:18, 12:64].float() + float(mult) * dW_pitch[:, :52].float()
    ).to(dt)
    st['actor.approach.4.bias'][12:18] = (
        st['actor.approach.4.bias'][12:18].float() + float(mult) * dW_pitch[:, 52].float()
    ).to(dt)
    assert torch.equal(st['actor.approach.4.weight'][:12], ck_base['actor']['actor.approach.4.weight'][:12])
    assert torch.equal(st['actor.approach.0.weight'], ck_base['actor']['actor.approach.0.weight'])
    return ck


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--train-spec', type=Path, required=True)
    p.add_argument('--mirror-spec', type=Path, required=True)
    p.add_argument('--tail-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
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
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, policy_forward, recovery_gate
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class TourneyEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    bundle = torch.load(args.bundle, map_location='cpu', weights_only=False)
    ck_v8a = bundle['V8a']['ckpt']

    train64 = json.loads(args.train_spec.read_text())['cases'][:64]
    mir_cs = json.loads(args.mirror_spec.read_text())['cases']
    tail_cs = json.loads(args.tail_spec.read_text())['cases']
    gate_mir64 = mir_cs[:32] + mir_cs[64:96]     # 32 A + 32 B unseen i.i.d.
    gate_tail64 = tail_cs[:32] + tail_cs[64:96]  # 32 A + 32 B unseen hard tail!
    assert len(train64) == 64 and len(gate_mir64) == 64 and len(gate_tail64) == 64

    init_meta = ck_v8a['metadata']['init_policy_checkpoint']
    source_path = Path(init_meta['path'])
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
    env = TourneyEnv(cfg, cases=gate_mir64 * 4, reset_noise=noise,
                     residual_policy_checkpoint=source, g07_execution_root=exec_root,
                     contact_flight_recovery=contract['contact_flight_recovery'],
                     relaxed_protocol=None,
                     approach_ball_protocol=contract['approach_ball_scoring'],
                     relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor_ref, _ = load_ppo_initialized_actor(source_path, device)
    actor_ref.load_state_dict(ck_v8a['actor'], strict=True)
    actor_ref.configure_approach_gate(0.25)
    actor_ref.eval()
    rec_mode = resolve_contract(ck_v8a)[0]['recovery_gate']
    mod = actor_ref.actor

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
            act = policy_forward(actor_ref, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(actor_ref.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V17 TOURNEY] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t0:.1f}s!', flush=True)

    def st_to_tuple(st):
        return tuple(st[k].to(device=device, dtype=torch.float32) for k in (
            'actor.approach.0.weight', 'actor.approach.0.bias',
            'actor.approach.2.weight', 'actor.approach.2.bias',
            'actor.approach.4.weight', 'actor.approach.4.bias',
        ))

    def eval_4_on_64(cks4: list, cases64: list):
        assert len(cks4) == 4 and len(cases64) == 64
        full_cases = cases64 * 4
        app_tuples = [st_to_tuple(c['actor']) for c in cks4]
        snapshot.restore(env)
        env.cases = full_cases
        p_obs = obs_snap.clone()
        first = {}
        cursor = 0
        t_s = time.perf_counter()
        with torch.inference_mode():
            for _ in range(args.max_ticks - args.snapshot_tick):
                if stop_request['signal']:
                    break
                norm = mod.normalizer(p_obs)
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                frozen = mod.base(norm) + rg * mod.recovery(norm) * mod.recovery_scale
                agate = actor_ref.approach_action_gate(p_obs)
                app_all = torch.empty((lanes, 18), dtype=p_obs.dtype, device=device)
                for m_i, (W0, b0, W2, b2, W4, b4) in enumerate(app_tuples):
                    sl = slice(m_i * 64, (m_i + 1) * 64)
                    h = F.elu(F.linear(F.elu(F.linear(norm[sl], W0, b0)), W2, b2))
                    app_all[sl] = F.linear(h, W4, b4)
                act = (frozen + agate * app_all * mod.approach_scale).clamp(-1.0, 1.0)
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

    # === PASS 1: Calibrate Null-Space Pitch Scale on V8a (train64) ===
    v8_mults = [0.00, 0.42, 0.78, 1.15]
    v8_cands = [(f'V8a_pitch{m:.2f}', apply_pitch(bundle['V8a']['ckpt'], bundle['V8a']['dW_pitch'], m)) for m in v8_mults]
    st_p1, dt1 = eval_4_on_64([c for _, c in v8_cands], train64)
    for (nm, _), st in zip(v8_cands, st_p1):
        print(f"  [PASS 1 Train64] ({dt1:.1f}s) {nm:16s}: ok={st['ok']:2d}/64 (A={st['okA']}/{st['nA']} B={st['okB']}/{st['nB']}) "
              f"str={st['str']:2d} frm={st['frm']:2d} low={st['low']} bnet={st['bnet']} lob={st['loob']} wob={st['woob']} rnet={st['rnet']} fit={st['fit']:+.3f}", flush=True)
    v8_pitched_pool = [(nm, ck, st) for (nm, ck), st in zip(v8_cands[1:], st_p1[1:]) if st['rnet'] == 0]
    best_v8p_nm, best_v8p_ck, _ = max(v8_pitched_pool, key=lambda x: (x[2]['ok'], -x[2]['loob'], x[2]['str'], x[2]['fit']))

    # === PASS 2: Evaluate Diverse Contenders on train64 ===
    p2_cands = [
        ('DAMP070_PA_p060', apply_pitch(bundle['DAMP070_PA']['ckpt'], bundle['DAMP070_PA']['dW_pitch'], 0.60)),
        ('V16a_p055',       apply_pitch(bundle['V16a']['ckpt'],       bundle['V16a']['dW_pitch'],       0.55)),
        ('V17_Cons_p000',   apply_pitch(bundle['V17_Consensus']['ckpt'], bundle['V17_Consensus']['dW_pitch'], 0.00)),
        ('V17_Cons_p035',   apply_pitch(bundle['V17_Consensus']['ckpt'], bundle['V17_Consensus']['dW_pitch'], 0.35)),
    ]
    st_p2, dt2 = eval_4_on_64([c for _, c in p2_cands], train64)
    for (nm, _), st in zip(p2_cands, st_p2):
        print(f"  [PASS 2 Train64] ({dt2:.1f}s) {nm:16s}: ok={st['ok']:2d}/64 (A={st['okA']}/{st['nA']} B={st['okB']}/{st['nB']}) "
              f"str={st['str']:2d} frm={st['frm']:2d} low={st['low']} bnet={st['bnet']} lob={st['loob']} wob={st['woob']} rnet={st['rnet']} fit={st['fit']:+.3f}", flush=True)
    p2_valid = sorted([(nm, ck, st) for (nm, ck), st in zip(p2_cands, st_p2) if st['rnet'] == 0],
                      key=lambda x: (x[2]['ok'], -x[2]['loob'], x[2]['str'], x[2]['fit']), reverse=True)

    # === PASSES 3 & 4: 4 Finalists on 128 Unseen Stratified Serves (`64 i.i.d.` + `64 Hard Tail`)! ===
    finalists = [
        ('V8a_exact', ck_v8a),
        (best_v8p_nm, best_v8p_ck),
        (p2_valid[0][0], p2_valid[0][1]),
        (p2_valid[1][0], p2_valid[1][1]),
    ]
    for nm, ck in finalists:
        torch.save(ck, args.output / f'finalist_{nm}.pt')

    st_mir, dt3 = eval_4_on_64([c for _, c in finalists], gate_mir64)
    st_tal, dt4 = eval_4_on_64([c for _, c in finalists], gate_tail64)
    st_128 = [merge_summaries(a, b) for a, b in zip(st_mir, st_tal)]

    print(f"\n=== [PASSES 3+4: 128 UNSEEN STRATIFIED TOURNAMENT (64 i.i.d. + 64 Hard Tail)] ({dt3+dt4:.1f}s) ===", flush=True)
    for (nm, _), sm, st, s_all in zip(finalists, st_mir, st_tal, st_128):
        print(f"  {nm:18s}: TOTAL={s_all['ok']:3d}/128 ({100*s_all['ok']/128:.2f}%) "
              f"[Mir64={sm['ok']:2d}/64 Tail64={st['ok']:2d}/64 | A={s_all['okA']:2d}/64 B={s_all['okB']:2d}/64] "
              f"str={s_all['str']:3d} frm={s_all['frm']:2d} low={s_all['low']} bnet={s_all['bnet']} lob={s_all['loob']} wob={s_all['woob']} rnet={s_all['rnet']} fit={s_all['fit']:+.3f}", flush=True)

    valid_fin = [(nm, ck, s_all) for (nm, ck), s_all in zip(finalists, st_128) if s_all['rnet'] == 0]
    win_nm, win_ck, win_st = max(valid_fin, key=lambda x: (x[2]['ok'], x[2]['str'], x[2]['fit']))
    torch.save(win_ck, args.output / 'v17_champion_best.pt')
    (args.output / 'summary.json').write_text(json.dumps(dict(
        winner=win_nm,
        finalists_128={nm: s_all for (nm, _), s_all in zip(finalists, st_128)},
        finalists_mir64={nm: sm for (nm, _), sm in zip(finalists, st_mir)},
        finalists_tail64={nm: st for (nm, _), st in zip(finalists, st_tal)},
    ), indent=2) + '\n')
    print(f"[V17 TOURNAMENT WINNER] {win_nm} -> {win_st['ok']}/128 ({100*win_st['ok']/128:.2f}%, A={win_st['okA']}/64, B={win_st['okB']}/64, lob={win_st['loob']}, rnet={win_st['rnet']}) -> v17_champion_best.pt!", flush=True)


if __name__ == '__main__':
    main()
