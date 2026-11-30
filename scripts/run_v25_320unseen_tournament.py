#!/usr/bin/env python3
"""V25 Unbiased 320-Serve Unseen Championship (`192 FRESH192` + `128 val128_strict_tail` = `160 A + 160 B`).

Evaluates `[V8a_exact, V25a_Sym3D_V8V24b50_WM, V25b_Sym2D_V24b60V8a40_WM, V25c_Sym3D_Triuet_WM]`
head-to-head in `5` 256-lane resident PhysX passes (`320` unseen serves per model, `0` adaptive reuse!),
promoting the highest-scoring `rnet == 0` candidate!
"""
from __future__ import annotations

import argparse
import copy
import faulthandler
import json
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


def merge_many(summaries: list[dict]) -> dict:
    out = summaries[0]
    for s in summaries[1:]:
        out = merge_summaries(out, s)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v8a-ckpt', type=Path, required=True)
    p.add_argument('--v25a-ckpt', type=Path, required=True)
    p.add_argument('--v25b-ckpt', type=Path, required=True)
    p.add_argument('--v25c-ckpt', type=Path, required=True)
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
    from freeze_full_racket_protocol_v4 import incoming_cases
    from train_smooth_ppo_v2_256 import reserved_case_ids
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

    class FinalsEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = args.v8a_ckpt.resolve().parent

    forb = set(reserved_case_ids(exec_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    val_a96 = [c for c in incoming_cases(160, 965001, 'A') if c['case_id'] not in forb][:96]
    val_b96 = [c for c in incoming_cases(160, 965002, 'B') if c['case_id'] not in forb][:96]
    tail_cs = json.loads(args.tail_spec.read_text())['cases']

    slices64 = [
        val_a96[:32] + val_b96[:32],
        val_a96[32:64] + val_b96[32:64],
        val_a96[64:96] + val_b96[64:96],
        tail_cs[:32] + tail_cs[64:96],
        tail_cs[32:64] + tail_cs[96:128],
    ]

    finalists = [
        ('V8a_exact', torch.load(args.v8a_ckpt, map_location='cpu', weights_only=False)),
        ('V25a_Sym3D_5050', torch.load(args.v25a_ckpt, map_location='cpu', weights_only=False)),
        ('V25b_Sym2D_6040', torch.load(args.v25b_ckpt, map_location='cpu', weights_only=False)),
        ('V25c_Sym3D_Tri', torch.load(args.v25c_ckpt, map_location='cpu', weights_only=False)),
    ]

    ck_ref = finalists[0][1]
    source_path = Path(ck_ref['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root)
    scoring_protocol = dict(protocol, _root=str(exec_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(ck_ref, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    lanes = 256
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = FinalsEnv(cfg, cases=slices64[0] * 4, reset_noise=noise,
                    residual_policy_checkpoint=source, g07_execution_root=exec_root,
                    contact_flight_recovery=contract['contact_flight_recovery'],
                    relaxed_protocol=None,
                    approach_ball_protocol=contract['approach_ball_scoring'],
                    relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor_ref, _ = load_ppo_initialized_actor(source_path, device)
    actor_ref.load_state_dict(ck_ref['actor'], strict=True)
    actor_ref.configure_approach_gate(0.25)
    actor_ref.eval()
    rec_mode = resolve_contract(ck_ref)[0]['recovery_gate']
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
    print(f'[V25 320-UNSEEN FINALS] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t0:.1f}s!', flush=True)

    app_tuples = [
        tuple(c['actor'][k].to(device=device, dtype=torch.float32) for k in (
            'actor.approach.0.weight', 'actor.approach.0.bias',
            'actor.approach.2.weight', 'actor.approach.2.bias',
            'actor.approach.4.weight', 'actor.approach.4.bias',
        )) for _, c in finalists
    ]

    def eval_64(cases64: list):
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

    all_slice_res = []
    tot_dt = 0.0
    for idx_s, sl64 in enumerate(slices64):
        st_s, dt_s = eval_64(sl64)
        all_slice_res.append(st_s)
        tot_dt += dt_s
        print(f"  [SLICE {idx_s+1}/5] ({dt_s:.1f}s) oks={[x['ok'] for x in st_s]}", flush=True)

    st_f192 = [merge_many([all_slice_res[0][m], all_slice_res[1][m], all_slice_res[2][m]]) for m in range(4)]
    st_t128 = [merge_many([all_slice_res[3][m], all_slice_res[4][m]]) for m in range(4)]
    st_320  = [merge_many([all_slice_res[k][m] for k in range(5)]) for m in range(4)]

    print(f"\n=== [V25 GRAND FINALS: 320 UNSEEN SERVES (192 FRESH192 + 128 Tail128)] ({tot_dt:.1f}s) ===", flush=True)
    for (nm, _), sf, st, sa in zip(finalists, st_f192, st_t128, st_320):
        print(f"  {nm:18s}: TOT320={sa['ok']:3d}/320 ({100*sa['ok']/320:.2f}%) "
              f"[F192={sf['ok']:3d}/192 Tail128={st['ok']:3d}/128 | A={sa['okA']:3d}/160 B={sa['okB']:3d}/160] "
              f"str={sa['str']:3d} frm={sa['frm']:2d} low={sa['low']} bnet={sa['bnet']} lob={sa['loob']} wob={sa['woob']} rnet={sa['rnet']} fit={sa['fit']:+.3f}", flush=True)

    valid_fin = [(nm, ck, sa) for (nm, ck), sa in zip(finalists, st_320) if sa['rnet'] == 0]
    win_nm, win_ck, win_s = max(valid_fin, key=lambda x: (x[2]['ok'], -x[2]['loob'] - x[2]['bnet'] - x[2]['woob'], x[2]['str'], x[2]['fit']))
    valid_new = [(nm, ck, sa) for (nm, ck), sa in zip(finalists[1:], st_320[1:]) if sa['rnet'] == 0]
    new_nm, new_ck, new_s = max(valid_new, key=lambda x: (x[2]['ok'], -x[2]['loob'] - x[2]['bnet'] - x[2]['woob'], x[2]['str'], x[2]['fit']))

    torch.save(copy.deepcopy(win_ck), args.output / 'v25_grand_champion.pt')
    torch.save(copy.deepcopy(new_ck), args.output / 'v25_best_new_candidate.pt')
    (args.output / 'summary.json').write_text(json.dumps(dict(
        winner=win_nm,
        best_new=new_nm,
        fresh192={nm: s for (nm, _), s in zip(finalists, st_f192)},
        tail128={nm: s for (nm, _), s in zip(finalists, st_t128)},
        total320={nm: s for (nm, _), s in zip(finalists, st_320)},
    ), indent=2) + '\n')
    print(f"[V25 CHAMPION] Overall={win_nm} ({win_s['ok']}/320 = {100*win_s['ok']/320:.2f}%) | "
          f"Best New={new_nm} ({new_s['ok']}/320 = {100*new_s['ok']/320:.2f}%, A={new_s['okA']}/160, B={new_s['okB']}/160, rnet={new_s['rnet']})!", flush=True)


if __name__ == '__main__':
    main()
