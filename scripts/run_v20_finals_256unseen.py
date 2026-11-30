#!/usr/bin/env python3
"""V20 Championship Finals on FULL 256 Unseen Serves (`iid_mirror128` [128] + `val128_strict_tail` [128]).

Evaluates `V20a_Pad10`, `V20b_Crisp055`, `V20c_H8dBlend`, and `V20d_Consensus` simultaneously (`4 x 64 = 256` lanes)
across 4 resident scene restores:
  1. `Mir64_A` + `Mir64_B` = Exact 128-serve `iid_mirror128` (`V8a` reference = `107/128 = 83.59%, A=60, B=47, rnet=0`)
  2. `Mir64_A` + `Tail64_A` = Exact 128-serve `Mir64+Tail64` (`V8a` reference = `95/128 = 74.22%, A=54, B=41, rnet=0`)
  3. All 4 slices = Full 256 unseen serves (`128 PA + 128 PB`), saving the strict `rnet == 0` Grand Champion!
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
from run_v17_tournament_256unseen import summarize_group, merge_summaries


def merge_many(summaries: list[dict]) -> dict:
    out = summaries[0]
    for s in summaries[1:]:
        out = merge_summaries(out, s)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v20a-ckpt', type=Path, required=True)
    p.add_argument('--v20b-ckpt', type=Path, required=True)
    p.add_argument('--v20c-ckpt', type=Path, required=True)
    p.add_argument('--v20d-ckpt', type=Path, required=True)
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

    class FinalsEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    finalists = [
        ('V20a_Pad10', torch.load(args.v20a_ckpt, map_location='cpu', weights_only=False)),
        ('V20b_Crisp055', torch.load(args.v20b_ckpt, map_location='cpu', weights_only=False)),
        ('V20c_H8dBlend', torch.load(args.v20c_ckpt, map_location='cpu', weights_only=False)),
        ('V20d_Consensus', torch.load(args.v20d_ckpt, map_location='cpu', weights_only=False)),
    ]

    mir_cs = json.loads(args.mirror_spec.read_text())['cases']
    tail_cs = json.loads(args.tail_spec.read_text())['cases']
    mir64_1 = mir_cs[:32] + mir_cs[64:96]
    mir64_2 = mir_cs[32:64] + mir_cs[96:128]
    tail64_1 = tail_cs[:32] + tail_cs[64:96]
    tail64_2 = tail_cs[32:64] + tail_cs[96:128]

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
    env = FinalsEnv(cfg, cases=mir64_1 * 4, reset_noise=noise,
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
    print(f'[V20 FINALS] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t0:.1f}s!', flush=True)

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

    st_m1, dt_m1 = eval_64(mir64_1)
    st_m2, dt_m2 = eval_64(mir64_2)
    st_mir128 = [merge_summaries(a, b) for a, b in zip(st_m1, st_m2)]
    print(f"\n=== [PASS 1+2: FULL iid_mirror128 (V8a exact ref = 107/128: A=60, B=47, str=117, low=6, lob=2, rnet=0)] ({dt_m1+dt_m2:.1f}s) ===", flush=True)
    for (nm, _), sm in zip(finalists, st_mir128):
        print(f"  {nm:16s}: MIR128={sm['ok']:3d}/128 ({100*sm['ok']/128:.2f}%) [A={sm['okA']:2d}/64 B={sm['okB']:2d}/64] "
              f"str={sm['str']:3d} frm={sm['frm']:2d} low={sm['low']} bnet={sm['bnet']} lob={sm['loob']} wob={sm['woob']} rnet={sm['rnet']} fit={sm['fit']:+.3f}", flush=True)

    st_t1, dt_t1 = eval_64(tail64_1)
    st_mt128 = [merge_summaries(a, b) for a, b in zip(st_m1, st_t1)]
    print(f"\n=== [PASS 1+3: Mir64+Tail64 (V8a exact ref = 95/128: A=54, B=41, str=109, rnet=0)] ({dt_t1:.1f}s) ===", flush=True)
    for (nm, _), smt in zip(finalists, st_mt128):
        print(f"  {nm:16s}: MT128={smt['ok']:3d}/128 ({100*smt['ok']/128:.2f}%) [A={smt['okA']:2d}/64 B={smt['okB']:2d}/64] "
              f"str={smt['str']:3d} frm={smt['frm']:2d} low={smt['low']} bnet={smt['bnet']} lob={smt['loob']} wob={smt['woob']} rnet={smt['rnet']}", flush=True)

    st_t2, dt_t2 = eval_64(tail64_2)
    st_tail128 = [merge_summaries(a, b) for a, b in zip(st_t1, st_t2)]
    st_256 = [merge_many([a, b, c, d]) for a, b, c, d in zip(st_m1, st_m2, st_t1, st_t2)]

    print(f"\n=== [V20 GRAND FINALS: FULL 256 UNSEEN SERVES (128 iid_mirror128 + 128 val128_strict_tail)] ({dt_m1+dt_m2+dt_t1+dt_t2:.1f}s) ===", flush=True)
    for (nm, _), sm, st, s_all in zip(finalists, st_mir128, st_tail128, st_256):
        print(f"  {nm:16s}: TOTAL={s_all['ok']:3d}/256 ({100*s_all['ok']/256:.2f}%) "
              f"[Mir128={sm['ok']:3d}/128 Tail128={st['ok']:3d}/128 | A={s_all['okA']:3d}/128 B={s_all['okB']:3d}/128] "
              f"str={s_all['str']:3d} frm={s_all['frm']:2d} low={s_all['low']} bnet={s_all['bnet']} lob={s_all['loob']} wob={s_all['woob']} rnet={s_all['rnet']} fit={s_all['fit']:+.3f}", flush=True)

    valid_fin = [(nm, ck, sm, st, s_all) for (nm, ck), sm, st, s_all in zip(finalists, st_mir128, st_tail128, st_256) if s_all['rnet'] == 0]
    win_nm, win_ck, win_sm, win_st, win_all = max(valid_fin, key=lambda x: (x[4]['ok'], x[2]['ok'], x[4]['str'], x[4]['fit']))
    torch.save(copy.deepcopy(win_ck), args.output / 'v20_grand_champion.pt')
    (args.output / 'summary.json').write_text(json.dumps(dict(
        winner=win_nm,
        v8a_mir128_ref=dict(ok=107, okA=60, okB=47, str=117, low=6, loob=2, rnet=0),
        v8a_mt128_ref=dict(ok=95, okA=54, okB=41, str=109, rnet=0),
        finalists_mir128={nm: sm for (nm, _), sm in zip(finalists, st_mir128)},
        finalists_tail128={nm: st for (nm, _), st in zip(finalists, st_tail128)},
        finalists_256={nm: s_all for (nm, _), s_all in zip(finalists, st_256)},
    ), indent=2) + '\n')
    print(f"[V20 GRAND CHAMPION] {win_nm} -> 256-Unseen={win_all['ok']}/256 ({100*win_all['ok']/256:.2f}%), "
          f"Mir128={win_sm['ok']}/128 (V8a=107/128), Tail128={win_st['ok']}/128, rnet={win_all['rnet']} -> v20_grand_champion.pt!", flush=True)


if __name__ == '__main__':
    main()
