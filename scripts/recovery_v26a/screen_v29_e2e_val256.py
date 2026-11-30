#!/usr/bin/env python3
"""Exact Full End-to-End `complete5` (BOTH Relaxed & Strict) Screening on Isolated VAL256_REC.

Uses `supermimic_e1_v2_recovery_scale` with official `env.rally_records` + `score_terminal_episode`
(exact `--recovery-full-tail` contract) in ONE resident GPU-PhysX session to evaluate V29 & weight-space
soup Approach candidates paired with `ppo_run02_best` Recovery.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REC_ROOT = Path('/home/autodrive/supermimic_e1_v2_recovery_scale')
sys.path.insert(0, str(REC_ROOT))
sys.path.insert(0, str(REC_ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')


def make_soup(ck_a: dict, ck_b: dict, alpha: float, tag: str) -> dict:
    """Return checkpoint `(1 - alpha) * ck_a + alpha * ck_b` with strict bit-level leg/base/rec invariance."""
    sd = {}
    for k, va in ck_a['actor'].items():
        vb = ck_b['actor'][k]
        if torch.equal(va, vb):
            sd[k] = va.clone()
        else:
            blended = ((1.0 - alpha) * va.float() + alpha * vb.float()).to(va.dtype)
            sd[k] = torch.where(va == vb, va, blended)
    for k in sd:
        if not k.startswith('actor.approach.'):
            assert torch.equal(sd[k], ck_a['actor'][k]), f'Frozen tensor mutated: {k}'
    assert torch.equal(sd['actor.approach.0.weight'][:24], ck_a['actor']['actor.approach.0.weight'][:24])
    assert torch.equal(sd['actor.approach.0.bias'][:24], ck_a['actor']['actor.approach.0.bias'][:24])
    assert torch.equal(sd['actor.approach.2.weight'][:12], ck_a['actor']['actor.approach.2.weight'][:12])
    assert torch.equal(sd['actor.approach.2.weight'][:, :24], ck_a['actor']['actor.approach.2.weight'][:, :24])
    assert torch.equal(sd['actor.approach.2.bias'][:12], ck_a['actor']['actor.approach.2.bias'][:12])
    assert torch.equal(sd['actor.approach.4.weight'][:12], ck_a['actor']['actor.approach.4.weight'][:12])
    assert torch.equal(sd['actor.approach.4.weight'][:, :12], ck_a['actor']['actor.approach.4.weight'][:, :12])
    assert torch.equal(sd['actor.approach.4.bias'][:12], ck_a['actor']['actor.approach.4.bias'][:12])
    out = dict(ck_a)
    out['actor'] = sd
    out['metadata'] = dict(ck_a['metadata'], v29_soup=dict(tag=tag, alpha=alpha))
    return out


def main():
    global torch
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--val-spec', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    app_launcher = AppLauncher(args)
    _ = app_launcher.app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg,
        zero_panel_reset_noise, validate_sweep_contract,
    )
    from quadsmash.rl.supermimic_terminal_scoring import (
        score_terminal_episode, relaxed_scoring_protocol,
    )
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1

    class EvalEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    root = Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt')
    ck_base = torch.load(root / 'ppo_run02_from_v5/best_val256.pt', map_location='cpu', weights_only=False)
    ck_v28c = torch.load(root / 'v28_approach_wm_strict/cand_V28c_WM_Strong.pt', map_location='cpu', weights_only=False)
    ck_v29a = torch.load(root / 'v29_clean_strict_approach_ppo/cand_V29a_IterMid.pt', map_location='cpu', weights_only=False)
    ck_it0 = torch.load(root / 'v29_clean_strict_approach_ppo/iter_00.pt', map_location='cpu', weights_only=False)

    soup_dir = args.output / 'soups'
    soup_dir.mkdir(parents=True, exist_ok=True)
    cands = [
        ('Base_V26a_ppo02', root / 'ppo_run02_from_v5/best_val256.pt', ck_base),
        ('V29a_IterMid', root / 'v29_clean_strict_approach_ppo/cand_V29a_IterMid.pt', ck_v29a),
        ('V29_iter00', root / 'v29_clean_strict_approach_ppo/iter_00.pt', ck_it0),
    ]
    for tag, ck_b, alpha in [
        ('Soup_V29a_70_Base_30', ck_v29a, 0.70),
        ('Soup_V29a_50_Base_50', ck_v29a, 0.50),
        ('Soup_V28c_70_Base_30', ck_v28c, 0.70),
    ]:
        sp = make_soup(ck_base, ck_b, alpha, tag)
        sp_path = soup_dir / f'{tag}.pt'
        torch.save(sp, sp_path)
        cands.append((tag, sp_path, sp))

    val256_cases = json.loads(args.val_spec.read_text())['cases']
    assert len(val256_cases) == 256
    exec_root = args.g07_execution_root.resolve()
    source_path = Path(ck_base['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_protocol_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract['relaxed_scoring'])
    scoring_protocol_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    policy_execution = resolve_contract(ck_base)[0]
    rec_mode = policy_execution['recovery_gate']

    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    max_ticks = int(round(cfg.episode_length_s / 0.01)) + 5
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = EvalEnv(
        cfg, cases=val256_cases, reset_noise=noise,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(ck_base['actor'], strict=True)
    if policy_execution.get('arm_preparation_seconds') is not None:
        actor.configure_approach_gate(policy_execution['arm_preparation_seconds'])
    actor.eval()

    # Capture resident tick-197 snapshot
    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
            act = actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[Screen] Captured tick {args.snapshot_tick} snapshot in {time.perf_counter()-t0:.1f}s (max_ticks={max_ticks})', flush=True)

    results = {}
    for name, ck_path, ck in cands:
        t_ev = time.perf_counter()
        actor.load_state_dict(ck['actor'], strict=True)
        actor.eval()
        snapshot.restore(env)
        env.cases = val256_cases
        cursor = len(env.rally_records)
        first_rec: dict[int, dict] = {}
        p_obs = obs_snap.clone()
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, max_ticks):
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                act = actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                for rec in env.rally_records[cursor:]:
                    ln = int(rec['env_id'])
                    if ln not in first_rec:
                        first_rec[ln] = rec
                cursor = len(env.rally_records)
                if len(first_rec) == lanes:
                    break
        if len(first_rec) != lanes:
            raise RuntimeError(f'{name}: only {len(first_rec)}/{lanes} terminal records')

        st = dict(
            ckpt=str(ck_path), dt=round(time.perf_counter() - t_ev, 1), n=256,
            qstr=0, frm=0, rnet=0, bnet=0, loob=0, low5=0, bg=0, bg_q=0,
            b_rel=0, b_str=0, rel_rec=0, str_rec=0,
            rel_c5=0, str_c5=0,
            pa_brel=0, pb_brel=0, pa_bstr=0, pb_bstr=0,
            pa_rc5=0, pb_rc5=0, pa_sc5=0, pb_sc5=0,
            pa_qstr=0, pb_qstr=0, surv1s=0,
        )
        for i in range(lanes):
            rec = first_rec[i]
            sc_r = score_terminal_episode(rec, scoring_protocol_rel)
            sc_s = score_terminal_episode(rec, scoring_protocol_str)
            is_a = (i < 128)
            qstr = bool(sc_r['qualified_airborne_string_contact'])
            frm = bool(rec.get('frame_hit') and not qstr)
            rnet = bool(rec.get('robot_net_fault'))
            bnet = bool(rec.get('shuttle_net_contact')) and qstr
            bg = bool(rec.get('body_ground_seen'))
            b_rel = bool(sc_r['ball_side_complete_except_recovery'])
            b_str = bool(sc_s['ball_side_complete_except_recovery'])
            rel_rec = bool(sc_r['recovery_success']) and qstr
            str_rec = bool(sc_s['recovery_success']) and qstr
            rel_c5 = bool(sc_r['complete5'])
            str_c5 = bool(sc_s['complete5'])
            surv1s = bool((sc_r.get('relaxed_survival_one_second') or {}).get('success'))

            land = rec.get('first_landing_m')
            loob = bool(qstr and land and math.isfinite(land[0]) and float(land[0]) > 4.0)

            st['qstr'] += int(qstr)
            st['frm'] += int(frm)
            st['rnet'] += int(rnet)
            st['bnet'] += int(bnet)
            st['loob'] += int(loob)
            st['low5'] += int(b_rel and not b_str)
            st['bg'] += int(bg)
            st['bg_q'] += int(bg and qstr)
            st['b_rel'] += int(b_rel)
            st['b_str'] += int(b_str)
            st['rel_rec'] += int(rel_rec)
            st['str_rec'] += int(str_rec)
            st['rel_c5'] += int(rel_c5)
            st['str_c5'] += int(str_c5)
            st['surv1s'] += int(surv1s)
            if is_a:
                st['pa_qstr'] += int(qstr); st['pa_brel'] += int(b_rel); st['pa_bstr'] += int(b_str)
                st['pa_rc5'] += int(rel_c5); st['pa_sc5'] += int(str_c5)
            else:
                st['pb_qstr'] += int(qstr); st['pb_brel'] += int(b_rel); st['pb_bstr'] += int(b_str)
                st['pb_rc5'] += int(rel_c5); st['pb_sc5'] += int(str_c5)

        results[name] = st
        print(
            f"[{name:22s}] ({st['dt']:.1f}s) qstr={st['qstr']:3d} frm={st['frm']:2d} rnet={st['rnet']} "
            f"| b_rel={st['b_rel']:3d} [A={st['pa_brel']:3d} B={st['pb_brel']:2d}] "
            f"| b_str={st['b_str']:3d} [A={st['pa_bstr']:3d} B={st['pb_bstr']:2d}] (low<5={st['low5']:2d} lob={st['loob']:2d} bnet={st['bnet']:2d}) "
            f"| bg={st['bg']:2d}(q={st['bg_q']:2d}) REL_rec={st['rel_rec']:3d} STR_rec={st['str_rec']:3d} "
            f"| REL_c5={st['rel_c5']:3d}/256 [A={st['pa_rc5']:3d} B={st['pb_rc5']:2d}] "
            f"| STR_c5={st['str_c5']:3d}/256 [A={st['pa_sc5']:3d} B={st['pb_sc5']:2d}]",
            flush=True,
        )
        (args.output / 'val256_e2e_championship.json').write_text(json.dumps(results, indent=2) + '\n')

    valid = [(k, v) for k, v in results.items() if v['rnet'] == 0]
    valid.sort(key=lambda kv: (1.2 * kv[1]['rel_c5'] + 1.0 * kv[1]['str_c5'], kv[1]['rel_c5'], kv[1]['str_c5']), reverse=True)
    print('\n=== [V29 FULL E2E VAL256_REC PARETO RANKING (rnet==0)] ===', flush=True)
    for rank, (k, v) in enumerate(valid, 1):
        print(
            f"  #{rank} {k:22s}: REL_c5={v['rel_c5']:3d}/256  STR_c5={v['str_c5']:3d}/256  "
            f"(b_rel={v['b_rel']} b_str={v['b_str']} qstr={v['qstr']} bg={v['bg']} REL_rec={v['rel_rec']} STR_rec={v['str_rec']})",
            flush=True,
        )
    os._exit(0)


if __name__ == '__main__':
    main()
