#!/usr/bin/env python3
"""Evaluate 2 smooth action-space ensembles simultaneously on a 128-serve spec (256 lanes).

Used strictly on unseen dev val sets (e.g. val256_strict) to measure whether Born-Again
multi-model smooth action-ensemble distillation can eliminate seed variance and jump >= 85%.
"""
import argparse
import faulthandler
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')

from isaaclab.app import AppLauncher


def parse_ensemble_spec(spec: str):
    """Parse 'name=w1:path1+w2:path2+...' -> (name, [(w, Path), ...])."""
    name, rhs = spec.split('=', 1)
    items = []
    for part in rhs.split('+'):
        w_s, p_s = part.split(':', 1)
        items.append((float(w_s), Path(p_s)))
    s = sum(w for w, _ in items)
    items = [(w / s, p) for w, p in items]
    return name, items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ensembles', nargs=2, required=True,
                   help='Two specs: name=w1:ckpt1+w2:ckpt2...')
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--max-ticks', type=int, default=540)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    fault_fd = os.open(args.output / 'native_fault.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    faulthandler.enable(file=fault_fd, all_threads=True)
    app = AppLauncher(args, fast_shutdown=False).app
    faulthandler.enable(file=fault_fd, all_threads=True)
    try:
        _run(args)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    else:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)


def _run(args):
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class EvalEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed)
    execution_root = args.g07_execution_root.resolve()
    ens_specs = [parse_ensemble_spec(s) for s in args.ensembles]
    cases = json.loads(args.spec.read_text())['cases']
    assert len(cases) == 128, f'Expected 128 cases, got {len(cases)}'

    first_ckpt_path = ens_specs[0][1][0][1]
    trained0 = torch.load(first_ckpt_path, map_location='cpu', weights_only=False,
                          mmap=zipfile.is_zipfile(first_ckpt_path))
    source_path = Path(trained0['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=execution_root, root=execution_root)
    scoring_protocol = dict(protocol, _root=str(execution_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(trained0, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None
    pe0, _ = resolve_contract(trained0)
    arm_prep = pe0.get('arm_preparation_seconds')

    lanes = 256
    full_cases = list(cases) + list(cases)
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=execution_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = EvalEnv(cfg, cases=full_cases, reset_noise=noise,
                  residual_policy_checkpoint=source, g07_execution_root=execution_root,
                  contact_flight_recovery=contract['contact_flight_recovery'],
                  relaxed_protocol=None,
                  approach_ball_protocol=contract['approach_ball_scoring'],
                  relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    # Deduplicate loaded actors on GPU
    actor_cache = {}
    for _, items in ens_specs:
        for _, cp in items:
            key = str(cp.resolve())
            if key not in actor_cache:
                ck = torch.load(cp, map_location='cpu', weights_only=False, mmap=zipfile.is_zipfile(cp))
                require_resume_contract(ck, contract)
                a, _ = load_ppo_initialized_actor(source_path, device)
                a.load_state_dict(ck['actor'], strict=True)
                if arm_prep is not None:
                    a.configure_approach_gate(arm_prep)
                a.eval()
                actor_cache[key] = a
    ref_actor = next(iter(actor_cache.values()))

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

    obs, _ = wrapper.reset()
    first = {}
    cursor = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for tick in range(args.max_ticks):
            pobs = obs['policy']
            rg_full = recovery_gate(env.rally, pobs, mode=pe0['recovery_gate'])
            act = torch.empty((lanes, 18), dtype=torch.float32, device=device)
            for idx_e, (_, items) in enumerate(ens_specs):
                sl = slice(idx_e * 128, (idx_e + 1) * 128)
                sub_obs = pobs[sl]
                sub_rg = rg_full[sl]
                acc = None
                for w, cp in items:
                    a = actor_cache[str(cp.resolve())]
                    req_i = a.forward_with_recovery_gate(sub_obs, sub_rg, sample=False)[0]
                    acc = w * req_i if acc is None else acc + w * req_i
                act[sl] = acc.clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(ref_actor.approach_action_gate(pobs))
            obs, _, _, _ = wrapper.step(act)
            for raw in env.rally_records[cursor:]:
                if raw['episode_index'] == 0 and raw['env_id'] not in first:
                    first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
            cursor = len(env.rally_records)
            if tick % 100 == 0 and tick > 0:
                print(f'ENS_EVAL tick={tick} settled={len(first)}/256 elapsed={time.perf_counter()-t0:.1f}s', flush=True)
            if len(first) >= lanes:
                break

    raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
    ordered_raw = [raw_ep0[i] for i in range(lanes)]
    rows_all = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']

    summary = {}
    for idx_e, (name, items) in enumerate(ens_specs):
        rs = rows_all[idx_e * 128:(idx_e + 1) * 128]
        raws = ordered_raw[idx_e * 128:(idx_e + 1) * 128]
        ok = sum(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'] for r in rs)
        okA = sum(r['case_id'].startswith('A-') and r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'] for r in rs)
        okB = ok - okA
        qstr = sum(r['string'] and not r['robot_net'] for r in rs)
        frm = sum(r['frame'] and not r['string'] for r in rs)
        rnet = sum(r['robot_net'] for r in rs)
        low = sum(r['string'] and r['low_speed'] for r in rs)
        bnet = sum(r['string'] and raw.get('shuttle_net_contact') for r, raw in zip(rs, raws))
        loob = sum(r['string'] and not r['success'] and (raw.get('first_landing_m') or [0, 0])[0] > 4.0 for r, raw in zip(rs, raws))
        woob = sum(r['string'] and not r['success'] and abs((raw.get('first_landing_m') or [0, 0])[1]) > 1.0 for r, raw in zip(rs, raws))
        print(f'ENSEMBLE {name:24s}: succ={ok:3d}/128 (A={okA:2d}/64 B={okB:2d}/64) str={qstr:3d} frm={frm:2d} '
              f'low={low:2d} bnet={bnet:2d} loob={loob:2d} woob={woob:2d} rnet={rnet}', flush=True)
        summary[name] = dict(ok=ok, okA=okA, okB=okB, str=qstr, frm=frm, low=low, bnet=bnet, loob=loob, woob=woob, rnet=rnet)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
