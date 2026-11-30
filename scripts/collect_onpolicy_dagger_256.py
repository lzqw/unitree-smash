#!/usr/bin/env python3
"""Fast Multi-Batch On-Policy Closed-Loop DAgger Trajectory Collector (256 lanes, NativeApproachRestart @ tick 197).

Runs a single Isaac Sim session + one-time standing prefix @ tick 197, then rolls out a checkpoint
across multiple 256-serve spec files sequentially, saving exact probe_tape.pt + probe_summary.json
+ episodes.jsonl compatible with distill_multi_expert_v2.py!
"""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import signal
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--specs', type=Path, nargs='+', required=True)
    p.add_argument('--outputs', type=Path, nargs='+', required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--start-capture-tick', type=int, default=200)
    p.add_argument('--max-ticks', type=int, default=510)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    assert len(args.specs) == len(args.outputs), 'Must match --specs and --outputs counts'

    args.outputs = [o.resolve() for o in args.outputs]
    for o in args.outputs:
        o.mkdir(parents=True, exist_ok=True)
    fault_fd = os.open(args.outputs[0] / 'native_fault.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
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
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, policy_forward
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.rl.supermimic_physical_dataset_v1 import encode_physical, STATE_FIELDS
    from quadsmash.rl.supermimic_physical_capture_v1 import capture_native_inputs
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class RolloutEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    spec_lists = [json.loads(sp.read_text())['cases'] for sp in args.specs]
    lanes = len(spec_lists[0])
    assert lanes == 256 and all(len(cs) == lanes for cs in spec_lists), 'All specs must have 256 cases'

    execution_root = args.g07_execution_root.resolve()
    trained = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=zipfile.is_zipfile(args.checkpoint))
    source_path = Path(trained['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=execution_root, root=execution_root)
    scoring_protocol = dict(protocol, _root=str(execution_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(trained, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=execution_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    env = RolloutEnv(cfg, cases=spec_lists[0], reset_noise=zero_panel_reset_noise(lanes, args.seed),
                     residual_policy_checkpoint=source, g07_execution_root=execution_root,
                     contact_flight_recovery=contract['contact_flight_recovery'],
                     relaxed_protocol=None, approach_ball_protocol=contract['approach_ball_scoring'],
                     relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained['actor'], strict=True)
    pe, _ = resolve_contract(trained)
    arm_prep = pe.get('arm_preparation_seconds')
    if arm_prep is not None:
        actor.configure_approach_gate(arm_prep)
    actor.eval()
    rec_mode = pe['recovery_gate']

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def ssm(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
            return None
        local = inverse_rotate(
            torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device),
            torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
            - torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        )[0, 1:3]
        return float((local @ inward.T - poly_offsets).min()) if local.isfinite().all() else None

    # One-time standing prefix capture @ tick 197
    t_pre = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for tick in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(actor, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(actor.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[DAGGER-256] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t_pre:.1f}s!', flush=True)

    for b_idx, (sp, out_dir, cases) in enumerate(zip(args.specs, args.outputs, spec_lists)):
        if stop_request['signal']:
            break
        t0 = time.perf_counter()
        snapshot.restore(env)
        env.cases = cases
        p_obs = obs_snap.clone()
        first, cursor = {}, 0
        rec_frames = []
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.max_ticks):
                if stop_request['signal']:
                    break
                act = policy_forward(actor, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
                agate = actor.approach_action_gate(p_obs)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                if tick >= args.start_capture_tick:
                    physical = capture_native_inputs(env)
                    rec_frames.append(dict(
                        state=encode_physical({k: getattr(physical, k) for k, _ in STATE_FIELDS}).half().cpu(),
                        observation=p_obs.half().cpu(),
                        request=act.float().cpu(),
                        gate=agate.half().cpu(),
                        elapsed=physical.elapsed_s.float().cpu(),
                        present=physical.ball_present.bool().cpu(),
                        episode=env.episode_index.to(torch.int16).cpu(),
                        had_contact=env.rally.had_contact.bool().cpu(),
                        released=env.rally.released.bool().cpu(),
                    ))
                obs, _, _, _ = wrapper.step(act)
                p_obs = obs['policy']
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes:
                    break

        tape = {k: torch.stack([fr[k] for fr in rec_frames], dim=0) for k in rec_frames[0]}
        torch.save(dict(tape=tape, start_capture_tick=args.start_capture_tick, checkpoint=str(args.checkpoint)),
                   out_dir / 'probe_tape.pt')

        raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
        for ln in range(lanes):
            if ln not in raw_ep0:
                raw_ep0[ln] = dict(
                    env_id=ln, episode_index=0, case_id=cases[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        with (out_dir / 'episodes.jsonl').open('w') as f:
            for row in ordered_raw:
                f.write(json.dumps(row) + '\n')

        rows = native_fitness(ordered_raw, env.court_config, ssm)['rows']
        ok_a = sum(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'] for r in rows if r['case_id'].startswith('A-'))
        n_a = sum(r['case_id'].startswith('A-') for r in rows)
        ok_b = sum(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'] for r in rows if r['case_id'].startswith('B-'))
        n_b = lanes - n_a
        qstr = sum(r['string'] and not r['robot_net'] for r in rows)
        rnet = sum(r['robot_net'] for r in rows)
        (out_dir / 'probe_summary.json').write_text(json.dumps(dict(
            checkpoint=str(args.checkpoint), cases_spec=str(sp),
            ok=ok_a + ok_b, ok_a=ok_a, n_a=n_a, ok_b=ok_b, n_b=n_b, str=qstr, rnet=rnet, rows=rows,
        ), indent=2) + '\n')
        print(f'[DAGGER {b_idx+1}/{len(args.specs)} DONE] ({time.perf_counter()-t0:.1f}s) {out_dir.name}: '
              f'ok={ok_a+ok_b}/{lanes} (A={ok_a}/{n_a} B={ok_b}/{n_b}) str={qstr} rnet={rnet}', flush=True)


if __name__ == '__main__':
    main()
