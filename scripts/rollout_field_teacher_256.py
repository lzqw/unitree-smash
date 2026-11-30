#!/usr/bin/env python3
"""Collect exact closed-loop on-policy trajectories (probe_tape.pt + probe_summary.json + episodes.jsonl)
of the Real-PhysX-verified Smooth Spatio-Temporal Super-Teacher T_B* = H8d + gate * Delta_a(Theta_best).

Eliminates off-policy covariate shift (obs_H8d vs obs_BLOCK_BEST) during student MLP distillation!
"""
import argparse
import faulthandler
import json
import math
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
from train_smooth_field_teacher_256 import phi_5d_case, fmt_strata
from train_block_field_es_256 import summarize_chunk_with_strata_fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--field-pt', type=Path, required=True)
    p.add_argument('--cases-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--field-scale', type=float, default=1.0)
    p.add_argument('--start-capture-tick', type=int, default=200)
    p.add_argument('--max-ticks', type=int, default=520)
    p.add_argument('--seed', type=int, default=882072)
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
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, policy_forward
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.rl.supermimic_physical_dataset_v1 import encode_physical, STATE_FIELDS
    from quadsmash.rl.supermimic_physical_capture_v1 import capture_native_inputs
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class RolloutEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    fld = torch.load(args.field_pt, map_location='cpu', weights_only=False)
    th = fld['theta'].float() * float(args.field_scale)
    base_path = Path(fld['base_ckpt'])
    width_ticks = float(fld.get('width_ticks', 54.0))

    cases = json.loads(args.cases_spec.read_text())['cases']
    lanes = len(cases)
    assert lanes <= 256

    execution_root = args.g07_execution_root.resolve()
    trained = torch.load(base_path, map_location='cpu', weights_only=False, mmap=zipfile.is_zipfile(base_path))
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
    env = RolloutEnv(cfg, cases=cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
                     residual_policy_checkpoint=source, g07_execution_root=execution_root,
                     contact_flight_recovery=contract['contact_flight_recovery'],
                     relaxed_protocol=None, approach_ball_protocol=contract['approach_ball_scoring'],
                     relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained['actor'], strict=True)
    pe, _ = resolve_contract(trained)
    arm_prep = float(fld.get('arm_prep', pe.get('arm_preparation_seconds', 0.25)))
    actor.configure_approach_gate(arm_prep)
    actor.eval()
    rec_mode = pe['recovery_gate']

    phi_p = torch.tensor([phi_5d_case(c) for c in cases], dtype=torch.float32, device=device)
    z12 = phi_p @ th.to(device)
    z_pos = torch.zeros((lanes, 18), dtype=torch.float32, device=device)
    z_rmp = torch.zeros((lanes, 18), dtype=torch.float32, device=device)
    z_pos[:, 12:18] = z12[:, :6]
    z_rmp[:, 12:18] = z12[:, 6:]
    peak_ticks = torch.tensor([round((2.0 + float(c['prediction_only']['flight_time_s'])) * 100.0) for c in cases], dtype=torch.float32, device=device)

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

    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    first, cursor = {}, 0
    rec_frames = []
    with torch.inference_mode():
        for tick in range(args.max_ticks):
            if stop_request['signal']:
                break
            p_obs = obs['policy']
            base_req = policy_forward(actor, p_obs, env.rally, mode=rec_mode, sample=False)[0]
            agate = actor.approach_action_gate(p_obs)
            t_f = float(tick)
            rise = ((t_f - (peak_ticks - width_ticks)) / width_ticks).clamp(0.0, 1.0)
            fall = ((t_f - peak_ticks) / 16.0).clamp(0.0, 1.0)
            env_p = torch.where(t_f <= peak_ticks, torch.sin(0.5 * math.pi * rise).square(), torch.cos(0.5 * math.pi * fall).square())
            env_r = ((t_f - (peak_ticks - 18.0)) / 18.0).clamp(0.0, 1.0) * (t_f <= peak_ticks + 4.0).float()
            pre = ((env.episode_index == 0) & (~env.rally.had_contact)).float()
            delta = (env_p[:, None] * z_pos + env_r[:, None] * z_rmp) * pre[:, None]
            act = (base_req + agate * delta * actor.actor.approach_scale).clamp(-1.0, 1.0)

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
            for raw in env.rally_records[cursor:]:
                if raw['episode_index'] == 0 and raw['env_id'] not in first:
                    first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
            cursor = len(env.rally_records)
            if (tick + 1) % 100 == 0 or len(first) >= lanes:
                print(f'FIELD_ROLLOUT tick={tick+1} settled={len(first)}/{lanes} elapsed={time.perf_counter()-t0:.1f}s', flush=True)
            if len(first) >= lanes:
                break

    tape = {k: torch.stack([fr[k] for fr in rec_frames], dim=0) for k in rec_frames[0]}
    torch.save(dict(tape=tape, start_capture_tick=args.start_capture_tick, field_pt=str(args.field_pt)),
               args.output / 'probe_tape.pt')

    raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
    ordered_raw = [raw_ep0[i] for i in range(lanes)]
    with (args.output / 'episodes.jsonl').open('w') as f:
        for row in ordered_raw:
            f.write(json.dumps(row) + '\n')

    rows = native_fitness(ordered_raw, env.court_config, ssm)['rows']
    st = summarize_chunk_with_strata_fit(rows, ordered_raw, cases)
    (args.output / 'probe_summary.json').write_text(json.dumps(dict(
        field_pt=str(args.field_pt), cases_spec=str(args.cases_spec),
        summary=st, rows=rows,
    ), indent=2) + '\n')
    print(f"[FIELD_ROLLOUT DONE] {args.output.name}: ok={st['ok']}/{lanes} str={st['str']} lob={st['loob']} low={st['low']} "
          f"bnt={st['bnet']} wob={st['woob']} rnet={st['rnet']} | {fmt_strata(st['strata'])}", flush=True)


if __name__ == '__main__':
    main()
