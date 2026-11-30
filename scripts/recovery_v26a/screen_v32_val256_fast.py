#!/usr/bin/env python3
"""Fast Real 1600 Hz GPU-PhysX VAL256_REC Ball-Strict + Ball-Rel Screen for V32 WM-Surgical Candidates."""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

APP_ROOT = Path('/home/autodrive/supermimic_e1_v2_approach_scale')
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(APP_ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser()
    p.add_argument('--val-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--max-ticks', type=int, default=500)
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
    from run_v21_surgical_pitch_reach_climb import summarize_group
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, zero_panel_reset_noise, validate_sweep_contract,
    )
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class EvalEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    root = Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt')
    ck_base = torch.load(root / 'ppo_run02_from_v5/best_val256.pt', map_location='cpu', weights_only=False)
    cands = [
        ('TV_V32d80_V29a15', root / 'v32_wm_surgical_approach/cand_TV_V32d80_V29a15.pt'),
        ('TV_V32d80_V29a25', root / 'v32_wm_surgical_approach/cand_TV_V32d80_V29a25.pt'),
        ('TV_V32d80_V29a35', root / 'v32_wm_surgical_approach/cand_TV_V32d80_V29a35.pt'),
    ]

    val256_cases = json.loads(args.val_spec.read_text())['cases']
    exec_root = args.g07_execution_root.resolve()
    source_path = Path(ck_base['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    ab_contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    scoring_protocol = dict(protocol, _root=str(exec_root), approach_ball_scoring=ab_contract['approach_ball_scoring'], relaxed_scoring=None)
    rec_mode = resolve_contract(ck_base)[0]['recovery_gate']

    lanes = 256
    cfg = make_task_cfg(lanes, ab_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, ab_contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = EvalEnv(
        cfg, cases=val256_cases, reset_noise=noise,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=ab_contract['contact_flight_recovery'],
        relaxed_protocol=None,
        approach_ball_protocol=ab_contract['approach_ball_scoring'],
        relaxed_survival_diagnostic=False,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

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

    def summarize_ball_strict(rows_g, raws_g):
        s = summarize_group(rows_g, raws_g)
        b_str = low5 = pa_str = pb_str = 0
        lzs, spds = [], []
        for r, raw in zip(rows_g, raws_g):
            ok_rel = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
            v = raw.get('outgoing_velocity_mps') or [float('nan')] * 3
            spd = math.hypot(*v) if all(map(math.isfinite, v)) else 0.0
            vz = float(v[2]) if (len(v) > 2 and math.isfinite(v[2])) else 1.0
            if r['string']:
                spds.append(spd)
            if ok_rel:
                if spd >= 5.0 and vz < 0.0:
                    b_str += 1
                    if str(r.get('case_id', '')).startswith('A-'):
                        pa_str += 1
                    else:
                        pb_str += 1
                else:
                    low5 += 1
            _, lz = signed_string_margin_and_locz(raw.get('first_approach_contact_motion'))
            if lz is not None:
                lzs.append(lz * 1000.0)
        s.update(
            b_str=b_str, low5=low5, pa_str=pa_str, pb_str=pb_str,
            med_lz_mm=round(float(sorted(lzs)[len(lzs)//2]), 1) if lzs else 0.0,
            spd_med=round(float(sorted(spds)[len(spds)//2]), 2) if spds else 0.0,
        )
        return s

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(ck_base['actor'], strict=True)
    actor.configure_approach_gate(0.25)
    actor.eval()
    m_e = actor.actor

    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
            if rg.ndim == 1:
                rg = rg[:, None]
            norm = m_e.normalizer(p_obs)
            ag = actor.approach_action_gate(p_obs)
            act = (m_e.base(norm) + rg * m_e.recovery(norm) * m_e.recovery_scale + ag * m_e.approach(norm) * m_e.approach_scale).clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(ag)
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V32 Screen] Snapshot tick {args.snapshot_tick} in {time.perf_counter()-t0:.1f}s', flush=True)

    out = {}
    for nm, pth in cands:
        t_v = time.perf_counter()
        ck = torch.load(pth, map_location='cpu', weights_only=False)
        actor.load_state_dict(ck['actor'], strict=True)
        actor.eval()
        snapshot.restore(env)
        env.cases = val256_cases
        p_obs = obs_snap.clone()
        first, cursor = {}, 0
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.max_ticks):
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                norm = m_e.normalizer(p_obs)
                ag = actor.approach_action_gate(p_obs)
                act = (m_e.base(norm) + rg * m_e.recovery(norm) * m_e.recovery_scale + ag * m_e.approach(norm) * m_e.approach_scale).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(ag)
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
                    env_id=ln, episode_index=0, case_id=val256_cases[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows_v = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        sv = summarize_ball_strict(rows_v, ordered_raw)
        sv['dt_s'] = round(time.perf_counter() - t_v, 1)
        sv['ckpt'] = str(pth)
        out[nm] = sv
        print(
            f"  {nm:18s} ({sv['dt_s']:.1f}s): b_rel={sv['ok']:3d}/256 [A={sv['okA']:3d} B={sv['okB']:3d}] | "
            f"b_str={sv['b_str']:3d}/256 [A={sv['pa_str']:3d} B={sv['pb_str']:3d}] (low<5={sv['low5']:2d}) | "
            f"qstr={sv['str']:3d} frm={sv['frm']:2d} lob={sv['loob']:2d} bnet={sv['bnet']} rnet={sv['rnet']} "
            f"lz={sv['med_lz_mm']:+.1f}mm spd_med={sv['spd_med']:.2f}",
            flush=True,
        )
        (args.output / 'v32_tv_physx_val256.json').write_text(json.dumps(out, indent=2) + '\n')
    os._exit(0)


if __name__ == '__main__':
    main()
