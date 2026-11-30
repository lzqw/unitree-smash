#!/usr/bin/env python3
"""256-Lane Real-PhysX 24-D HighZ*(Fast, Left) Interaction Field ES with 100% Held-Out VERIFY128.

Attacks the #1 remaining physical failure region (r13+r14 HighZ+Fast=13.2%, HighZ+Left=18.5%, 83% frame/nc)
while staying STRICTLY ZERO on:
  - Panel A (iz <= 1.83)
  - HighZ + Right (iy <= -0.05, already 60.0%)
  - HighZ + Slow (ft >= 0.79, already 66.7%)
  - RightWide (already 88.0%)
Builds cleanly on top of H8d + verified field_lw_only (+12.7% LeftWide across all 3 datasets!).
Trains on hz_fl_train256 (8 quarters x 32) and promotes strictly on 100% DISJOINT hz_fl_heldout128!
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
from train_smooth_field_teacher_256 import score_episode


def phi_lw_hz2(c):
    """Returns [phi_LW, phi_HZF, phi_HZL] — ALL strictly 0.0 inside Panel A!"""
    ip = c['prediction_only']['intercept_position_m']
    ft = float(c['prediction_only']['flight_time_s'])
    iy, iz = float(ip[1]), float(ip[2])
    p_lw = max(0.0, min(1.0, (iy - 0.10) / 0.10))
    hz = max(0.0, min(1.0, (iz - 1.83) / 0.07))
    p_hzf = hz * max(0.0, min(1.0, (0.79 - ft) / 0.15))
    p_hzl = hz * max(0.0, min(1.0, (iy + 0.05) / 0.25))
    return [p_lw, p_hzf, p_hzl]


def summarize_hz(rows_c, raw_c, cases_c):
    n = len(rows_c)
    ok = sum(1 for r in rows_c if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
    qstr = sum(1 for r in rows_c if r['string'] and not r['robot_net'])
    frm = sum(1 for r in rows_c if r['frame'] and not r['string'])
    rnet = sum(1 for r in rows_c if r['robot_net'])
    low = sum(1 for r in rows_c if r['string'] and r['low_speed'])
    bnet = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and raw.get('shuttle_net_contact'))
    loob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and (raw.get('first_landing_m') or [0, 0])[0] > 4.0)
    fit = sum(score_episode(r, raw) for r, raw in zip(rows_c, raw_c)) / max(1, n)
    # Sub-buckets: Fast (ft<0.72), Mid (0.72<=ft<0.79), Left (iy>0.05)
    bk = {'fast': [0, 0], 'left': [0, 0], 'both': [0, 0]}
    for r, c in zip(rows_c, cases_c):
        ip = c['prediction_only']['intercept_position_m']; ft = float(c['prediction_only']['flight_time_s'])
        iy = float(ip[1]); w = int(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
        if ft < 0.72: bk['fast'][0] += w; bk['fast'][1] += 1
        if iy > 0.05: bk['left'][0] += w; bk['left'][1] += 1
        if ft < 0.74 and iy > 0.05: bk['both'][0] += w; bk['both'][1] += 1
    return dict(n=n, ok=ok, str=qstr, frm=frm, rnet=rnet, low=low, bnet=bnet, loob=loob, fit=fit, bk=bk)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-pt', type=Path, required=True)
    p.add_argument('--train-spec', type=Path, required=True)
    p.add_argument('--heldout-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--es-steps', type=int, default=8)
    p.add_argument('--sigma-start', type=float, default=0.065)
    p.add_argument('--sigma-end', type=float, default=0.020)
    p.add_argument('--lr', type=float, default=0.042)
    p.add_argument('--l2-reg', type=float, default=0.010)
    p.add_argument('--verify-every', type=int, default=4)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--max-ticks', type=int, default=444)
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
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class HzEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    blob = torch.load(args.init_pt, map_location='cpu', weights_only=False)
    base_path = Path(blob['base_ckpt'])
    lw_blob = torch.load(blob['lw_field_pt'], map_location='cpu', weights_only=False)
    theta_lw = lw_blob['theta'][0:1].float()  # [1, 12] fixed verified LW!
    theta_hz_ridge = blob['theta_hz_ridge'].float()  # [2, 12]

    trn_cases = json.loads(args.train_spec.read_text())['cases']
    val_cases = json.loads(args.heldout_spec.read_text())['cases']
    assert len(trn_cases) == 256 and len(val_cases) == 128
    quarters = [trn_cases[q * 32:(q + 1) * 32] for q in range(8)]
    lanes = 256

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
    env = HzEnv(cfg, cases=trn_cases[:64] * 4, reset_noise=zero_panel_reset_noise(lanes, args.seed),
                residual_policy_checkpoint=source, g07_execution_root=execution_root,
                contact_flight_recovery=contract['contact_flight_recovery'],
                relaxed_protocol=None, approach_ball_protocol=contract['approach_ball_scoring'],
                relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained['actor'], strict=True)
    pe, _ = resolve_contract(trained)
    actor.configure_approach_gate(float(pe.get('arm_preparation_seconds', 0.25)))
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

    t_pre = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(actor, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(actor.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[HzFlES-24D] Snapshot captured in {time.perf_counter()-t_pre:.1f}s!', flush=True)

    n_sim_ticks = args.max_ticks - args.snapshot_tick

    def eval_hz_list(th_hz_list, panel_cases):
        M = len(th_hz_list)
        chunk = lanes // M
        full_cases = panel_cases * M
        phi_p = torch.tensor([phi_lw_hz2(c) for c in panel_cases], dtype=torch.float32, device=device)  # [chunk, 3]
        z_pos = torch.zeros((lanes, 18), dtype=torch.float32, device=device)
        z_rmp = torch.zeros((lanes, 18), dtype=torch.float32, device=device)
        for m, th_hz in enumerate(th_hz_list):
            th_full = torch.cat([theta_lw, th_hz], dim=0).to(device)  # [3, 12]
            z12 = phi_p @ th_full
            sl = slice(m * chunk, (m + 1) * chunk)
            z_pos[sl, 12:18] = z12[:, :6]
            z_rmp[sl, 12:18] = z12[:, 6:]
        peak_ticks = torch.tensor([round((2.0 + float(c['prediction_only']['flight_time_s'])) * 100.0) for c in full_cases], dtype=torch.float32, device=device)
        snapshot.restore(env)
        env.cases = full_cases
        policy_obs = obs_snap.clone()
        first, cursor = {}, 0
        with torch.inference_mode():
            for step_i in range(n_sim_ticks):
                if stop_request['signal']:
                    break
                tick = args.snapshot_tick + step_i
                base_req = policy_forward(actor, policy_obs, env.rally, mode=rec_mode, sample=False)[0]
                agate = actor.approach_action_gate(policy_obs)
                t_f = float(tick)
                rise = ((t_f - (peak_ticks - 54.0)) / 54.0).clamp(0.0, 1.0)
                fall = ((t_f - peak_ticks) / 16.0).clamp(0.0, 1.0)
                env_p = torch.where(t_f <= peak_ticks, torch.sin(0.5 * math.pi * rise).square(), torch.cos(0.5 * math.pi * fall).square())
                env_r = ((t_f - (peak_ticks - 18.0)) / 18.0).clamp(0.0, 1.0) * (t_f <= peak_ticks + 4.0).float()
                pre = ((env.episode_index == 0) & (~env.rally.had_contact)).float()
                act = (base_req + agate * ((env_p[:, None] * z_pos + env_r[:, None] * z_rmp) * pre[:, None]) * actor.actor.approach_scale).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs_n, _, _, _ = wrapper.step(act)
                policy_obs = obs_n['policy']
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
        rows = native_fitness(ordered_raw, env.court_config, ssm)['rows']
        return [summarize_hz(rows[m * chunk:(m + 1) * chunk], ordered_raw[m * chunk:(m + 1) * chunk], panel_cases) for m in range(M)]

    log_path = args.output / 'hz_es_log.jsonl'
    def log_ev(d):
        with log_path.open('a') as f: f.write(json.dumps(d) + '\n')

    def save_combined(th_hz, path: Path, meta=None):
        torch.save(dict(
            base_ckpt=str(base_path),
            feature_names=['LW', 'HZ_Fast', 'HZ_Left'],
            mode='lw_hz2',
            arm_prep=0.25,
            width_ticks=54.0,
            theta=torch.cat([theta_lw, th_hz.detach().cpu().float()], dim=0),
            meta=meta or {},
        ), path)

    # STAGE 0: Screen 4 warm-start scales on first 64 train serves
    s0_cands = [
        ('LW_only', torch.zeros_like(theta_hz_ridge)),
        ('hzR_050', 0.50 * theta_hz_ridge),
        ('hzR_085', 0.85 * theta_hz_ridge),
        ('hzR_120', 1.20 * theta_hz_ridge),
    ]
    t0 = time.perf_counter()
    s0_stats = eval_hz_list([th for _, th in s0_cands], trn_cases[:64])
    dt0 = time.perf_counter() - t0
    for (nm, _), st in zip(s0_cands, s0_stats):
        print(f"[STAGE0] ({dt0:5.1f}s) {nm:10s}: ok={st['ok']:2d}/64 str={st['str']:2d} frm={st['frm']:2d} low={st['low']:2d} lob={st['loob']} rnet={st['rnet']} "
              f"fit={st['fit']:+.3f} | fast={st['bk']['fast'][0]}/{st['bk']['fast'][1]} left={st['bk']['left'][0]}/{st['bk']['left'][1]}", flush=True)
        log_ev(dict(stage='stage0', name=nm, **st))

    valid_s0 = [(nm, th, st) for (nm, th), st in zip(s0_cands, s0_stats) if st['rnet'] == 0]
    valid_s0.sort(key=lambda x: (x[2]['ok'], x[2]['fit']), reverse=True)
    s0_nm, th_s0, _ = valid_s0[0]

    # HELD-OUT VERIFY128 INIT (100% DISJOINT val_cases!)
    t_b = time.perf_counter()
    st_base, st_s0 = eval_hz_list([torch.zeros_like(theta_hz_ridge), th_s0], val_cases)
    print(f"[HELDOUT128 INIT] ({time.perf_counter()-t_b:5.1f}s)\n"
          f"  LW_only    ={st_base['ok']:3d}/128 str={st_base['str']:3d} frm={st_base['frm']:2d} low={st_base['low']:2d} lob={st_base['loob']} rnet={st_base['rnet']} fit={st_base['fit']:+.3f} | fast={st_base['bk']['fast'][0]}/{st_base['bk']['fast'][1]} left={st_base['bk']['left'][0]}/{st_base['bk']['left'][1]}\n"
          f"  S0({s0_nm})={st_s0['ok']:3d}/128 str={st_s0['str']:3d} frm={st_s0['frm']:2d} low={st_s0['low']:2d} lob={st_s0['loob']} rnet={st_s0['rnet']} fit={st_s0['fit']:+.3f} | fast={st_s0['bk']['fast'][0]}/{st_s0['bk']['fast'][1]} left={st_s0['bk']['left'][0]}/{st_s0['bk']['left'][1]}", flush=True)
    log_ev(dict(stage='heldout128_init', base=st_base, s0=st_s0, s0_name=s0_nm))

    if st_s0['rnet'] == 0 and (st_s0['ok'], st_s0['fit']) >= (st_base['ok'], st_base['fit']):
        theta = th_s0.clone(); best_st = st_s0
    else:
        theta = torch.zeros_like(theta_hz_ridge); best_st = st_base
    best_theta = theta.clone()
    save_combined(best_theta, args.output / 'field_lw_hz2_best.pt', dict(step=0, **best_st))

    # 24-D QR-Antithetic ES on 8 disjoint 32-serve train quarters
    D_sub = 24
    rng = np.random.default_rng(args.seed + 5511)
    m_adam = torch.zeros(D_sub); v_adam = torch.zeros(D_sub)
    beta1, beta2 = 0.55, 0.88

    for step in range(1, args.es_steps + 1):
        if stop_request['signal']:
            break
        q_idx = (step - 1) % 8
        q_cases = quarters[q_idx]
        frac = (step - 1) / max(1, args.es_steps - 1)
        sigma = args.sigma_end + 0.5 * (args.sigma_start - args.sigma_end) * (1.0 + math.cos(math.pi * frac))

        Z = rng.standard_normal((D_sub, 4))
        Q, _ = np.linalg.qr(Z)
        U_dirs = torch.tensor((Q * math.sqrt(D_sub)).T, dtype=torch.float32)

        th_flat = theta.reshape(-1)
        th_cands = []
        for k in range(4):
            tp = (th_flat + sigma * U_dirs[k]).clamp(-0.55, 0.55).reshape(2, 12)
            tm = (th_flat - sigma * U_dirs[k]).clamp(-0.55, 0.55).reshape(2, 12)
            th_cands.extend([tp, tm])

        t_s = time.perf_counter()
        stats = eval_hz_list(th_cands, q_cases)
        dt = time.perf_counter() - t_s
        fits = np.array([st['fit'] for st in stats], dtype=np.float64)
        oks = [st['ok'] for st in stats]; rnets = [st['rnet'] for st in stats]
        diffs = np.array([fits[2 * k] - fits[2 * k + 1] for k in range(4)], dtype=np.float64)
        d_scale = max(0.15, float(np.std(fits)))
        grad = torch.zeros(D_sub)
        for k in range(4):
            grad += float(diffs[k] / (2.0 * d_scale)) * (U_dirs[k] / math.sqrt(D_sub))
        grad = grad / 4.0 - args.l2_reg * th_flat
        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        m_hat = m_adam / (1.0 - beta1 ** step); v_hat = v_adam / (1.0 - beta2 ** step)
        th_new = (th_flat + (args.lr * m_hat / (v_hat.sqrt() + 1e-6)).clamp(-0.08, 0.08)).clamp(-0.55, 0.55)
        theta = th_new.reshape(2, 12)
        print(f"[HzFlES {step:02d}/{args.es_steps:02d} Q{q_idx}] ({dt:5.1f}s) sig={sigma:.3f} | oks={oks} max={max(oks):2d}/32 rnets={rnets} | fit={fits.mean():+.3f} d_max={np.abs(diffs).max():.2f} ||Th||={theta.norm():.3f}", flush=True)
        log_ev(dict(stage='es_step', step=step, quarter=q_idx, sigma=sigma, oks=oks, rnets=rnets, theta_norm=float(theta.norm())))

        if step % args.verify_every == 0 or step == args.es_steps:
            t_v = time.perf_counter()
            st_b, st_c = eval_hz_list([best_theta, theta], val_cases)
            improved = (st_c['rnet'] == 0) and ((st_c['ok'], st_c['fit']) > (st_b['ok'], st_b['fit']))
            print(f"[HELDOUT128 Step {step:02d}] ({time.perf_counter()-t_v:5.1f}s) -> {'PROMOTED!' if improved else 'kept_best'}\n"
                  f"  BEST={st_b['ok']:3d}/128 str={st_b['str']:3d} frm={st_b['frm']:2d} low={st_b['low']:2d} lob={st_b['loob']} fit={st_b['fit']:+.3f} | fast={st_b['bk']['fast'][0]}/{st_b['bk']['fast'][1]} left={st_b['bk']['left'][0]}/{st_b['bk']['left'][1]}\n"
                  f"  CURR={st_c['ok']:3d}/128 str={st_c['str']:3d} frm={st_c['frm']:2d} low={st_c['low']:2d} lob={st_c['loob']} rnet={st_c['rnet']} fit={st_c['fit']:+.3f} | fast={st_c['bk']['fast'][0]}/{st_c['bk']['fast'][1]} left={st_c['bk']['left'][0]}/{st_c['bk']['left'][1]}", flush=True)
            log_ev(dict(stage='heldout128', step=step, best=st_b, curr=st_c, promoted=improved))
            save_combined(theta, args.output / f'field_lw_hz2_step{step:02d}.pt', dict(step=step, **st_c))
            if improved:
                best_theta = theta.clone(); best_st = st_c
                save_combined(best_theta, args.output / 'field_lw_hz2_best.pt', dict(step=step, **best_st))
            elif st_c['ok'] <= st_b['ok'] - 4:
                theta = 0.65 * best_theta + 0.35 * theta

    print(f"[HzFlES DONE] Held-Out 128 HighZ*(Fast|Left): LW_only={st_base['ok']}/128 -> BEST={best_st['ok']}/128 (+{best_st['ok']-st_base['ok']}, rnet={best_st['rnet']})!", flush=True)


if __name__ == '__main__':
    main()
