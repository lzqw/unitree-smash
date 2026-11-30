#!/usr/bin/env python3
"""256-Lane Real-PhysX Decoupled 4x12-D Block-Diagonal Smooth Spatio-Temporal Panel-B Teacher Field ES.

Key breakthrough over 60-D joint ES:
  - Runs FOUR independent 12-D QR-antithetic ES optimizers IN PARALLEL inside every single 256-lane pass:
      Block 0 (LeftWide,  12-D): gradient computed STRICTLY on LW serves (phi_RW=phi_HZ=phi_FF=0!)
      Block 1 (RightWide, 12-D): gradient computed STRICTLY on RW serves
      Block 2 (HighZ,     12-D): gradient computed STRICTLY on HZ serves
      Block 3 (FastFT,    12-D): gradient computed STRICTLY on FF serves
    -> 4/12 = 33.3% full-space QR coverage per stratum per step (5x higher SNR than 4/60!), ZERO cross-talk!
  - Independent Per-Stratum Promotion at every VERIFY128 check:
    Each row s in {LW, RW, HZ, FF} of best_theta is promoted independently whenever stratum s strictly improves
    with rnet==0, so gains on RW (15/16) or LW (32+/40) or HZ (24+/40) accumulate monotonically!
  - Warm-started from block-spliced verified winners (LW=S0, RW=step04/08, HZ=S0, FF=0).
  - Strictly 0.0000 inside the 4-D Panel-A box -> ZERO Panel-A interference when distilled with FB!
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
from train_smooth_field_teacher_256 import phi_5d_case, case_stratum, score_episode, fmt_strata

BLOCK_STRATA = ['LW', 'RW', 'HZ', 'FF']  # corresponds to rows 0, 1, 2, 3 of Theta [5, 12]


def summarize_chunk_with_strata_fit(rows_c, raw_c, cases_c):
    n = len(rows_c)
    ok = sum(1 for r in rows_c if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
    qstr = sum(1 for r in rows_c if r['string'] and not r['robot_net'])
    frm = sum(1 for r in rows_c if r['frame'] and not r['string'])
    rnet = sum(1 for r in rows_c if r['robot_net'])
    low = sum(1 for r in rows_c if r['string'] and r['low_speed'])
    bnet = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and raw.get('shuttle_net_contact'))
    loob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and (raw.get('first_landing_m') or [0, 0])[0] > 4.0)
    woob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and abs((raw.get('first_landing_m') or [0, 0])[1]) > 1.0)
    ep_fits = [score_episode(r, raw) for r, raw in zip(rows_c, raw_c)]
    fit = sum(ep_fits) / max(1, n)
    strata = {}
    strata_fit = {}
    strata_rnet = {}
    for r, f, c in zip(rows_c, ep_fits, cases_c):
        st = case_stratum(c)
        strata.setdefault(st, [0, 0])
        strata_fit.setdefault(st, [])
        strata_rnet.setdefault(st, 0)
        strata[st][1] += 1
        strata_fit[st].append(f)
        if r['robot_net']:
            strata_rnet[st] += 1
        if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed']:
            strata[st][0] += 1
    strata_fit_mean = {k: sum(v) / max(1, len(v)) for k, v in strata_fit.items()}
    return dict(n=n, ok=ok, str=qstr, frm=frm, rnet=rnet, low=low, bnet=bnet, loob=loob, woob=woob,
                fit=fit, strata=strata, strata_fit=strata_fit_mean, strata_rnet=strata_rnet)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--s0-pt', type=Path, required=True)
    p.add_argument('--step04-pt', type=Path, required=True)
    p.add_argument('--step08-pt', type=Path, required=True)
    p.add_argument('--cases-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--es-steps', type=int, default=8)
    p.add_argument('--sigma-start', type=float, default=0.055)
    p.add_argument('--sigma-end', type=float, default=0.018)
    p.add_argument('--lr', type=float, default=0.036)
    p.add_argument('--l2-reg', type=float, default=0.012)
    p.add_argument('--verify-every', type=int, default=4)
    p.add_argument('--arm-prep', type=float, default=None)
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

    class BlockFieldEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    b_s0 = torch.load(args.s0_pt, map_location='cpu', weights_only=False)
    b_s4 = torch.load(args.step04_pt, map_location='cpu', weights_only=False)
    b_s8 = torch.load(args.step08_pt, map_location='cpu', weights_only=False)
    base_ckpt_path = Path(b_s0['base_ckpt'])
    feature_names = b_s0['feature_names']
    th_s0 = b_s0['theta'].float()
    th_s4 = b_s4['theta'].float()
    th_s8 = b_s8['theta'].float()

    # Build clean block-spliced candidates
    th_splice_a = torch.zeros_like(th_s0)
    th_splice_a[0] = th_s0[0]          # LW=28/40
    th_splice_a[1] = th_s4[1]          # RW=15/16 (compact norm=0.268)
    th_splice_a[2] = th_s0[2]          # HZ=17/40
    th_splice_a[3] = 0.0               # FF=11/16 (H8d)
    th_splice_a[4] = 0.50 * th_s0[4]   # gentle OuterB

    th_splice_b = th_splice_a.clone()
    th_splice_b[0] = 0.5 * (th_s0[0] + th_s8[0])
    th_splice_b[1] = th_s8[1]          # RW=15/16

    th_splice_c = th_splice_a.clone()
    th_splice_c[2] = 1.40 * th_s0[2]   # stronger 2.3-sigma HighZ CEM direction!

    all_cases = json.loads(args.cases_spec.read_text())['cases']
    n_quarters = len(all_cases) // 32
    quarters = [all_cases[q * 32:(q + 1) * 32] for q in range(n_quarters)]
    lanes = 256

    execution_root = args.g07_execution_root.resolve()
    trained = torch.load(base_ckpt_path, map_location='cpu', weights_only=False,
                         mmap=zipfile.is_zipfile(base_ckpt_path))
    init_meta = trained['metadata']['init_policy_checkpoint']
    source_path = Path(init_meta['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=execution_root, root=execution_root)
    scoring_protocol = dict(protocol, _root=str(execution_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(trained, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    init_cases = all_cases[:64] * 4
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=execution_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = BlockFieldEnv(cfg, cases=init_cases, reset_noise=noise,
                        residual_policy_checkpoint=source, g07_execution_root=execution_root,
                        contact_flight_recovery=contract['contact_flight_recovery'],
                        relaxed_protocol=None,
                        approach_ball_protocol=contract['approach_ball_scoring'],
                        relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained['actor'], strict=True)
    policy_execution, _ = resolve_contract(trained)
    arm_prep = float(args.arm_prep) if args.arm_prep is not None else float(policy_execution.get('arm_preparation_seconds', 0.25))
    actor.configure_approach_gate(arm_prep)
    actor.eval()
    rec_mode = policy_execution['recovery_gate']
    width_ticks = 62.0 if arm_prep >= 0.32 else 54.0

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
    print(f'[BlockFieldES-256] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t_pre:.1f}s! '
          f'(4x12-D decoupled blocks, arm_prep={arm_prep:.2f}s)', flush=True)

    n_sim_ticks = args.max_ticks - args.snapshot_tick

    def eval_thetas(theta_list, panel_cases):
        M = len(theta_list)
        chunk = lanes // M
        assert len(panel_cases) == chunk and M * chunk == lanes
        full_cases = panel_cases * M
        phi_panel = torch.tensor([phi_5d_case(c) for c in panel_cases], dtype=torch.float32, device=device)
        z_pos = torch.zeros((lanes, 18), dtype=torch.float32, device=device)
        z_rmp = torch.zeros((lanes, 18), dtype=torch.float32, device=device)
        for m, th in enumerate(theta_list):
            z12 = phi_panel @ th.to(device)
            sl = slice(m * chunk, (m + 1) * chunk)
            z_pos[sl, 12:18] = z12[:, 0:6]
            z_rmp[sl, 12:18] = z12[:, 6:12]
        peak_ticks = torch.tensor(
            [round((2.0 + float(c['prediction_only']['flight_time_s'])) * 100.0) for c in full_cases],
            dtype=torch.float32, device=device,
        )
        snapshot.restore(env)
        env.cases = full_cases
        policy_obs = obs_snap.clone()
        first = {}
        cursor = 0
        with torch.inference_mode():
            for step_i in range(n_sim_ticks):
                if stop_request['signal']:
                    break
                tick = args.snapshot_tick + step_i
                base_req = policy_forward(actor, policy_obs, env.rally, mode=rec_mode, sample=False)[0]
                agate = actor.approach_action_gate(policy_obs)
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
        rows = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        return [
            summarize_chunk_with_strata_fit(rows[m * chunk:(m + 1) * chunk], ordered_raw[m * chunk:(m + 1) * chunk], panel_cases)
            for m in range(M)
        ]

    log_path = args.output / 'block_es_log.jsonl'
    def log_ev(d):
        with log_path.open('a') as f:
            f.write(json.dumps(d) + '\n')

    def save_field(th_mat, path: Path, meta_extra=None):
        torch.save(dict(
            base_ckpt=str(base_ckpt_path),
            feature_names=feature_names,
            arm_prep=arm_prep,
            width_ticks=width_ticks,
            theta=th_mat.detach().cpu().float(),
            meta=meta_extra or {},
        ), path)

    # === STAGE 0: Screen spliced warm-starts on 64 hard Panel-B serves ===
    panel64 = all_cases[:64]
    s0_cands = [
        ('H8d_zero', torch.zeros_like(th_s0)),
        ('Splice_A', th_splice_a),
        ('Splice_B', th_splice_b),
        ('Splice_HZ14', th_splice_c),
    ]
    t0 = time.perf_counter()
    s0_stats = eval_thetas([th for _, th in s0_cands], panel64)
    dt0 = time.perf_counter() - t0
    for (nm, _), st in zip(s0_cands, s0_stats):
        print(f"[STAGE0] ({dt0:5.1f}s) {nm:12s}: ok={st['ok']:2d}/64 str={st['str']:2d} low={st['low']:2d} lob={st['loob']:2d} rnet={st['rnet']} "
              f"fit={st['fit']:+.3f} | {fmt_strata(st['strata'])}", flush=True)
        log_ev(dict(stage='stage0', name=nm, **st))

    # Pick per-stratum best row from Stage 0 directly!
    th_init = th_splice_a.clone()
    for b_idx, st_name in enumerate(BLOCK_STRATA):
        best_r = max(
            [(st['strata'][st_name][0], st['strata_fit'][st_name], th[b_idx], nm)
             for (nm, th), st in zip(s0_cands, s0_stats) if st['strata_rnet'][st_name] == 0],
            key=lambda x: (x[0], x[1]),
        )
        th_init[b_idx] = best_r[2].clone()
        print(f"  [S0 Block {st_name}] picked {best_r[3]} ({best_r[0]}/{s0_stats[0]['strata'][st_name][1]}, fit={best_r[1]:+.3f})", flush=True)

    # === VERIFY128 INIT: H8d_zero vs Per-Block Spliced Init ===
    panel128 = all_cases[:128]
    t_b = time.perf_counter()
    st_base, st_init = eval_thetas([torch.zeros_like(th_s0), th_init], panel128)
    print(f"[VERIFY128 INIT] ({time.perf_counter()-t_b:5.1f}s)\n"
          f"  H8d_zero  ={st_base['ok']:3d}/128 str={st_base['str']:3d} lob={st_base['loob']:2d} low={st_base['low']:2d} rnet={st_base['rnet']} fit={st_base['fit']:+.3f} | {fmt_strata(st_base['strata'])}\n"
          f"  S0_Spliced={st_init['ok']:3d}/128 str={st_init['str']:3d} lob={st_init['loob']:2d} low={st_init['low']:2d} rnet={st_init['rnet']} fit={st_init['fit']:+.3f} | {fmt_strata(st_init['strata'])}", flush=True)
    log_ev(dict(stage='verify128_init', base=st_base, init=st_init))

    # Initialize per-block best tracker!
    best_theta = th_init.clone()
    best_block_score = {}
    for b_idx, st_name in enumerate(BLOCK_STRATA):
        if st_init['strata_rnet'][st_name] == 0 and (st_init['strata'][st_name][0], st_init['strata_fit'][st_name]) >= (st_base['strata'][st_name][0], st_base['strata_fit'][st_name]):
            best_block_score[st_name] = (st_init['strata'][st_name][0], st_init['strata_fit'][st_name])
        else:
            best_theta[b_idx] = 0.0
            best_block_score[st_name] = (st_base['strata'][st_name][0], st_base['strata_fit'][st_name])
    theta = best_theta.clone()
    save_field(best_theta, args.output / 'block_field_best.pt', dict(step=0, **st_init))

    # === STAGE 1: 4x12-D Parallel Block-Diagonal QR-Antithetic ES ===
    rng = np.random.default_rng(args.seed + 31415)
    m_adam = torch.zeros((4, 12), dtype=torch.float32)
    v_adam = torch.zeros((4, 12), dtype=torch.float32)
    beta1, beta2 = 0.55, 0.88

    for step in range(1, args.es_steps + 1):
        if stop_request['signal']:
            break
        q_idx = (step - 1) % n_quarters
        q_cases = quarters[q_idx]
        frac = (step - 1) / max(1, args.es_steps - 1)
        sigma = args.sigma_end + 0.5 * (args.sigma_start - args.sigma_end) * (1.0 + math.cos(math.pi * frac))

        # 4 independent QR-orthogonalized bases in R^12 (4/12 = 33.3% coverage per stratum per step!)
        U_blocks = []
        for _ in range(4):
            Z = rng.standard_normal((12, 4))
            Q, _ = np.linalg.qr(Z)
            U_blocks.append(torch.tensor((Q * math.sqrt(12.0)).T, dtype=torch.float32))  # [4, 12]

        th_cands = []
        for k in range(4):
            tp = theta.clone()
            tm = theta.clone()
            for b_idx in range(4):
                tp[b_idx] = (theta[b_idx] + sigma * U_blocks[b_idx][k]).clamp(-0.38, 0.38)
                tm[b_idx] = (theta[b_idx] - sigma * U_blocks[b_idx][k]).clamp(-0.38, 0.38)
            th_cands.extend([tp, tm])

        t_s = time.perf_counter()
        stats = eval_thetas(th_cands, q_cases)
        dt = time.perf_counter() - t_s

        # Compute 4 DECOUPLED gradients strictly from each block's own stratum serves!
        block_logs = []
        for b_idx, st_name in enumerate(BLOCK_STRATA):
            s_fits = np.array([st['strata_fit'][st_name] for st in stats], dtype=np.float64)
            s_oks = [st['strata'][st_name][0] for st in stats]
            diffs = np.array([s_fits[2 * k] - s_fits[2 * k + 1] for k in range(4)], dtype=np.float64)
            d_scale = max(0.15, float(np.std(s_fits)))
            grad = torch.zeros(12, dtype=torch.float32)
            for k in range(4):
                grad += float(diffs[k] / (2.0 * d_scale)) * (U_blocks[b_idx][k] / math.sqrt(12.0))
            grad = grad / 4.0 - args.l2_reg * theta[b_idx]
            m_adam[b_idx] = beta1 * m_adam[b_idx] + (1.0 - beta1) * grad
            v_adam[b_idx] = beta2 * v_adam[b_idx] + (1.0 - beta2) * (grad * grad)
            m_hat = m_adam[b_idx] / (1.0 - beta1 ** step)
            v_hat = v_adam[b_idx] / (1.0 - beta2 ** step)
            step_vec = args.lr * m_hat / (v_hat.sqrt() + 1e-6)
            theta[b_idx] = (theta[b_idx] + step_vec.clamp(-0.07, 0.07)).clamp(-0.38, 0.38)
            block_logs.append(f"{st_name}:max={max(s_oks)}/{stats[0]['strata'][st_name][1]}(d={np.abs(diffs).max():.2f})")

        oks_all = [st['ok'] for st in stats]
        rnets_all = [st['rnet'] for st in stats]
        print(f"[BlockES {step:02d}/{args.es_steps:02d} Q{q_idx}] ({dt:5.1f}s) sig={sigma:.3f} | oks={oks_all} rnets={rnets_all} | "
              + ' '.join(block_logs), flush=True)
        log_ev(dict(stage='es_step', step=step, quarter=q_idx, sigma=sigma, oks=oks_all, rnets=rnets_all))

        if step % args.verify_every == 0 or step == args.es_steps:
            t_v = time.perf_counter()
            st_best_v, st_curr_v = eval_thetas([best_theta, theta], panel128)
            dt_v = time.perf_counter() - t_v
            promoted_blocks = []
            for b_idx, st_name in enumerate(BLOCK_STRATA):
                b_sc = (st_best_v['strata'][st_name][0], st_best_v['strata_fit'][st_name])
                c_sc = (st_curr_v['strata'][st_name][0], st_curr_v['strata_fit'][st_name])
                if st_curr_v['strata_rnet'][st_name] == 0 and c_sc > b_sc:
                    best_theta[b_idx] = theta[b_idx].clone()
                    best_block_score[st_name] = c_sc
                    promoted_blocks.append(f"{st_name}:{b_sc[0]}->{c_sc[0]}")
                elif c_sc[0] <= b_sc[0] - 2:
                    # Pull back ONLY regressed block!
                    theta[b_idx] = 0.65 * best_theta[b_idx] + 0.35 * theta[b_idx]
            print(f"[VERIFY128 Step {step:02d}] ({dt_v:5.1f}s) PROMOTED_BLOCKS={promoted_blocks}\n"
                  f"  BEST={st_best_v['ok']:3d}/128 str={st_best_v['str']:3d} lob={st_best_v['loob']:2d} low={st_best_v['low']:2d} fit={st_best_v['fit']:+.3f} | {fmt_strata(st_best_v['strata'])}\n"
                  f"  CURR={st_curr_v['ok']:3d}/128 str={st_curr_v['str']:3d} lob={st_curr_v['loob']:2d} low={st_curr_v['low']:2d} rnet={st_curr_v['rnet']} fit={st_curr_v['fit']:+.3f} | {fmt_strata(st_curr_v['strata'])}", flush=True)
            log_ev(dict(stage='verify128', step=step, best=st_best_v, curr=st_curr_v, promoted_blocks=promoted_blocks))
            save_field(theta, args.output / f'block_field_step{step:02d}.pt', dict(step=step, **st_curr_v))
            save_field(best_theta, args.output / 'block_field_best.pt', dict(step=step, promoted_blocks=promoted_blocks))

    # Final paired verification of H8d_zero vs assembled best_theta!
    t_f = time.perf_counter()
    st_h8_f, st_best_f = eval_thetas([torch.zeros_like(th_s0), best_theta], panel128)
    print(f"[FINAL VERIFY128] ({time.perf_counter()-t_f:5.1f}s)\n"
          f"  H8d_zero  ={st_h8_f['ok']:3d}/128 str={st_h8_f['str']:3d} lob={st_h8_f['loob']:2d} low={st_h8_f['low']:2d} rnet={st_h8_f['rnet']} fit={st_h8_f['fit']:+.3f} | {fmt_strata(st_h8_f['strata'])}\n"
          f"  BLOCK_BEST={st_best_f['ok']:3d}/128 str={st_best_f['str']:3d} lob={st_best_f['loob']:2d} low={st_best_f['low']:2d} rnet={st_best_f['rnet']} fit={st_best_f['fit']:+.3f} | {fmt_strata(st_best_f['strata'])}", flush=True)
    log_ev(dict(stage='final_verify128', base=st_h8_f, best=st_best_f))
    save_field(best_theta, args.output / 'block_field_best.pt', dict(stage='final', **st_best_f))
    print(f"[BlockFieldES DONE] H8d={st_h8_f['ok']}/128 -> BLOCK_BEST={st_best_f['ok']}/128 (+{st_best_f['ok']-st_h8_f['ok']} net Panel-B wins, rnet={st_best_f['rnet']})!", flush=True)


if __name__ == '__main__':
    main()
