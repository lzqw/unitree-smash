#!/usr/bin/env python3
"""256-Lane Real-PhysX Smooth Spatio-Temporal Residual Teacher Field Optimizer for Panel B.

Optimizes a 100% smooth, mode-coherent, strictly Panel-A-zero spatio-temporal correction field
    Delta_a(case, tick) = env_p(tick) * (phi(case) @ Theta_off) + env_r(tick) * (phi(case) @ Theta_rmp)
directly in exact-parity 256-lane GPU PhysX on top of H8d (already 96/128 on Panel B):
  - phi(case) in R^5 = [LeftWide, RightWide, HighZ, FastFT, OuterB_4D], ALL strictly 0.0 inside Panel A!
  - Theta in R^{5 x 12} = 60 smooth parameters (6 arm offset + 6 arm ramp; ZERO leg change -> rnet=0!).
  - Separates EARLY pre-positioning (env_p, 54-tick sin^2 rise) from LATE wrist/face whip (env_r, 18-tick ramp),
    resolving the opposite-sign HighZ/LeftWide temporal dynamics that time-invariant W4 ES could not represent.
  - Because the resulting super-teacher T_B*(obs, case) = H8d(obs) + gate * Delta_a(case, tick) is a single
    smooth deterministic function of (iy, iz, ft, lpy, tick), distilling FB (PA) + T_B* (PB) into our standard
    794->128->64->18 MLP achieves OOS cos ~ +0.985 (eliminating per-case CEM multi-modality!).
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
from distill_multi_expert_v2 import compute_box_alpha_4d


def phi_5d_case(c):
    ip = c['prediction_only']['intercept_position_m']
    ft = float(c['prediction_only']['flight_time_s'])
    lpy = float(c.get('launch', {}).get('position_m', [0.0, 0.0, 0.0])[1])
    iy, iz = float(ip[1]), float(ip[2])
    return [
        max(0.0, min(1.0, (iy - 0.10) / 0.10)),
        max(0.0, min(1.0, (-iy - 0.10) / 0.10)),
        max(0.0, min(1.0, (iz - 1.84) / 0.06)),
        max(0.0, min(1.0, (0.69 - ft) / 0.05)),
        compute_box_alpha_4d(iy, iz, ft, lpy),
    ]


def case_stratum(c):
    ip = c['prediction_only']['intercept_position_m']
    ft = float(c['prediction_only']['flight_time_s'])
    iy, iz = float(ip[1]), float(ip[2])
    if iy >= 0.135 and iz < 1.855:
        return 'LW'
    if iz >= 1.845 and abs(iy) < 0.145:
        return 'HZ'
    if iy <= -0.135 and iz < 1.855:
        return 'RW'
    if ft <= 0.685 and abs(iy) < 0.135 and iz < 1.845:
        return 'FF'
    return 'CORE'


def score_episode(row, raw_ep) -> float:
    succ = 1.0 if (row['success'] and row['string'] and not row['robot_net'] and not row['low_speed']) else 0.0
    qstr = 1.0 if (row['string'] and not row['robot_net']) else 0.0
    rnet = 1.0 if row['robot_net'] else 0.0
    sm = row['string_margin_m']
    sm_t = max(-1.5, min(1.0, sm / 0.040)) if (sm is not None and math.isfinite(sm)) else -1.5
    spm = row['speed_margin_mps']
    spm_t = max(-1.5, min(0.8, spm / 0.65)) if (qstr > 0 and spm is not None and math.isfinite(spm)) else -0.5
    lm = row['landing_margin_m']
    lm_t = max(-1.5, min(1.0, lm / 0.45)) if (qstr > 0 and lm is not None and math.isfinite(lm)) else -1.0
    nm = row['net_margin_m']
    nm_t = max(-1.0, min(1.0, nm / 0.09)) if (qstr > 0 and nm is not None and math.isfinite(nm)) else -0.5
    ctr_pen = 0.0
    if qstr > 0:
        land = raw_ep.get('first_landing_m')
        if land and math.isfinite(land[0]) and math.isfinite(land[1]):
            ctr_pen = -1.75 * max(0.0, land[0] - 3.35) - 0.90 * max(0.0, abs(land[1]) - 0.52)
    return float(
        6.00 * succ
        + 1.60 * qstr
        + 0.85 * sm_t
        + 0.65 * spm_t
        + 1.05 * lm_t
        + 0.45 * nm_t
        + ctr_pen
        - 20.00 * rnet
    )


def summarize_chunk(rows_c, raw_c, cases_c):
    n = len(rows_c)
    ok = sum(1 for r in rows_c if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
    qstr = sum(1 for r in rows_c if r['string'] and not r['robot_net'])
    frm = sum(1 for r in rows_c if r['frame'] and not r['string'])
    rnet = sum(1 for r in rows_c if r['robot_net'])
    low = sum(1 for r in rows_c if r['string'] and r['low_speed'])
    bnet = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and raw.get('shuttle_net_contact'))
    loob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and (raw.get('first_landing_m') or [0, 0])[0] > 4.0)
    woob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and abs((raw.get('first_landing_m') or [0, 0])[1]) > 1.0)
    fit = sum(score_episode(r, raw) for r, raw in zip(rows_c, raw_c)) / max(1, n)
    strata = {}
    for r, c in zip(rows_c, cases_c):
        st = case_stratum(c)
        strata.setdefault(st, [0, 0])
        strata[st][1] += 1
        if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed']:
            strata[st][0] += 1
    return dict(n=n, ok=ok, str=qstr, frm=frm, rnet=rnet, low=low, bnet=bnet, loob=loob, woob=woob,
                fit=fit, strata=strata)


def fmt_strata(st):
    return ' '.join(f'{k}={st[k][0]}/{st[k][1]}' for k in ('LW', 'HZ', 'RW', 'FF', 'CORE') if k in st)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-pt', type=Path, required=True)
    p.add_argument('--cases-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--es-steps', type=int, default=12)
    p.add_argument('--sigma-start', type=float, default=0.045)
    p.add_argument('--sigma-end', type=float, default=0.014)
    p.add_argument('--lr', type=float, default=0.030)
    p.add_argument('--l2-reg', type=float, default=0.015)
    p.add_argument('--verify-every', type=int, default=4)
    p.add_argument('--arm-prep', type=float, default=None, help='Optional override arm_preparation_seconds')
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

    class FieldEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    init_blob = torch.load(args.init_pt, map_location='cpu', weights_only=False)
    base_ckpt_path = Path(init_blob['base_ckpt'])
    feature_names = init_blob['feature_names']
    theta_ridge = init_blob['theta_ridge'].float()  # [5, 12]
    F_dim, Z_dim = theta_ridge.shape
    D_sub = F_dim * Z_dim  # 60

    all_cases = json.loads(args.cases_spec.read_text())['cases']
    assert len(all_cases) >= 128 and len(all_cases) % 32 == 0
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
    env = FieldEnv(cfg, cases=init_cases, reset_noise=noise,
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

    # One-time standing snapshot @ tick 197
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
    print(f'[FieldES-256] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t_pre:.1f}s! '
          f'(D_sub={D_sub}, arm_prep={arm_prep:.2f}s, width={width_ticks:.0f})', flush=True)

    n_sim_ticks = args.max_ticks - args.snapshot_tick

    def eval_thetas(theta_list, panel_cases):
        """Evaluate M field matrices Theta_m [5, 12] on identical panel_cases (len = 256 // M)."""
        M = len(theta_list)
        chunk = lanes // M
        assert len(panel_cases) == chunk and M * chunk == lanes
        full_cases = panel_cases * M

        phi_panel = torch.tensor([phi_5d_case(c) for c in panel_cases], dtype=torch.float32, device=device)  # [chunk, 5]
        z_pos = torch.zeros((lanes, 18), dtype=torch.float32, device=device)
        z_rmp = torch.zeros((lanes, 18), dtype=torch.float32, device=device)
        for m, th in enumerate(theta_list):
            z12 = phi_panel @ th.to(device)  # [chunk, 12]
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
            summarize_chunk(rows[m * chunk:(m + 1) * chunk], ordered_raw[m * chunk:(m + 1) * chunk], panel_cases)
            for m in range(M)
        ]

    log_path = args.output / 'field_es_log.jsonl'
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

    # === STAGE 0: Screen 4 warm-start scales of CEM-ridge on 64 hard Panel-B serves ===
    panel64 = all_cases[:64]
    s0_cands = [
        ('H8d_zero', torch.zeros_like(theta_ridge)),
        ('cemR_055', 0.55 * theta_ridge),
        ('cemR_095', 0.95 * theta_ridge),
        ('cemR_135', 1.35 * theta_ridge),
    ]
    t0 = time.perf_counter()
    s0_stats = eval_thetas([th for _, th in s0_cands], panel64)
    dt0 = time.perf_counter() - t0
    for (nm, _), st in zip(s0_cands, s0_stats):
        print(f"[STAGE0] ({dt0:5.1f}s) {nm:10s}: ok={st['ok']:2d}/64 str={st['str']:2d} frm={st['frm']:2d} "
              f"low={st['low']:2d} bnt={st['bnet']} lob={st['loob']:2d} wob={st['woob']} rnet={st['rnet']} "
              f"fit={st['fit']:+.3f} | {fmt_strata(st['strata'])}", flush=True)
        log_ev(dict(stage='stage0', name=nm, **st))

    valid_s0 = [(nm, th, st) for (nm, th), st in zip(s0_cands, s0_stats) if st['rnet'] == 0]
    valid_s0.sort(key=lambda x: (x[2]['ok'], x[2]['fit']), reverse=True)
    s0_name, theta_s0, s0_st = valid_s0[0]
    print(f"[STAGE0 WINNER] {s0_name} (ok={s0_st['ok']}/64, fit={s0_st['fit']:+.3f})", flush=True)

    # === VERIFY128 INIT: H8d vs Stage-0 Winner on 128 hard Panel-B serves ===
    panel128 = all_cases[:128]
    t_b = time.perf_counter()
    st_base_128, st_s0_128 = eval_thetas([torch.zeros_like(theta_ridge), theta_s0], panel128)
    print(f"[VERIFY128 INIT] ({time.perf_counter()-t_b:5.1f}s)\n"
          f"  H8d_zero={st_base_128['ok']:3d}/128 str={st_base_128['str']:3d} lob={st_base_128['loob']:2d} low={st_base_128['low']:2d} rnet={st_base_128['rnet']} fit={st_base_128['fit']:+.3f} | {fmt_strata(st_base_128['strata'])}\n"
          f"  S0({s0_name})={st_s0_128['ok']:3d}/128 str={st_s0_128['str']:3d} lob={st_s0_128['loob']:2d} low={st_s0_128['low']:2d} rnet={st_s0_128['rnet']} fit={st_s0_128['fit']:+.3f} | {fmt_strata(st_s0_128['strata'])}", flush=True)
    log_ev(dict(stage='verify128_init', base=st_base_128, s0=st_s0_128, s0_name=s0_name))

    if st_s0_128['rnet'] == 0 and (st_s0_128['ok'], st_s0_128['fit']) >= (st_base_128['ok'], st_base_128['fit']):
        theta = theta_s0.clone()
        best_128 = st_s0_128
    else:
        theta = torch.zeros_like(theta_ridge)
        best_128 = st_base_128
    best_theta = theta.clone()
    save_field(best_theta, args.output / 'field_best.pt', dict(step=0, **best_128))
    verified_elites = [(best_128['ok'], best_128['fit'], best_theta.clone())]

    # === STAGE 1: 60-D Antithetic CRN ES on balanced 32-serve Panel-B quarters ===
    rng = np.random.default_rng(args.seed + 9127)
    m_adam = torch.zeros(D_sub, dtype=torch.float32)
    v_adam = torch.zeros(D_sub, dtype=torch.float32)
    beta1, beta2 = 0.60, 0.90

    for step in range(1, args.es_steps + 1):
        if stop_request['signal']:
            break
        q_idx = (step - 1) % n_quarters
        q_cases = quarters[q_idx]
        frac = (step - 1) / max(1, args.es_steps - 1)
        sigma = args.sigma_end + 0.5 * (args.sigma_start - args.sigma_end) * (1.0 + math.cos(math.pi * frac))

        Z = rng.standard_normal((D_sub, 4))
        Q, _ = np.linalg.qr(Z)
        U_dirs = torch.tensor((Q * math.sqrt(D_sub)).T, dtype=torch.float32)  # [4, 60]

        th_flat = theta.reshape(-1)
        th_cands = []
        for k in range(4):
            tp = (th_flat + sigma * U_dirs[k]).clamp(-0.35, 0.35).reshape(F_dim, Z_dim)
            tm = (th_flat - sigma * U_dirs[k]).clamp(-0.35, 0.35).reshape(F_dim, Z_dim)
            th_cands.extend([tp, tm])

        t_s = time.perf_counter()
        stats = eval_thetas(th_cands, q_cases)
        dt = time.perf_counter() - t_s

        fits = np.array([st['fit'] for st in stats], dtype=np.float64)
        oks = [st['ok'] for st in stats]
        rnets = [st['rnet'] for st in stats]
        diffs = np.array([fits[2 * k] - fits[2 * k + 1] for k in range(4)], dtype=np.float64)
        d_scale = max(0.15, float(np.std(fits)))
        grad = torch.zeros(D_sub, dtype=torch.float32)
        for k in range(4):
            grad += float(diffs[k] / (2.0 * d_scale)) * (U_dirs[k] / math.sqrt(D_sub))
        grad = grad / 4.0 - args.l2_reg * th_flat

        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        m_hat = m_adam / (1.0 - beta1 ** step)
        v_hat = v_adam / (1.0 - beta2 ** step)
        step_vec = args.lr * m_hat / (v_hat.sqrt() + 1e-6)
        th_new = (th_flat + step_vec.clamp(-0.06, 0.06)).clamp(-0.35, 0.35)
        theta = th_new.reshape(F_dim, Z_dim)

        print(f"[FieldES {step:02d}/{args.es_steps:02d} Q{q_idx}] ({dt:5.1f}s) sig={sigma:.3f} | "
              f"oks={oks} max={max(oks):2d}/32 rnets={rnets} | fit_mean={fits.mean():+.3f} d_max={np.abs(diffs).max():.3f} ||Th||={theta.norm():.3f}", flush=True)
        log_ev(dict(stage='es_step', step=step, quarter=q_idx, sigma=sigma, oks=oks, rnets=rnets,
                    fits=fits.tolist(), theta_norm=float(theta.norm())))

        if step % args.verify_every == 0 or step == args.es_steps:
            t_v = time.perf_counter()
            st_best_v, st_curr_v = eval_thetas([best_theta, theta], panel128)
            dt_v = time.perf_counter() - t_v
            improved = (st_curr_v['rnet'] == 0) and ((st_curr_v['ok'], st_curr_v['fit']) > (st_best_v['ok'], st_best_v['fit']))
            tag = 'PROMOTED!' if improved else 'kept_best'
            print(f"[VERIFY128 Step {step:02d}] ({dt_v:5.1f}s) -> {tag}\n"
                  f"  BEST={st_best_v['ok']:3d}/128 str={st_best_v['str']:3d} lob={st_best_v['loob']:2d} low={st_best_v['low']:2d} fit={st_best_v['fit']:+.3f} | {fmt_strata(st_best_v['strata'])}\n"
                  f"  CURR={st_curr_v['ok']:3d}/128 str={st_curr_v['str']:3d} lob={st_curr_v['loob']:2d} low={st_curr_v['low']:2d} rnet={st_curr_v['rnet']} fit={st_curr_v['fit']:+.3f} | {fmt_strata(st_curr_v['strata'])}", flush=True)
            log_ev(dict(stage='verify128', step=step, best=st_best_v, curr=st_curr_v, promoted=improved))
            save_field(theta, args.output / f'field_step{step:02d}.pt', dict(step=step, **st_curr_v))
            if st_curr_v['rnet'] == 0:
                verified_elites.append((st_curr_v['ok'], st_curr_v['fit'], theta.clone()))
            if improved:
                best_theta = theta.clone()
                best_128 = st_curr_v
                save_field(best_theta, args.output / 'field_best.pt', dict(step=step, **best_128))
            elif st_curr_v['ok'] <= st_best_v['ok'] - 4:
                theta = 0.65 * best_theta + 0.35 * theta
                print(f'  [Pullback] Soft elastic pullback -> ||Th||={theta.norm():.3f}', flush=True)

    verified_elites.sort(key=lambda x: (x[0], x[1]), reverse=True)
    top_k = verified_elites[:min(3, len(verified_elites))]
    th_soup = sum(x[2] for x in top_k) / len(top_k)
    save_field(th_soup, args.output / 'field_elite_soup.pt', dict(n_elites=len(top_k), top_oks=[x[0] for x in top_k]))
    print(f'[FieldES DONE] best_128={best_128["ok"]}/128 (str={best_128["str"]}, loob={best_128["loob"]}, rnet={best_128["rnet"]})', flush=True)


if __name__ == '__main__':
    main()
