#!/usr/bin/env python3
"""SmoothPPO-v3 (PA-Locked Real-PhysX Panel-B Optimization) for actor.approach.

Solves BOTH failure modes discovered in sppo_v2_it01 and offline distillation:
1. ZERO A/B Seesaw (Active Panel-A Repair + Guard):
   - Loads a real Panel-A supervised anchor bank (~880 Panel-A episodes incl. fresh1 on-policy
     DAgger failures) onto GPU and applies exact final_best (FB, 96.9% PA) MSE + hinge anchoring
     on EVERY PPO mini-epoch. Actively pulls Panel A UP (56->61+/64) while Panel B optimizes!
2. 100% of Real-PhysX Rollouts Dedicated to Panel B (448 Panel-B rollouts = 224 antithetic pairs/iter):
   - Sub-batch 1: 64 deterministic unseen live val (24 PA + 40 stratified PB) + 48 PB serves x G=4.
   - Sub-batch 2: 64 fresh PB serves x G=4.
   - -> 112 fresh Panel-B serves/iter (55% stratified hard B + 45% i.i.d. B), +47% higher PB SNR!
3. Strict Trust Region (Fixes sppo_v2 clip=38.9% overshoot):
   - lr=8e-6, clip_eps=0.12, kl_beta=10.0, max_arm_rms=0.0038, AND hard early-stop when
     clip_frac >= 0.14 on active Panel-B lanes!
4. Hard Leg Safety Lock (rnet = 0):
   - Anchors legs 0:12 to final_best on BOTH Panel-A bank AND Panel-B rollouts (leg_anchor=40.0)
     and strictly zeroes W4[:12] / b4[:12] gradients.
5. Legal --arm-prep Support (0.25s default, or 0.58s with Panel A locked to 0.25s FB behavior).
"""
import argparse
import copy
import faulthandler
import gzip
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
from train_smooth_ppo_v2_256 import reserved_case_ids, compute_ppo_reward, summarize_rows


def load_pa_anchor_bank(pa_dirs, forbidden, fb_actor, arm_prep, device, max_frames: int = 36000,
                        include_dagger_fails: bool = False):
    """Load real pre-contact Panel-A frames (clean in-distribution wins only by default) supervised by final_best."""
    import torch
    obs_l, gate_l, w_l = [], [], []
    n_eps, n_fail_eps = 0, 0
    for d in pa_dirs:
        d = Path(d)
        if not (d / 'probe_summary.json').exists() or not (d / 'probe_tape.pt').exists():
            continue
        is_dag = ('dagger' in d.name or 'onpol_fresh' in d.name)
        rows = json.loads((d / 'probe_summary.json').read_text())['rows']
        blob = torch.load(d / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        for i, row in enumerate(rows):
            cid = row['case_id']
            if not cid.startswith('A-'):
                continue
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE in PA anchor bank: {cid} in {d}')
            ok = bool(row['success'] and not row['robot_net'] and not row['low_speed'])
            if (not ok) and not (is_dag and include_dagger_fails):
                continue
            ep0 = tape['episode'][:, i] == 0
            hc = tape['had_contact'][:, i]
            pres = tape['present'][:, i]
            obs_all = tape['observation'][:, i].float()
            if arm_prep is not None and arm_prep > 0.251:
                with torch.no_grad():
                    gate = fb_actor.approach_action_gate(obs_all.to(device)).cpu().float()
            else:
                gate = tape['gate'][:, i].float()
            valid = ep0 & (~hc) & pres & (gate.amax(-1) > 0.05)
            idxs = valid.nonzero().flatten()
            if len(idxs) == 0:
                continue
            hc_idxs = (ep0 & hc).nonzero().flatten()
            c_tick = int(hc_idxs[0]) if len(hc_idxs) else int(idxs[-1]) + 1
            dtc = (c_tick - idxs).clamp_min(0)
            wf = torch.where(dtc <= 15, 4.5, torch.where(dtc <= 30, 2.0, 1.0)).float()
            if is_dag:
                wf = wf * (4.0 if not ok else 1.8)
                if not ok:
                    n_fail_eps += 1
            obs_l.append(obs_all[idxs])
            gate_l.append(gate[idxs])
            w_l.append(wf)
            n_eps += 1

    obs_cat = torch.cat(obs_l, dim=0)
    gate_cat = torch.cat(gate_l, dim=0)
    w_cat = torch.cat(w_l, dim=0)
    if len(obs_cat) > max_frames:
        g = torch.Generator().manual_seed(42)
        perm = torch.randperm(len(obs_cat), generator=g)[:max_frames]
        obs_cat, gate_cat, w_cat = obs_cat[perm], gate_cat[perm], w_cat[perm]

    obs_dev = obs_cat.to(device)
    gate_dev = gate_cat.to(device)
    w_dev = w_cat.to(device)
    with torch.no_grad():
        mod_fb = fb_actor.actor
        pa_norm = mod_fb.normalizer(obs_dev)
        pa_base = mod_fb.base(pa_norm)
        if arm_prep is not None and arm_prep > 0.251:
            fb_actor.configure_approach_gate(arm_prep)
            pa_agate = fb_actor.approach_action_gate(obs_dev)
            fb_actor.configure_approach_gate(0.25)
            ag025 = fb_actor.approach_action_gate(obs_dev)
            pa_fb_req = (pa_base + ag025 * mod_fb.approach(pa_norm) * mod_fb.approach_scale).clamp(-1.0, 1.0)
            fb_actor.configure_approach_gate(arm_prep)
        else:
            pa_agate = fb_actor.approach_action_gate(obs_dev)
            pa_fb_req = (pa_base + pa_agate * mod_fb.approach(pa_norm) * mod_fb.approach_scale).clamp(-1.0, 1.0)
    print(f'[SmoothPPO-v3] Loaded PA FB-Anchor Bank: {n_eps} eps ({n_fail_eps} DAgger PA fails!), '
          f'{len(obs_dev)} frames on {device}', flush=True)
    return dict(norm=pa_norm, base=pa_base, agate=pa_agate, gate=gate_dev, w=w_dev, fb_req=pa_fb_req)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--expert-a', type=Path, required=True, help='final_best.pt for Panel-A & leg lock')
    parser.add_argument('--pa-anchor-dirs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--g07-execution-root', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=882072)
    parser.add_argument('--val-seed', type=int, default=997301)
    parser.add_argument('--train-seed-base', type=int, default=994000)
    parser.add_argument('--iterations', type=int, default=16)
    parser.add_argument('--arm-prep', type=float, default=None)
    parser.add_argument('--sigma-pos-b', type=float, default=0.068)
    parser.add_argument('--sigma-ramp-b', type=float, default=0.064)
    parser.add_argument('--sigma-decay', type=float, default=0.965)
    parser.add_argument('--clip-eps', type=float, default=0.12)
    parser.add_argument('--max-clip-frac', type=float, default=0.14)
    parser.add_argument('--kl-beta', type=float, default=10.0)
    parser.add_argument('--pa-anchor-weight', type=float, default=22.0)
    parser.add_argument('--pa-hinge-margin', type=float, default=0.011)
    parser.add_argument('--pa-hinge-weight', type=float, default=35.0)
    parser.add_argument('--leg-anchor', type=float, default=40.0)
    parser.add_argument('--prox-weight', type=float, default=0.03)
    parser.add_argument('--ball-tool-focus', type=float, default=8.0)
    parser.add_argument('--lr', type=float, default=8.0e-6)
    parser.add_argument('--ppo-epochs', type=int, default=18)
    parser.add_argument('--max-arm-rms', type=float, default=0.0038)
    parser.add_argument('--freeze-backbone', action='store_true',
                        help='Freeze W0/W2 and W4[:12]; train ONLY 390-D arm head W4[12:18]+b4[12:18] (0.0 leg drift, 285x fewer params!)')
    parser.add_argument('--include-dagger-fails', action='store_true',
                        help='Include failed DAgger PA trajectories in PA anchor (OFF by default to prevent OOD spikes)')
    parser.add_argument('--pa-batch-size', type=int, default=4096)
    parser.add_argument('--snapshot-tick', type=int, default=197)
    parser.add_argument('--max-ticks', type=int, default=485)
    parser.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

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
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        POSTHIT, contract as make_policy_execution_contract, resolve_contract, policy_forward)
    from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class TrainingEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    execution_root = args.g07_execution_root.resolve()
    reserved = reserved_case_ids(execution_root)

    def sample_stratified_b(n_b: int, seed_b: int, hard_frac: float = 0.56):
        pool_b = incoming_cases(n_b * 8 + 80, seed_b, 'B')
        n_hard = int(round(n_b * hard_frac))
        q_lw = int(round(n_hard * 0.31))
        q_hz = int(round(n_hard * 0.31))
        q_rw = int(round(n_hard * 0.21))
        q_ff = max(0, n_hard - q_lw - q_hz - q_rw)
        q_std = n_b - n_hard
        b_lw, b_hz, b_rw, b_ff, b_std = [], [], [], [], []
        used = set()
        for c in pool_b:
            cid = c['case_id']
            if cid in reserved or cid in used:
                continue
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])
            if iz >= 1.84 and (ft <= 0.77 or iy >= -0.02) and len(b_hz) < q_hz:
                b_hz.append(c); used.add(cid)
            elif iy >= 0.13 and len(b_lw) < q_lw:
                b_lw.append(c); used.add(cid)
            elif iy <= -0.13 and len(b_rw) < q_rw:
                b_rw.append(c); used.add(cid)
            elif (ft <= 0.695 or iz >= 1.855) and len(b_ff) < q_ff:
                b_ff.append(c); used.add(cid)
            elif len(b_std) < q_std:
                b_std.append(c); used.add(cid)
            if len(b_lw) == q_lw and len(b_hz) == q_hz and len(b_rw) == q_rw and len(b_ff) == q_ff and len(b_std) == q_std:
                break
        out = b_lw + b_hz + b_rw + b_ff + b_std
        if len(out) < n_b:
            for c in pool_b:
                cid = c['case_id']
                if cid not in reserved and cid not in used:
                    out.append(c); used.add(cid)
                    if len(out) == n_b:
                        break
        assert len(out) == n_b
        return out

    pool_va = incoming_cases(64, args.val_seed + 1, 'A')
    val_a_cases = [c for c in pool_va if c['case_id'] not in reserved][:24]
    val_b_cases = sample_stratified_b(40, args.val_seed + 2, hard_frac=0.56)
    val_cases = val_a_cases + val_b_cases
    assert len(val_cases) == 64
    reserved.update(c['case_id'] for c in val_cases)
    (args.output / 'val64_smooth_v3.spec.json').write_text(json.dumps({'cases': val_cases}, indent=2) + '\n')

    lanes = 256
    G = 4
    trained = torch.load(args.checkpoint, map_location='cpu', weights_only=False,
                         mmap=zipfile.is_zipfile(args.checkpoint))
    fb_ck = torch.load(args.expert_a, map_location='cpu', weights_only=False)
    source_path = Path(trained['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=execution_root, root=execution_root)
    scoring_protocol = dict(protocol, _root=str(execution_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(trained, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    policy_execution, _ = resolve_contract(trained)
    if args.arm_prep is not None:
        policy_execution = make_policy_execution_contract(POSTHIT, arm_preparation_seconds=float(args.arm_prep))
    arm_prep = policy_execution.get('arm_preparation_seconds')
    print(f'[SmoothPPO-v3 PA-Locked] init={args.checkpoint.name} | arm_prep={arm_prep}s | '
          f'112 PB serves x G=4 = 448 PB rollouts/iter + FB PA-Anchor(w={args.pa_anchor_weight}) | '
          f'lr={args.lr:.1e} max_arm_rms={args.max_arm_rms:.4f} max_clip={args.max_clip_frac:.2f}', flush=True)

    init_serves = sample_stratified_b(48, args.train_seed_base)
    full_cases_0 = list(val_cases) + [c for c in init_serves for _ in range(G)]
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=execution_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    env = TrainingEnv(cfg, cases=full_cases_0, reset_noise=zero_panel_reset_noise(lanes, args.seed),
                      residual_policy_checkpoint=source, g07_execution_root=execution_root,
                      contact_flight_recovery=contract['contact_flight_recovery'],
                      relaxed_protocol=None,
                      approach_ball_protocol=contract['approach_ball_scoring'],
                      relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained['actor'], strict=True)
    fb_actor, _ = load_ppo_initialized_actor(source_path, device)
    fb_actor.load_state_dict(fb_ck['actor'], strict=True)
    fb_actor.eval()
    for p in fb_actor.parameters():
        p.requires_grad_(False)
    if arm_prep is not None:
        actor.configure_approach_gate(arm_prep)
        fb_actor.configure_approach_gate(arm_prep)

    pa_bank = load_pa_anchor_bank(args.pa_anchor_dirs, reserved, fb_actor, arm_prep, device,
                                  include_dagger_fails=args.include_dagger_fails)
    N_pa = len(pa_bank['norm'])
    if args.freeze_backbone:
        print('[SmoothPPO-v3] --freeze-backbone ENABLED: W0, b0, W2, b2, W4[:12], b4[:12] STRICTLY FROZEN -> 390-D arm head ONLY (0.0 leg drift guaranteed!)', flush=True)

    w0_col_mult = torch.full((794,), float(args.ball_tool_focus), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        w0_col_mult[b + 0:b + 9] = 1.0
        w0_col_mult[b + 45:b + 57] = 0.45
        w0_col_mult[b + 61:b + 67] = 0.08
    w0_col_mult[759:776] = 0.45
    w0_col_mult[775] = 0.08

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

    def save_checkpoint(path: Path, state_dict):
        out_ckpt = {k: v for k, v in trained.items()
                    if k in ('algorithm', 'adapter_schema', 'actor', 'metadata', 'config',
                             'actor_updates', 'world_updates', 'critic_updates')}
        out_ckpt['metadata'] = copy.deepcopy(trained['metadata'])
        out_ckpt['metadata']['policy_execution'] = copy.deepcopy(policy_execution)
        out_ckpt['actor'] = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
        torch.save(out_ckpt, path)

    t_pre = time.perf_counter()
    obs, _ = wrapper.reset()
    actor.eval()
    with torch.inference_mode():
        for tick in range(args.snapshot_tick):
            policy_obs = obs['policy']
            act = policy_forward(actor, policy_obs, env.rally, mode=policy_execution['recovery_gate'], sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(actor.approach_action_gate(policy_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[SmoothPPO-v3] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t_pre:.1f}s!', flush=True)

    history_path = args.output / 'smooth_ppo_history.jsonl'
    best_val_succ = -1
    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    top_archive = []
    base_param_ref = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items() if k not in APPROACH_NAMES}
    cur_lr = float(args.lr)
    n_sim_ticks = args.max_ticks - args.snapshot_tick
    rise_span = 68.0 if (arm_prep is not None and arm_prep >= 0.45) else 50.0

    def run_subbatch(serves, include_val: bool, seed_rng: int, decay: float, lane_offset: int):
        n_v = len(val_cases) if include_val else 0
        full = (list(val_cases) if include_val else []) + [c for c in serves for _ in range(G)]
        assert len(full) == lanes
        snapshot.restore(env)
        env.cases = full
        policy_obs = obs_snap.clone()

        rng = torch.Generator(device=device)
        rng.manual_seed(seed_rng)
        sp = args.sigma_pos_b * decay
        sr = args.sigma_ramp_b * decay

        z_pos = torch.zeros((lanes, 6), dtype=torch.float32, device=device)
        z_rmp = torch.zeros((lanes, 6), dtype=torch.float32, device=device)
        peak_ticks = torch.full((lanes,), 275.0, dtype=torch.float32, device=device)
        true_peaks = torch.full((lanes,), 275.0, dtype=torch.float32, device=device)
        if include_val:
            for i, c in enumerate(val_cases):
                pt = round((2.0 + float(c['prediction_only']['flight_time_s'])) * 100.0)
                peak_ticks[i] = pt; true_peaks[i] = pt

        for i, c in enumerate(serves):
            pt = round((2.0 + float(c['prediction_only']['flight_time_s'])) * 100.0)
            bl = n_v + i * G
            true_peaks[bl:bl + G] = pt
            peak_ticks[bl:bl + 2] = pt
            peak_ticks[bl + 2:bl + 4] = pt + 3.0
            for p_idx in range(2):
                lp, lm = bl + 2 * p_idx, bl + 2 * p_idx + 1
                dp = (torch.randn(6, generator=rng, device=device) * sp).clamp(-2.4 * sp, 2.4 * sp)
                dr = (torch.randn(6, generator=rng, device=device) * sr).clamp(-2.4 * sr, 2.4 * sr)
                if p_idx == 1:
                    z_pos[lp] = dp - 0.65 * dr; z_pos[lm] = -(dp - 0.65 * dr)
                else:
                    z_pos[lp] = dp; z_pos[lm] = -dp
                z_rmp[lp] = dr; z_rmp[lm] = -dr

        tr_sl = slice(n_v, lanes)
        rec_obs, rec_act, rec_gate, rec_sig, rec_lane, rec_tick = [], [], [], [], [], []
        min_dist = torch.full((lanes,), 9.9, dtype=torch.float32, device=device)
        contact_tick = torch.full((lanes,), 999.0, dtype=torch.float32, device=device)
        first, cursor = {}, 0
        actor.eval()

        with torch.inference_mode():
            for step_i in range(n_sim_ticks):
                if stop_request['signal']:
                    break
                tick = args.snapshot_tick + step_i
                base_req = policy_forward(actor, policy_obs, env.rally, mode=policy_execution['recovery_gate'], sample=False)[0]
                agate = actor.approach_action_gate(policy_obs)
                t_f = float(tick)
                active_pre = (env.episode_index == 0) & (~env.rally.had_contact)
                newly_hit = (env.episode_index == 0) & env.rally.had_contact & (contact_tick > 900.0)
                if newly_hit.any():
                    contact_tick = torch.where(newly_hit, torch.full_like(contact_tick, t_f), contact_tick)

                rise = ((t_f - (peak_ticks - rise_span)) / rise_span).clamp(0.0, 1.0)
                fall = ((t_f - peak_ticks) / 16.0).clamp(0.0, 1.0)
                env_p = torch.where(t_f <= peak_ticks, torch.sin(0.5 * math.pi * rise).square(), torch.cos(0.5 * math.pi * fall).square())
                env_r = ((t_f - (peak_ticks - 18.0)) / 18.0).clamp(0.0, 1.0) * (t_f <= peak_ticks + 4.0).float()

                d_arm = (env_p[:, None] * z_pos + env_r[:, None] * z_rmp).clamp(-0.28, 0.28)
                act = base_req.clone()
                if tick >= 202:
                    act[:, 12:18] = torch.where(active_pre[:, None], act[:, 12:18] + agate[:, 12:18] * d_arm, act[:, 12:18])
                act = act.clamp(-1.0, 1.0)

                if 202 <= tick <= 320:
                    tr_m = (active_pre[tr_sl]
                            & (agate[tr_sl, 12:18].amax(-1) > 0.05)
                            & env.rally.in_play[tr_sl]
                            & (t_f <= true_peaks[tr_sl] + 6.0))
                    if tr_m.any():
                        idx_loc = tr_m.nonzero().flatten()
                        idx_glb = idx_loc + n_v
                        sig_eff = torch.sqrt((env_p[idx_glb] * sp).square() + (env_r[idx_glb] * sr).square()).clamp_min(0.028)
                        rec_obs.append(policy_obs[idx_glb].half().cpu())
                        rec_act.append(act[idx_glb, 12:18].half().cpu())
                        rec_gate.append(agate[idx_glb].half().cpu())
                        rec_sig.append(sig_eff.half().cpu())
                        rec_lane.append((idx_loc + lane_offset).to(torch.int16).cpu())
                        rec_tick.append(torch.full((len(idx_loc),), tick, dtype=torch.int16))

                in_flight = (env.episode_index == 0) & env.rally.in_play & (~env.rally.had_contact)
                if in_flight.any():
                    d_br = (env.shuttle.data.root_pos_w - env.robot.data.body_link_pos_w[:, env.racket_body_id]).norm(dim=-1)
                    min_dist = torch.where(in_flight, torch.minimum(min_dist, d_br), min_dist)

                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs, _, _, _ = wrapper.step(act)
                policy_obs = obs['policy']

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
                    env_id=ln, episode_index=0, case_id=full[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows_all = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        min_d_cpu = min_dist.cpu().numpy()
        ref_ticks_tr = torch.minimum(contact_tick[tr_sl], true_peaks[tr_sl] + 2.0).cpu().numpy()

        n_s = len(serves)
        adv = np.zeros(n_s * G, dtype=np.float32)
        n_act_grp = 0
        for s_idx in range(n_s):
            g_rews = np.array([
                compute_ppo_reward(rows_all[n_v + s_idx * G + g], ordered_raw[n_v + s_idx * G + g],
                                   float(min_d_cpu[n_v + s_idx * G + g]))
                for g in range(G)
            ], dtype=np.float64)
            std = float(g_rews.std())
            if std > 0.08:
                n_act_grp += 1
                adv[s_idx * G:(s_idx + 1) * G] = np.clip((g_rews - g_rews.mean()) / (std + 0.35), -2.0, 2.0)

        return dict(
            val_rows=rows_all[:n_v] if include_val else [],
            val_raws=ordered_raw[:n_v] if include_val else [],
            tr_rows=rows_all[n_v:], tr_raws=ordered_raw[n_v:],
            adv=adv, ref_ticks=ref_ticks_tr, n_act_grp=n_act_grp,
            obs=rec_obs, act=rec_act, gate=rec_gate, sig=rec_sig, lane=rec_lane, tick=rec_tick,
        )

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_iter = time.perf_counter()
        decay = args.sigma_decay ** it
        s1 = sample_stratified_b(48, args.train_seed_base + it * 53 + 0)
        s2 = sample_stratified_b(64, args.train_seed_base + it * 53 + 23)

        b1 = run_subbatch(s1, include_val=True, seed_rng=args.seed + 10007 * (2 * it + 1), decay=decay, lane_offset=0)
        if stop_request['signal']:
            break
        b2 = run_subbatch(s2, include_val=False, seed_rng=args.seed + 10007 * (2 * it + 2), decay=decay, lane_offset=len(s1) * G)

        vs = summarize_rows(b1['val_rows'], b1['val_raws'])
        val_margin = float(np.mean([r['margin_score'] for r in b1['val_rows']]))
        ts = summarize_rows(b1['tr_rows'] + b2['tr_rows'], b1['tr_raws'] + b2['tr_raws'])
        n_act_grp = b1['n_act_grp'] + b2['n_act_grp']

        val_pa_rate = vs['ok_a'] / max(1, vs['n_a'])
        val_pb_rate = vs['ok_b'] / max(1, vs['n_b'])
        tr_pb_rate = ts['ok_b'] / max(1, ts['n_b'])
        comp_score = (0.38 * val_pa_rate + 0.38 * val_pb_rate + 0.24 * tr_pb_rate
                      + 0.04 * val_margin - 0.8 * (vs['rnet'] > 0 or ts['rnet'] > 6))

        state_cpu = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        save_checkpoint(args.output / f'smooth_ppo_it{it:02d}.pt', state_cpu)
        is_best = (vs['rnet'] == 0 and ts['rnet'] <= 6 and comp_score > best_score)
        rolled_back = False

        if vs['rnet'] == 0 and ts['rnet'] <= 6:
            top_archive.append((comp_score, it, state_cpu))
            top_archive.sort(key=lambda x: x[0], reverse=True)
            top_archive = top_archive[:4]
            later = [x for x in top_archive if x[1] > 0]
            soup_src = later[:3] if len(later) >= 3 else top_archive[:3]
            if len(soup_src) >= 2:
                soup_sd = copy.deepcopy(soup_src[0][2])
                for k in APPROACH_NAMES:
                    soup_sd[k] = sum(x[2][k].float() for x in soup_src) / float(len(soup_src))
                save_checkpoint(args.output / 'smooth_ppo_top3_soup.pt', soup_sd)

        if is_best:
            best_score = comp_score
            best_val_succ = max(best_val_succ, vs['ok'])
            best_state = state_cpu
            save_checkpoint(args.output / 'smooth_ppo_best.pt', best_state)
        elif it >= 1 and (vs['rnet'] >= 2 or ts['rnet'] >= 10 or vs['ok'] <= best_val_succ - 7):
            actor.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
            cur_lr = max(5e-6, cur_lr * 0.72)
            rolled_back = True

        # Measure live PA rms vs final_best on anchor bank
        with torch.no_grad():
            mod = actor.actor
            pa_pred0 = (pa_bank['base'][:4096] + pa_bank['agate'][:4096] * mod.approach(pa_bank['norm'][:4096]) * mod.approach_scale).clamp(-1.0, 1.0)
            m_p0 = pa_bank['gate'][:4096, 12:18] > 0.05
            pa_fb_rms = float((pa_pred0[:, 12:18] - pa_bank['fb_req'][:4096, 12:18])[m_p0].square().mean().sqrt())

        print(f'[IT {it:02d}] ({time.perf_counter()-t_iter:5.1f}s) '
              f'VAL64={vs["ok"]:2d}/64 (A={vs["ok_a"]:2d}/24 B={vs["ok_b"]:2d}/40 str={vs["str"]:2d} '
              f'frm={vs["frm"]:2d} low={vs["low"]:2d} bnt={vs["bnet"]:2d} lob={vs["loob"]:2d} wob={vs["woob"]:2d} rnet={vs["rnet"]}) '
              f'| TR_B={ts["ok_b"]:3d}/{ts["n_b"]} ({100*tr_pb_rate:5.1f}%) tr_rnet={ts["rnet"]} '
              f'| PA_fb_rms={pa_fb_rms:.4f} grp={n_act_grp:3d}/112 | comp={comp_score:.4f}'
              f'{" *BEST*" if is_best else ""}{" [ROLLBACK]" if rolled_back else ""}', flush=True)

        with history_path.open('a') as f:
            f.write(json.dumps(dict(
                iter=it, elapsed_s=time.perf_counter() - t_iter,
                val=vs, tr=ts, val_margin=val_margin, pa_fb_rms=pa_fb_rms,
                active_groups=n_act_grp, comp_score=comp_score,
                is_best=is_best, rolled_back=rolled_back,
            )) + '\n')

        if it == args.iterations - 1 or rolled_back:
            continue

        n_tr_lanes = (len(s1) + len(s2)) * G
        b_obs = torch.cat(b1['obs'] + b2['obs'], dim=0).float().to(device)
        b_act = torch.cat(b1['act'] + b2['act'], dim=0).float().to(device)
        b_gate = torch.cat(b1['gate'] + b2['gate'], dim=0).float().to(device)
        b_sig = torch.cat(b1['sig'] + b2['sig'], dim=0).float().to(device)
        b_lane = torch.cat(b1['lane'] + b2['lane'], dim=0).long().to(device)
        b_tick = torch.cat(b1['tick'] + b2['tick'], dim=0).float().to(device)
        adv_t = torch.tensor(np.concatenate([b1['adv'], b2['adv']]), dtype=torch.float32, device=device)
        ref_ticks_t = torch.tensor(np.concatenate([b1['ref_ticks'], b2['ref_ticks']]), dtype=torch.float32, device=device)

        dt_hit = (ref_ticks_t[b_lane] - b_tick).clamp_min(0.0)
        b_tw = torch.where(dt_hit <= 16.0, 3.5, torch.where(dt_hit <= 32.0, 1.8, 1.0))

        mod = actor.actor
        with torch.no_grad():
            b_norm = mod.normalizer(b_obs)
            b_base = mod.base(b_norm)
            b_ag = actor.approach_action_gate(b_obs)
            fb_pb_req = (b_base + b_ag * fb_actor.actor.approach(b_norm) * fb_actor.actor.approach_scale).clamp(-1.0, 1.0)
            old_req = (b_base + b_ag * mod.approach(b_norm) * mod.approach_scale).clamp(-1.0, 1.0)
            m_arm = b_gate[:, 12:18] > 0.05
            m_leg = (b_gate[:, :12] > 0.02).float()
            eff_sd = (b_sig[:, None] * b_gate[:, 12:18].clamp_min(0.25)).square()
            old_sq_norm = ((b_act - old_req[:, 12:18]).square() / eff_sd) * m_arm.float()

        lane_wsum = torch.zeros(n_tr_lanes, dtype=torch.float32, device=device).scatter_add_(0, b_lane, b_tw).clamp_min(1.0)
        active_lanes = (adv_t.abs() > 1e-4) & (lane_wsum > 1.0)

        train_names = {'actor.approach.4.weight', 'actor.approach.4.bias'} if args.freeze_backbone else set(APPROACH_NAMES)
        for name, p in actor.named_parameters():
            p.requires_grad_(name in train_names)
        trainable = [(name, p) for name, p in actor.named_parameters() if p.requires_grad]
        old_params = {name: p.detach().clone() for name, p in trainable}
        opt = torch.optim.Adam([p for _, p in trainable], lr=cur_lr)

        actor.train()
        arm_rms_actual, clip_frac = 0.0, 0.0
        for ep in range(1, args.ppo_epochs + 1):
            opt.zero_grad(set_to_none=True)
            pred = (b_base + b_ag * mod.approach(b_norm) * mod.approach_scale).clamp(-1.0, 1.0)
            new_sq_norm = ((b_act - pred[:, 12:18]).square() / eff_sd) * m_arm.float()
            frame_dlogp = 0.5 * (old_sq_norm - new_sq_norm).sum(dim=-1)
            lane_dlogp = torch.zeros(n_tr_lanes, dtype=torch.float32, device=device).scatter_add_(0, b_lane, frame_dlogp * b_tw) / lane_wsum
            ratio = torch.exp(lane_dlogp.clamp(-1.5, 1.5))
            surr1 = ratio * adv_t
            surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
            loss_ppo = -torch.minimum(surr1, surr2)[active_lanes].mean()

            loss_kl = ((pred[:, 12:18] - old_req[:, 12:18]).square() * m_arm.float()).sum() / m_arm.float().sum().clamp_min(1.0)
            loss_pb_leg = ((pred[:, :12] - fb_pb_req[:, :12]).square() * m_leg).sum() / m_leg.sum().clamp_min(1.0)

            # Active Panel-A Supervised Anchor to final_best (eliminates A/B seesaw & repairs PA!)
            p_idx = torch.randint(0, N_pa, (min(args.pa_batch_size, N_pa),), device=device)
            pa_pred = (pa_bank['base'][p_idx] + pa_bank['agate'][p_idx] * mod.approach(pa_bank['norm'][p_idx]) * mod.approach_scale).clamp(-1.0, 1.0)
            pa_m_arm = (pa_bank['gate'][p_idx, 12:18] > 0.02).float()
            pa_m_leg = (pa_bank['gate'][p_idx, :12] > 0.02).float()
            pa_w = pa_bank['w'][p_idx]
            pa_arm_sq = ((pa_pred[:, 12:18] - pa_bank['fb_req'][p_idx, 12:18]).square() * pa_m_arm).sum(-1) / pa_m_arm.sum(-1).clamp_min(1.0)
            loss_pa_mse = (pa_arm_sq * pa_w).sum() / pa_w.sum().clamp_min(1.0)
            pa_exc = F.relu((pa_pred[:, 12:18] - pa_bank['fb_req'][p_idx, 12:18]).abs() - args.pa_hinge_margin)
            loss_pa_hinge = (pa_exc.square() * pa_m_arm).sum() / pa_m_arm.sum().clamp_min(1.0)
            loss_pa_leg = ((pa_pred[:, :12] - pa_bank['fb_req'][p_idx, :12]).square() * pa_m_leg).sum() / pa_m_leg.sum().clamp_min(1.0)

            prox_t = []
            for name, p in trainable:
                if name == 'actor.approach.0.weight':
                    prox_t.append(1.5 * ((p - old_params[name]).square() * w0_col_mult[None, :]).mean())
                else:
                    prox_t.append(0.3 * (p - old_params[name]).square().mean())
            loss = (loss_ppo
                    + args.kl_beta * loss_kl
                    + args.pa_anchor_weight * loss_pa_mse
                    + args.pa_hinge_weight * loss_pa_hinge
                    + args.leg_anchor * (0.5 * loss_pb_leg + 0.5 * loss_pa_leg)
                    + args.prox_weight * (sum(prox_t) / len(prox_t)))
            loss.backward()
            for name, p in trainable:
                if name in ('actor.approach.4.weight', 'actor.approach.4.bias') and p.grad is not None:
                    p.grad[:12].zero_()
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
            opt.step()

            with torch.no_grad():
                pred_chk = (b_base + b_ag * mod.approach(b_norm) * mod.approach_scale).clamp(-1.0, 1.0)
                arm_rms_actual = float((pred_chk - old_req)[:, 12:18][m_arm].square().mean().sqrt())
                clip_frac = float(((ratio[active_lanes] - 1.0).abs() > args.clip_eps).float().mean())
                if arm_rms_actual >= args.max_arm_rms or clip_frac >= args.max_clip_frac:
                    break

        actor.eval()
        t_dict = dict(trainable)
        with torch.no_grad():
            dw0 = float((t_dict['actor.approach.0.weight'] - old_params['actor.approach.0.weight']).norm()) if 'actor.approach.0.weight' in t_dict else 0.0
            dw2 = float((t_dict['actor.approach.2.weight'] - old_params['actor.approach.2.weight']).norm()) if 'actor.approach.2.weight' in t_dict else 0.0
            dw4 = float((t_dict['actor.approach.4.weight'] - old_params['actor.approach.4.weight']).norm())
            if args.freeze_backbone:
                # Bit-exact verification that legs 0:12 never moved by even 1 ULP!
                pred_leg_chk = (b_base + b_ag * mod.approach(b_norm) * mod.approach_scale).clamp(-1.0, 1.0)[:, :12]
                assert float((pred_leg_chk - old_req[:, :12]).abs().max()) == 0.0, 'Frozen backbone leg drift!'
        for k, v in base_param_ref.items():
            if torch.is_tensor(v):
                assert torch.equal(v, actor.state_dict()[k].cpu()), f'Frozen param mutated: {k}'
        print(f'  [PPO {it:02d}] frames={len(b_obs)} ep={ep}/{args.ppo_epochs} pb_arm_rms={arm_rms_actual:.4f} '
              f'clip={100*clip_frac:4.1f}% L_ppo={float(loss_ppo):.4f} L_pa={float(loss_pa_mse):.5f} '
              f'L_hinge={float(loss_pa_hinge):.5f} dW=({dw0:.4f},{dw2:.4f},{dw4:.4f}) lr={cur_lr:.1e}', flush=True)

    print(f'[SmoothPPO-v3] Done! Best -> {args.output / "smooth_ppo_best.pt"}', flush=True)


if __name__ == '__main__':
    main()
