#!/usr/bin/env python3
"""Warm-Start Surgical On-Policy Closed-Loop DAgger Fine-Tuning for Leg-Isolated 0.60s Policy.

Why this breaks the Generation-0 offline distillation plateau:
  1. Initializes DIRECTLY at base_ckpt (e.g. optimal_v7b_legiso_prep060.pt) — ZERO random-init drift!
  2. Freezes the entire Leg Block [0:24 -> 0:12 -> legs 0:12] BIT-FOR-BIT IDENTICAL to base_ckpt
     (W4[:12, 12:] == 0, W4[12:, :12] == 0 -> rnet == 0 is a mathematical invariant!).
  3. Self-retention uses base_ckpt's OWN clean centered nominal wins (0.0000 loss at step 0, ZERO
     multi-teacher style conflict!), removing any case superseded by a verified probe rescue.
  4. Supervises BOTH closed-loop (obs_probe -> req_probe) AND exact parent-matched
     (obs_nom -> req_nom + g60 * delta_sched) on all newly verified PA & PB rescues!
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from distill_native_approach import compute_delta_schedule
from train_optimal_v6_fortress import load_landing_map, make_column_masks
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES


def extract_active_060(tape, lane: int, actor_060_cpu, override_delta=None):
    ep0 = tape['episode'][:, lane] == 0
    hc = tape['had_contact'][:, lane]
    pres = tape['present'][:, lane]
    idxs_pre = (ep0 & (~hc) & pres).nonzero().flatten()
    if len(idxs_pre) == 0:
        return None
    obs_pre = tape['observation'][idxs_pre, lane].float()
    with torch.no_grad():
        g60 = actor_060_cpu.approach_action_gate(obs_pre).cpu()
    act = g60[:, 12:18].amax(-1) > 0.02
    if not act.any():
        return None
    sub = act.nonzero().flatten()
    idxs = idxs_pre[sub]
    obs = obs_pre[sub]
    g = g60[sub]
    hc_idxs = (ep0 & hc).nonzero().flatten()
    c_tick = int(hc_idxs[0]) if len(hc_idxs) else int(idxs[-1]) + 1
    dtc = (c_tick - idxs).clamp_min(0)
    w = torch.where(dtc <= 15, 4.5, torch.where(dtc <= 30, 2.2, 1.2)).float()
    req = tape['request'][idxs, lane].float()
    if override_delta is not None:
        req = (req + g * override_delta[idxs]).clamp(-1.0, 1.0)
    return dict(obs=obs, req=req, g60=g, weight=w)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-ckpt', type=Path, required=True)
    p.add_argument('--nom-dirs', type=Path, nargs='+', required=True)
    p.add_argument('--probe-dirs', type=Path, nargs='+', required=True)
    p.add_argument('--probe-specs', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--epochs', type=int, default=180)
    p.add_argument('--lr', type=float, default=3.0e-4)
    p.add_argument('--prox-weight', type=float, default=0.012)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    ck = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    src = Path(ck['metadata']['init_policy_checkpoint']['path'])
    arm_prep = float(ck['metadata']['policy_execution'].get('arm_preparation_seconds', 0.60))

    forb = set(reserved_case_ids(args.g07_execution_root))
    p27 = args.base_ckpt.parent
    for fn in ('val256_strict.spec.json', 'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    a_cpu, _ = load_ppo_initialized_actor(src, torch.device('cpu'))
    a_cpu.load_state_dict(ck['actor'], strict=True); a_cpu.configure_approach_gate(arm_prep); a_cpu.eval()

    nom_map = {}
    retentions = {}
    nom_ok_set = set()
    for ndir in args.nom_dirs:
        ndir = Path(ndir)
        ndir_res = str(ndir.resolve())
        rows = json.loads((ndir / 'probe_summary.json').read_text())['rows']
        lmap = load_landing_map(ndir)
        blob = torch.load(ndir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        start_tick = int(blob.get('start_capture_tick', 200))

        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forb:
                raise RuntimeError(f'LEAKAGE: {cid}')
            nom_map[(ndir_res, cid)] = (tape, i, start_tick)
            ok = bool(row['success'] and row.get('string', True) and not row['robot_net'] and not row['low_speed'])
            if ok:
                nom_ok_set.add(cid)
                lx, ly, _ = lmap.get(i, (None, None, None))
                ep = extract_active_060(tape, i, a_cpu)
                if ep is not None:
                    # Margin-weighted self-retention (strongest on clean centered wins, softer on razor edges)
                    sm = float(row.get('string_margin_m') or 0.02)
                    spm = float(row.get('speed_margin_mps') or 0.4)
                    b_gap = min(4.0 - (lx or 3.0), (lx or 3.0) - 2.0, 1.0 - abs(ly or 0.0))
                    mw = max(0.35, min(1.0, b_gap / 0.28)) * max(0.40, min(1.0, spm / 0.30)) * max(0.35, min(1.0, sm / 0.018))
                    is_a = cid.startswith('A-')
                    ep['weight'] = ep['weight'] * mw * (2.4 if is_a else 1.6)
                    ep['is_ret'] = True
                    ep['is_a'] = is_a
                    retentions[cid] = ep

    rescues = {}
    for pdir, pspec_path in zip(args.probe_dirs, args.probe_specs):
        pdir = Path(pdir)
        pspec = json.loads(Path(pspec_path).read_text())
        rows = json.loads((pdir / 'probe_summary.json').read_text())['rows']
        lmap = load_landing_map(pdir)
        blob = torch.load(pdir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        offsets = pspec['offsets']
        ramps = pspec.get('ramp_offsets') or [None] * len(offsets)
        peaks = pspec['peak_ticks']
        widths = pspec['width_ticks']
        bmeta = pspec.get('branch_meta') or [{}] * len(offsets)

        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forb:
                raise RuntimeError(f'LEAKAGE: {cid}')
            if not (row['success'] and row.get('string', True) and not row['robot_net']
                    and not row.get('ball_net', False) and not row['low_speed']):
                continue
            lx, ly, _ = lmap.get(i, (None, None, None))
            if (lx is not None and (lx > 3.78 or lx < 2.15)) or (ly is not None and abs(ly) > 0.88):
                continue
            off = np.array(offsets[i], dtype=np.float64)
            rmp = np.array(ramps[i], dtype=np.float64) if ramps[i] is not None else np.zeros(18)
            eff_l2 = float(np.linalg.norm(off) + np.linalg.norm(rmp))
            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)

            was_ok = cid in nom_ok_set
            if was_ok and (lx is None or (2.40 <= lx <= 3.58 and abs(ly or 0.0) <= 0.72 and sm >= 0.015)):
                continue

            centered = (lx is None or (2.45 <= lx <= 3.50 and abs(ly or 0.0) <= 0.72))
            tier = 2 if (centered and spm >= 0.25 and sm >= 0.010) else 1
            rank = (tier, -0.45 * eff_l2 + 0.30 * min(spm, 1.2) + 3.0 * min(sm, 0.04) + 0.50 * min(lm, 0.45))

            prev = rescues.get(cid)
            if prev is not None and rank <= prev['rank']:
                continue

            ep_tea = extract_active_060(tape, i, a_cpu)
            if ep_tea is None:
                continue
            is_a = cid.startswith('A-')
            tw = (3.4 if is_a else 2.6) * (1.35 if not was_ok else 0.90)
            ep_tea['weight'] = ep_tea['weight'] * tw
            ep_tea['is_ret'] = False
            ep_tea['is_a'] = is_a
            pair_eps = [ep_tea]

            p_str = bmeta[i].get('nominal_dir')
            if p_str and (p_str, cid) in nom_map:
                ntape, nlane, nstart = nom_map[(p_str, cid)]
                d_sched = compute_delta_schedule(
                    ntape['observation'].shape[0], nstart, offsets[i], ramps[i], peaks[i], widths[i])
                ep_np = extract_active_060(ntape, nlane, a_cpu, override_delta=d_sched)
                if ep_np is not None:
                    ep_np['weight'] = ep_np['weight'] * tw * 1.20
                    ep_np['is_ret'] = False
                    ep_np['is_a'] = is_a
                    pair_eps.append(ep_np)

            rescues[cid] = dict(rank=rank, eps=pair_eps, was_ok=was_ok, is_a=is_a)
            retentions.pop(cid, None)

    n_res_pa = sum(1 for v in rescues.values() if v['is_a'] and not v['was_ok'])
    n_res_pb = sum(1 for v in rescues.values() if (not v['is_a']) and not v['was_ok'])
    n_upg = sum(1 for v in rescues.values() if v['was_ok'])
    print(f'[Surgical DAgger] Self-retentions={len(retentions)} | Verified Rescues: PA_fail_rescued={n_res_pa}, '
          f'PB_fail_rescued={n_res_pb}, marginal_centered={n_upg} (total teacher cases={len(rescues)})!', flush=True)

    # 10% stratified OOS validation split over both retentions and rescues
    rng = np.random.default_rng(9101)
    ret_cids = sorted(retentions.keys())
    res_cids = sorted(rescues.keys())
    val_ret = {ret_cids[i] for i in rng.permutation(len(ret_cids))[:max(1, int(0.10 * len(ret_cids)))]}
    val_res = {res_cids[i] for i in rng.permutation(len(res_cids))[:max(1, int(0.10 * len(res_cids)))]} if res_cids else set()

    trn_eps = ([retentions[c] for c in ret_cids if c not in val_ret]
               + [ep for c in res_cids if c not in val_res for ep in rescues[c]['eps']])
    val_eps = ([retentions[c] for c in ret_cids if c in val_ret]
               + [ep for c in res_cids if c in val_res for ep in rescues[c]['eps']])

    actor, _ = load_ppo_initialized_actor(src, device)
    actor.load_state_dict(ck['actor'], strict=True); actor.configure_approach_gate(arm_prep); actor.eval()
    j_mask, _, _ = make_column_masks(device)

    def pack(ep_l):
        obs = torch.cat([e['obs'] for e in ep_l], 0).to(device)
        req = torch.cat([e['req'][:, 12:18] for e in ep_l], 0).to(device)
        g60 = torch.cat([e['g60'][:, 12:18] for e in ep_l], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_l], 0).to(device)
        is_ret = torch.cat([torch.full((len(e['obs']),), e['is_ret'], dtype=torch.bool) for e in ep_l], 0).to(device)
        with torch.no_grad():
            norm = actor.actor.normalizer(obs)
            base_arm = actor.actor.base(norm)[:, 12:18]
        return dict(norm=norm, base_arm=base_arm, g60=g60, tgt_arm=req, w=w, is_ret=is_ret)

    trn = pack(trn_eps)
    val = pack(val_eps)

    # Extract exact frozen Leg Block [0:24 -> 0:12 -> 0:12] and warm-started Arm Block [24:128 -> 12:64 -> 12:18]!
    st_init = copy.deepcopy(ck['actor'])
    W0_init = st_init['actor.approach.0.weight'].float().to(device)
    b0_init = st_init['actor.approach.0.bias'].float().to(device)
    W2_init = st_init['actor.approach.2.weight'].float().to(device)
    b2_init = st_init['actor.approach.2.bias'].float().to(device)
    W4_init = st_init['actor.approach.4.weight'].float().to(device)
    b4_init = st_init['actor.approach.4.bias'].float().to(device)

    # Verify input ckpt really has 24->12 leg isolation!
    assert float(W4_init[:12, 12:].abs().max()) == 0.0 and float(W4_init[12:, :12].abs().max()) == 0.0
    assert float(W2_init[:12, 24:].abs().max()) == 0.0 and float(W2_init[12:, :24].abs().max()) == 0.0

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    # Un-fold s_vec from W0_arm [24:128] so Adam step sizes on ball columns match Stage 2!
    W0_m = torch.nn.Parameter((W0_init[24:] / s_vec[None, :]).clone())
    b0_m = torch.nn.Parameter(b0_init[24:].clone())
    W2_m = torch.nn.Parameter(W2_init[12:, 24:].clone())
    b2_m = torch.nn.Parameter(b2_init[12:].clone())
    W4_m = torch.nn.Parameter(W4_init[12:18, 12:].clone())
    b4_m = torch.nn.Parameter(b4_init[12:18].clone())

    anch = [p.detach().clone() for p in (W0_m, b0_m, W2_m, b2_m, W4_m, b4_m)]
    ema_m = [p.detach().clone() for p in (W0_m, b0_m, W2_m, b2_m, W4_m, b4_m)]
    opt = torch.optim.AdamW([W0_m, b0_m, W2_m, b2_m, W4_m, b4_m], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    # Proximal weight mask: anchor endogenous joint/prev-action columns tightly to base_ckpt, free on ball!
    prox_col = torch.ones((794,), dtype=torch.float32, device=device) * 0.35 + j_mask * 3.0
    for f in range(11):
        b = f * 69
        prox_col[b + 61:b + 67] = 0.05
    prox_col[775] = 0.05

    noise_col_mult = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        noise_col_mult[b + 61:b + 64] = 0.06
        noise_col_mult[b + 64:b + 67] = 0.12
    noise_col_mult[775] = 0.04

    @torch.no_grad()
    def eval_m(pars):
        w0, b0, w2, b2, w4, b4 = pars
        inp = val['norm'] * s_vec[None, :]
        app = F.linear(F.elu(F.linear(F.elu(F.linear(inp, w0, b0)), w2, b2)), w4, b4)
        pred = (val['base_arm'] + val['g60'] * app).clamp(-1.0, 1.0)
        m = val['g60'] > 0.05
        rt = val['is_ret']
        tc = ~val['is_ret']
        ret_rms = float((pred[rt][m[rt]] - val['tgt_arm'][rt][m[rt]]).square().mean().sqrt()) if rt.any() else 0.0
        ret_q95 = float((pred[rt][m[rt]] - val['tgt_arm'][rt][m[rt]]).abs().quantile(0.95)) if rt.any() else 0.0
        tea_rms = float((pred[tc][m[tc]] - val['tgt_arm'][tc][m[tc]]).square().mean().sqrt()) if tc.any() else 0.0
        return dict(ret_rms=ret_rms, ret_q95=ret_q95, tea_rms=tea_rms)

    print('  [Init @ ep 0] OOS:', eval_m(anch), flush=True)
    N = len(trn['norm'])
    best_sc, best_pars, best_mv = float('inf'), [x.clone() for x in anch], {}

    for ep in range(1, args.epochs + 1):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1024):
            idx = pidx[s:s + 1024]
            opt.zero_grad(set_to_none=True)
            ns = torch.where(trn['is_ret'][idx], 0.002, 0.005)[:, None]
            inp = (trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * ns * noise_col_mult[None, :]) * s_vec[None, :]
            app = F.linear(F.elu(F.linear(F.elu(F.linear(inp, W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
            pred = (trn['base_arm'][idx] + trn['g60'][idx] * app).clamp(-1.0, 1.0)
            gm = (trn['g60'][idx] > 0.02).float()
            sq = ((pred - trn['tgt_arm'][idx]).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            # Tight L_inf hinge on self-retention frames so existing 395+ wins NEVER drift > 0.012!
            rt_m = trn['is_ret'][idx]
            if rt_m.any():
                rm = (trn['g60'][idx][rt_m] > 0.02).float()
                exc = F.relu((pred[rt_m] - trn['tgt_arm'][idx][rt_m]).abs() - 0.010)
                loss = loss + 25.0 * (exc.square() * rm).sum() / rm.sum().clamp_min(1.0)

            loss_prox = (((W0_m - anch[0]).square() * prox_col[None, :]).mean()
                         + 0.25 * sum((p - a).square().mean() for p, a in zip((b0_m, W2_m, b2_m, W4_m, b4_m), anch[1:])))
            loss = loss + args.prox_weight * loss_prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_([W0_m, b0_m, W2_m, b2_m, W4_m, b4_m], 1.5)
            opt.step()
            with torch.no_grad():
                for e_p, p in zip(ema_m, (W0_m, b0_m, W2_m, b2_m, W4_m, b4_m)):
                    e_p.mul_(0.992).add_(p.data, alpha=0.008)
        sched.step()

        if ep % 10 == 0 or ep == args.epochs:
            for tag, pars in [('raw', (W0_m, b0_m, W2_m, b2_m, W4_m, b4_m)), ('ema', ema_m)]:
                mv = eval_m(pars)
                sc = 3.2 * (mv['ret_rms'] ** 2) + 1.0 * (mv['tea_rms'] ** 2) + 3.0 * max(0.0, mv['ret_q95'] - 0.016) ** 2
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in pars]
            if ep % 60 == 0 or ep == args.epochs:
                print(f'  [Surgical DAgger] ep {ep:3d}/{args.epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'ret_rms={best_mv["ret_rms"]:.4f} ret_q95={best_mv["ret_q95"]:.4f} tea_rms={best_mv["tea_rms"]:.4f}', flush=True)

    w0m, b0m, w2m, b2m, w4m, b4m = best_pars
    w0m_folded = (w0m * s_vec[None, :]).cpu()

    out_st = copy.deepcopy(ck['actor'])
    dt = out_st['actor.approach.0.weight'].dtype
    out_st['actor.approach.0.weight'][24:] = w0m_folded.to(dt)
    out_st['actor.approach.0.bias'][24:]   = b0m.cpu().to(dt)
    out_st['actor.approach.2.weight'][12:, 24:] = w2m.cpu().to(dt)
    out_st['actor.approach.2.bias'][12:]   = b2m.cpu().to(dt)
    out_st['actor.approach.4.weight'][12:18, 12:] = w4m.cpu().to(dt)
    out_st['actor.approach.4.bias'][12:18] = b4m.cpu().to(dt)

    # Mathematical invariance assertions: Leg Block & all frozen base/recovery params 100% BIT-IDENTICAL!
    assert torch.equal(out_st['actor.approach.0.weight'][:24], ck['actor']['actor.approach.0.weight'][:24])
    assert torch.equal(out_st['actor.approach.2.weight'][:12], ck['actor']['actor.approach.2.weight'][:12])
    assert torch.equal(out_st['actor.approach.4.weight'][:12], ck['actor']['actor.approach.4.weight'][:12])
    assert torch.equal(out_st['actor.approach.4.bias'][:12],   ck['actor']['actor.approach.4.bias'][:12])
    for k, v in ck['actor'].items():
        if k not in APPROACH_NAMES and torch.is_tensor(v):
            assert torch.equal(out_st[k], v), f'Frozen mutated: {k}'

    out_ck = copy.deepcopy(ck)
    out_ck['actor'] = out_st
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.output)
    args.output.with_suffix('.json').write_text(json.dumps(best_mv, indent=2) + '\n')
    print(f'[Surgical DAgger DONE] Bit-identical legs verified! Saved -> {args.output}', flush=True)


if __name__ == '__main__':
    main()
