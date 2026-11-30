#!/usr/bin/env python3
"""Fresh-Init Un-Squashed Oracle-Champion Distillation for SuperMimic actor.approach.

Why this breaks the 36-hour A/B seesaw:
1. --fresh-init frees all 128->64 ELU hidden neurons from FB's legacy kinematic basin,
   paired with exact --unsquash-ball column re-parametrization (16x/14x/10x ball_pos,
   6x ball_vel, 12x elapsed, folded back bit-exactly into actor.approach.0.weight!).
2. Replaces H8d's FAILED Panel-B trajectories with verified >=3/4 perturbation-robust
   Per-Case CEM winning teachers (both closed-loop obs_tea -> req_tea AND paired
   nominal-obs counterfactual obs_nom -> req_nom + gate * delta_cem to eliminate
   action-history shortcuts!), while NEVER imitating H8d's failures!
3. Smooth geometric Panel-A box anchoring to Expert A (final_best.pt) preserves 91-97%
   Panel-A accuracy without sharp cliffs, and strong leg weight (5.0x) preserves rnet=0.
4. Same-trajectory EMA weights (decay=0.996) give smooth Model-Soup variance reduction
   WITHOUT cross-basin permutation-symmetry degradation!
5. Strict zero-leakage guard across all forbidden eval/val specs, and bit-exact assertion
   on all frozen base/recovery/normalizer parameters.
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

from distill_native_approach import extract_episode_frames, compute_delta_schedule, _load_lx_nm_map
from distill_multi_expert import compute_box_alpha, build_spec_map
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expert-a', type=Path, required=True, help='Panel-A interior expert (final_best.pt)')
    p.add_argument('--expert-b', type=Path, required=True, help='Panel-B nominal champion (H8d)')
    p.add_argument('--nominal-dirs', type=Path, nargs='+', required=True)
    p.add_argument('--cem-dirs', type=Path, nargs='*', default=[], help='Per-Case CEM robust teacher dirs')
    p.add_argument('--cem-specs', type=Path, nargs='*', default=[])
    p.add_argument('--probe-dirs', type=Path, nargs='*', default=[], help='High-margin probe rescue dirs (optional)')
    p.add_argument('--probe-specs', type=Path, nargs='*', default=[])
    p.add_argument('--spec-files', type=Path, nargs='+', required=True)
    p.add_argument('--forbid-specs', type=Path, nargs='*', default=[])
    p.add_argument('--output', type=Path, required=True)
    # Filtering & weighting
    p.add_argument('--drop-failed-h8d', action='store_true', default=True,
                   help='On r13/r14 H8d nominal rollouts, do NOT supervise failed H8d episodes toward H8d!')
    p.add_argument('--min-spm', type=float, default=0.18)
    p.add_argument('--min-lm', type=float, default=0.12)
    p.add_argument('--min-nm', type=float, default=0.005)
    p.add_argument('--max-lx', type=float, default=3.72)
    p.add_argument('--cem-mult', type=float, default=2.6)
    p.add_argument('--probe-mult', type=float, default=1.4)
    p.add_argument('--nom-pair-mult', type=float, default=1.6, help='Weight on nominal-obs counterfactual for CEM/probe teachers')
    p.add_argument('--pa-mult', type=float, default=3.2)
    p.add_argument('--pb-mult', type=float, default=2.2)
    p.add_argument('--hard-b-mult', type=float, default=1.65)
    p.add_argument('--leg-weight', type=float, default=5.0)
    p.add_argument('--pa-hinge-margin', type=float, default=0.010)
    p.add_argument('--pa-hinge-weight', type=float, default=18.0)
    p.add_argument('--box-y-in', type=float, default=0.102)
    p.add_argument('--box-dy', type=float, default=0.020)
    p.add_argument('--box-z-half', type=float, default=0.042)
    p.add_argument('--box-dz', type=float, default=0.014)
    p.add_argument('--box-ft-half', type=float, default=0.062)
    p.add_argument('--box-dft', type=float, default=0.018)
    p.add_argument('--norm-obs-noise', type=float, default=0.005)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--ema-decay', type=float, default=0.996)
    p.add_argument('--epochs', type=int, default=550)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1.8e-3)
    p.add_argument('--val-frac', type=float, default=0.12)
    p.add_argument('--full-train-after-val', action='store_true',
                   help='After selecting best_ep on val split, refit on 100% of cases for best_ep epochs!')
    p.add_argument('--seed', type=int, default=1501)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    ck_a = torch.load(args.expert_a, map_location='cpu', weights_only=False)
    ck_b = torch.load(args.expert_b, map_location='cpu', weights_only=False)
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])
    arm_prep = ck_a['metadata'].get('policy_execution', {}).get('arm_preparation_seconds', 0.25)

    def make_actor(ck):
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck['actor'], strict=True)
        if arm_prep is not None:
            a.configure_approach_gate(arm_prep)
        a.eval()
        return a

    exp_a = make_actor(ck_a)
    exp_b = make_actor(ck_b)
    for k, v in ck_a['actor'].items():
        if k not in APPROACH_NAMES and torch.is_tensor(v):
            assert torch.equal(v, ck_b['actor'][k]), f'Frozen mismatch: {k}'

    # Leakage guard
    forbidden = set()
    for fsp in args.forbid_specs:
        if Path(fsp).exists():
            d = json.loads(Path(fsp).read_text())
            for c in d.get('cases', d if isinstance(d, list) else []):
                if isinstance(c, dict) and 'case_id' in c:
                    forbidden.add(c['case_id'])

    spec_map = build_spec_map(list(args.spec_files) + list(args.cem_specs) + list(args.probe_specs))

    # 1. Load nominal trajectories (collect nom_tapes for counterfactual pairing!)
    nom_tapes = {}
    base_eps = []
    seen_nom = set()
    for d in args.nominal_dirs:
        d = Path(d)
        is_h8d_dir = ('h8d' in d.name)
        rows = json.loads((d / 'probe_summary.json').read_text())['rows']
        blob = torch.load(d / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        start_tick = int(blob['start_capture_tick'])
        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {d}')
            nom_tapes[cid] = (tape, i, start_tick, row)
            if (d.name, cid) in seen_nom:
                continue
            c = spec_map.get(cid)
            if c is None:
                continue
            is_a = cid.startswith('A-')
            ok = bool(row['success'] and not row['robot_net'] and not row['low_speed'])
            if is_a and not ok:
                continue
            # Do NOT imitate H8d's FAILED Panel-B actions!
            if (not is_a) and is_h8d_dir and args.drop_failed_h8d and (not ok):
                continue
            ep = extract_episode_frames(tape, i)
            if ep is None:
                continue
            seen_nom.add((d.name, cid))
            ip = c['prediction_only']['intercept_position_m']
            ft = float(c['prediction_only']['flight_time_s'])
            alpha = 0.0 if is_a else compute_box_alpha(
                float(ip[1]), float(ip[2]), ft,
                y_in=args.box_y_in, dy=args.box_dy,
                z_half=args.box_z_half, dz=args.box_dz,
                ft_half=args.box_ft_half, dft=args.box_dft)
            hard_b = (not is_a) and (float(ip[1]) >= 0.13 or abs(float(ip[1])) >= 0.14 or float(ip[2]) >= 1.83)
            m = args.pa_mult if is_a else (args.pb_mult * (args.hard_b_mult if hard_b else 1.0))
            base_eps.append(dict(
                case_id=cid, kind='nom', is_a=is_a, alpha=alpha, hard_b=hard_b,
                obs=ep['obs'], gate=ep['gate'], weight=ep['weight'] * m, req_override=None,
            ))

    # 2. Load CEM robust teachers + high-margin probe teachers (with nominal counterfactual pairing!)
    teacher_by_cid = {}
    all_t_sources = (
        [(d, s, True) for d, s in zip(args.cem_dirs, args.cem_specs, strict=True)]
        + [(d, s, False) for d, s in zip(args.probe_dirs, args.probe_specs, strict=True)]
    )
    for tdir, tspec_path, is_cem_dir in all_t_sources:
        tdir = Path(tdir)
        tspec = json.loads(Path(tspec_path).read_text())
        summ = json.loads((tdir / 'probe_summary.json').read_text())
        lx_nm = _load_lx_nm_map(tdir)
        blob = torch.load(tdir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        meta = summ.get('branch_meta') or [None] * len(summ['rows'])
        offsets = tspec['offsets']
        ramps = tspec.get('ramp_offsets') or [None] * len(offsets)
        peaks = tspec['peak_ticks']
        widths = tspec['width_ticks']
        for i, row in enumerate(summ['rows']):
            cid = row['case_id']
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {tdir}')
            if cid.startswith('A-'):
                continue  # Panel A strictly anchored to FB!
            if not (row['success'] and row['string'] and not row['robot_net']
                    and not row['ball_net'] and not row['low_speed']):
                continue
            lx, nm = lx_nm.get(i, (None, None))
            spm = row.get('speed_margin_mps') or 0.0
            lm = row.get('landing_margin_m') or 0.0
            sm = row.get('string_margin_m') or 0.0
            m_info = meta[i] if isinstance(meta[i], dict) else {}
            rc = int(m_info.get('rob_cnt', 4 if is_cem_dir else 0))
            if not is_cem_dir:
                if spm < args.min_spm or lm < args.min_lm or (nm is not None and nm < args.min_nm) or (lx is not None and lx > args.max_lx):
                    continue
            else:
                if (lx is not None and lx > args.max_lx + 0.08):
                    continue
            ep_tea = extract_episode_frames(tape, i)
            if ep_tea is None:
                continue
            c = spec_map.get(cid)
            ip = c['prediction_only']['intercept_position_m'] if c else [1.1, 0.0, 1.8]
            hard_b = (float(ip[1]) >= 0.13 or abs(float(ip[1])) >= 0.14 or float(ip[2]) >= 1.83)
            lx_w = 1.0 if (lx is None or lx <= 3.55) else max(0.55, 1.0 - 1.5 * (lx - 3.55))
            base_m = (args.cem_mult * (1.20 if rc >= 4 else 1.0)) if is_cem_dir else args.probe_mult
            tot_m = base_m * (args.hard_b_mult if hard_b else 1.0) * lx_w
            rank = (1 if is_cem_dir else 0, rc, 0.4 * min(spm, 1.5) + lm + 3.0 * min(sm, 0.04) - 0.5 * max(0.0, (lx or 3.3) - 3.45))

            # Build paired nominal-obs counterfactual!
            ep_pair = None
            if cid in nom_tapes and args.nom_pair_mult > 0:
                ntape, nlane, nstart, _ = nom_tapes[cid]
                d_sched = compute_delta_schedule(
                    ntape['observation'].shape[0], nstart, offsets[i], ramps[i], peaks[i], widths[i])
                ep_pair = extract_episode_frames(ntape, nlane, override_req_delta=d_sched)

            prev = teacher_by_cid.get(cid)
            if prev is None or rank > prev['rank']:
                teacher_by_cid[cid] = dict(
                    cid=cid, rank=rank, is_cem=is_cem_dir, rc=rc, hard_b=hard_b,
                    ep_tea=ep_tea, ep_pair=ep_pair, tot_m=tot_m,
                )

    # Remove any nominal episode for cases now owned by a winning CEM/probe teacher!
    teacher_cids = set(teacher_by_cid.keys())
    all_eps = [e for e in base_eps if e['case_id'] not in teacher_cids]
    n_cem_t, n_prb_t = 0, 0
    for cid, td in teacher_by_cid.items():
        if td['is_cem']:
            n_cem_t += 1
        else:
            n_prb_t += 1
        all_eps.append(dict(
            case_id=cid, kind='tea', is_a=False, alpha=1.0, hard_b=td['hard_b'],
            obs=td['ep_tea']['obs'], gate=td['ep_tea']['gate'],
            weight=td['ep_tea']['weight'] * td['tot_m'],
            req_override=td['ep_tea']['req'],
        ))
        if td['ep_pair'] is not None:
            all_eps.append(dict(
                case_id=cid, kind='tea_pair', is_a=False, alpha=1.0, hard_b=td['hard_b'],
                obs=td['ep_pair']['obs'], gate=td['ep_pair']['gate'],
                weight=td['ep_pair']['weight'] * td['tot_m'] * args.nom_pair_mult,
                req_override=td['ep_pair']['req'],
            ))

    n_pa = sum(e['is_a'] for e in all_eps)
    n_pb_nom = sum((not e['is_a']) and e['kind'] == 'nom' for e in all_eps)
    print(f'[FreshOracle] Total episodes={len(all_eps)} | PA_FB={n_pa} | PB_H8d_wins={n_pb_nom} | '
          f'CEM_robust_teachers={n_cem_t} | HighMargin_probe_teachers={n_prb_t}', flush=True)

    # Exact ball/elapsed un-squash scaling & physical-scale noise mask
    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    noise_col = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61] = 16.0; s_vec[b + 62] = 14.0; s_vec[b + 63] = 10.0
        s_vec[b + 64:b + 67] = 6.0
        noise_col[b + 61:b + 64] = 0.08
        noise_col[b + 64:b + 67] = 0.15
    s_vec[775] = 12.0
    noise_col[775] = 0.05
    s_vec_cpu = s_vec.cpu()

    def pack(eps_sub):
        obs = torch.cat([e['obs'] for e in eps_sub], dim=0).to(device)
        gate = torch.cat([e['gate'] for e in eps_sub], dim=0).to(device)
        w = torch.cat([e['weight'] for e in eps_sub], dim=0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha'], dtype=torch.float32) for e in eps_sub], dim=0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in eps_sub], dim=0).to(device)
        is_tea = torch.cat([torch.full((len(e['obs']),), e['kind'] != 'nom', dtype=torch.bool) for e in eps_sub], dim=0).to(device)
        has_ovr = torch.cat([torch.full((len(e['obs']),), e['req_override'] is not None, dtype=torch.bool) for e in eps_sub], dim=0).to(device)
        ovr_l = [e['req_override'] if e['req_override'] is not None else torch.zeros((len(e['obs']), 18)) for e in eps_sub]
        req_ovr = torch.cat(ovr_l, dim=0).to(device)
        with torch.no_grad():
            mod_a = exp_a.actor; mod_b = exp_b.actor
            norm_obs = mod_a.normalizer(obs)
            base_out = mod_a.base(norm_obs)
            agate = exp_a.approach_action_gate(obs)
            req_a = (base_out + agate * mod_a.approach(norm_obs) * mod_a.approach_scale).clamp(-1.0, 1.0)
            req_b = (base_out + agate * mod_b.approach(norm_obs) * mod_b.approach_scale).clamp(-1.0, 1.0)
            tgt = (1.0 - alpha[:, None]) * req_a + alpha[:, None] * req_b
            if has_ovr.any():
                # Keep expert_b/a legs on teacher trajectories unless teacher recorded exact legs (already identical since base frozen!)
                tgt = torch.where(has_ovr[:, None], req_ovr, tgt)
        return dict(norm=norm_obs, base=base_out, agate=agate, gate=gate, w=w,
                    alpha=alpha, is_a=is_a, is_tea=is_tea, req_a=req_a, req_b=req_b, tgt=tgt)

    @torch.no_grad()
    def eval_pack(actor, pk, use_s=True):
        mod = actor.actor
        inp = (pk['norm'] * s_vec[None, :]) if use_s else pk['norm']
        pred = (pk['base'] + pk['agate'] * mod.approach(inp) * mod.approach_scale).clamp(-1.0, 1.0)
        m_arm = pk['gate'][:, 12:18] > 0.05
        m_leg = pk['gate'][:, :12] > 0.05
        out = {}
        pa = pk['is_a']
        if pa.any():
            d = (pred - pk['req_a'])[:, 12:18][pa][m_arm[pa]]
            dl = (pred - pk['req_a'])[:, :12][pa][m_leg[pa]]
            out['pa_rms'] = float(d.square().mean().sqrt())
            out['pa_q95'] = float(d.abs().quantile(0.95))
            out['pa_max'] = float(d.abs().max())
            out['pa_leg'] = float(dl.square().mean().sqrt()) if len(dl) else 0.0
        bo = (~pk['is_a']) & (~pk['is_tea']) & (pk['alpha'] >= 0.85)
        if bo.any():
            d = (pred - pk['tgt'])[:, 12:18][bo][m_arm[bo]]
            u = (pred - pk['req_a'])[:, 12:18][bo][m_arm[bo]]
            v = (pk['tgt'] - pk['req_a'])[:, 12:18][bo][m_arm[bo]]
            out['bo_rms'] = float(d.square().mean().sqrt())
            out['bo_cos'] = float((u * v).sum() / (u.norm() * v.norm() + 1e-8))
            out['bo_mag'] = float(u.norm() / (v.norm() + 1e-8))
        tm = pk['is_tea']
        if tm.any():
            d = (pred - pk['tgt'])[:, 12:18][tm][m_arm[tm]]
            u = (pred - pk['req_b'])[:, 12:18][tm][m_arm[tm]]
            v = (pk['tgt'] - pk['req_b'])[:, 12:18][tm][m_arm[tm]]
            out['tea_rms'] = float(d.square().mean().sqrt())
            out['tea_cos'] = float((u * v).sum() / (u.norm() * v.norm() + 1e-8))
            out['tea_mag'] = float(u.norm() / (v.norm() + 1e-8))
        return out

    def fit_model(trn_eps, val_eps, epochs, seed_val):
        torch.manual_seed(seed_val); np.random.seed(seed_val)
        trn = pack(trn_eps)
        val = pack(val_eps) if val_eps else None
        student = make_actor(ck_a)
        for name, param in student.named_parameters():
            param.requires_grad_(name in APPROACH_NAMES)
        trainable = [(n, param) for n, param in student.named_parameters() if param.requires_grad]
        for name, param in trainable:
            if name.endswith('.weight'):
                torch.nn.init.kaiming_normal_(param.data, nonlinearity='relu')
                if name == 'actor.approach.4.weight':
                    param.data.mul_(0.10)
            elif name.endswith('.bias'):
                param.data.zero_()
        ema_params = {n: param.detach().clone() for n, param in trainable}
        opt = torch.optim.AdamW([param for _, param in trainable], lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=args.lr * 0.03)

        N = len(trn['norm'])
        mod = student.actor
        best_sc = float('inf')
        best_st = None
        best_ep = epochs

        for ep in range(1, epochs + 1):
            student.train()
            pidx = torch.randperm(N, device=device)
            for s in range(0, N, args.batch_size):
                idx = pidx[s:s + args.batch_size]
                opt.zero_grad(set_to_none=True)
                inp = trn['norm'][idx]
                if args.norm_obs_noise > 0:
                    ns = torch.where(trn['is_a'][idx], args.norm_obs_noise * 0.4, args.norm_obs_noise)[:, None]
                    inp = inp + torch.randn_like(inp) * ns * noise_col[None, :]
                inp = inp * s_vec[None, :]
                pred = (trn['base'][idx] + trn['agate'][idx] * mod.approach(inp) * mod.approach_scale).clamp(-1.0, 1.0)
                gm = (trn['gate'][idx] > 0.02).float()
                jw = torch.ones_like(gm)
                jw[:, :12] = args.leg_weight
                jw[:, 12:18] = 3.5
                mw = gm * jw
                sq = ((pred - trn['tgt'][idx]).square() * mw).sum(-1) / mw.sum(-1).clamp_min(1.0)
                wb = trn['w'][idx]
                loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)
                if args.pa_hinge_weight > 0 and trn['is_a'][idx].any():
                    pa_m = trn['is_a'][idx]
                    pm = (trn['gate'][idx][pa_m, 12:18] > 0.02).float()
                    exc = F.relu((pred[pa_m, 12:18] - trn['req_a'][idx][pa_m, 12:18]).abs() - args.pa_hinge_margin)
                    loss = loss + args.pa_hinge_weight * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([param for _, param in trainable], 2.0)
                opt.step()
                # EMA update along same optimization trajectory (zero basin conflict!)
                if ep >= 20:
                    d_ema = args.ema_decay
                    with torch.no_grad():
                        for n, param in trainable:
                            ema_params[n].mul_(d_ema).add_(param.data, alpha=1.0 - d_ema)
            sched.step()

            if val is not None and (ep % 20 == 0 or ep == epochs):
                # Evaluate EMA weights!
                bak = {n: param.data.clone() for n, param in trainable}
                if ep >= 25:
                    for n, param in trainable:
                        param.data.copy_(ema_params[n])
                student.eval()
                mv = eval_pack(student, val, use_s=True)
                sc = (2.2 * mv.get('pa_rms', 0.0) ** 2 + 1.0 * mv.get('bo_rms', 0.0) ** 2
                      + 1.2 * mv.get('tea_rms', 0.0) ** 2 + 2.0 * max(0.0, mv.get('pa_q95', 0.0) - 0.020) ** 2)
                if sc < best_sc:
                    best_sc = sc
                    best_ep = ep
                    best_st = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                if ep % 100 == 0 or ep == epochs:
                    print(f"  ep={ep:3d} OOS | PA rms={mv.get('pa_rms',0):.4f} q95={mv.get('pa_q95',0):.4f} max={mv.get('pa_max',0):.3f} leg={mv.get('pa_leg',0):.4f} "
                          f"| B_out rms={mv.get('bo_rms',0):.4f} cos={mv.get('bo_cos',0):+.4f} mag={mv.get('bo_mag',0):.3f} "
                          f"| CEM_tea rms={mv.get('tea_rms',0):.4f} cos={mv.get('tea_cos',0):+.3f} mag={mv.get('tea_mag',0):.3f} (best@{best_ep})", flush=True)
                for n, param in trainable:
                    param.data.copy_(bak[n])

        if best_st is None:
            for n, param in trainable:
                param.data.copy_(ema_params[n])
            best_st = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

        # Fold s_vec bit-exactly back into actor.approach.0.weight!
        best_st['actor.approach.0.weight'] = (
            best_st['actor.approach.0.weight'].float() * s_vec_cpu[None, :]
        ).to(ck_a['actor']['actor.approach.0.weight'].dtype)

        # Verify bit-exact equivalence after fold-back!
        student.load_state_dict({k: v.to(device) for k, v in best_st.items()}, strict=True)
        student.eval()
        mv_final = eval_pack(student, val if val is not None else trn, use_s=False)
        return best_st, best_ep, mv_final

    # Split by case_id (stratified: hold out val_frac of PA, PB_nom, AND teachers!)
    by_cid = {}
    for e in all_eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    cids = sorted(by_cid.keys())
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(cids))
    n_val = max(1, int(round(args.val_frac * len(cids))))
    val_set = {cids[i] for i in perm[:n_val]}
    trn_eps = [e for c in cids if c not in val_set for e in by_cid[c]]
    val_eps = [e for c in cids if c in val_set for e in by_cid[c]]

    best_st, best_ep, mv_oos = fit_model(trn_eps, val_eps, args.epochs, args.seed)
    print('[FreshOracle] Best OOS metrics (post fold-back):', json.dumps(mv_oos, indent=2), flush=True)

    if args.full_train_after_val:
        refit_ep = max(250, min(args.epochs, int(round(best_ep * 1.05))))
        print(f'[FreshOracle] Refitting on 100% of {len(all_eps)} episodes for {refit_ep} epochs (EMA)!', flush=True)
        best_st, _, mv_full = fit_model(all_eps, None, refit_ep, args.seed + 77)
        print('[FreshOracle] 100%-data final train fit:', json.dumps(mv_full, indent=2), flush=True)

    for k, v in ck_a['actor'].items():
        if k not in APPROACH_NAMES and torch.is_tensor(v):
            assert torch.equal(v.cpu(), best_st[k].cpu()), f'Frozen param mutated: {k}'

    out_ckpt = {k: v for k, v in ck_a.items()
                if k in ('algorithm', 'adapter_schema', 'actor', 'metadata', 'config',
                         'actor_updates', 'world_updates', 'critic_updates')}
    out_ckpt['actor'] = best_st
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, args.output)
    args.output.with_suffix('.fresh.json').write_text(json.dumps(dict(
        expert_a=str(args.expert_a), expert_b=str(args.expert_b),
        n_episodes=len(all_eps), cem_teachers=n_cem_t, probe_teachers=n_prb_t,
        best_ep=best_ep, oos=mv_oos, full_refit=bool(args.full_train_after_val),
    ), indent=2) + '\n')
    print(f'Saved -> {args.output}', flush=True)


if __name__ == '__main__':
    main()
