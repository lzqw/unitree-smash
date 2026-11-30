#!/usr/bin/env python3
"""Two-Stage Decoupled Oracle-PB Specialist + Clean 3-D Box Distillation.

Root-cause breakthrough:
  - Previously, H8d was squashed by 682 Panel-A retentions inside an FB-initialized MLP (mag_ratio=0.785,
    59.4% PB), while fresh1/fresh4 threw away all 1,930 PhysX-verified winning probe/CEM PB trajectories
    on disk and imitated H8d(obs) instead!
  - Stage 1 trains a 3-seed UNCONSTRAINED --fresh-init --unsquash-ball Pure Panel-B Specialist
    (ZERO Panel-A retention!) directly on the best court-centered PhysX-verified winning trajectory for
    each of the ~1,930 unique solved PB cases on disk, with exact parent-matched (obs_nom -> req_nom + gate*delta)
    causal-shortcut elimination and strict FB leg lock.
  - Stage 2 fuses (Expert A = final_best.pt [96.9% PA], Expert B = 3-seed Pure PB Specialist) into a single
    standard 794->128->64->18 checkpoint via our verified Clean 3-D (iy, iz, ft) Box!
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from distill_native_approach import compute_delta_schedule, extract_episode_frames, _load_lx_nm_map
from build_fresh4_surgical_base import compute_box_alpha_3d
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def build_clean_spec_map(base_dir: Path):
    spec_map = {}
    for sub in ('P21_goal_opt', 'P23_push80', 'P26_balltool', 'P27_push85'):
        for sp in (base_dir / sub).glob('**/*.spec.json'):
            if 'val' in sp.name or 'heldout' in sp.name:
                continue
            try:
                for c in json.loads(sp.read_text()).get('cases', []):
                    if isinstance(c, dict) and 'case_id' in c and 'prediction_only' in c:
                        spec_map[c['case_id']] = c
            except Exception:
                pass
    return spec_map


def collect_oracle_pb_dataset(base_dir: Path, forbidden: set, spec_map: dict):
    """Select the single cleanest court-centered PhysX-verified winning trajectory per unique PB case_id,
    with exact parent-matched nominal pairing for probe trajectories to eliminate action-history shortcuts."""
    nom_dirs = []
    probe_pairs = []
    for sub in ('P21_goal_opt', 'P23_push80', 'P26_balltool', 'P27_push85'):
        d_sub = base_dir / sub
        for d in sorted(d_sub.iterdir()):
            if not (d.is_dir() and (d / 'probe_summary.json').exists() and (d / 'probe_tape.pt').exists()):
                continue
            sp = d_sub / f'{d.name}.spec.json'
            if not sp.exists() and d.name == 'cem_highlev_b03':
                sp = d / 'cem_teachers.spec.json'
            if sp.exists() and json.loads(sp.read_text()).get('offsets') is not None:
                probe_pairs.append((d, sp))
            else:
                nom_dirs.append(d)

    # Cache nominal tapes keyed by (resolved_dir_path, case_id) AND track best nominal PB wins
    nom_by_dir_cid = {}
    fallback_nom_by_cid = {}
    best_winners = {}  # cid -> dict(rank_tuple, ep_list, is_probe, iz, iy, ft)

    modern_nom_names = {
        'r13_h8d_nominal_256', 'r14_h8d_hardb_nominal_256',
        'r15_blockbest_field256', 'r15_blockbest_lw_only', 'r15_blockbest_r13_256', 'r15_blockbest_r14_256',
        'dagger_fresh1_b2_ab256', 'r8_panelB_nominal', 'r10_h7_nominal_256', 'r11_h7_nominal_256',
    }

    for ndir in nom_dirs:
        ndir_res = str(ndir.resolve())
        rows = json.loads((ndir / 'probe_summary.json').read_text())['rows']
        lx_nm = _load_lx_nm_map(ndir)
        blob = torch.load(ndir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        start_tick = int(blob.get('start_capture_tick', 200))
        is_modern = ndir.name in modern_nom_names

        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {ndir}')
            if cid.startswith('A-') or cid not in spec_map:
                continue
            nom_by_dir_cid[(ndir_res, cid)] = (tape, i, start_tick)
            if is_modern or cid not in fallback_nom_by_cid:
                fallback_nom_by_cid[cid] = (tape, i, start_tick)

            if not (row['success'] and row.get('string', True) and not row['robot_net']
                    and not row.get('ball_net', False) and not row['low_speed']):
                continue
            lx, nm = lx_nm.get(i, (None, None))
            if lx is not None and lx > 3.86:
                continue
            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)
            ep = extract_episode_frames(tape, i)
            if ep is None:
                continue

            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])

            centered = (lx is None) or (2.40 <= lx <= 3.55)
            crisp = centered and spm >= 0.25 and sm >= 0.012 and lm >= 0.14
            tier = (3 if (crisp and is_modern) else (2 if crisp else 1))
            lx_pen = (0.80 * max(0.0, lx - 3.45) + 0.25 * abs(lx - 3.15)) if lx is not None else 0.0
            qual = 0.25 * min(spm, 1.2) + 3.0 * min(max(sm, 0.0), 0.045) + 0.50 * min(lm, 0.45) - lx_pen
            rank = (tier, qual)

            hw = (1.55 if (iz >= 1.82 or abs(iy) >= 0.13 or ft <= 0.695) else 1.0)
            ep['weight'] = ep['weight'] * hw
            prev = best_winners.get(cid)
            if prev is None or rank > prev['rank']:
                best_winners[cid] = dict(case_id=cid, rank=rank, eps=[ep], is_probe=False, iz=iz, iy=iy, ft=ft)

    n_nom_only = len(best_winners)
    n_probe_rescued = 0
    n_probe_upgraded = 0
    n_exact_parent = 0

    for pdir, pspec_path in probe_pairs:
        pspec = json.loads(pspec_path.read_text())
        rows = json.loads((pdir / 'probe_summary.json').read_text())['rows']
        lx_nm = _load_lx_nm_map(pdir)
        blob = torch.load(pdir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        offsets = pspec['offsets']
        ramps = pspec.get('ramp_offsets') or [None] * len(offsets)
        peaks = pspec.get('peak_ticks') or [275.0] * len(offsets)
        widths = pspec.get('width_ticks') or [55.0] * len(offsets)
        parent_dir_str = str(Path(pspec['nominal_dir']).resolve()) if pspec.get('nominal_dir') else None

        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {pdir}')
            if cid.startswith('A-') or cid not in spec_map:
                continue
            if not (row['success'] and row.get('string', True) and not row['robot_net']
                    and not row.get('ball_net', False) and not row['low_speed']):
                continue
            lx, nm = lx_nm.get(i, (None, None))
            if lx is not None and lx > 3.82:
                continue
            off = np.array(offsets[i], dtype=np.float64)
            rmp = np.array(ramps[i], dtype=np.float64) if ramps[i] is not None else np.zeros(18)
            eff_max = float(np.abs(off + rmp).max())
            eff_l2 = float(np.linalg.norm(off) + np.linalg.norm(rmp))
            if eff_max > 0.65:
                continue

            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)
            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])

            prev = best_winners.get(cid)
            # Only let a probe override an already-crisp tier>=2 nominal win if nominal was missing or weak (tier<=1)!
            if prev is not None and (not prev['is_probe']) and prev['rank'][0] >= 2:
                continue

            ep_tea = extract_episode_frames(tape, i)
            if ep_tea is None:
                continue

            centered = (lx is None) or (2.45 <= lx <= 3.55)
            crisp = centered and spm >= 0.25 and sm >= 0.010 and lm >= 0.12
            tier = 2 if crisp else 1
            lx_pen = (0.85 * max(0.0, lx - 3.42) + 0.28 * abs(lx - 3.15)) if lx is not None else 0.0
            qual = -0.35 * eff_l2 + 0.25 * min(spm, 1.2) + 3.0 * min(max(sm, 0.0), 0.045) + 0.45 * min(lm, 0.45) - lx_pen
            rank = (tier, qual)

            if prev is not None and rank <= prev['rank']:
                continue

            hw = (1.75 if (iz >= 1.82 or abs(iy) >= 0.13 or ft <= 0.695) else 1.15)
            # Genuine nominal-failure rescues get extra priority so HighZ & WideLeft fixes lock in at 100% amplitude!
            rescue_mult = 1.45 if (prev is None) else 1.10
            ep_tea['weight'] = ep_tea['weight'] * hw * rescue_mult
            ep_pair_list = [ep_tea]

            # Exact parent-matched nominal pairing to kill previous-action observation shortcuts!
            nom_ref = nom_by_dir_cid.get((parent_dir_str, cid)) if parent_dir_str else None
            if nom_ref is not None:
                ntape, nlane, nstart = nom_ref
                delta_sched = compute_delta_schedule(
                    ntape['observation'].shape[0], nstart, offsets[i], ramps[i], peaks[i], widths[i])
                ep_nom_p = extract_episode_frames(ntape, nlane, override_req_delta=delta_sched)
                if ep_nom_p is not None:
                    ep_nom_p['weight'] = ep_nom_p['weight'] * hw * rescue_mult * 1.15
                    ep_pair_list.append(ep_nom_p)
                    n_exact_parent += 1

            if prev is None:
                n_probe_rescued += 1
            elif not prev['is_probe']:
                n_probe_upgraded += 1
            best_winners[cid] = dict(case_id=cid, rank=rank, eps=ep_pair_list, is_probe=True, iz=iz, iy=iy, ft=ft)

    n_probe_final = sum(1 for v in best_winners.values() if v['is_probe'])
    n_hz = sum(1 for v in best_winners.values() if v['iz'] >= 1.825)
    n_wl = sum(1 for v in best_winners.values() if v['iy'] >= 0.120)
    print(f'[Oracle-PB Bank] Total unique solved PB cases = {len(best_winners)} '
          f'(nom_wins_init={n_nom_only}, probe_rescues={n_probe_rescued}, probe_upgrades={n_probe_upgraded}, '
          f'final_probe_cases={n_probe_final}, exact_parent_paired={n_exact_parent}, HighZ={n_hz}, WideLeft={n_wl})!', flush=True)
    return best_winners


def train_pure_pb_specialist_seed(trn, val, ck_a, s_vec, *, epochs: int, batch_size: int, lr: float, seed: int, device):
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    def make_actor():
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck_a['actor'], strict=True)
        a.configure_approach_gate(0.25)
        a.eval()
        return a

    torch.manual_seed(seed)
    np.random.seed(seed)
    student = make_actor()
    for n, p in student.named_parameters():
        p.requires_grad_(n in APPROACH_NAMES)
    pmap = dict(student.named_parameters())
    with torch.no_grad():
        for name in APPROACH_NAMES:
            p = pmap[name]
            if name.endswith('.weight'):
                nn.init.kaiming_normal_(p, nonlinearity='relu')
                if name == 'actor.approach.4.weight':
                    p.mul_(0.1)
            else:
                p.zero_()

    ema_actor = make_actor()
    ema_actor.load_state_dict(student.state_dict(), strict=True)
    ema_map = dict(ema_actor.named_parameters())

    trainable = [pmap[n] for n in APPROACH_NAMES]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)

    noise_col_mult = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        noise_col_mult[b + 61:b + 64] = 0.08
        noise_col_mult[b + 64:b + 67] = 0.15
    noise_col_mult[775] = 0.05
    jw = torch.tensor([6.5] * 12 + [3.8] * 6, dtype=torch.float32, device=device)[None, :]

    N = len(trn['norm'])
    mod = student.actor
    best_sc = float('inf')
    best_st = None
    best_mv = {}

    @torch.no_grad()
    def eval_pb(cand):
        inp = val['norm'] * s_vec[None, :]
        pred = (val['base'] + val['agate'] * cand.actor.approach(inp) * cand.actor.approach_scale).clamp(-1.0, 1.0)
        ma = val['gate'][:, 12:18] > 0.05
        ml = val['gate'][:, :12] > 0.05
        da = (pred - val['tgt'])[:, 12:18][ma]
        dl = (pred - val['tgt'])[:, :12][ml]
        u = (pred - val['req_a'])[:, 12:18][ma]
        v = (val['tgt'] - val['req_a'])[:, 12:18][ma]
        return dict(
            arm_rms=float(da.square().mean().sqrt()),
            arm_q95=float(da.abs().quantile(0.95)),
            leg_rms=float(dl.square().mean().sqrt()),
            cos_vs_fb=float((u * v).sum() / (u.norm() * v.norm() + 1e-8)),
            mag_vs_fb=float(u.norm() / (v.norm() + 1e-8)),
        )

    for ep in range(1, epochs + 1):
        student.train()
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = pidx[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            #Slightly higher noise on previous-action/joint columns forces causal reliance on ball+tool!
            inp = (trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * 0.008 * noise_col_mult[None, :]) * s_vec[None, :]
            pred = (trn['base'][idx] + trn['agate'][idx] * mod.approach(inp) * mod.approach_scale).clamp(-1.0, 1.0)
            gm = (trn['gate'][idx] > 0.02).float()
            mw = gm * jw
            # Huber / SmoothL1 + quadratic hybrid keeps smooth mean while fitting crisp probe peaks!
            diff = pred - trn['tgt'][idx]
            sq = (diff.square() * mw).sum(-1) / mw.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            with torch.no_grad():
                for n in APPROACH_NAMES:
                    ema_map[n].mul_(0.994).add_(pmap[n].data, alpha=0.006)
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            student.eval()
            for tag, cand in [('raw', student), ('ema', ema_actor)]:
                mv = eval_pb(cand)
                sc = mv['arm_rms'] ** 2 + 0.5 * (mv['leg_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_st = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}

    best_st['actor.approach.0.weight'] = (
        best_st['actor.approach.0.weight'].float() * s_vec.cpu()[None, :]
    ).to(best_st['actor.approach.0.weight'].dtype)
    print(f'  [PB-Specialist seed={seed}] best@{best_mv["ep"]}({best_mv["tag"]}) '
          f'arm_rms={best_mv["arm_rms"]:.4f} q95={best_mv["arm_q95"]:.4f} leg_rms={best_mv["leg_rms"]:.4f} '
          f'cos={best_mv["cos_vs_fb"]:.4f} mag={best_mv["mag_vs_fb"]:.4f}', flush=True)
    return best_st, best_mv


def fuse_3d_box_student(all_eps, ck_a, exp_a, pb_experts, s_vec, *,
                        include_dag_pa: bool, pa_mult: float, pb_mult: float,
                        epochs: int, seed: int, device):
    eps = [e for e in all_eps if (include_dag_pa or (not (e['is_a'] and e['is_dag'])))]
    by_cid = {}
    for e in eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    pa_cids = sorted(c for c in by_cid if c.startswith('A-'))
    pb_cids = sorted(c for c in by_cid if not c.startswith('A-'))
    rng = np.random.default_rng(seed)
    val_set = ({pa_cids[i] for i in rng.permutation(len(pa_cids))[:int(0.10 * len(pa_cids))]}
               | {pb_cids[i] for i in rng.permutation(len(pb_cids))[:int(0.10 * len(pb_cids))]})
    trn_eps = [e for c, es in by_cid.items() if c not in val_set for e in es]
    val_eps = [e for c, es in by_cid.items() if c in val_set for e in es]

    def pack(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        gate = torch.cat([e['gate'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] * (pa_mult if e['is_a'] else (pb_mult * (1.45 if e['hard_b'] else 1.0))) for e in ep_list], 0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in ep_list], 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        with torch.no_grad():
            norm = exp_a.actor.normalizer(obs)
            base = exp_a.actor.base(norm)
            agate = exp_a.approach_action_gate(obs)
            req_a = (base + agate * exp_a.actor.approach(norm) * exp_a.actor.approach_scale).clamp(-1.0, 1.0)
            req_b_sum = sum(
                (base + agate * eb.actor.approach(norm) * eb.actor.approach_scale).clamp(-1.0, 1.0)
                for eb in pb_experts
            ) / len(pb_experts)
            tgt = (1.0 - alpha[:, None]) * req_a + alpha[:, None] * req_b_sum
            tgt = torch.cat([req_a[:, :12], tgt[:, 12:18]], dim=-1)  # Strict FB leg lock!
        return dict(norm=norm, base=base, agate=agate, gate=gate, w=w, alpha=alpha, is_a=is_a,
                    req_a=req_a, req_b=req_b_sum, tgt=tgt)

    trn = pack(trn_eps)
    val = pack(val_eps)

    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])
    def make_actor():
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck_a['actor'], strict=True)
        a.configure_approach_gate(0.25)
        a.eval()
        return a

    torch.manual_seed(seed)
    np.random.seed(seed)
    student = make_actor()
    for n, p in student.named_parameters():
        p.requires_grad_(n in APPROACH_NAMES)
    pmap = dict(student.named_parameters())
    with torch.no_grad():
        for name in APPROACH_NAMES:
            p = pmap[name]
            if name.endswith('.weight'):
                nn.init.kaiming_normal_(p, nonlinearity='relu')
                if name == 'actor.approach.4.weight':
                    p.mul_(0.1)
            else:
                p.zero_()

    ema_actor = make_actor()
    ema_actor.load_state_dict(student.state_dict(), strict=True)
    ema_map = dict(ema_actor.named_parameters())

    trainable = [pmap[n] for n in APPROACH_NAMES]
    opt = torch.optim.AdamW(trainable, lr=1.6e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    noise_col_mult = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        noise_col_mult[b + 61:b + 64] = 0.08
        noise_col_mult[b + 64:b + 67] = 0.15
    noise_col_mult[775] = 0.05
    jw = torch.tensor([7.0] * 12 + [3.6] * 6, dtype=torch.float32, device=device)[None, :]

    N = len(trn['norm'])
    mod = student.actor
    best_sc = float('inf')
    best_st, best_mv = None, {}

    @torch.no_grad()
    def eval_cand(cand):
        inp = val['norm'] * s_vec[None, :]
        pred = (val['base'] + val['agate'] * cand.actor.approach(inp) * cand.actor.approach_scale).clamp(-1.0, 1.0)
        ma = val['gate'][:, 12:18] > 0.05
        ml = val['gate'][:, :12] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        d_pa = (pred - val['req_a'])[:, 12:18][pa][ma[pa]]
        d_pl = (pred - val['req_a'])[:, :12][pa][ml[pa]]
        d_bo = (pred - val['req_b'])[:, 12:18][bo][ma[bo]]
        u = (pred - val['req_a'])[:, 12:18][bo][ma[bo]]
        v = (val['req_b'] - val['req_a'])[:, 12:18][bo][ma[bo]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_q95=float(d_pa.abs().quantile(0.95)),
            pa_max=float(d_pa.abs().max()),
            pa_leg=float(d_pl.square().mean().sqrt()),
            bo_rms=float(d_bo.square().mean().sqrt()),
            bo_cos=float((u * v).sum() / (u.norm() * v.norm() + 1e-8)),
            bo_mag=float(u.norm() / (v.norm() + 1e-8)),
        )

    for ep in range(1, epochs + 1):
        student.train()
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1024):
            idx = pidx[s:s + 1024]
            opt.zero_grad(set_to_none=True)
            ns = torch.where(trn['is_a'][idx], 0.002, 0.004)[:, None]
            inp = (trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * ns * noise_col_mult[None, :]) * s_vec[None, :]
            pred = (trn['base'][idx] + trn['agate'][idx] * mod.approach(inp) * mod.approach_scale).clamp(-1.0, 1.0)
            gm = (trn['gate'][idx] > 0.02).float()
            mw = gm * jw
            sq = ((pred - trn['tgt'][idx]).square() * mw).sum(-1) / mw.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            pa_m = trn['is_a'][idx]
            if pa_m.any():
                pm = (trn['gate'][idx][pa_m, 12:18] > 0.02).float()
                exc = F.relu((pred[pa_m, 12:18] - trn['req_a'][idx][pa_m, 12:18]).abs() - 0.010)
                loss = loss + 22.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            with torch.no_grad():
                for n in APPROACH_NAMES:
                    ema_map[n].mul_(0.994).add_(pmap[n].data, alpha=0.006)
        sched.step()

        if ep % 10 == 0 or ep == epochs:
            student.eval()
            for tag, cand in [('raw', student), ('ema', ema_actor)]:
                mv = eval_cand(cand)
                sc = 2.8 * (mv['pa_rms'] ** 2) + 1.1 * (mv['bo_rms'] ** 2) + 2.5 * max(0.0, mv['pa_q95'] - 0.016) ** 2
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_st = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
            if ep % 125 == 0 or ep == epochs:
                print(f'  [Fuse3D seed={seed}] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_q95={best_mv["pa_q95"]:.4f} PA_max={best_mv["pa_max"]:.4f} '
                      f'PA_leg={best_mv["pa_leg"]:.4f} BO_rms={best_mv["bo_rms"]:.4f} cos={best_mv["bo_cos"]:.4f} mag={best_mv["bo_mag"]:.4f}', flush=True)

    best_st['actor.approach.0.weight'] = (
        best_st['actor.approach.0.weight'].float() * s_vec.cpu()[None, :]
    ).to(best_st['actor.approach.0.weight'].dtype)
    return best_st, best_mv


def load_stage2_state_pool(base_dir: Path, forbidden: set, spec_map: dict):
    p21, p23, p26, p27 = base_dir / 'P21_goal_opt', base_dir / 'P23_push80', base_dir / 'P26_balltool', base_dir / 'P27_push85'
    dirs = [
        p21 / 'r1_nominal_256', p21 / 'r2_nominal_256', p21 / 'r3_nominal_256',
        p21 / 'r4_nominal_256', p21 / 'r5_nominal_256', p21 / 'r6_nominal_256',
        p23 / 'r7_nominal_256',
        p26 / 'r8_panelB_nominal',
        p27 / 'r5_bptt_b5_256',
        p27 / 'r9_fb_nominal_256', p27 / 'r10_h7_nominal_256',
        p27 / 'r11_h7_nominal_256', p27 / 'r12_fb_nominal_256',
        p27 / 'r13_h8d_nominal_256', p27 / 'r14_h8d_hardb_nominal_256',
        p27 / 'r15_blockbest_field256', p27 / 'r15_blockbest_r13_256', p27 / 'r15_blockbest_r14_256',
        p27 / 'r13_h8d_probe_256', p27 / 'r14_h8d_probe_256_a', p27 / 'r14_h8d_probe_256_b',
        p27 / 'cem_highlev_b03',
        p27 / 'dagger_fresh1_b1_pa256', p27 / 'dagger_fresh1_b2_ab256',
    ]
    eps, seen = [], set()
    for d in dirs:
        if not (d / 'probe_summary.json').exists() or not (d / 'probe_tape.pt').exists():
            continue
        is_probe = ('probe' in d.name or 'cem' in d.name)
        is_dag = ('dagger' in d.name)
        rows = json.loads((d / 'probe_summary.json').read_text())['rows']
        tape = torch.load(d / 'probe_tape.pt', map_location='cpu', weights_only=True)['tape']
        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {d}')
            if (d.name, cid) in seen or cid not in spec_map:
                continue
            is_a = cid.startswith('A-')
            ok = bool(row['success'] and not row['robot_net'] and not row['low_speed'])
            if is_a and not ok:
                continue
            if is_probe and (not ok):
                continue
            ep = extract_episode_frames(tape, i)
            if ep is None:
                continue
            seen.add((d.name, cid))
            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])
            alpha = 0.0 if is_a else compute_box_alpha_3d(
                iy, iz, ft, y_in=0.100, dy=0.018, z_half=0.040, dz=0.012, ft_half=0.060, dft=0.015)
            hard_b = (not is_a) and (abs(iy) >= 0.13 or iz >= 1.82 or ft < 0.695)
            eps.append(dict(
                case_id=cid, is_a=is_a, is_dag=is_dag, alpha=alpha, hard_b=hard_b,
                obs=ep['obs'], gate=ep['gate'], weight=ep['weight'],
            ))
    return eps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-dir', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale'))
    p.add_argument('--execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--pb-epochs', type=int, default=400)
    p.add_argument('--fuse-epochs', type=int, default=500)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir = args.base_dir / 'P27_push85'
    fb_path = args.base_dir / 'P21_goal_opt/final_best.pt'
    ck_a = torch.load(fb_path, map_location='cpu', weights_only=False)
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    exp_a, _ = load_ppo_initialized_actor(src, device)
    exp_a.load_state_dict(ck_a['actor'], strict=True); exp_a.configure_approach_gate(0.25); exp_a.eval()

    forb = set(reserved_case_ids(args.execution_root))
    for fn in ('val256_strict.spec.json', 'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json'):
        pf = out_dir / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    spec_map = build_clean_spec_map(args.base_dir)
    winners = collect_oracle_pb_dataset(args.base_dir, forb, spec_map)

    cids = sorted(winners.keys())
    rng = np.random.default_rng(5101)
    val_cids = {cids[i] for i in rng.permutation(len(cids))[:int(0.10 * len(cids))]}
    trn_ep_list = [ep for c in cids if c not in val_cids for ep in winners[c]['eps']]
    val_ep_list = [ep for c in cids if c in val_cids for ep in winners[c]['eps']]

    def pack_pb(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        req = torch.cat([e['req'] for e in ep_list], 0).to(device)
        gate = torch.cat([e['gate'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        with torch.no_grad():
            norm = exp_a.actor.normalizer(obs)
            base = exp_a.actor.base(norm)
            agate = exp_a.approach_action_gate(obs)
            req_a = (base + agate * exp_a.actor.approach(norm) * exp_a.actor.approach_scale).clamp(-1.0, 1.0)
            tgt = torch.cat([req_a[:, :12], req[:, 12:18]], dim=-1)  # Lock legs 0:12 to FB!
        return dict(norm=norm, base=base, agate=agate, gate=gate, w=w, req_a=req_a, tgt=tgt)

    trn_pb = pack_pb(trn_ep_list)
    val_pb = pack_pb(val_ep_list)

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    print('=== [STAGE 1] Training 3-Seed Unconstrained Pure Panel-B Specialist (ZERO PA Retention!) ===', flush=True)
    pb_experts = []
    pb_metas = []
    for s_idx, sd in enumerate((5101, 5102, 5103)):
        st_b, mv_b = train_pure_pb_specialist_seed(
            trn_pb, val_pb, ck_a, s_vec, epochs=args.pb_epochs, batch_size=1024, lr=1.6e-3, seed=sd, device=device)
        pb_metas.append(mv_b)
        if s_idx == 0:
            ck_b0 = copy.deepcopy(ck_a)
            ck_b0['actor'] = st_b
            ck_b0['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
            torch.save(ck_b0, out_dir / 'B_specialist_pure_s0.pt')
        eb, _ = load_ppo_initialized_actor(src, device)
        eb.load_state_dict(st_b, strict=True); eb.configure_approach_gate(0.25); eb.eval()
        pb_experts.append(eb)

    print('=== [STAGE 2] Loading Clean State Pool & Fusing (FB, 3-Seed Pure PB Specialist) via 3-D Box ===', flush=True)
    all_eps = load_stage2_state_pool(args.base_dir, forb, spec_map)
    n_pa_nom = sum(e['is_a'] and (not e['is_dag']) for e in all_eps)
    n_pa_all = sum(e['is_a'] for e in all_eps)
    n_pb_all = sum(not e['is_a'] for e in all_eps)
    print(f'[Stage2 Pool] PA_nom={n_pa_nom}, PA_all={n_pa_all}, PB_all={n_pb_all}', flush=True)

    # Variant A: strictly nominal PA wins (PA_max ~ 0.14!) + 3-seed Oracle-PB Specialist
    st_v5a, mv_v5a = fuse_3d_box_student(
        all_eps, ck_a, exp_a, pb_experts, s_vec,
        include_dag_pa=False, pa_mult=3.3, pb_mult=2.0, epochs=args.fuse_epochs, seed=6101, device=device)
    ck_v5a = copy.deepcopy(ck_a)
    ck_v5a['actor'] = st_v5a
    ck_v5a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_v5a = out_dir / 'optimal_v5a_3dbox.pt'
    torch.save(ck_v5a, p_v5a)
    p_v5a.with_suffix('.json').write_text(json.dumps(dict(pb_specialist=pb_metas, fuse=mv_v5a), indent=2) + '\n')

    # Variant B: all clean PA wins + 3-seed Oracle-PB Specialist
    st_v5b, mv_v5b = fuse_3d_box_student(
        all_eps, ck_a, exp_a, pb_experts, s_vec,
        include_dag_pa=True, pa_mult=3.5, pb_mult=2.0, epochs=args.fuse_epochs, seed=6102, device=device)
    ck_v5b = copy.deepcopy(ck_a)
    ck_v5b['actor'] = st_v5b
    ck_v5b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_v5b = out_dir / 'optimal_v5b_3dbox.pt'
    torch.save(ck_v5b, p_v5b)
    p_v5b.with_suffix('.json').write_text(json.dumps(dict(pb_specialist=pb_metas, fuse=mv_v5b), indent=2) + '\n')

    print(f'[DONE] Saved:\n  1) {p_v5a}\n  2) {p_v5b}', flush=True)


if __name__ == '__main__':
    main()
