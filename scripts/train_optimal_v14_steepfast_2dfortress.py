#!/usr/bin/env python3
"""Optimal V14: Steep-Fast Centered 2-D `(iy, iz)` Live-Tube Fortress (Converting V13c's 121/128 [94.5%] String Hits!).

Why V13c jumped string-bed contact to `121/128 (94.5%, frm=6, rnet=0)` on `val128_strict` yet left +8 serves on the table (`106/128`):
  1. `32.6%` of Oracle-PB winners had borderline long landings (`lx in [3.60, 3.85]m`) and `6.1%` had borderline
     speed (`spm < 0.25 m/s`), causing `loob=5, low=6, woob=2` (`lx_med=3.46m, q90=3.88m, spd10=4.72m/s`)!
  2. `pad06` (`|iy|<=0.1065`) + applying `32x` PA Huber to `Fast/Slow-FT` PB diluted genuine PA precision (`A=57/64` vs V8a's `59/64`).

Exact V14 fixes:
  1. 4-Tier Steep-Fast Centered Winner Selection & Quality Weighting in Stage-1 Oracle-PB:
       - Rejects `lx > 3.66m`, `|ly| > 0.80m`, or `spm < 0.24 m/s` everywhere EXCEPT unreplaced High-Z (`iz >= 1.852`)
         orphans (kept at `0.42x` weight so 100% of High-Z contact reach `frm=6` is preserved!).
       - Upweights steep-fast centered smashes (`2.30 <= lx <= 3.42m, |ly| <= 0.65m, spm >= 0.45m/s`) by `1.65x`,
         shifting PB landing center from `3.46m -> ~3.18m` and `spd10` well above `5.0 m/s`!
  2. 10mm-Cushioned Pure 2-D `(iy, iz)` Box (`|iy|<=0.110, iz in [1.752, 1.8415]`, ZERO `ft` cut!) + Pure-PA `36x`
     `0.0065` Huber (applied strictly to `orig_is_a == True` while keeping `alpha=0` FB supervision on `Fast/Slow-FT` tube!).
  3. Produces TWO complementary candidates (both with V8a's bit-exact `[0:24->0:12]` Leg Block -> `rnet == 0`):
       - `optimal_v14a_steepfast_pad110_2d_025.pt`: Pure data-driven Steep-Fast 2-D Pad110 Tube Fortress.
       - `optimal_v14b_steepfast_block2d_025.pt`:   Upgraded `[24->12 Legs] + [44->22 FB-Clone] + [60->30 Exog-PB]`
         Block-Additive Pad110 2-D Tube Fortress (`FB-Clone` widened `36->44` so `clone_rms` drops `0.0066 -> 0.0035`!).
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from distill_native_approach import compute_delta_schedule, extract_episode_frames
from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map, load_stage2_state_pool
from train_optimal_v6_fortress import load_landing_map, make_column_masks, train_pb_specialist_v6
from train_optimal_v8_tubefortress_025 import make_endo_exog_noise_scales
from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def bayes_alpha_2d_pad110(iy: float, iz: float) -> float:
    """10mm-cushioned Bayes-Optimal 2-D `(iy, iz)` PA Tube (ZERO `ft` cut: all `ft in [0.64, 0.86]` inside stay FB!):"""
    uy = max(0.0, abs(iy) - 0.1100) / 0.017
    uz_hi = max(0.0, iz - 1.8415) / 0.013
    uz_lo = max(0.0, 1.7520 - iz) / 0.014
    u = min(1.0, max(uy, uz_hi, uz_lo))
    return float(u * u * (3.0 - 2.0 * u))


def collect_v14_steepfast_oracle_pb(base_dir: Path, forbidden: set, spec_map: dict):
    """Collect 4-Tier Steep-Fast Centered Oracle-PB Bank (`lx <= 3.42, spm >= 0.45` strongly preferred;
    borderline `lx > 3.66` or `spm < 0.24` rejected except as `0.42x`-weighted fallback on `iz >= 1.852` High-Z!)."""
    nom_dirs, probe_pairs = [], []
    for sub in ('P21_goal_opt', 'P23_push80', 'P26_balltool', 'P27_push85'):
        d_sub = base_dir / sub
        for d in sorted(d_sub.iterdir()):
            if not (d.is_dir() and (d.joinpath('probe_summary.json')).exists() and (d.joinpath('probe_tape.pt')).exists()):
                continue
            if 'biphasic060' in d.name:
                continue
            sp = d_sub / f'{d.name}.spec.json'
            if not sp.exists() and d.name == 'cem_highlev_b03':
                sp = d / 'cem_teachers.spec.json'
            if sp.exists() and json.loads(sp.read_text()).get('offsets') is not None:
                probe_pairs.append((d, sp))
            else:
                nom_dirs.append(d)

    nom_by_dir_cid = {}
    best_winners = {}
    pa_core_anchors = []
    seen_pa = set()
    modern_nom_names = {
        'r13_h8d_nominal_256', 'r14_h8d_hardb_nominal_256',
        'r15_blockbest_field256', 'r15_blockbest_lw_only', 'r15_blockbest_r13_256', 'r15_blockbest_r14_256',
        'dagger_fresh1_b2_ab256', 'r8_panelB_nominal', 'r10_h7_nominal_256', 'r11_h7_nominal_256',
    }

    def region_hw(iy: float, iz: float) -> float:
        w = 1.0
        if iz >= 1.860:
            w = max(w, 4.30)
        elif iz >= 1.840:
            w = max(w, 3.15)
        elif iz <= 1.750:
            w = max(w, 1.80)
        if abs(iy) >= 0.155:
            w = max(w, 2.30)
        elif abs(iy) >= 0.110:
            w = max(w, 1.70)
        return w

    def score_steepfast(lx, ly, spm: float, sm: float, lm: float, iz: float, is_modern: bool, eff_l2: float = 0.0):
        # Hard reject deep floaters / slow dinks unless High-Z >= 1.852 fallback
        is_hz_hi = (iz >= 1.852)
        if lx is not None and lx > (3.82 if is_hz_hi else 3.65):
            return None
        if lx is not None and lx < 2.15:
            return None
        if ly is not None and abs(ly) > (0.88 if is_hz_hi else 0.78):
            return None
        if spm < (0.12 if is_hz_hi else 0.25):
            return None

        t4 = ((lx is not None and 2.32 <= lx <= 3.42) and (ly is None or abs(ly) <= 0.65)
              and spm >= 0.45 and sm >= 0.013)
        t3 = ((lx is None or 2.24 <= lx <= 3.54) and (ly is None or abs(ly) <= 0.74)
              and spm >= 0.34 and sm >= 0.010)
        t2 = ((lx is None or 2.18 <= lx <= 3.65) and (ly is None or abs(ly) <= 0.80)
              and spm >= 0.25)

        if t4:
            tier = 5 if is_modern else 4
            q_mult = 1.65
        elif t3:
            tier = 3
            q_mult = 1.20
        elif t2:
            tier = 2
            q_mult = 0.72
        else:
            tier = 1  # High-Z fallback only
            q_mult = 0.42

        lx_pen = (1.60 * max(0.0, lx - 3.35) + 0.32 * abs(lx - 3.08)) if lx is not None else 0.20
        ly_pen = (1.35 * max(0.0, abs(ly) - 0.58) + 0.30 * abs(ly)) if ly is not None else 0.10
        qual = (-0.28 * eff_l2 + 0.42 * min(spm, 1.4) + 3.0 * min(max(sm, 0.0), 0.045)
                + 0.45 * min(lm, 0.45) - lx_pen - ly_pen)
        return (tier, qual), q_mult

    for ndir in nom_dirs:
        ndir_res = str(ndir.resolve())
        rows = json.loads((ndir / 'probe_summary.json').read_text())['rows']
        lmap = load_landing_map(ndir)
        blob = torch.load(ndir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        start_tick = int(blob.get('start_capture_tick', 200))
        is_modern = ndir.name in modern_nom_names

        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {ndir}')
            if cid not in spec_map:
                continue
            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])

            if cid.startswith('A-'):
                in_core = (abs(iy) <= 0.078 and 1.774 <= iz <= 1.824)
                if (in_core and cid not in seen_pa and row['success'] and not row['robot_net']
                        and not row['low_speed'] and 'dagger' not in ndir.name):
                    ep_pa = extract_episode_frames(tape, i)
                    if ep_pa is not None:
                        seen_pa.add(cid)
                        ep_pa['weight'] = ep_pa['weight'] * 0.85
                        ep_pa['use_fb'] = True
                        pa_core_anchors.append(ep_pa)
                continue

            nom_by_dir_cid[(ndir_res, cid)] = (tape, i, start_tick)
            if not (row['success'] and row.get('string', True) and not row['robot_net']
                    and not row.get('ball_net', False) and not row['low_speed']):
                continue
            lx, ly, _ = lmap.get(i, (None, None, None))
            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)
            sc_res = score_steepfast(lx, ly, spm, sm, lm, iz, is_modern, eff_l2=0.0)
            if sc_res is None:
                continue
            rank, q_mult = sc_res
            prev = best_winners.get(cid)
            if prev is not None and rank <= prev['rank']:
                continue
            ep = extract_episode_frames(tape, i)
            if ep is None:
                continue
            ep['weight'] = ep['weight'] * region_hw(iy, iz) * q_mult
            ep['use_fb'] = False
            best_winners[cid] = dict(case_id=cid, rank=rank, eps=[ep], is_probe=False, iz=iz, iy=iy, lx=lx, spm=spm)

    for pdir, pspec_path in probe_pairs:
        pspec = json.loads(pspec_path.read_text())
        rows = json.loads((pdir / 'probe_summary.json').read_text())['rows']
        lmap = load_landing_map(pdir)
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
            off = np.array(offsets[i], dtype=np.float64)
            rmp = np.array(ramps[i], dtype=np.float64) if ramps[i] is not None else np.zeros(18)
            eff_max = float(np.abs(off + rmp).max())
            eff_l2 = float(np.linalg.norm(off) + np.linalg.norm(rmp))
            if eff_max > 0.65:
                continue

            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            lx, ly, _ = lmap.get(i, (None, None, None))
            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)

            sc_res = score_steepfast(lx, ly, spm, sm, lm, iz, False, eff_l2=eff_l2)
            if sc_res is None:
                continue
            rank, q_mult = sc_res
            prev = best_winners.get(cid)
            # Allow a steep-fast Tier>=4 probe to upgrade a borderline Tier<=2 nominal floater!
            if prev is not None and (not prev['is_probe']) and prev['rank'][0] >= 3:
                continue
            if prev is not None and rank <= prev['rank']:
                continue

            ep_tea = extract_episode_frames(tape, i)
            if ep_tea is None:
                continue
            hw = region_hw(iy, iz) * q_mult * (1.45 if prev is None else 1.15)
            ep_tea['weight'] = ep_tea['weight'] * hw
            ep_tea['use_fb'] = False
            ep_pair_list = [ep_tea]

            nom_ref = nom_by_dir_cid.get((parent_dir_str, cid)) if parent_dir_str else None
            if nom_ref is not None:
                ntape, nlane, nstart = nom_ref
                delta_sched = compute_delta_schedule(
                    ntape['observation'].shape[0], nstart, offsets[i], ramps[i], peaks[i], widths[i])
                ep_nom_p = extract_episode_frames(ntape, nlane, override_req_delta=delta_sched)
                if ep_nom_p is not None:
                    ep_nom_p['weight'] = ep_nom_p['weight'] * hw * 1.15
                    ep_nom_p['use_fb'] = False
                    ep_pair_list.append(ep_nom_p)

            best_winners[cid] = dict(case_id=cid, rank=rank, eps=ep_pair_list, is_probe=True, iz=iz, iy=iy, lx=lx, spm=spm)

    lxs = [v['lx'] for v in best_winners.values() if v['lx'] is not None]
    spms = [v['spm'] for v in best_winners.values()]
    n_hz = sum(1 for v in best_winners.values() if v['iz'] >= 1.855)
    print(f'[V14 Steep-Fast Oracle-PB] Unique PB winners={len(best_winners)} (HighZ>=1.855: {n_hz}!) | '
          f'lx_med={np.median(lxs):.3f}m (q90={np.quantile(lxs, 0.90):.3f}m) | spm_q10={np.quantile(spms, 0.10):.3f}m/s!', flush=True)
    return best_winners, pa_core_anchors


def load_v14_stage2_pool(base_dir: Path, forbidden: set, spec_map: dict, act_f1, device):
    """Load wide-tube Stage-2 pool with 10mm-cushioned 2-D `(iy, iz)` alpha + separate `orig_is_a` PA Huber mask!"""
    eps = load_stage2_state_pool(base_dir, forbidden, spec_map)
    seen = {(e['case_id'], len(e['obs'])) for e in eps}

    extra_pa_dirs = [
        base_dir / 'P27_push85/r10_h7_nominal_256',
        base_dir / 'P27_push85/r11_h7_nominal_256',
        base_dir / 'P21_goal_opt/r1_probe_256',
        base_dir / 'P21_goal_opt/r2_probe_256',
        base_dir / 'P21_goal_opt/r4_probe_256_b',
    ]
    for d in extra_pa_dirs:
        if not (d / 'probe_summary.json').exists() or not (d / 'probe_tape.pt').exists():
            continue
        rows = json.loads((d / 'probe_summary.json').read_text())['rows']
        tape = torch.load(d / 'probe_tape.pt', map_location='cpu', weights_only=True)['tape']
        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE: {cid}')
            if not cid.startswith('A-') or cid not in spec_map or row.get('robot_net'):
                continue
            ep = extract_episode_frames(tape, i)
            if ep is None or (cid, len(ep['obs'])) in seen:
                continue
            seen.add((cid, len(ep['obs'])))
            eps.append(dict(case_id=cid, is_a=True, obs=ep['obs'], gate_arm=ep['gate'][:, 12:18], weight=ep['weight'] * 0.85))

    # Add V8a's nominal PA miss states + Tier-2 centered non-Fresh1 outer-PB rescues!
    h3_path = base_dir / 'P27_push85/resident_dagger_v9_r1to4/round3_harvest.pt'
    outer_pb_rescues = []
    if h3_path.exists():
        h3 = torch.load(h3_path, map_location='cpu', weights_only=False)['cum_rescues']
        with torch.no_grad():
            for cid, v in h3.items():
                if cid in forbidden or cid not in spec_map:
                    continue
                if v['is_a']:
                    ep_nom = v['eps'][-1]
                    eps.append(dict(
                        case_id=cid, is_a=True,
                        obs=ep_nom['obs'].float(), gate_arm=ep_nom['gate_arm'].float(),
                        weight=(ep_nom['weight'].float() * 0.70).clamp_max(8.0),
                    ))
                else:
                    # Only keep Tier-2 centered-fast rescues (`2.40 <= lx <= 3.55, |ly| <= 0.75, spm >= 0.25`)!
                    if v['rank'][0] < 2:
                        continue
                    c = spec_map[cid]; ip = c['prediction_only']['intercept_position_m']
                    al = bayes_alpha_2d_pad110(float(ip[1]), float(ip[2]))
                    if al < 0.95:
                        continue
                    ep_np = v['eps'][-1]
                    ob_d = ep_np['obs'].float().to(device)
                    pf1 = act_f1._gated_distribution(ob_d, torch.zeros(len(ob_d), dtype=torch.bool, device=device)).loc[:, 12:18].clamp(-1, 1).cpu()
                    if (ep_np['req_arm'].float() - pf1).abs().max() < 1e-4:
                        continue
                    for ep_h in v['eps']:
                        outer_pb_rescues.append(dict(
                            obs=ep_h['obs'].float().detach().clone(),
                            gate_arm=ep_h['gate_arm'].float().detach().clone(),
                            req_arm=ep_h['req_arm'].float().detach().clone(),
                            weight=(ep_h['weight'].float().detach().clone() * 0.80).clamp_max(11.5),
                        ))

    out = []
    for e in eps:
        c = spec_map[e['case_id']]
        ip = c['prediction_only']['intercept_position_m']
        iy, iz = float(ip[1]), float(ip[2])
        orig_pa = bool(e['is_a'])
        al = 0.0 if orig_pa else bayes_alpha_2d_pad110(iy, iz)
        if orig_pa:
            rmult = 4.60
        elif al < 0.02:
            rmult = 2.60   # Fast-FT / Slow-FT PB inside (iy, iz) tube: supervised to FB without diluting genuine PA Huber!
        elif iz >= 1.855:
            rmult = 4.50
        elif iz >= 1.839:
            rmult = 3.45
        elif abs(iy) >= 0.145 or iz <= 1.750:
            rmult = 2.80
        else:
            rmult = 2.25
        ga = e['gate_arm'] if 'gate_arm' in e else e['gate'][:, 12:18]
        out.append(dict(case_id=e['case_id'], is_a=orig_pa, alpha=al,
                        iz=iz, obs=e['obs'].float(), gate_arm=ga.float(), weight=(e['weight'].float() * rmult)))

    print(f'[V14 Stage-2 Pool] Episodes={len(out)} | Tier-2 centered outer-PB rescues={len(outer_pb_rescues)} trajs!', flush=True)
    return out, outer_pb_rescues


def train_v14a_unified(trn, val, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, endo_scale, *,
                       epochs: int, seed: int, device):
    """V14a: [24->12 V8a Legs] + [104->52 Unified Steep-Fast Pad110 2-D Tube Fortress]."""
    torch.manual_seed(seed); np.random.seed(seed)
    W0_m = nn.Parameter(torch.empty(104, 794, device=device)); nn.init.kaiming_normal_(W0_m, nonlinearity='relu')
    b0_m = nn.Parameter(torch.zeros(104, device=device))
    W2_m = nn.Parameter(torch.empty(52, 104, device=device)); nn.init.kaiming_normal_(W2_m, nonlinearity='relu')
    b2_m = nn.Parameter(torch.zeros(52, device=device))
    W4_m = nn.Parameter(torch.empty(6, 52, device=device)); nn.init.kaiming_normal_(W4_m, nonlinearity='relu'); W4_m.data.mul_(0.1)
    b4_m = nn.Parameter(torch.zeros(6, device=device))
    pars = [W0_m, b0_m, W2_m, b2_m, W4_m, b4_m]
    ema_m = [p.detach().clone() for p in pars]

    opt_m = torch.optim.AdamW(pars, lr=1.6e-3, weight_decay=0.0)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=epochs, eta_min=4e-5)
    N = len(trn['norm'])
    best_sc, best_pars, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_fn(ps):
        w0, b0_, w2, b2_, w4, b4_ = ps
        inp_c = val['norm'] * s_vec[None, :]
        pred_c = (val['base_arm'] + val['agate_arm'] *
                  F.linear(F.elu(F.linear(F.elu(F.linear(inp_c, w0, b0_)), w2, b2_)), w4, b4_)).clamp(-1.0, 1.0)
        ma = val['agate_arm'] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        hz = bo & (val['iz'] >= 1.845)
        d_pa = (pred_c - val['req_a'])[pa][ma[pa]]
        d_bo = (pred_c - val['req_b'])[bo][ma[bo]]
        d_hz = (pred_c - val['req_b'])[hz][ma[hz]] if hz.any() else d_bo

        x_pt = val['norm'][pa] + val['tube_noise_pa']
        b_pt = exp_a.actor.base(x_pt)[:, 12:18]
        fb_pt = (b_pt + val['agate_arm'][pa] * exp_a.actor.approach(x_pt)[:, 12:18]).clamp(-1.0, 1.0)
        pr_pt = (b_pt + val['agate_arm'][pa] *
                 F.linear(F.elu(F.linear(F.elu(F.linear(x_pt * s_vec[None, :], w0, b0_)), w2, b2_)), w4, b4_)).clamp(-1.0, 1.0)
        d_tube = (pr_pt - fb_pt)[ma[pa]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_tube_rms=float(d_tube.square().mean().sqrt()),
            bo_rms=float(d_bo.square().mean().sqrt()),
            hz_rms=float(d_hz.square().mean().sqrt()),
        )

    for ep in range(1, epochs + 1):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1536):
            idx = pidx[s:s + 1536]
            opt_m.zero_grad(set_to_none=True)
            use_tube = (torch.rand((len(idx), 1), device=device) < 0.65).float()
            x_pert = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * (use_tube * endo_scale[None, :] + (1.0 - use_tube) * 0.002)

            with torch.no_grad():
                b_arm = exp_a.actor.base(x_pert)[:, 12:18]
                ag_arm = trn['agate_arm'][idx]
                ra_arm = (b_arm + ag_arm * exp_a.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0)
                rb_arm = sum((b_arm + ag_arm * eb.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
                al = trn['alpha'][idx, None]
                tgt_arm = (1.0 - al) * ra_arm + al * rb_arm

            app_m = F.linear(F.elu(F.linear(F.elu(F.linear(x_pert * s_vec[None, :], W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
            pred_arm = (b_arm + ag_arm * app_m).clamp(-1.0, 1.0)
            gm = (ag_arm > 0.02).float()
            sq = ((pred_arm - tgt_arm).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            pa_m = trn['is_a'][idx]
            if pa_m.any():
                pm = gm[pa_m]
                exc = F.relu((pred_arm[pa_m] - ra_arm[pa_m]).abs() - 0.0065)
                loss = loss + 36.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            if res_pack is not None:
                NR = len(res_pack['norm'])
                ir = torch.randint(0, NR, (min(256, NR),), device=device)
                ut_r = (torch.rand((len(ir), 1), device=device) < 0.55).float()
                xr = res_pack['norm'][ir] + torch.randn_like(res_pack['norm'][ir]) * (ut_r * 0.65 * endo_scale[None, :] + 0.002)
                with torch.no_grad():
                    br = exp_a.actor.base(xr)[:, 12:18]
                    agr = res_pack['agate_arm'][ir]
                    pb_p = sum((br + agr * eb.actor.approach(xr)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
                    tgt_r = (res_pack['tgt_arm'][ir] + (pb_p - res_pack['pb_clean'][ir])).clamp(-1.0, 1.0)
                appr = F.linear(F.elu(F.linear(F.elu(F.linear(xr * s_vec[None, :], W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
                pr_r = (br + agr * appr).clamp(-1.0, 1.0)
                gmr = (agr > 0.02).float()
                sqr = ((pr_r - tgt_r).square() * gmr).sum(-1) / gmr.sum(-1).clamp_min(1.0)
                loss = loss + 0.25 * (sqr * res_pack['w'][ir]).sum() / res_pack['w'][ir].sum().clamp_min(1.0)

            loss = loss + 3.2e-4 * (W0_m.square() * j_mask[None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 2.0)
            opt_m.step()
            with torch.no_grad():
                for e_p, p in zip(ema_m, pars):
                    e_p.mul_(0.994).add_(p.data, alpha=0.006)
        sched_m.step()

        if ep % 15 == 0 or ep == epochs:
            cands = [('ema', ema_m)] if ep >= 90 else [('raw', pars), ('ema', ema_m)]
            for tag, ps in cands:
                mv = eval_fn(ps)
                sc = 2.8 * (mv['pa_rms'] ** 2) + 2.4 * (mv['pa_tube_rms'] ** 2) + 1.25 * (mv['bo_rms'] ** 2) + 0.35 * (mv['hz_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 120 == 0 or ep == epochs:
                print(f'  [V14a SteepFast2D] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_tube_rms={best_mv["pa_tube_rms"]:.4f} '
                      f'BO_rms={best_mv["bo_rms"]:.4f} HZ_rms={best_mv["hz_rms"]:.4f}', flush=True)

    w0m, b0m, w2m, b2m, w4m, b4m = best_pars
    w0m_folded = w0m * s_vec[None, :]
    st = {k: v.detach().cpu().clone() for k, v in ck_v8a['actor'].items()}
    dt = st['actor.approach.0.weight'].dtype
    st['actor.approach.0.weight'][24:] = w0m_folded.detach().cpu().to(dt)
    st['actor.approach.0.bias'][24:]   = b0m.detach().cpu().to(dt)
    st['actor.approach.2.weight'][12:, :24] = 0.0
    st['actor.approach.2.weight'][:12, 24:] = 0.0
    st['actor.approach.2.weight'][12:, 24:] = w2m.detach().cpu().to(dt)
    st['actor.approach.2.bias'][12:]   = b2m.detach().cpu().to(dt)
    st['actor.approach.4.weight'][:12, 12:] = 0.0
    st['actor.approach.4.weight'][12:18, :12] = 0.0
    st['actor.approach.4.weight'][12:18, 12:] = w4m.detach().cpu().to(dt)
    st['actor.approach.4.bias'][12:18] = b4m.detach().cpu().to(dt)
    assert torch.equal(st['actor.approach.0.weight'][:24], ck_v8a['actor']['actor.approach.0.weight'][:24])
    assert torch.equal(st['actor.approach.4.weight'][:12], ck_v8a['actor']['actor.approach.4.weight'][:12])
    return st, best_mv


def train_v14b_block_pad110(trn, val, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, exog_arm_mask, endo_scale, *,
                            epochs: int, seed: int, device):
    """V14b: [24->12 V8a Legs] + [44->22 Tight FB-Clone] + [60->30 Exog+Arm Steep-Fast Pad110 2-D Residual]!"""
    torch.manual_seed(seed); np.random.seed(seed)

    W0_a = nn.Parameter(torch.empty(44, 794, device=device)); nn.init.kaiming_normal_(W0_a, nonlinearity='relu')
    b0_a = nn.Parameter(torch.zeros(44, device=device))
    W2_a = nn.Parameter(torch.empty(22, 44, device=device)); nn.init.kaiming_normal_(W2_a, nonlinearity='relu')
    b2_a = nn.Parameter(torch.zeros(22, device=device))
    W4_a = nn.Parameter(torch.empty(6, 22, device=device)); nn.init.kaiming_normal_(W4_a, nonlinearity='relu'); W4_a.data.mul_(0.1)
    b4_a = nn.Parameter(torch.zeros(6, device=device))
    pars_a = [W0_a, b0_a, W2_a, b2_a, W4_a, b4_a]

    opt_a = torch.optim.AdamW(pars_a, lr=2.2e-3, weight_decay=0.0)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=300, eta_min=5e-5)
    N = len(trn['norm'])
    for ep in range(1, 301):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1536):
            idx = pidx[s:s + 1536]
            opt_a.zero_grad(set_to_none=True)
            ut = (torch.rand((len(idx), 1), device=device) < 0.60).float()
            x = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * (ut * endo_scale[None, :] + 0.002)
            with torch.no_grad():
                b_arm = exp_a.actor.base(x)[:, 12:18]
                ag_arm = trn['agate_arm'][idx]
                tgt_fb = (b_arm + ag_arm * exp_a.actor.approach(x)[:, 12:18]).clamp(-1.0, 1.0)
            app_a = F.linear(F.elu(F.linear(F.elu(F.linear(x, W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
            pr_a = (b_arm + ag_arm * app_a).clamp(-1.0, 1.0)
            gm = (ag_arm > 0.02).float()
            sq = ((pr_a - tgt_fb).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            (sq.mean() + 6e-4 * (W0_a.square() * j_mask[None, :]).mean()).backward()
            opt_a.step()
        sched_a.step()

    for p in pars_a:
        p.requires_grad_(False)
    with torch.no_grad():
        app_av = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'], W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
        pr_av = (val['base_arm'] + val['agate_arm'] * app_av).clamp(-1.0, 1.0)
        ma = val['agate_arm'] > 0.05
        cl_rms = float((pr_av - val['req_a'])[val['is_a']][ma[val['is_a']]].square().mean().sqrt())
        print(f'  [V14b Block A_arm 44->22->6 FB-Clone] OOS clone_rms={cl_rms:.5f}!', flush=True)

    W0_b = nn.Parameter(torch.empty(60, 794, device=device)); nn.init.kaiming_normal_(W0_b, nonlinearity='relu')
    b0_b = nn.Parameter(torch.zeros(60, device=device))
    W2_b = nn.Parameter(torch.empty(30, 60, device=device)); nn.init.kaiming_normal_(W2_b, nonlinearity='relu')
    b2_b = nn.Parameter(torch.full((30,), -0.65, device=device))
    W4_b = nn.Parameter(torch.zeros(6, 30, device=device))
    b4_b = nn.Parameter(torch.zeros(6, device=device))
    pars_b = [W0_b, b0_b, W2_b, b2_b, W4_b, b4_b]
    ema_b = [p.detach().clone() for p in pars_b]

    col_mask = (exog_arm_mask * s_vec)[None, :]
    arm_j_mask = torch.zeros((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        arm_j_mask[b + 21:b + 27] = 1.0
        arm_j_mask[b + 39:b + 45] = 1.0

    opt_b = torch.optim.AdamW(pars_b, lr=1.6e-3, weight_decay=0.0)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=epochs, eta_min=4e-5)
    best_sc, best_pars, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_fn(ps):
        w0, b0_, w2, b2_, w4, b4_ = ps
        eff_w0 = w0 * col_mask
        app_b = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'], eff_w0, b0_)), w2, b2_)), w4, b4_)
        pred_c = (val['base_arm'] + val['agate_arm'] * (app_av + app_b)).clamp(-1.0, 1.0)
        ma = val['agate_arm'] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        hz = bo & (val['iz'] >= 1.845)
        d_pa = (pred_c - val['req_a'])[pa][ma[pa]]
        d_bo = (pred_c - val['req_b'])[bo][ma[bo]]
        d_hz = (pred_c - val['req_b'])[hz][ma[hz]] if hz.any() else d_bo

        x_pt = val['norm'][pa] + val['tube_noise_pa']
        b_pt = exp_a.actor.base(x_pt)[:, 12:18]
        fb_pt = (b_pt + val['agate_arm'][pa] * exp_a.actor.approach(x_pt)[:, 12:18]).clamp(-1.0, 1.0)
        aa_pt = F.linear(F.elu(F.linear(F.elu(F.linear(x_pt, W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
        ab_pt = F.linear(F.elu(F.linear(F.elu(F.linear(x_pt, eff_w0, b0_)), w2, b2_)), w4, b4_)
        pr_pt = (b_pt + val['agate_arm'][pa] * (aa_pt + ab_pt)).clamp(-1.0, 1.0)
        d_tube = (pr_pt - fb_pt)[ma[pa]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_tube_rms=float(d_tube.square().mean().sqrt()),
            bo_rms=float(d_bo.square().mean().sqrt()),
            hz_rms=float(d_hz.square().mean().sqrt()),
        )

    for ep in range(1, epochs + 1):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1536):
            idx = pidx[s:s + 1536]
            opt_b.zero_grad(set_to_none=True)
            use_tube = (torch.rand((len(idx), 1), device=device) < 0.65).float()
            x_pert = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * (use_tube * endo_scale[None, :] + (1.0 - use_tube) * 0.002)

            with torch.no_grad():
                b_arm = exp_a.actor.base(x_pert)[:, 12:18]
                ag_arm = trn['agate_arm'][idx]
                ra_arm = (b_arm + ag_arm * exp_a.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0)
                rb_arm = sum((b_arm + ag_arm * eb.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
                al = trn['alpha'][idx, None]
                tgt_arm = (1.0 - al) * ra_arm + al * rb_arm
                aa_pert = F.linear(F.elu(F.linear(F.elu(F.linear(x_pert, W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)

            eff_w0 = W0_b * col_mask
            ab_pert = F.linear(F.elu(F.linear(F.elu(F.linear(x_pert, eff_w0, b0_b)), W2_b, b2_b)), W4_b, b4_b)
            pred_arm = (b_arm + ag_arm * (aa_pert + ab_pert)).clamp(-1.0, 1.0)
            gm = (ag_arm > 0.02).float()
            sq = ((pred_arm - tgt_arm).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            zero_m = trn['alpha'][idx] < 0.01
            if zero_m.any():
                zm = gm[zero_m]
                exc_b = F.relu((ag_arm[zero_m] * ab_pert[zero_m]).abs() - 0.0030)
                loss = loss + 55.0 * (exc_b.square() * zm).sum() / zm.sum().clamp_min(1.0)

            if res_pack is not None:
                NR = len(res_pack['norm'])
                ir = torch.randint(0, NR, (min(256, NR),), device=device)
                ut_r = (torch.rand((len(ir), 1), device=device) < 0.55).float()
                xr = res_pack['norm'][ir] + torch.randn_like(res_pack['norm'][ir]) * (ut_r * 0.65 * endo_scale[None, :] + 0.002)
                with torch.no_grad():
                    br = exp_a.actor.base(xr)[:, 12:18]
                    agr = res_pack['agate_arm'][ir]
                    pb_p = sum((br + agr * eb.actor.approach(xr)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
                    tgt_r = (res_pack['tgt_arm'][ir] + (pb_p - res_pack['pb_clean'][ir])).clamp(-1.0, 1.0)
                    aar = F.linear(F.elu(F.linear(F.elu(F.linear(xr, W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
                abr = F.linear(F.elu(F.linear(F.elu(F.linear(xr, eff_w0, b0_b)), W2_b, b2_b)), W4_b, b4_b)
                pr_r = (br + agr * (aar + abr)).clamp(-1.0, 1.0)
                gmr = (agr > 0.02).float()
                sqr = ((pr_r - tgt_r).square() * gmr).sum(-1) / gmr.sum(-1).clamp_min(1.0)
                loss = loss + 0.25 * (sqr * res_pack['w'][ir]).sum() / res_pack['w'][ir].sum().clamp_min(1.0)

            loss = loss + 3.0e-4 * (W0_b.square() * arm_j_mask[None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars_b, 2.0)
            opt_b.step()
            with torch.no_grad():
                for e_p, p in zip(ema_b, pars_b):
                    e_p.mul_(0.994).add_(p.data, alpha=0.006)
        sched_b.step()

        if ep % 15 == 0 or ep == epochs:
            cands = [('ema', ema_b)] if ep >= 90 else [('raw', pars_b), ('ema', ema_b)]
            for tag, ps in cands:
                mv = eval_fn(ps)
                sc = 3.0 * (mv['pa_rms'] ** 2) + 2.6 * (mv['pa_tube_rms'] ** 2) + 1.25 * (mv['bo_rms'] ** 2) + 0.35 * (mv['hz_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 120 == 0 or ep == epochs:
                print(f'  [V14b BlockPad110] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_tube_rms={best_mv["pa_tube_rms"]:.4f} '
                      f'BO_rms={best_mv["bo_rms"]:.4f} HZ_rms={best_mv["hz_rms"]:.4f}', flush=True)

    w0b, b0b, w2b, b2b, w4b, b4b = best_pars
    w0b_folded = w0b * col_mask

    st = {k: v.detach().cpu().clone() for k, v in ck_v8a['actor'].items()}
    dt = st['actor.approach.0.weight'].dtype
    W0_f = torch.zeros((128, 794), dtype=torch.float32, device=device)
    b0_f = torch.zeros((128,), dtype=torch.float32, device=device)
    W2_f = torch.zeros((64, 128), dtype=torch.float32, device=device)
    b2_f = torch.zeros((64,), dtype=torch.float32, device=device)
    W4_f = torch.zeros((18, 64), dtype=torch.float32, device=device)
    b4_f = torch.zeros((18,), dtype=torch.float32, device=device)

    W0_f[:24] = ck_v8a['actor']['actor.approach.0.weight'][:24].float().to(device)
    b0_f[:24] = ck_v8a['actor']['actor.approach.0.bias'][:24].float().to(device)
    W2_f[:12, :24] = ck_v8a['actor']['actor.approach.2.weight'][:12, :24].float().to(device)
    b2_f[:12] = ck_v8a['actor']['actor.approach.2.bias'][:12].float().to(device)
    W4_f[:12, :12] = ck_v8a['actor']['actor.approach.4.weight'][:12, :12].float().to(device)
    b4_f[:12] = ck_v8a['actor']['actor.approach.4.bias'][:12].float().to(device)

    W0_f[24:68] = W0_a.detach(); b0_f[24:68] = b0_a.detach()
    W2_f[12:34, 24:68] = W2_a.detach(); b2_f[12:34] = b2_a.detach()
    W4_f[12:18, 12:34] = W4_a.detach()

    W0_f[68:128] = w0b_folded.detach(); b0_f[68:128] = b0b.detach()
    W2_f[34:64, 68:128] = w2b.detach(); b2_f[34:64] = b2b.detach()
    W4_f[12:18, 34:64] = w4b.detach()
    b4_f[12:18] = (b4_a + b4b).detach()

    st['actor.approach.0.weight'] = W0_f.cpu().to(dt)
    st['actor.approach.0.bias']   = b0_f.cpu().to(dt)
    st['actor.approach.2.weight'] = W2_f.cpu().to(dt)
    st['actor.approach.2.bias']   = b2_f.cpu().to(dt)
    st['actor.approach.4.weight'] = W4_f.cpu().to(dt)
    st['actor.approach.4.bias']   = b4_f.cpu().to(dt)
    assert torch.equal(st['actor.approach.0.weight'][:24], ck_v8a['actor']['actor.approach.0.weight'][:24])
    assert torch.equal(st['actor.approach.4.weight'][:12], ck_v8a['actor']['actor.approach.4.weight'][:12])
    return st, best_mv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-dir', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale'))
    p.add_argument('--execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--pb-epochs', type=int, default=350)
    p.add_argument('--fuse-epochs', type=int, default=450)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir = args.base_dir / 'P27_push85'
    ck_a = torch.load(args.base_dir / 'P21_goal_opt/final_best.pt', map_location='cpu', weights_only=False)
    ck_v8a = torch.load(out_dir / 'optimal_v8a_tubefortress_025.pt', map_location='cpu', weights_only=False)
    ck_f1 = torch.load(out_dir / 'fresh1_fb_h8d.pt', map_location='cpu', weights_only=False)
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    def ld_act(ck):
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck['actor'], strict=True); a.configure_approach_gate(0.25); a.eval()
        return a

    exp_a = ld_act(ck_a)
    act_f1 = ld_act(ck_f1)

    forb = set(reserved_case_ids(args.execution_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = out_dir / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    spec_map = extend_spec_map_for_resident(build_clean_spec_map(args.base_dir))
    j_mask, _, exog_arm_mask = make_column_masks(device)
    endo_scale = make_endo_exog_noise_scales(device)

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    print('=== [V14 STAGE 1] Training 3-Seed Steep-Fast Centered High-Z PB Specialist ===', flush=True)
    winners, pa_core = collect_v14_steepfast_oracle_pb(args.base_dir, forb, spec_map)
    cids = sorted(winners.keys())
    rng = np.random.default_rng(14101)
    val_cids = {cids[i] for i in rng.permutation(len(cids))[:int(0.08 * len(cids))]}
    trn_ep_list = [ep for c in cids if c not in val_cids for ep in winners[c]['eps']] + pa_core
    val_ep_list = [ep for c in cids if c in val_cids for ep in winners[c]['eps']]

    @torch.no_grad()
    def pack_pb(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        req = torch.cat([e['req'] for e in ep_list], 0).to(device)
        gate = torch.cat([e['gate'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        use_fb = torch.cat([torch.full((len(e['obs']),), e.get('use_fb', False), dtype=torch.bool) for e in ep_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base = exp_a.actor.base(norm)
        agate = exp_a.approach_action_gate(obs)
        req_a = (base + agate * exp_a.actor.approach(norm)).clamp(-1.0, 1.0)
        arm_tgt = torch.where(use_fb[:, None], req_a[:, 12:18], req[:, 12:18])
        tgt = torch.cat([req_a[:, :12], arm_tgt], dim=-1)
        return dict(norm=norm, base=base, agate=agate, gate=gate, w=w, req_a=req_a, tgt=tgt)

    trn_pb, val_pb = pack_pb(trn_ep_list), pack_pb(val_ep_list)
    pb_experts = []
    for sd in (14101, 14102, 14103):
        st_b = train_pb_specialist_v6(trn_pb, val_pb, ck_a, s_vec, j_mask, epochs=args.pb_epochs, seed=sd, device=device)
        pb_experts.append(ld_act({'actor': st_b}))

    pool_eps, outer_pb_rescues = load_v14_stage2_pool(args.base_dir, forb, spec_map, act_f1, device)
    by_cid = {}
    for e in pool_eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    all_cids = sorted(by_cid.keys())
    rng2 = np.random.default_rng(14201)
    val_set = {all_cids[i] for i in rng2.permutation(len(all_cids))[:int(0.08 * len(all_cids))]}

    @torch.no_grad()
    def pack_s2(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in ep_list], 0).to(device)
        iz = torch.cat([torch.full((len(e['obs']),), e['iz']) for e in ep_list], 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base_arm = exp_a.actor.base(norm)[:, 12:18]
        agate_arm = exp_a.approach_action_gate(obs)[:, 12:18]
        req_a = (base_arm + agate_arm * exp_a.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0)
        req_b = sum((base_arm + agate_arm * eb.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
        torch.manual_seed(999)
        tube_noise_pa = torch.randn((int(is_a.sum()), 794), device=device) * endo_scale[None, :]
        return dict(norm=norm, base_arm=base_arm, agate_arm=agate_arm, w=w, alpha=alpha, iz=iz,
                    is_a=is_a, req_a=req_a, req_b=req_b, tube_noise_pa=tube_noise_pa)

    @torch.no_grad()
    def pack_rescues(res_list):
        if not res_list:
            return None
        obs = torch.cat([e['obs'] for e in res_list], 0).to(device)
        tgt_arm = torch.cat([e['req_arm'] for e in res_list], 0).to(device)
        w = torch.cat([e['weight'] for e in res_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base_arm = exp_a.actor.base(norm)[:, 12:18]
        agate_arm = exp_a.approach_action_gate(obs)[:, 12:18]
        pb_clean = sum((base_arm + agate_arm * eb.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
        return dict(norm=norm, agate_arm=agate_arm, tgt_arm=tgt_arm, pb_clean=pb_clean, w=w)

    trn_s2 = pack_s2([e for c, es in by_cid.items() if c not in val_set for e in es])
    val_s2 = pack_s2([e for c, es in by_cid.items() if c in val_set for e in es])
    res_pack = pack_rescues(outer_pb_rescues)

    print('=== [STAGE 2A] Training V14a (Unified Steep-Fast Pad110 2-D Tube Fortress) ===', flush=True)
    st_14a, mv_14a = train_v14a_unified(
        trn_s2, val_s2, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, endo_scale,
        epochs=args.fuse_epochs, seed=14201, device=device)
    ck_14a = copy.deepcopy(ck_v8a); ck_14a['actor'] = st_14a
    ck_14a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_14a = out_dir / 'optimal_v14a_steepfast_pad110_2d_025.pt'
    torch.save(ck_14a, p_14a)
    p_14a.with_suffix('.json').write_text(json.dumps(mv_14a, indent=2) + '\n')

    print('=== [STAGE 2B] Training V14b (Block-Additive 44/60 Steep-Fast Pad110 2-D Tube Fortress) ===', flush=True)
    st_14b, mv_14b = train_v14b_block_pad110(
        trn_s2, val_s2, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, exog_arm_mask, endo_scale,
        epochs=args.fuse_epochs, seed=14202, device=device)
    ck_14b = copy.deepcopy(ck_v8a); ck_14b['actor'] = st_14b
    ck_14b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_14b = out_dir / 'optimal_v14b_steepfast_block2d_025.pt'
    torch.save(ck_14b, p_14b)
    p_14b.with_suffix('.json').write_text(json.dumps(mv_14b, indent=2) + '\n')

    tape_pa = torch.load(args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_tape.pt', map_location='cpu', weights_only=True)['tape']
    rows_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_summary.json').read_text())['rows']
    spec_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b.spec.json').read_text())['cases']

    for nm, st_m in [('V14a Unified_Pad110_2D', st_14a), ('V14b Block_Pad110_2D', st_14b)]:
        am = ld_act({'actor': st_m})
        ep_rms = []
        with torch.no_grad():
            for i, r in enumerate(rows_pa):
                if not spec_pa[i]['case_id'].startswith('A-') or not r['success']:
                    continue
                ep0 = (tape_pa['episode'][:, i] == 0) & (~tape_pa['had_contact'][:, i]) & tape_pa['present'][:, i]
                m = tape_pa['gate'][ep0, i].float()[:, 12:18].amax(-1) > 0.05
                if not m.any():
                    continue
                ob = tape_pa['observation'][ep0, i][m].float().to(device)
                n = exp_a.actor.normalizer(ob); b = exp_a.actor.base(n); ag = exp_a.approach_action_gate(ob)
                ep_rms.append(float(((b + ag * am.actor.approach(n)).clamp(-1, 1)[:, 12:18] -
                                     (b + ag * exp_a.actor.approach(n)).clamp(-1, 1)[:, 12:18]).square().mean().sqrt()))
        print(f'[AUDIT {nm:24s}] OffNom_PA_rms={np.mean(ep_rms):.4f} (q90={np.quantile(ep_rms, 0.9):.4f})', flush=True)


if __name__ == '__main__':
    main()
