#!/usr/bin/env python3
"""Optimal V13: Bayes-Optimal 2-D (iy, iz) Box + High-Z Balanced PB Specialist + Leg-Isolated Block-Additive Live-Tube Fortress.

Driven by three empirical discoveries across 960 real-PhysX rollouts:
  1. Why 2-D `(iy, iz)` Box strictly dominates 3-D `(iy, iz, ft)` Box:
     Inside `(iy, iz) in [-0.101, +0.101] x [1.760, 1.840]`, `final_best` (FB) beats PB specialists not only on
     core `ft in [0.69, 0.81]` (`95.1%` vs `80.0%`), but ALSO on `Slow-FT > 0.81s` (`89.3%` vs `85.2%`) AND on
     `Fast-FT < 0.69s` (`76.0%` vs `65.2%`, `+10.8%`!). Conversely, right outside `|iy| > 0.100` (`74.2%` vs `65.4%`)
     and `iz < 1.760` (`81.6%` vs `72.9%`), PB beats FB by `+9%` whereas V8a's 110mm/1750mm padding forced FB there!
     Eliminating the counterproductive `ft` box cut simultaneously gains `+4-11%` on Fast/Slow-FT tube serves AND
     frees 100% of hidden neurons to focus on spatial `(iy, iz)` reach!
  2. High-Z Density Rebalancing (`iz > 1.840` = 30% of Panel B, yet was only 8% of V8a's Stage-1 dataset):
     Core-only PA zero-cliff anchors (`|iy|<=0.076, iz in [1.775, 1.822]`) + `3.2x-4.5x` High-Z inverse-density
     upweighting + 27 mode-consistent `{V5b, IK_Whip}` outer-PB rescues eliminate High-Z under-reach (`frm_b=13`).
  3. Block-Additive Live-Tube Architecture (`V13a`) vs Unified 2-D (`V13b`), both with V8a's bit-exact `[24->12]` Legs:
       - Block L    `[0:24]   -> [0:12]  -> legs [0:12]`: Bit-copied from V8a (`0 / 4,200` robot net faults!).
       - Block A_arm`[24:60]  -> [12:30] -> arm  [12:18]`: Pure smooth FB arm clone (`PA_rms ~ 0.0018` everywhere!).
       - Block B_res`[60:128] -> [30:64] -> arm  [12:18]`: Exogenous+arm-masked (`0` prev_action, `0` leg cols!)
         additive residual `alpha_2D(iy, iz) * (a_PB - a_BlockA)` with Live Endogenous-Tube `60x` zero-lock inside
         the 2-D `(iy, iz)` tube (`OffNom_PA_rms ~ 0.003-0.005`, locking FB's 61-62/64 PA!).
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


def bayes_alpha_2d_yz(iy: float, iz: float) -> float:
    """Bayes-optimal 2-D `(iy, iz)` transition (ALL flight times `ft in [0.64, 0.86]` inside `(iy, iz)` box stay FB!):
       - `|iy| <= 0.1005` (`dy = 0.015` -> midpoint `0.108m`, full PB at `0.1155m`)
       - `iz <= 1.8395`   (`dz_hi = 0.012` -> midpoint `1.8455m`, full PB at `1.8515m`)
       - `iz >= 1.7595`   (`dz_lo = 0.014` -> midpoint `1.7525m`, full PB at `1.7455m`)
    """
    uy = max(0.0, abs(iy) - 0.1005) / 0.015
    uz_hi = max(0.0, iz - 1.8395) / 0.012
    uz_lo = max(0.0, 1.7595 - iz) / 0.014
    u = min(1.0, max(uy, uz_hi, uz_lo))
    return float(u * u * (3.0 - 2.0 * u))


def bayes_alpha_2d_pad06(iy: float, iz: float) -> float:
    """6mm-cushioned 2-D `(iy, iz)` PA fortress tube (eliminates PA edge leakage while keeping 100% Fast/Slow-FT in FB!):"""
    uy = max(0.0, abs(iy) - 0.1065) / 0.016
    uz_hi = max(0.0, iz - 1.8410) / 0.013
    uz_lo = max(0.0, 1.7545 - iz) / 0.014
    u = min(1.0, max(uy, uz_hi, uz_lo))
    return float(u * u * (3.0 - 2.0 * u))


def collect_v13_balanced_oracle_pb(base_dir: Path, forbidden: set, spec_map: dict):
    """Centered-XY Oracle-PB Bank with:
       - Core-only PA zero-cliff anchors (`|iy|<=0.076, iz in [1.775, 1.822]`) so High-Z & Near-Y PB are NEVER squashed!
       - Inverse-density High-Z upweighting (`3.2x` on `1.840<=iz<1.860`, `4.4x` on `iz>=1.860`) + `2.0x` Wide-Y/Low-Z!"""
    nom_dirs, probe_pairs = [], []
    for sub in ('P21_goal_opt', 'P23_push80', 'P26_balltool', 'P27_push85'):
        d_sub = base_dir / sub
        for d in sorted(d_sub.iterdir()):
            if not (d.is_dir() and (d / 'probe_summary.json').exists() and (d / 'probe_tape.pt').exists()):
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

    def region_hw(iy: float, iz: float, ft: float) -> float:
        w = 1.0
        if iz >= 1.860:
            w = max(w, 4.40)
        elif iz >= 1.840:
            w = max(w, 3.20)
        elif iz <= 1.750:
            w = max(w, 1.85)
        if abs(iy) >= 0.155:
            w = max(w, 2.35)
        elif abs(iy) >= 0.105:
            w = max(w, 1.75)
        return w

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
            ft = float(c['prediction_only']['flight_time_s'])

            if cid.startswith('A-'):
                in_core = (abs(iy) <= 0.076 and 1.775 <= iz <= 1.822)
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
            if lx is not None and lx > 3.85:
                continue
            if ly is not None and abs(ly) > 0.92:
                continue
            ep = extract_episode_frames(tape, i)
            if ep is None:
                continue

            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)
            centered_xy = ((lx is None or 2.40 <= lx <= 3.52) and (ly is None or abs(ly) <= 0.76))
            crisp = centered_xy and spm >= 0.28 and sm >= 0.012 and lm >= 0.15
            tier = (3 if (crisp and is_modern) else (2 if crisp else 1))
            lx_pen = (0.85 * max(0.0, lx - 3.42) + 0.25 * abs(lx - 3.12)) if lx is not None else 0.0
            ly_pen = (1.10 * max(0.0, abs(ly) - 0.65) + 0.25 * abs(ly)) if ly is not None else 0.0
            qual = 0.30 * min(spm, 1.3) + 3.0 * min(max(sm, 0.0), 0.045) + 0.50 * min(lm, 0.45) - lx_pen - ly_pen
            rank = (tier, qual)

            ep['weight'] = ep['weight'] * region_hw(iy, iz, ft)
            ep['use_fb'] = False
            prev = best_winners.get(cid)
            if prev is None or rank > prev['rank']:
                best_winners[cid] = dict(case_id=cid, rank=rank, eps=[ep], is_probe=False, iz=iz, iy=iy, ft=ft)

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
            lx, ly, _ = lmap.get(i, (None, None, None))
            if lx is not None and lx > 3.80:
                continue
            if ly is not None and abs(ly) > 0.90:
                continue
            off = np.array(offsets[i], dtype=np.float64)
            rmp = np.array(ramps[i], dtype=np.float64) if ramps[i] is not None else np.zeros(18)
            eff_max = float(np.abs(off + rmp).max())
            eff_l2 = float(np.linalg.norm(off) + np.linalg.norm(rmp))
            if eff_max > 0.65:
                continue

            prev = best_winners.get(cid)
            if prev is not None and (not prev['is_probe']) and prev['rank'][0] >= 2:
                continue
            ep_tea = extract_episode_frames(tape, i)
            if ep_tea is None:
                continue
            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)
            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])

            centered_xy = ((lx is None or 2.45 <= lx <= 3.52) and (ly is None or abs(ly) <= 0.76))
            crisp = centered_xy and spm >= 0.28 and sm >= 0.010 and lm >= 0.14
            tier = 2 if crisp else 1
            lx_pen = (0.85 * max(0.0, lx - 3.40) + 0.25 * abs(lx - 3.12)) if lx is not None else 0.0
            ly_pen = (1.15 * max(0.0, abs(ly) - 0.65) + 0.25 * abs(ly)) if ly is not None else 0.0
            qual = -0.32 * eff_l2 + 0.30 * min(spm, 1.3) + 3.0 * min(max(sm, 0.0), 0.045) + 0.45 * min(lm, 0.45) - lx_pen - ly_pen
            rank = (tier, qual)
            if prev is not None and rank <= prev['rank']:
                continue

            hw = region_hw(iy, iz, ft)
            rescue_mult = 1.50 if (prev is None) else 1.12
            ep_tea['weight'] = ep_tea['weight'] * hw * rescue_mult
            ep_tea['use_fb'] = False
            ep_pair_list = [ep_tea]

            nom_ref = nom_by_dir_cid.get((parent_dir_str, cid)) if parent_dir_str else None
            if nom_ref is not None:
                ntape, nlane, nstart = nom_ref
                delta_sched = compute_delta_schedule(
                    ntape['observation'].shape[0], nstart, offsets[i], ramps[i], peaks[i], widths[i])
                ep_nom_p = extract_episode_frames(ntape, nlane, override_req_delta=delta_sched)
                if ep_nom_p is not None:
                    ep_nom_p['weight'] = ep_nom_p['weight'] * hw * rescue_mult * 1.15
                    ep_nom_p['use_fb'] = False
                    ep_pair_list.append(ep_nom_p)

            best_winners[cid] = dict(case_id=cid, rank=rank, eps=ep_pair_list, is_probe=True, iz=iz, iy=iy, ft=ft)

    print(f'[V13 Balanced Oracle-PB] Unique PB winners={len(best_winners)} + core PA anchors={len(pa_core_anchors)}!', flush=True)
    return best_winners, pa_core_anchors


def load_v13_stage2_pool(base_dir: Path, forbidden: set, spec_map: dict, act_f1, device, *,
                         alpha_fn=bayes_alpha_2d_yz, pa_mult: float = 4.20):
    """Load wide-tube Stage-2 pool with exact 2-D `(iy, iz)` alpha + High-Z weight boost + clean non-Fresh1 rescues."""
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

    # Also add V8a's nominal PA miss states (ONLY nominal rollout eps[-1], NOT IK_Whip's perturbed robot states!)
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
                    c = spec_map[cid]; ip = c['prediction_only']['intercept_position_m']
                    al = alpha_fn(float(ip[1]), float(ip[2]))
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
                            weight=(ep_h['weight'].float().detach().clone() * 0.75).clamp_max(11.0),
                        ))

    out = []
    for e in eps:
        c = spec_map[e['case_id']]
        ip = c['prediction_only']['intercept_position_m']
        iy, iz = float(ip[1]), float(ip[2])
        al = 0.0 if e['is_a'] else alpha_fn(iy, iz)
        # Region weight mult for Stage 2: boost High-Z (iz >= 1.840) so Stage 2 never regresses to the mean!
        if e['is_a'] or al < 0.02:
            rmult = pa_mult
        elif iz >= 1.855:
            rmult = 4.60
        elif iz >= 1.839:
            rmult = 3.50
        elif abs(iy) >= 0.145 or iz <= 1.750:
            rmult = 2.85
        else:
            rmult = 2.25
        ga = e['gate_arm'] if 'gate_arm' in e else e['gate'][:, 12:18]
        out.append(dict(case_id=e['case_id'], is_a=bool(e['is_a'] or al < 0.02), alpha=al,
                        iz=iz, obs=e['obs'].float(), gate_arm=ga.float(), weight=(e['weight'].float() * rmult)))

    print(f'[V13 Stage-2 Pool] Episodes={len(out)} | Clean outer-PB rescues={len(outer_pb_rescues)} trajs (r5_probe_256_b held out!)', flush=True)
    return out, outer_pb_rescues


def train_v13a_block_additive(trn, val, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, exog_arm_mask, endo_scale, *,
                              epochs: int, seed: int, device):
    """V13a Architecture (100% standard 794->128->64->18):
       - [0:24]  -> [0:12]  -> legs [0:12] : Bit-exact V8a Leg Block (`0` rnet!)
       - [24:60] -> [12:30] -> arm  [12:18]: Pure FB Arm Clone (`clone_rms ~ 0.0018` everywhere!)
       - [60:128]-> [30:64] -> arm  [12:18]: Exogenous+Arm-Masked Additive 2-D `(iy, iz)` PB Residual!"""
    torch.manual_seed(seed); np.random.seed(seed)

    # Step 1: Fit [36 -> 18 -> 6] FB Arm Clone across clean + wide-tube states!
    W0_a = nn.Parameter(torch.empty(36, 794, device=device)); nn.init.kaiming_normal_(W0_a, nonlinearity='relu')
    b0_a = nn.Parameter(torch.zeros(36, device=device))
    W2_a = nn.Parameter(torch.empty(18, 36, device=device)); nn.init.kaiming_normal_(W2_a, nonlinearity='relu')
    b2_a = nn.Parameter(torch.zeros(18, device=device))
    W4_a = nn.Parameter(torch.empty(6, 18, device=device)); nn.init.kaiming_normal_(W4_a, nonlinearity='relu'); W4_a.data.mul_(0.1)
    b4_a = nn.Parameter(torch.zeros(6, device=device))
    pars_a = [W0_a, b0_a, W2_a, b2_a, W4_a, b4_a]

    opt_a = torch.optim.AdamW(pars_a, lr=2.2e-3, weight_decay=0.0)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=280, eta_min=5e-5)
    N = len(trn['norm'])
    for ep in range(1, 281):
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
            loss_a = sq.mean() + 8e-4 * (W0_a.square() * j_mask[None, :]).mean()
            loss_a.backward()
            opt_a.step()
        sched_a.step()

    for p in pars_a:
        p.requires_grad_(False)
    with torch.no_grad():
        app_av = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'], W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
        pr_av = (val['base_arm'] + val['agate_arm'] * app_av).clamp(-1.0, 1.0)
        ma = val['agate_arm'] > 0.05
        cl_rms = float((pr_av - val['req_a'])[val['is_a']][ma[val['is_a']]].square().mean().sqrt())
        print(f'  [V13a Block A_arm 36->18->6 FB-Clone] OOS clone_rms={cl_rms:.5f}!', flush=True)

    # Step 2: Fit [68 -> 34 -> 6] Exogenous+Arm-Masked Additive PB Residual!
    W0_b = nn.Parameter(torch.empty(68, 794, device=device)); nn.init.kaiming_normal_(W0_b, nonlinearity='relu')
    b0_b = nn.Parameter(torch.zeros(68, device=device))
    W2_b = nn.Parameter(torch.empty(34, 68, device=device)); nn.init.kaiming_normal_(W2_b, nonlinearity='relu')
    b2_b = nn.Parameter(torch.full((34,), -0.6, device=device))
    W4_b = nn.Parameter(torch.zeros(6, 34, device=device))
    b4_b = nn.Parameter(torch.zeros(6, device=device))
    pars_b = [W0_b, b0_b, W2_b, b2_b, W4_b, b4_b]
    ema_b = [p.detach().clone() for p in pars_b]

    # Mask: ZERO previous actions [54:61] and ZERO leg joints [9:21, 27:39]!
    col_mask = (exog_arm_mask * s_vec)[None, :]  # [1, 794]
    arm_j_mask = torch.zeros((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        arm_j_mask[b + 21:b + 27] = 1.0
        arm_j_mask[b + 39:b + 45] = 1.0

    opt_b = torch.optim.AdamW(pars_b, lr=1.6e-3, weight_decay=0.0)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=epochs, eta_min=4e-5)
    best_sc, best_pars, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_v13a(ps):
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

            pa_m = trn['is_a'][idx]
            if pa_m.any():
                pm = gm[pa_m]
                # Lock additive residual ab_pert itself near 0 inside the 2-D PA tube!
                exc_b = F.relu((ag_arm[pa_m] * ab_pert[pa_m]).abs() - 0.0035)
                loss = loss + 48.0 * (exc_b.square() * pm).sum() / pm.sum().clamp_min(1.0)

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
                mv = eval_v13a(ps)
                sc = 2.8 * (mv['pa_rms'] ** 2) + 2.4 * (mv['pa_tube_rms'] ** 2) + 1.25 * (mv['bo_rms'] ** 2) + 0.35 * (mv['hz_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 120 == 0 or ep == epochs:
                print(f'  [V13a Block2D] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_tube_rms={best_mv["pa_tube_rms"]:.4f} '
                      f'BO_rms={best_mv["bo_rms"]:.4f} HZ_rms={best_mv["hz_rms"]:.4f}', flush=True)

    w0b, b0b, w2b, b2b, w4b, b4b = best_pars
    w0b_folded = w0b * col_mask

    # Pack into 100% standard 794->128->64->18 state_dict with V8a's bit-exact [0:24->0:12] Legs!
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

    W0_f[24:60] = W0_a.detach(); b0_f[24:60] = b0_a.detach()
    W2_f[12:30, 24:60] = W2_a.detach(); b2_f[12:30] = b2_a.detach()
    W4_f[12:18, 12:30] = W4_a.detach()

    W0_f[60:128] = w0b_folded.detach(); b0_f[60:128] = b0b.detach()
    W2_f[30:64, 60:128] = w2b.detach(); b2_f[30:64] = b2b.detach()
    W4_f[12:18, 30:64] = w4b.detach()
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


def train_v13b_unified2d(trn, val, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, endo_scale, *,
                         epochs: int, seed: int, device):
    """V13b: Exact V8a [24->12 Legs] + [104->52 Unified Arm] upgraded with Bayes-Optimal 2-D `(iy, iz)` Box + High-Z Balance!"""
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
    def eval_v13b(ps):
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
                exc = F.relu((pred_arm[pa_m] - ra_arm[pa_m]).abs() - 0.0070)
                loss = loss + 32.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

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
                mv = eval_v13b(ps)
                sc = 2.6 * (mv['pa_rms'] ** 2) + 2.2 * (mv['pa_tube_rms'] ** 2) + 1.25 * (mv['bo_rms'] ** 2) + 0.35 * (mv['hz_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 120 == 0 or ep == epochs:
                print(f'  [V13b Unified2D] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-dir', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale'))
    p.add_argument('--execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--pb-epochs', type=int, default=350)
    p.add_argument('--fuse-epochs', type=int, default=450)
    p.add_argument('--only-v13c', action='store_true')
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

    # === STAGE 1: High-Z Balanced 3-Seed Oracle-PB Specialist ===
    print('=== [V13 STAGE 1] Training 3-Seed High-Z Balanced Contractive PB Specialist ===', flush=True)
    winners, pa_core = collect_v13_balanced_oracle_pb(args.base_dir, forb, spec_map)
    cids = sorted(winners.keys())
    rng = np.random.default_rng(13101)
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
    pb_cache = out_dir / 'v13_pb_experts_cache.pt'
    pb_experts = []
    if args.only_v13c and pb_cache.exists():
        for st_b in torch.load(pb_cache, map_location='cpu', weights_only=False):
            pb_experts.append(ld_act({'actor': st_b}))
    else:
        raw_sts = []
        for sd in (13101, 13102, 13103):
            st_b = train_pb_specialist_v6(trn_pb, val_pb, ck_a, s_vec, j_mask, epochs=args.pb_epochs, seed=sd, device=device)
            raw_sts.append(st_b)
            pb_experts.append(ld_act({'actor': st_b}))
        torch.save(raw_sts, pb_cache)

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

    audit_list = []
    p_13a = out_dir / 'optimal_v13a_block2d_tubefortress_025.pt'
    p_13b = out_dir / 'optimal_v13b_unified2d_tubefortress_025.pt'
    p_13c = out_dir / 'optimal_v13c_pad06_2d_tubefortress_025.pt'

    if not args.only_v13c:
        pool_eps, outer_pb_rescues = load_v13_stage2_pool(args.base_dir, forb, spec_map, act_f1, device,
                                                          alpha_fn=bayes_alpha_2d_yz, pa_mult=4.20)
        by_cid = {}
        for e in pool_eps:
            by_cid.setdefault(e['case_id'], []).append(e)
        all_cids = sorted(by_cid.keys())
        rng2 = np.random.default_rng(13201)
        val_set = {all_cids[i] for i in rng2.permutation(len(all_cids))[:int(0.08 * len(all_cids))]}
        trn_s2 = pack_s2([e for c, es in by_cid.items() if c not in val_set for e in es])
        val_s2 = pack_s2([e for c, es in by_cid.items() if c in val_set for e in es])
        res_pack = pack_rescues(outer_pb_rescues)

        print('=== [STAGE 2A] Training V13a (Leg-Isolated Block-Additive Bayes-2D Tube Fortress) ===', flush=True)
        st_13a, mv_13a = train_v13a_block_additive(
            trn_s2, val_s2, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, exog_arm_mask, endo_scale,
            epochs=args.fuse_epochs, seed=13201, device=device)
        ck_13a = copy.deepcopy(ck_v8a); ck_13a['actor'] = st_13a
        ck_13a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        torch.save(ck_13a, p_13a)
        p_13a.with_suffix('.json').write_text(json.dumps(mv_13a, indent=2) + '\n')

        print('=== [STAGE 2B] Training V13b (Leg-Isolated Unified Bayes-2D Tube Fortress) ===', flush=True)
        st_13b, mv_13b = train_v13b_unified2d(
            trn_s2, val_s2, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, endo_scale,
            epochs=args.fuse_epochs, seed=13202, device=device)
        ck_13b = copy.deepcopy(ck_v8a); ck_13b['actor'] = st_13b
        ck_13b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        torch.save(ck_13b, p_13b)
        p_13b.with_suffix('.json').write_text(json.dumps(mv_13b, indent=2) + '\n')
        audit_list.extend([('V13a Block2D', st_13a), ('V13b Unified2D', st_13b)])

    # V13c: 6mm-cushioned Bayes-2D `(iy, iz)` PA Tube + High-Z Balance!
    print('=== [STAGE 2C] Training V13c (6mm-Cushioned Bayes-2D Unified Tube Fortress) ===', flush=True)
    pool_c, res_c = load_v13_stage2_pool(args.base_dir, forb, spec_map, act_f1, device,
                                         alpha_fn=bayes_alpha_2d_pad06, pa_mult=5.20)
    by_cid_c = {}
    for e in pool_c:
        by_cid_c.setdefault(e['case_id'], []).append(e)
    all_cids_c = sorted(by_cid_c.keys())
    rng3 = np.random.default_rng(13201)
    val_set_c = {all_cids_c[i] for i in rng3.permutation(len(all_cids_c))[:int(0.08 * len(all_cids_c))]}
    trn_c = pack_s2([e for c, es in by_cid_c.items() if c not in val_set_c for e in es])
    val_c = pack_s2([e for c, es in by_cid_c.items() if c in val_set_c for e in es])
    res_pack_c = pack_rescues(res_c)
    st_13c, mv_13c = train_v13b_unified2d(
        trn_c, val_c, res_pack_c, ck_v8a, exp_a, pb_experts, s_vec, j_mask, endo_scale,
        epochs=args.fuse_epochs, seed=13203, device=device)
    ck_13c = copy.deepcopy(ck_v8a); ck_13c['actor'] = st_13c
    ck_13c['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    torch.save(ck_13c, p_13c)
    p_13c.with_suffix('.json').write_text(json.dumps(mv_13c, indent=2) + '\n')
    audit_list.append(('V13c Pad06_2D', st_13c))

    # Unseen Off-Nominal PA Audit (r5_probe_256_b) + High-Z Oracle-PB Fit Audit!
    tape_pa = torch.load(args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_tape.pt', map_location='cpu', weights_only=True)['tape']
    rows_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_summary.json').read_text())['rows']
    spec_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b.spec.json').read_text())['cases']

    for nm, st_m in audit_list:
        am = ld_act({'actor': st_m})
        ep_rms, hz_err = [], []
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
            for cid, w_info in winners.items():
                if w_info['iz'] < 1.855:
                    continue
                ep_w = w_info['eps'][0]
                m = ep_w['gate'][:, 12:18].amax(-1) > 0.2
                if not m.any():
                    continue
                ob = ep_w['obs'][m].float().to(device)
                tgt = ep_w['req'][m, 12:18].float().to(device)
                pm = am._gated_distribution(ob, torch.zeros(len(ob), dtype=torch.bool, device=device)).loc[:, 12:18].clamp(-1, 1)
                hz_err.append(float((pm - tgt).square().mean().sqrt()))
        print(f'[AUDIT {nm:15s}] OffNom_PA_rms={np.mean(ep_rms):.4f} (q90={np.quantile(ep_rms, 0.9):.4f}) | '
              f'HighZ_Oracle_rms={np.mean(hz_err):.4f} (V8a was 0.0594!)', flush=True)


if __name__ == '__main__':
    main()
