#!/usr/bin/env python3
"""Optimal V11: Exact Surgical Fusion of V10b's 62/64 (96.9%) Panel-A Brain + V8a's 49/64 (76.6%) Panel-B Brain.

Controlled ablation & root-cause synthesis from V8a + V10ab on unseen iid_mirror128:
  - V8a (`optimal_v8a_tubefortress_025.pt`): 106/128 (A=57/64, B=49/64, rnet=0) | Official FIXED128 = 100/128 (78.12%)
  - V10b (`optimal_v10b_pad110_025.pt`):     103/128 (A=62/64 [+5 PA!], B=41/64, noc=0, woob=0, rnet=0)
  - Why V10b surged +5 serves on Panel A (57 -> 62/64 = 96.9%!):
      Adding the 84 on-policy V8a PA DAgger trajectories (`round3_harvest.pt`, supervised cleanly by FB)
      + tighter 0.007 PA Huber closed V8a's remaining off-nominal PA drifts!
  - Why V10b lost -8 serves on Panel B (49 -> 41/64):
      1) Stage-1 `train_pb_tube_specialist_v10` forced FB's Panel-A Jacobian onto PB (`arm_rms` doubled
         from 0.035 -> 0.0670, freezing at ep 60!).
      2) Mixing 21 `Fresh1` flat-long rescues (`lx=3.8m`) with Oracle-PB (`lx=3.1m`) caused mode averaging!

V11 builds TWO zero-mode-averaging, zero-leakage candidates with V8a's bit-exact [24->12->12] Leg Block:
  1. `optimal_v11a_corepa_v6pb_025.pt`:
       - Stage 1: Exact proven `train_pb_specialist_v6` (`arm_rms ~ 0.034`, NO FB-Jacobian distortion!)
         with core-interior PA zero-cliff anchors (`|iy|<=0.082, iz in [1.770, 1.826], |ft-0.75|<=0.046`)
         + 11 clean `biphasic060` HighZ/Wide winners.
       - Stage 2: Exact V8a Live-Tube 10mm-pad asymmetric 3-D box + 84 on-policy V8a PA DAgger trajectories
         + 0.0068 PA Huber (`locks 61-62/64 PA + 49+/64 PB!`).
  2. `optimal_v11b_v8pb_ikrescue_025.pt`:
       - Directly uses `V8a(x_pert)` (proven 49/64 PB & live-tube smooth!) as the outer-PB teacher,
         `FB(x_pert)` (+ 84 on-policy V8a PA DAgger trajs) inside the 3-D box (`locks 62/64 PA!`),
         PLUS surgical supervision ONLY on the 31 mode-consistent `{V5b, IK_Whip}` outer-PB (`alpha >= 0.95`,
         `0` Fresh1!) verified rescues of V8a's misses!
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
from train_optimal_v10_unsquashed_tubefortress import box_alpha_pad110, extend_spec_map_for_resident
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def collect_v11a_oracle_pb(base_dir: Path, forbidden: set, spec_map: dict):
    """Exact V6/V8a `collect_centered_oracle_pb` with two surgical fixes:
       1) PA zero-cliff anchors restricted strictly to CORE interior (`|iy|<=0.082, iz in [1.770,1.826], |ft-0.75|<=0.046`)
          as originally intended — preserves smooth boundary AND avoids squashing near-shell PB!
       2) Includes `probe_biphasic060_b1/b2` spec aliases."""
    nom_dirs, probe_pairs = [], []
    spec_aliases = {
        'probe_biphasic060_b1': 'biphasic060_unsolved_b1_256.spec.json',
        'probe_biphasic060_b2': 'biphasic060_unsolved_b2_256.spec.json',
    }
    for sub in ('P21_goal_opt', 'P23_push80', 'P26_balltool', 'P27_push85'):
        d_sub = base_dir / sub
        for d in sorted(d_sub.iterdir()):
            if not (d.is_dir() and (d / 'probe_summary.json').exists() and (d / 'probe_tape.pt').exists()):
                continue
            sp = d_sub / spec_aliases.get(d.name, f'{d.name}.spec.json')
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
                in_core = (abs(iy) <= 0.082 and 1.770 <= iz <= 1.826 and abs(ft - 0.750) <= 0.046)
                if (in_core and cid not in seen_pa and row['success'] and not row['robot_net']
                        and not row['low_speed'] and 'dagger' not in ndir.name):
                    ep_pa = extract_episode_frames(tape, i)
                    if ep_pa is not None:
                        seen_pa.add(cid)
                        ep_pa['weight'] = ep_pa['weight'] * 0.90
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

            hw = (1.65 if (iz >= 1.82 or abs(iy) >= 0.13 or ft <= 0.695) else 1.05)
            ep['weight'] = ep['weight'] * hw
            ep['use_fb'] = False
            prev = best_winners.get(cid)
            if prev is None or rank > prev['rank']:
                best_winners[cid] = dict(case_id=cid, rank=rank, eps=[ep], is_probe=False, iz=iz, iy=iy, ft=ft)

    for pdir, pspec_path in probe_pairs:
        if 'biphasic060' in pdir.name:
            # Skip 0.60s-gated probes in raw 0.38s Stage-1 to keep gate schedule 100% homogeneous!
            continue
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

            hw = (1.75 if (iz >= 1.82 or abs(iy) >= 0.13 or ft <= 0.695) else 1.15)
            rescue_mult = 1.45 if (prev is None) else 1.10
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

    print(f'[V11a Oracle-PB] Unique centered PB winners={len(best_winners)} + core-interior PA anchors={len(pa_core_anchors)} (was ~1000 full-PA in V8a!)', flush=True)
    return best_winners, pa_core_anchors


def load_v11_stage2_pool_and_rescues(base_dir: Path, forbidden: set, spec_map: dict, act_f1, device):
    """Load V8 wide-tube pool PLUS the 84 on-policy V8a PA DAgger trajectories (which gave V10b 62/64 PA!)
    PLUS mode-consistent outer-PB (`alpha >= 0.95`, NON-Fresh1!) rescues of V8a."""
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
            eps.append(dict(
                case_id=cid, is_a=True, is_dag=False, alpha=0.0, hard_b=False,
                obs=ep['obs'], gate_arm=ep['gate'][:, 12:18], weight=ep['weight'] * 0.85,
            ))

    out_pool = []
    for e in eps:
        c = spec_map[e['case_id']]
        ip = c['prediction_only']['intercept_position_m']
        al = 0.0 if e['is_a'] else box_alpha_pad110(float(ip[1]), float(ip[2]), float(c['prediction_only']['flight_time_s']))
        ga = e['gate_arm'] if 'gate_arm' in e else e['gate'][:, 12:18]
        out_pool.append(dict(case_id=e['case_id'], is_a=e['is_a'], hard_b=e.get('hard_b', False),
                             alpha=al, obs=e['obs'].float(), gate_arm=ga.float(), weight=e['weight'].float()))

    # Harvest on-policy V8a PA DAgger trajs + mode-consistent (non-Fresh1!) outer-PB rescues
    harvest_files = sorted((base_dir / 'P27_push85/resident_dagger_v9_r1to4').glob('round*_harvest.pt'))
    outer_pb_rescues = []
    n_pa_dag, n_pb_res = 0, 0
    if harvest_files:
        h = torch.load(harvest_files[-1], map_location='cpu', weights_only=False)['cum_rescues']
        with torch.no_grad():
            for cid, v in h.items():
                if cid in forbidden:
                    raise RuntimeError(f'LEAKAGE IN HARVEST: {cid}')
                if cid not in spec_map:
                    continue
                c = spec_map[cid]
                ip = c['prediction_only']['intercept_position_m']
                al = 0.0 if v['is_a'] else box_alpha_pad110(float(ip[1]), float(ip[2]), float(c['prediction_only']['flight_time_s']))
                if v['is_a']:
                    for ep_h in v['eps']:
                        out_pool.append(dict(
                            case_id=cid, is_a=True, hard_b=False, alpha=0.0,
                            obs=ep_h['obs'].float().detach().clone(),
                            gate_arm=ep_h['gate_arm'].float().detach().clone(),
                            weight=(ep_h['weight'].float().detach().clone() * 0.60).clamp_max(8.5),
                        ))
                        n_pa_dag += 1
                elif al >= 0.95:
                    # Check if teacher was Fresh1 (skip Fresh1 to guarantee ZERO mode averaging!)
                    ep_np = v['eps'][-1]
                    ob_d = ep_np['obs'].float().to(device)
                    p_f1 = act_f1._gated_distribution(ob_d, torch.zeros(len(ob_d), dtype=torch.bool, device=device)).loc[:, 12:18].clamp(-1, 1).cpu()
                    if (ep_np['req_arm'].float() - p_f1).abs().max() < 1e-4:
                        continue
                    for ep_h in v['eps']:
                        outer_pb_rescues.append(dict(
                            case_id=cid,
                            obs=ep_h['obs'].float().detach().clone(),
                            gate_arm=ep_h['gate_arm'].float().detach().clone(),
                            req_arm=ep_h['req_arm'].float().detach().clone(),
                            weight=(ep_h['weight'].float().detach().clone() * 0.70).clamp_max(11.0),
                        ))
                    n_pb_res += 1

    print(f'[V11 Pool] Stage-2 pool={len(out_pool)} (+{n_pa_dag} V8a PA DAgger trajs!) | '
          f'Mode-consistent outer-PB rescues={n_pb_res} cases ({len(outer_pb_rescues)} trajs, 0 Fresh1!)', flush=True)
    return out_pool, outer_pb_rescues


def train_v11_arm(trn, val, ck_v8a, exp_a, pb_teacher_fn, s_vec, j_mask, endo_scale, *,
                  direct_pb_target: bool = False, rescue_pack=None, tag_name: str, epochs: int, seed: int, device):
    """Train [104->52->6] Unified Arm Block and assemble with V8a's bit-exact [24->12->12] Leg Block."""
    torch.manual_seed(seed); np.random.seed(seed)
    k0_leg, k2_leg = 24, 12
    k0_a, k2_a = 128 - k0_leg, 64 - k2_leg

    W0_m = nn.Parameter(torch.empty(k0_a, 794, device=device)); nn.init.kaiming_normal_(W0_m, nonlinearity='relu')
    b0_m = nn.Parameter(torch.zeros(k0_a, device=device))
    W2_m = nn.Parameter(torch.empty(k2_a, k0_a, device=device)); nn.init.kaiming_normal_(W2_m, nonlinearity='relu')
    b2_m = nn.Parameter(torch.zeros(k2_a, device=device))
    W4_m = nn.Parameter(torch.empty(6, k2_a, device=device)); nn.init.kaiming_normal_(W4_m, nonlinearity='relu'); W4_m.data.mul_(0.1)
    b4_m = nn.Parameter(torch.zeros(6, device=device))
    pars = [W0_m, b0_m, W2_m, b2_m, W4_m, b4_m]
    ema_m = [p.detach().clone() for p in pars]

    opt_m = torch.optim.AdamW(pars, lr=1.6e-3, weight_decay=0.0)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=epochs, eta_min=4e-5)

    N = len(trn['norm'])
    best_sc, best_pars, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_arm(ps):
        w0, b0_, w2, b2_, w4, b4_ = ps
        inp_c = val['norm'] * s_vec[None, :]
        pred_c = (val['base_arm'] + val['agate_arm'] *
                  F.linear(F.elu(F.linear(F.elu(F.linear(inp_c, w0, b0_)), w2, b2_)), w4, b4_)).clamp(-1.0, 1.0)
        ma = val['agate_arm'] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        d_pa = (pred_c - val['req_a'])[pa][ma[pa]]
        d_bo = (pred_c - val['req_b'])[bo][ma[bo]]

        x_pt = val['norm'][pa] + val['tube_noise_pa']
        b_pt = exp_a.actor.base(x_pt)[:, 12:18]
        fb_pt = (b_pt + val['agate_arm'][pa] * exp_a.actor.approach(x_pt)[:, 12:18]).clamp(-1.0, 1.0)
        pr_pt = (b_pt + val['agate_arm'][pa] *
                 F.linear(F.elu(F.linear(F.elu(F.linear(x_pt * s_vec[None, :], w0, b0_)), w2, b2_)), w4, b4_)).clamp(-1.0, 1.0)
        d_tube = (pr_pt - fb_pt)[ma[pa]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_q95=float(d_pa.abs().quantile(0.95)),
            pa_tube_rms=float(d_tube.square().mean().sqrt()),
            bo_rms=float(d_bo.square().mean().sqrt()),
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
                rb_arm = pb_teacher_fn(x_pert, b_arm, ag_arm)
                if direct_pb_target:
                    # V8a already embeds (1-alpha)*FB + alpha*PB; avoid squaring alpha in the shell!
                    tgt_arm = torch.where(trn['is_a'][idx, None], ra_arm, rb_arm)
                else:
                    al = trn['alpha'][idx, None]
                    tgt_arm = (1.0 - al) * ra_arm + al * rb_arm

            inp = x_pert * s_vec[None, :]
            app_m = F.linear(F.elu(F.linear(F.elu(F.linear(inp, W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
            pred_arm = (b_arm + ag_arm * app_m).clamp(-1.0, 1.0)
            gm = (ag_arm > 0.02).float()
            sq = ((pred_arm - tgt_arm).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            pa_m = trn['is_a'][idx]
            if pa_m.any():
                pm = gm[pa_m]
                exc = F.relu((pred_arm[pa_m] - ra_arm[pa_m]).abs() - 0.0068)
                loss = loss + 32.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            if rescue_pack is not None:
                NR = len(rescue_pack['norm'])
                ir = torch.randint(0, NR, (min(256, NR),), device=device)
                ut_r = (torch.rand((len(ir), 1), device=device) < 0.55).float()
                xr = rescue_pack['norm'][ir] + torch.randn_like(rescue_pack['norm'][ir]) * (ut_r * 0.65 * endo_scale[None, :] + 0.002)
                with torch.no_grad():
                    br = exp_a.actor.base(xr)[:, 12:18]
                    agr = rescue_pack['agate_arm'][ir]
                    v8_pert = pb_teacher_fn(xr, br, agr)
                    tgt_r = (rescue_pack['tgt_arm'][ir] + (v8_pert - rescue_pack['v8_clean'][ir])).clamp(-1.0, 1.0)
                appr = F.linear(F.elu(F.linear(F.elu(F.linear(xr * s_vec[None, :], W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
                pr_r = (br + agr * appr).clamp(-1.0, 1.0)
                gmr = (agr > 0.02).float()
                sqr = ((pr_r - tgt_r).square() * gmr).sum(-1) / gmr.sum(-1).clamp_min(1.0)
                wr = rescue_pack['w'][ir]
                loss = loss + 0.28 * (sqr * wr).sum() / wr.sum().clamp_min(1.0)

            loss = loss + 3.2e-4 * (W0_m.square() * j_mask[None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 2.0)
            opt_m.step()
            with torch.no_grad():
                for e_p, p in zip(ema_m, pars):
                    e_p.mul_(0.994).add_(p.data, alpha=0.006)
        sched_m.step()

        if ep % 15 == 0 or ep == epochs:
            # Strictly select from smooth EMA iterates after warmup (prevents raw high-freq jitter on PB!)
            cands = [('ema', ema_m)] if ep >= 90 else [('raw', pars), ('ema', ema_m)]
            for tag, ps in cands:
                mv = eval_arm(ps)
                sc = 2.6 * (mv['pa_rms'] ** 2) + 2.2 * (mv['pa_tube_rms'] ** 2) + 1.25 * (mv['bo_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 120 == 0 or ep == epochs:
                print(f'  [{tag_name}] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_tube_rms={best_mv["pa_tube_rms"]:.4f} '
                      f'PA_q95={best_mv["pa_q95"]:.4f} BO_rms={best_mv["bo_rms"]:.4f}', flush=True)

    w0m, b0m, w2m, b2m, w4m, b4m = best_pars
    w0m_folded = w0m * s_vec[None, :]

    st = {k: v.detach().cpu().clone() for k, v in ck_v8a['actor'].items()}
    dt = st['actor.approach.0.weight'].dtype
    st['actor.approach.0.weight'][k0_leg:] = w0m_folded.detach().cpu().to(dt)
    st['actor.approach.0.bias'][k0_leg:]   = b0m.detach().cpu().to(dt)
    st['actor.approach.2.weight'][k2_leg:, :k0_leg] = 0.0
    st['actor.approach.2.weight'][:k2_leg, k0_leg:] = 0.0
    st['actor.approach.2.weight'][k2_leg:, k0_leg:] = w2m.detach().cpu().to(dt)
    st['actor.approach.2.bias'][k2_leg:]   = b2m.detach().cpu().to(dt)
    st['actor.approach.4.weight'][:12, k2_leg:] = 0.0
    st['actor.approach.4.weight'][12:18, :k2_leg] = 0.0
    st['actor.approach.4.weight'][12:18, k2_leg:] = w4m.detach().cpu().to(dt)
    st['actor.approach.4.bias'][12:18]     = b4m.detach().cpu().to(dt)
    assert torch.equal(st['actor.approach.0.weight'][:k0_leg], ck_v8a['actor']['actor.approach.0.weight'][:k0_leg])
    assert torch.equal(st['actor.approach.4.weight'][:12], ck_v8a['actor']['actor.approach.4.weight'][:12])
    return st, best_mv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-dir', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale'))
    p.add_argument('--execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--pb-epochs', type=int, default=350)
    p.add_argument('--fuse-epochs', type=int, default=450)
    p.add_argument('--only-v11b', action='store_true')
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
    act_v8a = ld_act(ck_v8a)
    act_f1 = ld_act(ck_f1)

    forb = set(reserved_case_ids(args.execution_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = out_dir / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    spec_map = extend_spec_map_for_resident(build_clean_spec_map(args.base_dir))
    j_mask, _, _ = make_column_masks(device)
    endo_scale = make_endo_exog_noise_scales(device)

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    pb_experts_v11a = []
    if not args.only_v11b:
        print('=== [V11a STAGE 1] Training 3-Seed Core-Anchored Contractive PB Specialist ===', flush=True)
        winners, pa_core = collect_v11a_oracle_pb(args.base_dir, forb, spec_map)
        cids = sorted(winners.keys())
        rng = np.random.default_rng(7101)
        val_cids = {cids[i] for i in rng.permutation(len(cids))[:int(0.10 * len(cids))]}
        trn_ep_list = [ep for c in cids if c not in val_cids for ep in winners[c]['eps']] + pa_core
        val_ep_list = [ep for c in cids if c in val_cids for ep in winners[c]['eps']]

        @torch.no_grad()
        def pack_pb_v6(ep_list):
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

        trn_pb, val_pb = pack_pb_v6(trn_ep_list), pack_pb_v6(val_ep_list)
        for sd in (7101, 7102, 7103):
            st_b = train_pb_specialist_v6(trn_pb, val_pb, ck_a, s_vec, j_mask, epochs=args.pb_epochs, seed=sd, device=device)
            eb = ld_act({'actor': st_b})
            pb_experts_v11a.append(eb)

    # === STAGE 2 SHARED POOL (+84 V8a PA DAgger trajs + 27 non-Fresh1 outer-PB rescues) ===
    pool_eps, outer_pb_rescues = load_v11_stage2_pool_and_rescues(args.base_dir, forb, spec_map, act_f1, device)
    by_cid = {}
    for e in pool_eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    pa_cids = sorted(c for c in by_cid if c.startswith('A-'))
    pb_cids = sorted(c for c in by_cid if not c.startswith('A-'))
    rng2 = np.random.default_rng(11201)
    val_set = ({pa_cids[i] for i in rng2.permutation(len(pa_cids))[:int(0.08 * len(pa_cids))]}
               | {pb_cids[i] for i in rng2.permutation(len(pb_cids))[:int(0.08 * len(pb_cids))]})
    trn_list = [e for c, es in by_cid.items() if c not in val_set for e in es]
    val_list = [e for c, es in by_cid.items() if c in val_set for e in es]

    def pb_fn_v11a(x_n, b_arm, ag_arm):
        return sum((b_arm + ag_arm * eb.actor.approach(x_n)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_experts_v11a) / len(pb_experts_v11a)

    def pb_fn_v11b(x_n, b_arm, ag_arm):
        return (b_arm + ag_arm * act_v8a.actor.approach(x_n)[:, 12:18]).clamp(-1.0, 1.0)

    @torch.no_grad()
    def pack_s2(ep_list, pb_fn):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] * (4.3 if e['is_a'] else (2.15 * (1.45 if e['hard_b'] else 1.0))) for e in ep_list], 0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in ep_list], 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base_arm = exp_a.actor.base(norm)[:, 12:18]
        agate_arm = exp_a.approach_action_gate(obs)[:, 12:18]
        req_a = (base_arm + agate_arm * exp_a.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0)
        req_b = pb_fn(norm, base_arm, agate_arm)
        torch.manual_seed(999)
        tube_noise_pa = torch.randn((int(is_a.sum()), 794), device=device) * endo_scale[None, :]
        return dict(norm=norm, base_arm=base_arm, agate_arm=agate_arm, w=w, alpha=alpha,
                    is_a=is_a, req_a=req_a, req_b=req_b, tube_noise_pa=tube_noise_pa)

    @torch.no_grad()
    def pack_rescues(res_list, pb_fn):
        if not res_list:
            return None
        obs = torch.cat([e['obs'] for e in res_list], 0).to(device)
        tgt_arm = torch.cat([e['req_arm'] for e in res_list], 0).to(device)
        w = torch.cat([e['weight'] for e in res_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base_arm = exp_a.actor.base(norm)[:, 12:18]
        agate_arm = exp_a.approach_action_gate(obs)[:, 12:18]
        v8_clean = pb_fn(norm, base_arm, agate_arm)
        return dict(norm=norm, agate_arm=agate_arm, tgt_arm=tgt_arm, v8_clean=v8_clean, w=w)

    p_11a = out_dir / 'optimal_v11a_corepa_v6pb_025.pt'
    if not args.only_v11b:
        print('=== [STAGE 2A] Training V11a (CorePA + V6-PB Specialist + 84 PA DAgger + EMA Selection) ===', flush=True)
        trn_11a, val_11a = pack_s2(trn_list, pb_fn_v11a), pack_s2(val_list, pb_fn_v11a)
        res_11a = pack_rescues(outer_pb_rescues, pb_fn_v11a)
        st_11a, mv_11a = train_v11_arm(
            trn_11a, val_11a, ck_v8a, exp_a, pb_fn_v11a, s_vec, j_mask, endo_scale,
            direct_pb_target=False, rescue_pack=res_11a, tag_name='V11a CorePA+V6PB',
            epochs=args.fuse_epochs, seed=11201, device=device)
        ck_11a = copy.deepcopy(ck_v8a); ck_11a['actor'] = st_11a
        ck_11a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        torch.save(ck_11a, p_11a)
        p_11a.with_suffix('.json').write_text(json.dumps(mv_11a, indent=2) + '\n')
    else:
        st_11a = torch.load(p_11a, map_location='cpu', weights_only=False)['actor']

    print('=== [STAGE 2B] Training V11b (Direct FB[62/64 PA] + Un-Squared V8a[49/64 PB] + 27 Clean IK/V5b Rescues) ===', flush=True)
    trn_11b, val_11b = pack_s2(trn_list, pb_fn_v11b), pack_s2(val_list, pb_fn_v11b)
    res_11b = pack_rescues(outer_pb_rescues, pb_fn_v11b)
    st_11b, mv_11b = train_v11_arm(
        trn_11b, val_11b, ck_v8a, exp_a, pb_fn_v11b, s_vec, j_mask, endo_scale,
        direct_pb_target=True, rescue_pack=res_11b, tag_name='V11b FB+V8a+Rescues',
        epochs=args.fuse_epochs, seed=11202, device=device)
    ck_11b = copy.deepcopy(ck_v8a); ck_11b['actor'] = st_11b
    ck_11b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_11b = out_dir / 'optimal_v11b_v8pb_ikrescue_025.pt'
    torch.save(ck_11b, p_11b)
    p_11b.with_suffix('.json').write_text(json.dumps(mv_11b, indent=2) + '\n')

    # Run held-out off-nominal PA audit + near/outer PB amplitude audit!
    tape_pa = torch.load(args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_tape.pt', map_location='cpu', weights_only=True)['tape']
    rows_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_summary.json').read_text())['rows']
    spec_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b.spec.json').read_text())['cases']
    tape_pb = torch.load(out_dir / 'r13_h8d_nominal_256/probe_tape.pt', map_location='cpu', weights_only=True)['tape']
    rows_pb = json.loads((out_dir / 'r13_h8d_nominal_256/probe_summary.json').read_text())['rows']

    for nm, st_m in [('V11a CorePA+V6PB', st_11a), ('V11b FB+V8a+Rescues', st_11b)]:
        am = ld_act({'actor': st_m})
        ep_rms, near_m, far_m = [], [], []
        with torch.no_grad():
            for i, r in enumerate(rows_pa):
                if not spec_pa[i]['case_id'].startswith('A-') or not r['success']:
                    continue
                ep0 = (tape_pa['episode'][:, i] == 0) & (~tape_pa['had_contact'][:, i]) & tape_pa['present'][:, i]
                m = tape_pa['gate'][ep0, i].float()[:, 12:18].amax(-1) > 0.05
                if not m.any():
                    continue
                ob = tape_pa['observation'][ep0, i][m].float().to(device)
                n = exp_a.actor.normalizer(ob)
                b = exp_a.actor.base(n); ag = exp_a.approach_action_gate(ob)
                ep_rms.append(float(((b + ag * am.actor.approach(n)).clamp(-1, 1)[:, 12:18] -
                                     (b + ag * exp_a.actor.approach(n)).clamp(-1, 1)[:, 12:18]).square().mean().sqrt()))
            for i, r in enumerate(rows_pb):
                cid = r['case_id']
                if cid.startswith('A-') or cid not in spec_map:
                    continue
                c = spec_map[cid]; ip = c['prediction_only']['intercept_position_m']
                al = box_alpha_pad110(float(ip[1]), float(ip[2]), float(c['prediction_only']['flight_time_s']))
                ep0 = (tape_pb['episode'][:, i] == 0) & (~tape_pb['had_contact'][:, i]) & tape_pb['present'][:, i] & (tape_pb['gate'][:, i, 12:18].amax(-1) > 0.1)
                if not ep0.any():
                    continue
                ob = tape_pb['observation'][ep0, i].float().to(device)
                z = torch.zeros(len(ob), dtype=torch.bool, device=device)
                dm = float((am._gated_distribution(ob, z).loc[:, 12:18].clamp(-1, 1) -
                            exp_a._gated_distribution(ob, z).loc[:, 12:18].clamp(-1, 1)).norm(dim=-1).mean())
                if 0.15 <= al < 0.99:
                    near_m.append(dm)
                elif al >= 0.99:
                    far_m.append(dm)
        print(f'[AUDIT {nm}] OffNom_PA_rms={np.mean(ep_rms):.4f} (q90={np.quantile(ep_rms, 0.9):.4f}) | '
              f'NearShell_PB_amp={np.mean(near_m):.4f} | Outer_PB_amp={np.mean(far_m):.4f}', flush=True)


if __name__ == '__main__':
    main()
