#!/usr/bin/env python3
"""Optimal V10: Un-Squashed Wide-Tube Pure-PB Specialist + On-Policy Harvested Rescues + Bit-Exact V8a Leg Isolation.

Fixes the three exact root causes uncovered by forensic audit of V8a (100/128 = 78.12% official FIXED128)
and Rounds 1-3 of resident closed-loop DAgger:
  1. Double-Squashing Bug in V8a's Stage-1 PB Specialist:
     `collect_centered_oracle_pb` accidentally included ~1,000 full-boundary PA episodes (`iz<=1.85, |iy|<=0.10`)
     with `use_fb=True` inside Stage-1 `pb_experts`, squashing near-shell PB amplitude by -27.1% (`0.1734` vs
     V5b's `0.2377`) even before Stage-2's `alpha_box` blending! V10 trains Stage-1 `pb_experts` 100% purely on
     centered-XY PhysX-verified PB winners (`0` PA dilution -> full near-shell PB reach & whip!).
  2. Stage-1 OOD Tube Query Bug (`sigma=0.008` in Stage 1 vs `sigma=0.085..0.110` in Stage 2):
     V10 trains Stage-1 `pb_experts` ITSELF on the wide endogenous state tube (`0.65 * endo_scale`) with
     stabilizing Jacobian consistency (`tgt(x+dx) = tgt(x) + (FB(x+dx) - FB(x))`), making Stage-2's live
     endogenous-tube queries 100% in-distribution and contractive!
  3. Integrates V8a's On-Policy Closed-Loop Rescues (`resident_dagger_v9_r1to4/round*_harvest.pt` +
     `probe_biphasic060_b1/b2` 0.25s-filtered HighZ/Wide winners) AND reuses V8a's bit-exact `[0:24->0:12]`
     Leg Block (proven 0 / 1,920 robot net faults!).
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

from freeze_full_racket_protocol_v4 import incoming_cases
from distill_native_approach import compute_delta_schedule, extract_episode_frames
from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map, load_stage2_state_pool
from train_optimal_v6_fortress import load_landing_map, make_column_masks
from train_optimal_v8_tubefortress_025 import make_endo_exog_noise_scales
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def box_alpha_crisp(iy: float, iz: float, ft: float) -> float:
    """Crisp 6mm-pad asymmetric 3-D PA fortress box:
       - 100% alpha=0 on |iy|<=0.106, iz in [1.752, 1.8405], |ft-0.750|<=0.066
       - Reaches 100% un-squashed PB by |iy|=0.122, iz=1.8535, ft=0.669/0.831!"""
    uy = max(0.0, abs(iy) - 0.106) / 0.016
    uz_hi = max(0.0, iz - 1.8405) / 0.013
    uz_lo = max(0.0, 1.752 - iz) / 0.013
    ut = max(0.0, abs(ft - 0.750) - 0.066) / 0.015
    u = min(1.0, max(uy, uz_hi, uz_lo, ut))
    return float(u * u * (3.0 - 2.0 * u))


def box_alpha_pad110(iy: float, iz: float, ft: float) -> float:
    """Exact V8a 10mm-pad asymmetric 3-D PA fortress box."""
    uy = max(0.0, abs(iy) - 0.110) / 0.018
    uz_hi = max(0.0, iz - 1.8415) / 0.014
    uz_lo = max(0.0, 1.750 - iz) / 0.014
    ut = max(0.0, abs(ft - 0.750) - 0.069) / 0.016
    u = min(1.0, max(uy, uz_hi, uz_lo, ut))
    return float(u * u * (3.0 - 2.0 * u))


def extend_spec_map_for_resident(spec_map: dict):
    """Deterministically populate spec_map with resident_dagger_v9_r1to4 random i.i.d. serves."""
    out = dict(spec_map)
    for rnd in range(1, 9):
        for c in incoming_cases(200, 820000 + 1009 * rnd, 'A'):
            out.setdefault(c['case_id'], c)
        for c in incoming_cases(200, 850000 + 1009 * rnd, 'B'):
            out.setdefault(c['case_id'], c)
    return out


def collect_unsquashed_oracle_pb_v10(base_dir: Path, forbidden: set, spec_map: dict, exp_a, device):
    """Collect 100% PURE Panel-B centered-XY PhysX winners (ZERO PA dilution!) + biphasic060 0.25s-gated
    winners + newly harvested on-policy V8a PB rescues from resident_dagger_v9_r1to4."""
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
    modern_nom_names = {
        'r13_h8d_nominal_256', 'r14_h8d_hardb_nominal_256',
        'r15_blockbest_field256', 'r15_blockbest_lw_only', 'r15_blockbest_r13_256', 'r15_blockbest_r14_256',
        'dagger_fresh1_b2_ab256', 'r8_panelB_nominal', 'r10_h7_nominal_256', 'r11_h7_nominal_256',
    }

    @torch.no_grad()
    def filter_to_025_gate(ep_d, is_biph: bool = False):
        ob_d = ep_d['obs'].float().to(device)
        ag = exp_a.approach_action_gate(ob_d).cpu()
        m = ag[:, 12:18].amax(-1) > 0.02
        if int(m.sum()) < 4:
            return None
        obs_sub = ep_d['obs'][m].float().detach().clone()
        ag_sub = ag[m, 12:18].float().detach().clone()
        req_sub = ep_d['req'][m, 12:18].float().detach().clone()
        if is_biph:
            # Convert 0.60s-gated action (where g_060 == 1) cleanly to 0.25s gate ramp!
            n_sub = exp_a.actor.normalizer(obs_sub.to(device))
            b_sub = exp_a.actor.base(n_sub)[:, 12:18].cpu()
            g060_sub = ep_d['gate'][m, 12:18].float().clamp_min(0.25)
            app_equiv = (req_sub - b_sub) / g060_sub
            req_sub = (b_sub + ag_sub * app_equiv).clamp(-1.0, 1.0).detach().clone()
        return dict(
            obs=obs_sub,
            req_arm=req_sub,
            agate_arm=ag_sub,
            weight=ep_d['weight'][m].float().detach().clone(),
        )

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
            if cid.startswith('A-') or cid not in spec_map:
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
            ep_raw = extract_episode_frames(tape, i)
            if ep_raw is None:
                continue
            ep = filter_to_025_gate(ep_raw)
            if ep is None:
                continue

            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])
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

            hw = (1.65 if (iz >= 1.82 or abs(iy) >= 0.13 or ft <= 0.695) else 1.10)
            ep['weight'] = ep['weight'] * hw
            prev = best_winners.get(cid)
            if prev is None or rank > prev['rank']:
                best_winners[cid] = dict(case_id=cid, rank=rank, eps=[ep], is_probe=False, iz=iz, iy=iy, ft=ft)

    n_biphasic_added = 0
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
        is_biph = 'biphasic060' in pdir.name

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
            if eff_max > 0.68:
                continue

            prev = best_winners.get(cid)
            if prev is not None and (not prev['is_probe']) and prev['rank'][0] >= 2:
                continue

            ep_raw = extract_episode_frames(tape, i)
            if ep_raw is None:
                continue
            ep_tea = filter_to_025_gate(ep_raw, is_biph=is_biph)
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
            qual = -0.30 * eff_l2 + 0.30 * min(spm, 1.3) + 3.0 * min(max(sm, 0.0), 0.045) + 0.45 * min(lm, 0.45) - lx_pen - ly_pen
            rank = (tier, qual)
            if prev is not None and rank <= prev['rank']:
                continue

            hw = (1.80 if (iz >= 1.82 or abs(iy) >= 0.13 or ft <= 0.695) else 1.15)
            rescue_mult = 1.50 if (prev is None) else 1.10
            ep_tea['weight'] = ep_tea['weight'] * hw * rescue_mult
            ep_pair_list = [ep_tea]

            nom_ref = nom_by_dir_cid.get((parent_dir_str, cid)) if parent_dir_str else None
            if nom_ref is not None and not is_biph:
                ntape, nlane, nstart = nom_ref
                delta_sched = compute_delta_schedule(
                    ntape['observation'].shape[0], nstart, offsets[i], ramps[i], peaks[i], widths[i])
                ep_nom_raw = extract_episode_frames(ntape, nlane, override_req_delta=delta_sched)
                if ep_nom_raw is not None:
                    ep_nom_p = filter_to_025_gate(ep_nom_raw)
                    if ep_nom_p is not None:
                        ep_nom_p['weight'] = ep_nom_p['weight'] * hw * rescue_mult * 1.15
                        ep_pair_list.append(ep_nom_p)

            if is_biph and prev is None:
                n_biphasic_added += 1
            best_winners[cid] = dict(case_id=cid, rank=rank, eps=ep_pair_list, is_probe=True, iz=iz, iy=iy, ft=ft)

    # Load fresh V8a closed-loop rescues from resident_dagger_v9_r1to4/round*_harvest.pt!
    harvest_files = sorted((base_dir / 'P27_push85/resident_dagger_v9_r1to4').glob('round*_harvest.pt'))
    harvest_pa_dagger_eps = []
    n_res_pb = 0
    if harvest_files:
        h_latest = torch.load(harvest_files[-1], map_location='cpu', weights_only=False)
        for cid, v in h_latest['cum_rescues'].items():
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE IN HARVEST: {cid}')
            if cid not in spec_map:
                continue
            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])
            if v['is_a']:
                # Add V8a's off-nominal PA trajectories to Stage-2 PA pool (supervised cleanly by FB!)
                for ep_h in v['eps']:
                    harvest_pa_dagger_eps.append(dict(
                        case_id=cid, is_a=True, is_dag=True, alpha=0.0, hard_b=False,
                        obs=ep_h['obs'].float().detach().clone(),
                        gate_arm=ep_h['gate_arm'].float().detach().clone(),
                        weight=(ep_h['weight'].float().detach().clone() * 0.55).clamp_max(8.0),
                    ))
            else:
                conv_eps = []
                for ep_h in v['eps']:
                    conv_eps.append(dict(
                        obs=ep_h['obs'].float().detach().clone(),
                        req_arm=ep_h['req_arm'].float().detach().clone(),
                        agate_arm=ep_h['gate_arm'].float().detach().clone(),
                        weight=(ep_h['weight'].float().detach().clone() * 0.78).clamp_max(14.0),
                    ))
                best_winners[cid] = dict(case_id=cid, rank=(4, 1.0), eps=conv_eps, is_probe=True, iz=iz, iy=iy, ft=ft)
                n_res_pb += 1

    print(f'[V10 Un-Squashed Pure-PB Bank] Unique PB winners={len(best_winners)} '
          f'(+{n_biphasic_added} biphasic HighZ/Wide, +{n_res_pb} on-policy V8a PB rescues from {harvest_files[-1].name if harvest_files else "none"}, '
          f'0 PA dilution!) + {len(harvest_pa_dagger_eps)} V8a PA DAgger trajs!', flush=True)
    return best_winners, harvest_pa_dagger_eps


def train_pb_tube_specialist_v10(trn, val, exp_a, s_vec, j_mask, endo_scale, *, epochs: int, seed: int, device):
    """Train [794 -> 128 -> 64 -> 6] Pure-PB Arm Specialist WITH wide endogenous state-tube
    regularization so Stage-2 live tube queries are 100% in-distribution and noise-free!"""
    torch.manual_seed(seed); np.random.seed(seed)
    W0 = nn.Parameter(torch.empty(128, 794, device=device)); nn.init.kaiming_normal_(W0, nonlinearity='relu')
    b0 = nn.Parameter(torch.zeros(128, device=device))
    W2 = nn.Parameter(torch.empty(64, 128, device=device)); nn.init.kaiming_normal_(W2, nonlinearity='relu')
    b2 = nn.Parameter(torch.zeros(64, device=device))
    W4 = nn.Parameter(torch.empty(6, 64, device=device)); nn.init.kaiming_normal_(W4, nonlinearity='relu'); W4.data.mul_(0.1)
    b4 = nn.Parameter(torch.zeros(6, device=device))
    pars = [W0, b0, W2, b2, W4, b4]
    ema = [p.detach().clone() for p in pars]

    opt = torch.optim.AdamW(pars, lr=1.6e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    N = len(trn['norm'])
    best_sc, best_pars, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_pb(ps):
        w0, b0_, w2, b2_, w4, b4_ = ps
        inp_c = val['norm'] * s_vec[None, :]
        pr_c = (val['base_arm'] + val['agate_arm'] *
                F.linear(F.elu(F.linear(F.elu(F.linear(inp_c, w0, b0_)), w2, b2_)), w4, b4_)).clamp(-1.0, 1.0)
        m = val['agate_arm'] > 0.05
        d_c = (pr_c - val['tgt_arm'])[m]

        # Wide-tube OOS consistency check!
        x_pt = val['norm'] + val['tube_noise']
        b_pt = exp_a.actor.base(x_pt)[:, 12:18]
        fb_pt = (b_pt + val['agate_arm'] * exp_a.actor.approach(x_pt)[:, 12:18]).clamp(-1.0, 1.0)
        tgt_pt = (val['tgt_arm'] + (fb_pt - val['fb_arm'])).clamp(-1.0, 1.0)
        pr_pt = (b_pt + val['agate_arm'] *
                 F.linear(F.elu(F.linear(F.elu(F.linear(x_pt * s_vec[None, :], w0, b0_)), w2, b2_)), w4, b4_)).clamp(-1.0, 1.0)
        d_t = (pr_pt - tgt_pt)[m]
        return dict(arm_rms=float(d_c.square().mean().sqrt()), tube_rms=float(d_t.square().mean().sqrt()))

    for ep in range(1, epochs + 1):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1280):
            idx = pidx[s:s + 1280]
            opt.zero_grad(set_to_none=True)
            use_tb = (torch.rand((len(idx), 1), device=device) < 0.55).float()
            x_p = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * (use_tb * 0.65 * endo_scale[None, :] + 0.003)
            with torch.no_grad():
                b_p = exp_a.actor.base(x_p)[:, 12:18]
                ag_p = trn['agate_arm'][idx]
                fb_p = (b_p + ag_p * exp_a.actor.approach(x_p)[:, 12:18]).clamp(-1.0, 1.0)
                tgt_p = (trn['tgt_arm'][idx] + (fb_p - trn['fb_arm'][idx])).clamp(-1.0, 1.0)

            app = F.linear(F.elu(F.linear(F.elu(F.linear(x_p * s_vec[None, :], W0, b0)), W2, b2)), W4, b4)
            pr = (b_p + ag_p * app).clamp(-1.0, 1.0)
            gm = (ag_p > 0.02).float()
            sq = ((pr - tgt_p).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0) + 2.5e-4 * (W0.square() * j_mask[None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 2.0)
            opt.step()
            with torch.no_grad():
                for e_p, p in zip(ema, pars):
                    e_p.mul_(0.994).add_(p.data, alpha=0.006)
        sched.step()
        if ep % 20 == 0 or ep == epochs:
            for tag, ps in [('raw', pars), ('ema', ema)]:
                mv = eval_pb(ps)
                sc = mv['arm_rms'] ** 2 + 0.5 * (mv['tube_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]

    w0, b0_, w2, b2_, w4, b4_ = best_pars
    w0_folded = w0 * s_vec[None, :]
    print(f'  [V10 Pure-PB TubeSpec seed={seed}] best@{best_mv["ep"]}({best_mv["tag"]}) '
          f'arm_rms={best_mv["arm_rms"]:.4f} tube_rms={best_mv["tube_rms"]:.4f}', flush=True)
    return (w0_folded.detach(), b0_.detach(), w2.detach(), b2_.detach(), w4.detach(), b4_.detach())


@torch.no_grad()
def query_pb_ensemble(pb_specs, x_norm):
    """Query 3-seed Pure-PB Tube-Specialist arm output [N, 6] on normalized obs x_norm."""
    acc = None
    for w0, b0, w2, b2, w4, b4 in pb_specs:
        y = F.linear(F.elu(F.linear(F.elu(F.linear(x_norm, w0, b0)), w2, b2)), w4, b4)
        acc = y if acc is None else (acc + y)
    return acc / len(pb_specs)


def load_v10_stage2_pool(base_dir: Path, forbidden: set, spec_map: dict, winners: dict, harvest_pa_eps: list):
    """Build Stage-2 state pool including wide-tube PA trajectories + V8a on-policy PA/PB rescues."""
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

    # Normalize existing eps to gate_arm
    norm_eps = []
    for e in eps:
        ga = e['gate_arm'] if 'gate_arm' in e else e['gate'][:, 12:18]
        norm_eps.append(dict(case_id=e['case_id'], is_a=e['is_a'], hard_b=e.get('hard_b', False),
                             obs=e['obs'], gate_arm=ga, weight=e['weight']))

    for e in harvest_pa_eps:
        norm_eps.append(dict(case_id=e['case_id'], is_a=True, hard_b=False,
                             obs=e['obs'], gate_arm=e['gate_arm'], weight=e['weight']))

    # Also ensure every on-policy rescued PB trajectory & biphasic trajectory is in Stage-2's state support!
    for cid, w_info in winners.items():
        if w_info['rank'][0] == 4 or (cid, len(w_info['eps'][0]['obs'])) not in seen:
            hb = (w_info['iz'] >= 1.82 or abs(w_info['iy']) >= 0.13 or w_info['ft'] <= 0.695)
            for ep_b in w_info['eps']:
                key = (cid, len(ep_b['obs']))
                if key in seen and w_info['rank'][0] != 4:
                    continue
                seen.add(key)
                norm_eps.append(dict(
                    case_id=cid, is_a=False, hard_b=hb,
                    obs=ep_b['obs'], gate_arm=ep_b['agate_arm'],
                    weight=ep_b['weight'] * (1.25 if w_info['rank'][0] == 4 else 0.90),
                ))

    print(f'[V10 Stage-2 Pool] Total trajectory episodes={len(norm_eps)} (r5_probe_256_b strictly held out!)', flush=True)
    return norm_eps


def train_v10_arm_student(trn, val, ck_v8a, exp_a, pb_specs, s_vec, j_mask, endo_scale, *,
                          tag_name: str, epochs: int, seed: int, device):
    """Train [104 -> 52 -> 6] Unified Arm Block and assemble with V8a's exact bit-frozen [24->12->12] Leg Block!"""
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
                rb_arm = (b_arm + ag_arm * query_pb_ensemble(pb_specs, x_pert)).clamp(-1.0, 1.0)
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
                exc = F.relu((pred_arm[pa_m] - ra_arm[pa_m]).abs() - 0.007)
                loss = loss + 30.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            loss = loss + 3.0e-4 * (W0_m.square() * j_mask[None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 2.0)
            opt_m.step()
            with torch.no_grad():
                for e_p, p in zip(ema_m, pars):
                    e_p.mul_(0.994).add_(p.data, alpha=0.006)
        sched_m.step()

        if ep % 15 == 0 or ep == epochs:
            for tag, ps in [('raw', pars), ('ema', ema_m)]:
                mv = eval_arm(ps)
                sc = 2.4 * (mv['pa_rms'] ** 2) + 2.0 * (mv['pa_tube_rms'] ** 2) + 1.35 * (mv['bo_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 120 == 0 or ep == epochs:
                print(f'  [{tag_name}] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_tube_rms={best_mv["pa_tube_rms"]:.4f} '
                      f'PA_q95={best_mv["pa_q95"]:.4f} BO_rms={best_mv["bo_rms"]:.4f}', flush=True)

    w0m, b0m, w2m, b2m, w4m, b4m = best_pars
    w0m_folded = w0m * s_vec[None, :]

    # Assemble with V8a's BIT-EXACT [0:24 -> 0:12 -> legs 0:12] Leg Block (0 / 1,920 rnet!)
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
    p.add_argument('--pb-epochs', type=int, default=360)
    p.add_argument('--fuse-epochs', type=int, default=450)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir = args.base_dir / 'P27_push85'
    fb_path = args.base_dir / 'P21_goal_opt/final_best.pt'
    v8a_path = out_dir / 'optimal_v8a_tubefortress_025.pt'
    ck_a = torch.load(fb_path, map_location='cpu', weights_only=False)
    ck_v8a = torch.load(v8a_path, map_location='cpu', weights_only=False)
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    exp_a, _ = load_ppo_initialized_actor(src, device)
    exp_a.load_state_dict(ck_a['actor'], strict=True); exp_a.configure_approach_gate(0.25); exp_a.eval()

    forb = set(reserved_case_ids(args.execution_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = out_dir / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    spec_map = extend_spec_map_for_resident(build_clean_spec_map(args.base_dir))
    winners, harvest_pa_eps = collect_unsquashed_oracle_pb_v10(args.base_dir, forb, spec_map, exp_a, device)
    j_mask, _, _ = make_column_masks(device)
    endo_scale = make_endo_exog_noise_scales(device)

    cids = sorted(winners.keys())
    rng = np.random.default_rng(10101)
    val_cids = {cids[i] for i in rng.permutation(len(cids))[:int(0.08 * len(cids))]}
    trn_pb_list = [ep for c in cids if c not in val_cids for ep in winners[c]['eps']]
    val_pb_list = [ep for c in cids if c in val_cids for ep in winners[c]['eps']]

    @torch.no_grad()
    def pack_pb_v10(ep_list, with_tube_noise: bool = False):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        tgt_arm = torch.cat([e['req_arm'] for e in ep_list], 0).to(device)
        agate_arm = torch.cat([e['agate_arm'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base_arm = exp_a.actor.base(norm)[:, 12:18]
        fb_arm = (base_arm + agate_arm * exp_a.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0)
        out = dict(norm=norm, base_arm=base_arm, agate_arm=agate_arm, tgt_arm=tgt_arm, fb_arm=fb_arm, w=w)
        if with_tube_noise:
            torch.manual_seed(777)
            out['tube_noise'] = torch.randn_like(norm) * 0.65 * endo_scale[None, :]
        return out

    trn_pb = pack_pb_v10(trn_pb_list, with_tube_noise=False)
    val_pb = pack_pb_v10(val_pb_list, with_tube_noise=True)

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    print('=== [STAGE 1] Training 3-Seed Un-Squashed Wide-Tube Pure-PB Specialist ===', flush=True)
    pb_specs = [
        train_pb_tube_specialist_v10(trn_pb, val_pb, exp_a, s_vec, j_mask, endo_scale,
                                     epochs=args.pb_epochs, seed=sd, device=device)
        for sd in (10101, 10102, 10103)
    ]

    print('=== [STAGE 2] Training V10a (Crisp-Shell) & V10b (Pad110) Leg-Isolated Tube Fortress ===', flush=True)
    raw_eps = load_v10_stage2_pool(args.base_dir, forb, spec_map, winners, harvest_pa_eps)
    by_cid = {}
    for e in raw_eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    pa_cids = sorted(c for c in by_cid if c.startswith('A-'))
    pb_cids = sorted(c for c in by_cid if not c.startswith('A-'))
    rng2 = np.random.default_rng(10201)
    val_set = ({pa_cids[i] for i in rng2.permutation(len(pa_cids))[:int(0.08 * len(pa_cids))]}
               | {pb_cids[i] for i in rng2.permutation(len(pb_cids))[:int(0.08 * len(pb_cids))]})

    @torch.no_grad()
    def pack_s2(ep_list, alpha_fn):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] * (4.0 if e['is_a'] else (2.35 * (1.40 if e['hard_b'] else 1.0))) for e in ep_list], 0).to(device)
        als = []
        for e in ep_list:
            if e['is_a']:
                al = 0.0
            else:
                c = spec_map[e['case_id']]
                ip = c['prediction_only']['intercept_position_m']
                al = alpha_fn(float(ip[1]), float(ip[2]), float(c['prediction_only']['flight_time_s']))
            als.append(torch.full((len(e['obs']),), al))
        alpha = torch.cat(als, 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base_arm = exp_a.actor.base(norm)[:, 12:18]
        agate_arm = exp_a.approach_action_gate(obs)[:, 12:18]
        req_a = (base_arm + agate_arm * exp_a.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0)
        req_b = (base_arm + agate_arm * query_pb_ensemble(pb_specs, norm)).clamp(-1.0, 1.0)
        torch.manual_seed(999)
        tube_noise_pa = torch.randn((int(is_a.sum()), 794), device=device) * endo_scale[None, :]
        return dict(norm=norm, base_arm=base_arm, agate_arm=agate_arm, w=w, alpha=alpha,
                    is_a=is_a, req_a=req_a, req_b=req_b, tube_noise_pa=tube_noise_pa)

    trn_list = [e for c, es in by_cid.items() if c not in val_set for e in es]
    val_list = [e for c, es in by_cid.items() if c in val_set for e in es]

    # V10a: Crisp 6mm-pad asymmetric 3-D box + Un-Squashed Wide-Tube PB + V8a Leg Block
    trn_a, val_a = pack_s2(trn_list, box_alpha_crisp), pack_s2(val_list, box_alpha_crisp)
    st_v10a, mv_v10a = train_v10_arm_student(
        trn_a, val_a, ck_v8a, exp_a, pb_specs, s_vec, j_mask, endo_scale,
        tag_name='V10a CrispShell', epochs=args.fuse_epochs, seed=10201, device=device)
    ck_v10a = copy.deepcopy(ck_v8a); ck_v10a['actor'] = st_v10a
    ck_v10a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_v10a = out_dir / 'optimal_v10a_unsquashed_025.pt'
    torch.save(ck_v10a, p_v10a)
    p_v10a.with_suffix('.json').write_text(json.dumps(mv_v10a, indent=2) + '\n')

    # V10b: Exact V8a 10mm-pad asymmetric 3-D box + Un-Squashed Wide-Tube PB + V8a Leg Block
    trn_b, val_b = pack_s2(trn_list, box_alpha_pad110), pack_s2(val_list, box_alpha_pad110)
    st_v10b, mv_v10b = train_v10_arm_student(
        trn_b, val_b, ck_v8a, exp_a, pb_specs, s_vec, j_mask, endo_scale,
        tag_name='V10b Pad110', epochs=args.fuse_epochs, seed=10202, device=device)
    ck_v10b = copy.deepcopy(ck_v8a); ck_v10b['actor'] = st_v10b
    ck_v10b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_v10b = out_dir / 'optimal_v10b_pad110_025.pt'
    torch.save(ck_v10b, p_v10b)
    p_v10b.with_suffix('.json').write_text(json.dumps(mv_v10b, indent=2) + '\n')

    # Audit 1: Unseen Off-Nominal PA Trajectory Audit (r5_probe_256_b)
    tape_pa = torch.load(args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_tape.pt', map_location='cpu', weights_only=True)['tape']
    rows_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_summary.json').read_text())['rows']
    spec_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b.spec.json').read_text())['cases']

    # Audit 2: Near-Shell vs Outer PB Reach/Whip Amplitude Audit (r13_h8d_nominal_256)
    tape_pb = torch.load(out_dir / 'r13_h8d_nominal_256/probe_tape.pt', map_location='cpu', weights_only=True)['tape']
    rows_pb = json.loads((out_dir / 'r13_h8d_nominal_256/probe_summary.json').read_text())['rows']

    for nm, st_m in [('V10a CrispShell', st_v10a), ('V10b Pad110', st_v10b)]:
        am, _ = load_ppo_initialized_actor(src, device)
        am.load_state_dict(st_m, strict=True); am.configure_approach_gate(0.25); am.eval()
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
                n = exp_a.actor.normalizer(ob)
                b = exp_a.actor.base(n); ag = exp_a.approach_action_gate(ob)
                p_fb = (b + ag * exp_a.actor.approach(n)).clamp(-1, 1)[:, 12:18]
                p_m  = (b + ag * am.actor.approach(n)).clamp(-1, 1)[:, 12:18]
                ep_rms.append(float((p_m - p_fb).square().mean().sqrt()))

            near_m, far_m = [], []
            for i, r in enumerate(rows_pb):
                cid = r['case_id']
                if cid.startswith('A-') or cid not in spec_map:
                    continue
                c = spec_map[cid]
                ip = c['prediction_only']['intercept_position_m']
                al = box_alpha_pad110(float(ip[1]), float(ip[2]), float(c['prediction_only']['flight_time_s']))
                ep0 = (tape_pb['episode'][:, i] == 0) & (~tape_pb['had_contact'][:, i]) & tape_pb['present'][:, i] & (tape_pb['gate'][:, i, 12:18].amax(-1) > 0.1)
                if not ep0.any():
                    continue
                ob = tape_pb['observation'][ep0, i].float().to(device)
                z = torch.zeros(len(ob), dtype=torch.bool, device=device)
                d_m = float((am._gated_distribution(ob, z).loc[:, 12:18].clamp(-1, 1) -
                             exp_a._gated_distribution(ob, z).loc[:, 12:18].clamp(-1, 1)).norm(dim=-1).mean())
                if 0.15 <= al < 0.99:
                    near_m.append(d_m)
                elif al >= 0.99:
                    far_m.append(d_m)

        print(f'[AUDIT {nm}] OffNom_PA_rms={np.mean(ep_rms):.4f} (q90={np.quantile(ep_rms, 0.9):.4f}) | '
              f'NearShell_PB_amp={np.mean(near_m):.4f} (V8a was 0.1734, V5b=0.2377!) | Outer_PB_amp={np.mean(far_m):.4f}', flush=True)


if __name__ == '__main__':
    main()
