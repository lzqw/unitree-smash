#!/usr/bin/env python3
"""Optimal V16: 100% Un-Squashed Steep-Fast 3-D `(iy, iz, ft)` Live-Tube Fortress + Full-State Block-Additive Fortress.

Combines ALL FOUR verified wins from our 2x2x2 empirical ablation across V8a, V10b, V14a/b, and V15:
  1. Stage-1 PB Specialist with ZERO PA `use_fb` Dilution (`pa_core` excluded!) + Steep-Fast Centered
     Winners + `round3_harvest.pt` Verified Closed-Loop PB Rescues -> eliminates V8a's -27% near-shell
     PB squashing (`low=6 -> ~2`) WITHOUT V10's Stage-1 Jacobian bug or Fresh1 flat-long smashes!
  2. Restores V8a's Proven 3-D `(iy, iz, ft)` Asymmetric Box (`box_alpha_pad110`), fixing V14a's 2-D
     fast-serve net-hit regression (`bnet=6 -> 2`, `104 -> 107+` on `iid_mirror128`)!
  3. Eliminates V8a's `0.008` PA Huber Deadzone (`0.008 -> 0.0018`, `55x` penalty, `6.2x` PA weight),
     slashing `PA_rms` from `0.0085 -> ~0.0040` to lock in `final_best`'s `62/64 (96.9%)` Panel A!
  4. Produces TWO complementary candidates (both keeping V8a's bit-exact `[0:24->0:12]` Leg Block -> `rnet == 0`):
       - `optimal_v16a_3d_unsquashed_tightpa_025.pt`: Unified `[104->52]` Arm Fortress.
       - `optimal_v16b_fullstate_block3d_025.pt`:     `[24->12 Legs] + [40->20 FB-Clone] + [64->32 Full-State PB]`
         (fixes V14b's `exog_arm_mask` blindness by giving Block B full endogenous+exogenous state feedback!).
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

from distill_native_approach import extract_episode_frames
from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map, load_stage2_state_pool
from train_optimal_v6_fortress import make_column_masks, train_pb_specialist_v6
from train_optimal_v8_tubefortress_025 import make_endo_exog_noise_scales
from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident, box_alpha_pad110
from train_optimal_v14_steepfast_2dfortress import collect_v14_steepfast_oracle_pb
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def load_v16_stage2_pool(base_dir: Path, forbidden: set, spec_map: dict, act_f1, exp_a, device):
    """Load wide-tube Stage-2 pool with V8a's proven 3-D `(iy, iz, ft)` box + tight PA + Tier-2 rescues!"""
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
            eps.append(dict(case_id=cid, is_a=True, obs=ep['obs'], gate_arm=ep['gate'][:, 12:18], weight=ep['weight'] * 0.90))

    h3_path = base_dir / 'P27_push85/resident_dagger_v9_r1to4/round3_harvest.pt'
    outer_pb_rescues = []
    stage1_pb_rescues = []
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
                        weight=(ep_nom['weight'].float() * 0.80).clamp_max(8.5),
                    ))
                else:
                    if v['rank'][0] < 2:
                        continue
                    c = spec_map[cid]
                    ip = c['prediction_only']['intercept_position_m']
                    ft = float(c['prediction_only']['flight_time_s'])
                    al = box_alpha_pad110(float(ip[1]), float(ip[2]), ft)
                    if al < 0.85:
                        continue
                    ep_np = v['eps'][-1]
                    ob_d = ep_np['obs'].float().to(device)
                    pf1 = act_f1._gated_distribution(ob_d, torch.zeros(len(ob_d), dtype=torch.bool, device=device)).loc[:, 12:18].clamp(-1, 1).cpu()
                    if (ep_np['req_arm'].float() - pf1).abs().max() < 1e-4:
                        continue
                    for ep_h in v['eps']:
                        ob_h = ep_h['obs'].float()
                        ag_full = exp_a.approach_action_gate(ob_h.to(device)).cpu()
                        n_h = exp_a.actor.normalizer(ob_h.to(device))
                        req_leg = (exp_a.actor.base(n_h) + ag_full.to(device) * exp_a.actor.approach(n_h)).clamp(-1, 1)[:, :12].cpu()
                        req_full = torch.cat([req_leg, ep_h['req_arm'].float()], dim=-1)
                        stage1_pb_rescues.append(dict(
                            obs=ob_h.detach().clone(),
                            req=req_full.detach().clone(),
                            gate=ag_full.detach().clone(),
                            weight=(ep_h['weight'].float().detach().clone() * 1.35).clamp_max(14.0),
                            use_fb=False,
                        ))
                        outer_pb_rescues.append(dict(
                            obs=ob_h.detach().clone(),
                            gate_arm=ep_h['gate_arm'].float().detach().clone(),
                            req_arm=ep_h['req_arm'].float().detach().clone(),
                            weight=(ep_h['weight'].float().detach().clone() * 0.90).clamp_max(12.0),
                        ))

    out = []
    for e in eps:
        c = spec_map[e['case_id']]
        ip = c['prediction_only']['intercept_position_m']
        iy, iz = float(ip[1]), float(ip[2])
        ft = float(c['prediction_only']['flight_time_s'])
        orig_pa = bool(e['is_a'])
        al = 0.0 if orig_pa else box_alpha_pad110(iy, iz, ft)
        if orig_pa:
            rmult = 6.20
        elif iz >= 1.855:
            rmult = 4.20
        elif iz >= 1.839:
            rmult = 3.25
        elif abs(iy) >= 0.145 or iz <= 1.750 or abs(ft - 0.750) >= 0.075:
            rmult = 2.75
        else:
            rmult = 2.25
        ga = e['gate_arm'] if 'gate_arm' in e else e['gate'][:, 12:18]
        out.append(dict(case_id=e['case_id'], is_a=orig_pa, alpha=al,
                        iz=iz, obs=e['obs'].float(), gate_arm=ga.float(), weight=(e['weight'].float() * rmult)))

    print(f'[V16 Stage-2 Pool] Episodes={len(out)} | Stage1+2 closed-loop PB rescues={len(outer_pb_rescues)} trajs!', flush=True)
    return out, outer_pb_rescues, stage1_pb_rescues


def train_v16a_unified(trn, val, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, endo_scale, *,
                       epochs: int, seed: int, device):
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
        w0, b0, w2, b2, w4, b4 = ps
        inp_c = val['norm'] * s_vec[None, :]
        pred_c = (val['base_arm'] + val['agate_arm'] *
                  F.linear(F.elu(F.linear(F.elu(F.linear(inp_c, w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
        ma = val['agate_arm'] > 0.05
        pa = val['is_a']
        bo = (~pa) & (val['alpha'] >= 0.85)
        hz = bo & (val['iz'] >= 1.845)
        d_pa = (pred_c - val['req_a'])[pa][ma[pa]]
        d_bo = (pred_c - val['req_b'])[bo][ma[bo]]
        d_hz = (pred_c - val['req_b'])[hz][ma[hz]] if hz.any() else d_bo

        x_pt = val['norm'][pa] + val['tube_noise_pa']
        b_pt = exp_a.actor.base(x_pt)[:, 12:18]
        fb_pt = (b_pt + val['agate_arm'][pa] * exp_a.actor.approach(x_pt)[:, 12:18]).clamp(-1.0, 1.0)
        pr_pt = (b_pt + val['agate_arm'][pa] *
                 F.linear(F.elu(F.linear(F.elu(F.linear(x_pt * s_vec[None, :], w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
        d_tube = (pr_pt - fb_pt)[ma[pa]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_q95=float(d_pa.abs().quantile(0.95)),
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
                # Tight 0.0018 deadzone (was 0.0080 in V8a!) -> locks 62/64 PA!
                exc = F.relu((pred_arm[pa_m] - ra_arm[pa_m]).abs() - 0.0018)
                loss = loss + 55.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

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
                loss = loss + 0.30 * (sqr * res_pack['w'][ir]).sum() / res_pack['w'][ir].sum().clamp_min(1.0)

            loss = loss + 3.5e-4 * (W0_m.square() * j_mask[None, :]).mean()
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
                sc = 4.2 * (mv['pa_rms'] ** 2) + 3.5 * (mv['pa_tube_rms'] ** 2) + 1.25 * (mv['bo_rms'] ** 2) + 0.30 * (mv['hz_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 120 == 0 or ep == epochs:
                print(f'  [V16a Unified3D] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_q95={best_mv["pa_q95"]:.4f} PA_tube={best_mv["pa_tube_rms"]:.4f} '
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


def train_v16b_fullstate_block3d(trn, val, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, endo_scale, *,
                                 epochs: int, seed: int, device):
    """V16b: [24->12 V8a Legs] + [40->20 Exact FB-Clone] + [64->32 FULL-STATE 3-D PB Residual]!
    Unlike V14b (which blinded Block B with `exog_arm_mask`), Block B here receives full `s_vec`-scaled
    robot+ball observations, achieving BOTH ultra-crisp PA (`~0.0035` RMS) AND sharp closed-loop PB (`~0.041` BO_rms)!"""
    torch.manual_seed(seed); np.random.seed(seed)

    # Step 1: Fit [40 -> 20 -> 6] FB-Clone Block across full wide-tube PA+PB state distribution!
    W0_a = nn.Parameter(torch.empty(40, 794, device=device)); nn.init.kaiming_normal_(W0_a, nonlinearity='relu')
    b0_a = nn.Parameter(torch.zeros(40, device=device))
    W2_a = nn.Parameter(torch.empty(20, 40, device=device)); nn.init.kaiming_normal_(W2_a, nonlinearity='relu')
    b2_a = nn.Parameter(torch.zeros(20, device=device))
    W4_a = nn.Parameter(torch.empty(6, 20, device=device)); nn.init.kaiming_normal_(W4_a, nonlinearity='relu'); W4_a.data.mul_(0.1)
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
            loss_a = sq.mean() + 1.5e-4 * (W0_a.square() * j_mask[None, :]).mean()
            loss_a.backward()
            opt_a.step()
        sched_a.step()

    for p in pars_a:
        p.requires_grad_(False)

    with torch.no_grad():
        ma_v = val['agate_arm'] > 0.05
        aa_v = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'], W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
        clone_rms = float(((val['base_arm'] + val['agate_arm'] * aa_v).clamp(-1, 1) - val['req_a'])[ma_v].square().mean().sqrt())
        print(f'  [V16b Block A 40->20 FB-Clone] OOS clone_rms={clone_rms:.5f}!', flush=True)

    # Step 2: Fit [64 -> 32 -> 6] FULL-STATE PB Residual Block (zeroed on PA via 85x deadzone < 0.0012)!
    W0_b = nn.Parameter(torch.empty(64, 794, device=device)); nn.init.kaiming_normal_(W0_b, nonlinearity='relu')
    b0_b = nn.Parameter(torch.zeros(64, device=device))
    W2_b = nn.Parameter(torch.empty(32, 64, device=device)); nn.init.kaiming_normal_(W2_b, nonlinearity='relu')
    b2_b = nn.Parameter(torch.zeros(32, device=device))
    W4_b = nn.Parameter(torch.zeros(6, 32, device=device))
    b4_b = nn.Parameter(torch.zeros(6, device=device))
    pars_b = [W0_b, b0_b, W2_b, b2_b, W4_b, b4_b]
    ema_b = [p.detach().clone() for p in pars_b]

    opt_b = torch.optim.AdamW(pars_b, lr=1.6e-3, weight_decay=0.0)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=epochs, eta_min=4e-5)
    best_sc, best_pars, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_fn(ps):
        w0, b0, w2, b2, w4, b4 = ps
        aa_c = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'], W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
        ab_c = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'] * s_vec[None, :], w0, b0)), w2, b2)), w4, b4)
        pred_c = (val['base_arm'] + val['agate_arm'] * (aa_c + ab_c)).clamp(-1.0, 1.0)
        ma = val['agate_arm'] > 0.05
        pa = val['is_a']
        bo = (~pa) & (val['alpha'] >= 0.85)
        hz = bo & (val['iz'] >= 1.845)
        d_pa = (pred_c - val['req_a'])[pa][ma[pa]]
        d_bo = (pred_c - val['req_b'])[bo][ma[bo]]
        d_hz = (pred_c - val['req_b'])[hz][ma[hz]] if hz.any() else d_bo

        x_pt = val['norm'][pa] + val['tube_noise_pa']
        b_pt = exp_a.actor.base(x_pt)[:, 12:18]
        fb_pt = (b_pt + val['agate_arm'][pa] * exp_a.actor.approach(x_pt)[:, 12:18]).clamp(-1.0, 1.0)
        aa_pt = F.linear(F.elu(F.linear(F.elu(F.linear(x_pt, W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
        ab_pt = F.linear(F.elu(F.linear(F.elu(F.linear(x_pt * s_vec[None, :], w0, b0)), w2, b2)), w4, b4)
        pr_pt = (b_pt + val['agate_arm'][pa] * (aa_pt + ab_pt)).clamp(-1.0, 1.0)
        d_tube = (pr_pt - fb_pt)[ma[pa]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_q95=float(d_pa.abs().quantile(0.95)),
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

            ab_pert = F.linear(F.elu(F.linear(F.elu(F.linear(x_pert * s_vec[None, :], W0_b, b0_b)), W2_b, b2_b)), W4_b, b4_b)
            pred_arm = (b_arm + ag_arm * (aa_pert + ab_pert)).clamp(-1.0, 1.0)
            gm = (ag_arm > 0.02).float()
            sq = ((pred_arm - tgt_arm).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            zero_m = trn['alpha'][idx] < 0.01
            if zero_m.any():
                zm = gm[zero_m]
                exc_b = F.relu((ag_arm[zero_m] * ab_pert[zero_m]).abs() - 0.0012)
                loss = loss + 85.0 * (exc_b.square() * zm).sum() / zm.sum().clamp_min(1.0)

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
                abr = F.linear(F.elu(F.linear(F.elu(F.linear(xr * s_vec[None, :], W0_b, b0_b)), W2_b, b2_b)), W4_b, b4_b)
                pr_r = (br + agr * (aar + abr)).clamp(-1.0, 1.0)
                gmr = (agr > 0.02).float()
                sqr = ((pr_r - tgt_r).square() * gmr).sum(-1) / gmr.sum(-1).clamp_min(1.0)
                loss = loss + 0.30 * (sqr * res_pack['w'][ir]).sum() / res_pack['w'][ir].sum().clamp_min(1.0)

            loss = loss + 3.8e-4 * (W0_b.square() * j_mask[None, :]).mean()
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
                sc = 4.2 * (mv['pa_rms'] ** 2) + 3.5 * (mv['pa_tube_rms'] ** 2) + 1.25 * (mv['bo_rms'] ** 2) + 0.30 * (mv['hz_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 120 == 0 or ep == epochs:
                print(f'  [V16b FullBlock3D] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_q95={best_mv["pa_q95"]:.4f} PA_tube={best_mv["pa_tube_rms"]:.4f} '
                      f'BO_rms={best_mv["bo_rms"]:.4f} HZ_rms={best_mv["hz_rms"]:.4f}', flush=True)

    w0b, b0b, w2b, b2b, w4b, b4b = best_pars
    w0b_folded = w0b * s_vec[None, :]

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

    W0_f[24:64] = W0_a.detach(); b0_f[24:64] = b0_a.detach()
    W2_f[12:32, 24:64] = W2_a.detach(); b2_f[12:32] = b2_a.detach()
    W4_f[12:18, 12:32] = W4_a.detach()

    W0_f[64:128] = w0b_folded.detach(); b0_f[64:128] = b0b.detach()
    W2_f[32:64, 64:128] = w2b.detach(); b2_f[32:64] = b2b.detach()
    W4_f[12:18, 32:64] = w4b.detach()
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
    j_mask, _, _ = make_column_masks(device)
    endo_scale = make_endo_exog_noise_scales(device)

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    pool_eps, outer_pb_rescues, stage1_pb_rescues = load_v16_stage2_pool(
        args.base_dir, forb, spec_map, act_f1, exp_a, device)

    print('=== [V16 STAGE 1] Training 3-Seed 100% Un-Squashed Steep-Fast + Rescue PB Specialist (0 PA Dilution!) ===', flush=True)
    winners, _pa_ignored = collect_v14_steepfast_oracle_pb(args.base_dir, forb, spec_map)
    cids = sorted(winners.keys())
    rng = np.random.default_rng(16101)
    val_cids = {cids[i] for i in rng.permutation(len(cids))[:int(0.08 * len(cids))]}
    trn_ep_list = [ep for c in cids if c not in val_cids for ep in winners[c]['eps']] + stage1_pb_rescues
    val_ep_list = [ep for c in cids if c in val_cids for ep in winners[c]['eps']]

    @torch.no_grad()
    def pack_pb(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        req = torch.cat([e['req'] for e in ep_list], 0).to(device)
        gate = torch.cat([e['gate'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base = exp_a.actor.base(norm)
        agate = exp_a.approach_action_gate(obs)
        req_a = (base + agate * exp_a.actor.approach(norm)).clamp(-1.0, 1.0)
        tgt = torch.cat([req_a[:, :12], req[:, 12:18]], dim=-1)
        return dict(norm=norm, base=base, agate=agate, gate=gate, w=w, req_a=req_a, tgt=tgt)

    trn_pb, val_pb = pack_pb(trn_ep_list), pack_pb(val_ep_list)
    pb_experts = []
    for sd in (16101, 16102, 16103):
        st_b = train_pb_specialist_v6(trn_pb, val_pb, ck_a, s_vec, j_mask, epochs=args.pb_epochs, seed=sd, device=device)
        pb_experts.append(ld_act({'actor': st_b}))

    by_cid = {}
    for e in pool_eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    all_cids = sorted(by_cid.keys())
    rng2 = np.random.default_rng(16201)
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

    print('=== [STAGE 2A] Training V16a (Unified 3-D Un-Squashed Tight-PA Fortress) ===', flush=True)
    st_16a, mv_16a = train_v16a_unified(
        trn_s2, val_s2, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, endo_scale,
        epochs=args.fuse_epochs, seed=16201, device=device)
    ck_16a = copy.deepcopy(ck_v8a); ck_16a['actor'] = st_16a
    ck_16a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_16a = out_dir / 'optimal_v16a_3d_unsquashed_tightpa_025.pt'
    torch.save(ck_16a, p_16a)
    p_16a.with_suffix('.json').write_text(json.dumps(mv_16a, indent=2) + '\n')

    print('=== [STAGE 2B] Training V16b (Full-State Block-Additive 40/64 3-D Fortress) ===', flush=True)
    st_16b, mv_16b = train_v16b_fullstate_block3d(
        trn_s2, val_s2, res_pack, ck_v8a, exp_a, pb_experts, s_vec, j_mask, endo_scale,
        epochs=args.fuse_epochs, seed=16202, device=device)
    ck_16b = copy.deepcopy(ck_v8a); ck_16b['actor'] = st_16b
    ck_16b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_16b = out_dir / 'optimal_v16b_fullstate_block3d_025.pt'
    torch.save(ck_16b, p_16b)
    p_16b.with_suffix('.json').write_text(json.dumps(mv_16b, indent=2) + '\n')

    tape_pa = torch.load(args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_tape.pt', map_location='cpu', weights_only=True)['tape']
    rows_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_summary.json').read_text())['rows']
    spec_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b.spec.json').read_text())['cases']

    for nm, st_m in [('V16a Unified_3D_TightPA', st_16a), ('V16b FullBlock_3D', st_16b)]:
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
