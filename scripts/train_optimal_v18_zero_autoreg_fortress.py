#!/usr/bin/env python3
"""Optimal V18: Zero-Autoregressive-Lag (`[776:794]` `last_action` Bug Fix) 3-D Live-Tube Fortress.

Root-cause bug uncovered via W0 column-norm & observation_contract.py layout audit:
  - In `observation_contract.py` L95:
      `obs = cat((history[0:759], command[759:770], phase[770:775], elapsed[775:776], last_action[776:794]))`
    Indices `[b+54:b+61]` inside each 69-D frame are `tool_ang_vel (3) + foot_contact (4)`, NOT `last_action`!
  - Every script from V6 through V17 accidentally set `j_mask[b+54:b+61] = 1.5` and `endo_scale[b+54:b+61] = 0.11`,
    leaving the ACTUAL 18-D `env.last_action` (`obs[:, 776:794]`) with `j_mask == 0.0` and `endo_scale == 0.0`!
  - Consequently, `W0[:, 788:794]` (`last_action` arm columns) exploded `7.0x` higher than `final_best`
    (`5.97-6.13` vs `0.85`!), learning an offline autoregressive shortcut (`a_t ≈ f(a_{t-1})` from probe tapes)
    that caused severe 60-100ms phase lag at closed-loop approach onset (`frm=15, loob=7`) and `OffNom_PA_rms=0.025`!

Exact V18 Fixes:
  1. Stage-1 PB Specialist (`train_pb_specialist_v18`): Sets `s_vec_pb[776:794] = 0.0` (100% zero `last_action`
     shortcut!) so PB specialists compute crisp, zero-lag swings purely from ball + physical joint/tool state!
  2. Stage-2 Live-Tube Fusion: Fixes `endo_scale[776:794] = 0.160` and `j_mask[776:794] = 6.0`, so live
     endogenous-tube teacher querying matches `FB`'s exact `last_action` sensitivity (`0.85` norm) and kills
     off-nominal PA/PB drift completely!
  3. Produces TWO clean candidates (both keeping `V8a`'s bit-exact `[0:24->0:12]` Leg Block -> `rnet == 0`):
       - `optimal_v18a_zero_autoreg_v8box_025.pt`:     Controlled V8a upgrade (`collect_centered_oracle_pb` + 3-D Box + Tight `0.002` PA + `[776:794]` fix).
       - `optimal_v18b_zero_autoreg_steepfast_025.pt`: Steep-Fast High-Z Oracle-PB + `round3_harvest.pt` Rescues + 3-D Box + Tight `0.002` PA + `[776:794]` fix.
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
from train_optimal_v6_fortress import collect_centered_oracle_pb
from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident, box_alpha_pad110
from train_optimal_v14_steepfast_2dfortress import collect_v14_steepfast_oracle_pb
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def make_true_masks_and_endo_scales(device):
    """Exact observation_contract.py layout:
      - frame [0..10] * 69: root_vel/ang/grav[0:9], q[9:27], qd[27:45], tool[45:57], feet[57:61], ball[61:68], valid[68]
      - command[759:770], phase[770:775], elapsed[775], env.last_action[776:794]!"""
    j_mask = torch.zeros((794,), dtype=torch.float32, device=device)
    endo_scale = torch.zeros((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        j_mask[b + 9:b + 45] = 1.0          # joint pos + joint vel
        j_mask[b + 45:b + 57] = 0.5         # tool pos/normal/lin_vel/ang_vel
        endo_scale[b + 0:b + 9] = 0.015     # gentle root vel/ang/grav tube
        endo_scale[b + 9:b + 45] = 0.085    # wide joint pos + vel tube
        endo_scale[b + 45:b + 57] = 0.075   # wide tool pos/rot/vel/angvel tube
        endo_scale[b + 57:b + 61] = 0.050   # foot contact
        endo_scale[b + 61:b + 67] = 0.002   # crisp ball pos/vel!
    endo_scale[759:773] = 0.035
    endo_scale[775] = 0.001                 # crisp elapsed!
    # ACTUAL 18-D env.last_action [776:794] — previously missed (`0.0`) in V6..V17!
    j_mask[776:788] = 3.0                   # leg last_action contraction
    j_mask[788:794] = 6.5                   # strong arm last_action contraction (kills autoregressive lag!)
    endo_scale[776:794] = 0.160             # wide last_action perturbation tube (kills PA/PB last_action shortcut!)
    return j_mask, endo_scale


def train_pb_specialist_zero_autoreg(trn, val, ck_a, s_vec_pb, j_mask, *, epochs: int, seed: int, device):
    """Stage-1 PB Specialist with `s_vec_pb[776:794] == 0.0` so probe `last_action` CANNOT leak into PB swings!"""
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    def make_actor():
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck_a['actor'], strict=True); a.configure_approach_gate(0.25); a.eval()
        return a

    torch.manual_seed(seed); np.random.seed(seed)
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
    jw = torch.tensor([6.5] * 12 + [3.8] * 6, dtype=torch.float32, device=device)[None, :]

    N = len(trn['norm'])
    mod = student.actor
    best_sc, best_st, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_pb(cand):
        inp = val['norm'] * s_vec_pb[None, :]
        pred = (val['base'] + val['agate'] * cand.actor.approach(inp) * cand.actor.approach_scale).clamp(-1.0, 1.0)
        ma = val['gate'][:, 12:18] > 0.05
        da = (pred - val['tgt'])[:, 12:18][ma]
        return dict(arm_rms=float(da.square().mean().sqrt()), arm_q95=float(da.abs().quantile(0.95)))

    for ep in range(1, epochs + 1):
        student.train()
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1024):
            idx = pidx[s:s + 1024]
            opt.zero_grad(set_to_none=True)
            inp = (trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * 0.012 * noise_col_mult[None, :]) * s_vec_pb[None, :]
            pred = (trn['base'][idx] + trn['agate'][idx] * mod.approach(inp) * mod.approach_scale).clamp(-1.0, 1.0)
            gm = (trn['gate'][idx] > 0.02).float()
            mw = gm * jw
            sq = ((pred - trn['tgt'][idx]).square() * mw).sum(-1) / mw.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            reg_j = 3.5e-4 * (pmap['actor.approach.0.weight'].square() * j_mask[None, :]).mean()
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0) + reg_j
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
                if mv['arm_rms'] < best_sc:
                    best_sc, best_mv = mv['arm_rms'], dict(ep=ep, tag=tag, **mv)
                    best_st = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}

    best_st['actor.approach.0.weight'] = (
        best_st['actor.approach.0.weight'].float() * s_vec_pb.cpu()[None, :]
    ).to(best_st['actor.approach.0.weight'].dtype)
    assert float(best_st['actor.approach.0.weight'][:, 776:794].abs().max()) == 0.0
    print(f'  [V18 ZeroAutoreg PB-Spec seed={seed}] best@{best_mv["ep"]}({best_mv["tag"]}) '
          f'arm_rms={best_mv["arm_rms"]:.4f} q95={best_mv["arm_q95"]:.4f} (W0[:,776:794]==0.0 EXACT!)', flush=True)
    return best_st


def train_v18_unified_student(trn, val, res_pack, ck_v8a, exp_a, pb_experts, s_vec_s2, j_mask, endo_scale, *,
                              label: str, epochs: int, seed: int, device):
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
        pred_c = (val['base_arm'] + val['agate_arm'] *
                  F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'] * s_vec_s2[None, :], w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
        ma = val['agate_arm'] > 0.05
        pa = val['is_a']
        bo = (~pa) & (val['alpha'] >= 0.85)
        d_pa = (pred_c - val['req_a'])[pa][ma[pa]]
        d_bo = (pred_c - val['req_b'])[bo][ma[bo]]

        x_pt = val['norm'][pa] + val['tube_noise_pa']
        b_pt = exp_a.actor.base(x_pt)[:, 12:18]
        fb_pt = (b_pt + val['agate_arm'][pa] * exp_a.actor.approach(x_pt)[:, 12:18]).clamp(-1.0, 1.0)
        pr_pt = (b_pt + val['agate_arm'][pa] *
                 F.linear(F.elu(F.linear(F.elu(F.linear(x_pt * s_vec_s2[None, :], w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
        d_tube = (pr_pt - fb_pt)[ma[pa]]
        la_norm = float((w0 * s_vec_s2[None, :])[:, 788:794].norm())
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_q95=float(d_pa.abs().quantile(0.95)),
            pa_tube_rms=float(d_tube.square().mean().sqrt()),
            bo_rms=float(d_bo.square().mean().sqrt()),
            last_arm_norm=la_norm,
        )

    for ep in range(1, epochs + 1):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1536):
            idx = pidx[s:s + 1536]
            opt_m.zero_grad(set_to_none=True)
            use_tube = (torch.rand((len(idx), 1), device=device) < 0.68).float()
            x_pert = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * (use_tube * endo_scale[None, :] + (1.0 - use_tube) * 0.002)

            with torch.no_grad():
                b_arm = exp_a.actor.base(x_pert)[:, 12:18]
                ag_arm = trn['agate_arm'][idx]
                ra_arm = (b_arm + ag_arm * exp_a.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0)
                rb_arm = sum((b_arm + ag_arm * eb.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
                al = trn['alpha'][idx, None]
                tgt_arm = (1.0 - al) * ra_arm + al * rb_arm

            app_m = F.linear(F.elu(F.linear(F.elu(F.linear(x_pert * s_vec_s2[None, :], W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
            pred_arm = (b_arm + ag_arm * app_m).clamp(-1.0, 1.0)
            gm = (ag_arm > 0.02).float()
            sq = ((pred_arm - tgt_arm).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            pa_m = trn['is_a'][idx]
            if pa_m.any():
                pm = gm[pa_m]
                exc = F.relu((pred_arm[pa_m] - ra_arm[pa_m]).abs() - 0.0020)
                loss = loss + 50.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            if res_pack is not None:
                NR = len(res_pack['norm'])
                ir = torch.randint(0, NR, (min(256, NR),), device=device)
                ut_r = (torch.rand((len(ir), 1), device=device) < 0.60).float()
                xr = res_pack['norm'][ir] + torch.randn_like(res_pack['norm'][ir]) * (ut_r * 0.70 * endo_scale[None, :] + 0.002)
                with torch.no_grad():
                    br = exp_a.actor.base(xr)[:, 12:18]
                    agr = res_pack['agate_arm'][ir]
                    pb_p = sum((br + agr * eb.actor.approach(xr)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
                    tgt_r = (res_pack['tgt_arm'][ir] + (pb_p - res_pack['pb_clean'][ir])).clamp(-1.0, 1.0)
                appr = F.linear(F.elu(F.linear(F.elu(F.linear(xr * s_vec_s2[None, :], W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
                pr_r = (br + agr * appr).clamp(-1.0, 1.0)
                gmr = (agr > 0.02).float()
                sqr = ((pr_r - tgt_r).square() * gmr).sum(-1) / gmr.sum(-1).clamp_min(1.0)
                loss = loss + 0.28 * (sqr * res_pack['w'][ir]).sum() / res_pack['w'][ir].sum().clamp_min(1.0)

            loss = loss + 4.0e-4 * ((W0_m * s_vec_s2[None, :]).square() * j_mask[None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 2.0)
            opt_m.step()
            with torch.no_grad():
                for e_p, p in zip(ema_m, pars):
                    e_p.mul_(0.994).add_(p.data, alpha=0.006)
        sched_m.step()

        if ep % 15 == 0 or ep == epochs:
            for tag, ps in ([('ema', ema_m)] if ep >= 90 else [('raw', pars), ('ema', ema_m)]):
                mv = eval_fn(ps)
                sc = 3.8 * (mv['pa_rms'] ** 2) + 3.2 * (mv['pa_tube_rms'] ** 2) + 1.25 * (mv['bo_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 150 == 0 or ep == epochs:
                print(f'  [{label}] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_tube={best_mv["pa_tube_rms"]:.4f} '
                      f'BO_rms={best_mv["bo_rms"]:.4f} ||W0_last_arm||={best_mv["last_arm_norm"]:.2f}!', flush=True)

    w0m, b0m, w2m, b2m, w4m, b4m = best_pars
    st = {k: v.detach().cpu().clone() for k, v in ck_v8a['actor'].items()}
    dt = st['actor.approach.0.weight'].dtype
    st['actor.approach.0.weight'][24:] = (w0m * s_vec_s2[None, :]).detach().cpu().to(dt)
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
    j_mask, endo_scale = make_true_masks_and_endo_scales(device)

    s_vec_s2 = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec_s2[b + 61], s_vec_s2[b + 62], s_vec_s2[b + 63] = 16.0, 14.0, 10.0
        s_vec_s2[b + 64:b + 67] = 6.0
    s_vec_s2[775] = 12.0
    s_vec_s2[776:794] = 0.35   # Damp raw last_action scale + strong j_mask=6.5!

    # Stage-1 PB Specialist strictly masks out `last_action` (`0.0`) so probe offsets NEVER create phase lag!
    s_vec_pb = s_vec_s2.clone()
    s_vec_pb[776:794] = 0.0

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

    # === BRANCH A: Controlled Zero-Autoreg V8a Upgrade (`V18a`) ===
    print('=== [V18A STAGE 1] Zero-Autoreg Centered-XY PB Specialist (V8a Winner Pool, W0[:,776:794]==0!) ===', flush=True)
    win_v8, pa_anc_v8 = collect_centered_oracle_pb(args.base_dir, forb, spec_map)
    cids_8 = sorted(win_v8.keys())
    rng8 = np.random.default_rng(18101)
    val_c8 = {cids_8[i] for i in rng8.permutation(len(cids_8))[:int(0.08 * len(cids_8))]}
    trn_pb8 = pack_pb([ep for c in cids_8 if c not in val_c8 for ep in win_v8[c]['eps']] + pa_anc_v8)
    val_pb8 = pack_pb([ep for c in cids_8 if c in val_c8 for ep in win_v8[c]['eps']])
    pb_exp_a = [ld_act({'actor': train_pb_specialist_zero_autoreg(trn_pb8, val_pb8, ck_a, s_vec_pb, j_mask, epochs=args.pb_epochs, seed=sd, device=device)})
                for sd in (18101, 18102, 18103)]

    # === BRANCH B: Zero-Autoreg Steep-Fast High-Z PB Specialist (`V18b`) ===
    print('=== [V18B STAGE 1] Zero-Autoreg Steep-Fast High-Z PB Specialist (W0[:,776:794]==0!) ===', flush=True)
    win_14, pa_anc_14 = collect_v14_steepfast_oracle_pb(args.base_dir, forb, spec_map)
    cids_14 = sorted(win_14.keys())
    rng14 = np.random.default_rng(18201)
    val_c14 = {cids_14[i] for i in rng14.permutation(len(cids_14))[:int(0.08 * len(cids_14))]}
    trn_pb14 = pack_pb([ep for c in cids_14 if c not in val_c14 for ep in win_14[c]['eps']] + pa_anc_14)
    val_pb14 = pack_pb([ep for c in cids_14 if c in val_c14 for ep in win_14[c]['eps']])
    pb_exp_b = [ld_act({'actor': train_pb_specialist_zero_autoreg(trn_pb14, val_pb14, ck_a, s_vec_pb, j_mask, epochs=args.pb_epochs, seed=sd, device=device)})
                for sd in (18201, 18202, 18203)]

    # Build shared wide-tube Stage-2 pool + round3_harvest rescues
    from train_optimal_v16_3d_unsquashed_fortress import load_v16_stage2_pool
    pool_eps, outer_pb_rescues, _ = load_v16_stage2_pool(args.base_dir, forb, spec_map, act_f1, exp_a, device)
    by_cid = {}
    for e in pool_eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    all_cids = sorted(by_cid.keys())
    rng2 = np.random.default_rng(18301)
    val_set = {all_cids[i] for i in rng2.permutation(len(all_cids))[:int(0.08 * len(all_cids))]}

    @torch.no_grad()
    def pack_s2(ep_list, pb_exps):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in ep_list], 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base_arm = exp_a.actor.base(norm)[:, 12:18]
        agate_arm = exp_a.approach_action_gate(obs)[:, 12:18]
        req_a = (base_arm + agate_arm * exp_a.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0)
        req_b = sum((base_arm + agate_arm * eb.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_exps) / len(pb_exps)
        torch.manual_seed(999)
        tube_noise_pa = torch.randn((int(is_a.sum()), 794), device=device) * endo_scale[None, :]
        return dict(norm=norm, base_arm=base_arm, agate_arm=agate_arm, w=w, alpha=alpha,
                    is_a=is_a, req_a=req_a, req_b=req_b, tube_noise_pa=tube_noise_pa)

    @torch.no_grad()
    def pack_res(res_list, pb_exps):
        if not res_list:
            return None
        obs = torch.cat([e['obs'] for e in res_list], 0).to(device)
        tgt_arm = torch.cat([e['req_arm'] for e in res_list], 0).to(device)
        w = torch.cat([e['weight'] for e in res_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs)
        base_arm = exp_a.actor.base(norm)[:, 12:18]
        agate_arm = exp_a.approach_action_gate(obs)[:, 12:18]
        pb_clean = sum((base_arm + agate_arm * eb.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0) for eb in pb_exps) / len(pb_exps)
        return dict(norm=norm, agate_arm=agate_arm, tgt_arm=tgt_arm, pb_clean=pb_clean, w=w)

    trn_ep_s2 = [e for c, es in by_cid.items() if c not in val_set for e in es]
    val_ep_s2 = [e for c, es in by_cid.items() if c in val_set for e in es]

    print('=== [STAGE 2A] Training V18a (Zero-Autoreg Controlled V8-Box Fortress) ===', flush=True)
    st_18a, mv_18a = train_v18_unified_student(
        pack_s2(trn_ep_s2, pb_exp_a), pack_s2(val_ep_s2, pb_exp_a), None,
        ck_v8a, exp_a, pb_exp_a, s_vec_s2, j_mask, endo_scale,
        label='V18a ZeroAutoreg_V8Box', epochs=args.fuse_epochs, seed=18301, device=device)
    ck_18a = copy.deepcopy(ck_v8a); ck_18a['actor'] = st_18a
    ck_18a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_18a = out_dir / 'optimal_v18a_zero_autoreg_v8box_025.pt'
    torch.save(ck_18a, p_18a)
    p_18a.with_suffix('.json').write_text(json.dumps(mv_18a, indent=2) + '\n')

    print('=== [STAGE 2B] Training V18b (Zero-Autoreg Steep-Fast + Rescues 3-D Fortress) ===', flush=True)
    st_18b, mv_18b = train_v18_unified_student(
        pack_s2(trn_ep_s2, pb_exp_b), pack_s2(val_ep_s2, pb_exp_b), pack_res(outer_pb_rescues, pb_exp_b),
        ck_v8a, exp_a, pb_exp_b, s_vec_s2, j_mask, endo_scale,
        label='V18b ZeroAutoreg_SteepFast', epochs=args.fuse_epochs, seed=18302, device=device)
    ck_18b = copy.deepcopy(ck_v8a); ck_18b['actor'] = st_18b
    ck_18b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_18b = out_dir / 'optimal_v18b_zero_autoreg_steepfast_025.pt'
    torch.save(ck_18b, p_18b)
    p_18b.with_suffix('.json').write_text(json.dumps(mv_18b, indent=2) + '\n')

    print('=== [STAGE 2C] Training V18c (Zero-Autoreg Consensus: FB PA + V18a/V18b/V17c PB) ===', flush=True)
    pb_exp_c = [ld_act({'actor': st_18a}), ld_act({'actor': st_18b})]
    v17c_path = out_dir / 'optimal_v17_consensus3d_025.pt'
    if v17c_path.exists():
        pb_exp_c.append(ld_act(torch.load(v17c_path, map_location='cpu', weights_only=False)))
    st_18c, mv_18c = train_v18_unified_student(
        pack_s2(trn_ep_s2, pb_exp_c), pack_s2(val_ep_s2, pb_exp_c), None,
        ck_v8a, exp_a, pb_exp_c, s_vec_s2, j_mask, endo_scale,
        label='V18c ZeroAutoreg_Consensus', epochs=args.fuse_epochs, seed=18303, device=device)
    ck_18c = copy.deepcopy(ck_v8a); ck_18c['actor'] = st_18c
    ck_18c['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_18c = out_dir / 'optimal_v18c_zero_autoreg_consensus_025.pt'
    torch.save(ck_18c, p_18c)
    p_18c.with_suffix('.json').write_text(json.dumps(mv_18c, indent=2) + '\n')

    tape_pa = torch.load(args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_tape.pt', map_location='cpu', weights_only=True)['tape']
    rows_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_summary.json').read_text())['rows']
    spec_pa = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b.spec.json').read_text())['cases']

    for nm, st_m in [('V18a ZeroAutoreg_V8Box', st_18a), ('V18b ZeroAutoreg_SteepFast', st_18b), ('V18c ZeroAutoreg_Consensus', st_18c)]:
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
        print(f'[AUDIT {nm:26s}] OffNom_PA_rms={np.mean(ep_rms):.4f} (q90={np.quantile(ep_rms, 0.9):.4f}) [was 0.0246 (q90=0.0662) before [776:794] fix!]', flush=True)


if __name__ == '__main__':
    main()
