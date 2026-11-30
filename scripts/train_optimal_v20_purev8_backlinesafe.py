#!/usr/bin/env python3
"""Optimal V20: Pure V8a Dynamics (`100/128` Proven!) + BacklineSafe Full-Coverage Pool + Crisp Near-Shell Un-Squashing.

Synthesizes our two proven empirical wins without breaking V8a's `s_vec=1.0` velocity continuity:
  - `V20a` (`optimal_v20a_purev8_backlinesafe_pad10_025.pt`):
      100% identical to `V8a` (`pad=10mm` 3-D box), upgrading ONLY:
        (i) `collect_fullcov_backlinesafe_oracle_pb` (`+3` serves verified in V19 Round 0!) + parent-paired
            on-policy PB rescues from `v9` & `v19`, and
        (ii) tightening PA Huber deadzone `0.0080 -> 0.0022` to eliminate V8a's 3 PA `loob` floaters!
  - `V20b` (`optimal_v20b_purev8_crisp055_025.pt`):
      Same upgraded Stage-1 PB, paired with a Crisp `5.5mm`-Pad 3-D Box (`|iy|<=0.1055, iz in [1.754, 1.8405],
      |ft-0.750|<=0.064`, shell `0.014m`) -> keeps 100% of PA at `alpha==0` (`FB`) while un-squashing the
      `18..28mm` Near-Shell PB annulus where V8a had `0.086` damping error vs H8d!
  - `V20c` (`optimal_v20c_crisp055_h8d_blend_025.pt`):
      Crisp `5.5mm`-Pad 3-D Box blending `0.75 * V20_PB_Experts + 0.25 * H8d` (`H8d` = `96/128` `val256_strict`
      PB record holder!) on PB + `100% FB` (`0.0020` Huber) on PA!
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

from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map
from train_optimal_v6_fortress import make_column_masks, train_pb_specialist_v6
from train_optimal_v8_tubefortress_025 import make_endo_exog_noise_scales, load_wide_tube_stage2_pool
from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident, box_alpha_pad110
from train_optimal_v19_backlinesafe_zero_autoreg import collect_fullcov_backlinesafe_oracle_pb
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def box_alpha_crisp055(iy: float, iz: float, ft: float) -> float:
    """Crisp 5.5mm-pad 3-D PA box: 100% `alpha=0` across ALL Panel A (`|iy|<=0.100, iz in [1.76,1.84], ft in [0.69,0.81]`)
    plus a 5.5mm safety margin, reaching full un-squashed `alpha=1.0` by `|iy|=0.1195m, iz=1.854m` (vs `0.128m` in V8a)!"""
    uy = max(0.0, abs(iy) - 0.1055) / 0.0140
    uz_hi = max(0.0, iz - 1.8405) / 0.0130
    uz_lo = max(0.0, 1.7545 - iz) / 0.0130
    ut = max(0.0, abs(ft - 0.750) - 0.0645) / 0.0145
    u = min(1.0, max(uy, uz_hi, uz_lo, ut))
    return float(u * u * (3.0 - 2.0 * u))


def train_v20_arm_on_v8legs(trn, val, ck_v8a, exp_a, pb_experts, pb_weights, s_vec, j_mask, endo_scale, *,
                            label: str, pa_deadzone: float, epochs: int, seed: int, device):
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
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=epochs, eta_min=5e-5)

    N = len(trn['norm'])
    best_sc, best_pars, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_arm(ps):
        w0, b0, w2, b2, w4, b4 = ps
        inp_c = val['norm'] * s_vec[None, :]
        pred_c = (val['base'][:, 12:18] + val['agate'][:, 12:18] *
                  F.linear(F.elu(F.linear(F.elu(F.linear(inp_c, w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
        ma = val['agate'][:, 12:18] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        d_pa = (pred_c - val['req_a'][:, 12:18])[pa][ma[pa]]
        d_bo = (pred_c - val['req_b'][:, 12:18])[bo][ma[bo]]

        x_pt = val['norm'][pa] + val['tube_noise_pa']
        b_pt = exp_a.actor.base(x_pt)[:, 12:18]
        fb_pt = (b_pt + val['agate'][pa, 12:18] * exp_a.actor.approach(x_pt)[:, 12:18]).clamp(-1.0, 1.0)
        pr_pt = (b_pt + val['agate'][pa, 12:18] *
                 F.linear(F.elu(F.linear(F.elu(F.linear(x_pt * s_vec[None, :], w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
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
                ag_arm = trn['agate'][idx, 12:18]
                ra_arm = (b_arm + ag_arm * exp_a.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0)
                rb_arm = sum(
                    wt * (b_arm + ag_arm * eb.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0)
                    for wt, eb in zip(pb_weights, pb_experts)
                )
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
                exc = F.relu((pred_arm[pa_m] - ra_arm[pa_m]).abs() - pa_deadzone)
                loss = loss + 48.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            loss = loss + 3.5e-4 * (W0_m.square() * j_mask[None, :]).mean()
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
                sc = 3.4 * (mv['pa_rms'] ** 2) + 2.8 * (mv['pa_tube_rms'] ** 2) + 1.15 * (mv['bo_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_pars = [x.detach().clone() for x in ps]
            if ep % 140 == 0 or ep == epochs:
                print(f'  [{label}] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_tube={best_mv["pa_tube_rms"]:.4f} '
                      f'PA_q95={best_mv["pa_q95"]:.4f} BO_rms={best_mv["bo_rms"]:.4f}', flush=True)

    w0m, b0m, w2m, b2m, w4m, b4m = best_pars
    st = {k: v.detach().cpu().clone() for k, v in ck_v8a['actor'].items()}
    dt = st['actor.approach.0.weight'].dtype
    st['actor.approach.0.weight'][24:] = (w0m * s_vec[None, :]).detach().cpu().to(dt)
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
    p.add_argument('--fuse-epochs', type=int, default=420)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir = args.base_dir / 'P27_push85'
    ck_a = torch.load(args.base_dir / 'P21_goal_opt/final_best.pt', map_location='cpu', weights_only=False)
    ck_v8a = torch.load(out_dir / 'optimal_v8a_tubefortress_025.pt', map_location='cpu', weights_only=False)
    ck_h8d = torch.load(out_dir / 'h8d_pureret_rw55.pt', map_location='cpu', weights_only=False)
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    def ld_act(ck):
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck['actor'], strict=True); a.configure_approach_gate(0.25); a.eval()
        return a

    exp_a = ld_act(ck_a)
    act_h8d = ld_act(ck_h8d)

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
    endo_scale[776:794] = 0.025  # Gentle smoothing, preserving 100% of V8a's Stage-1/2 velocity continuity!

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    winners, pa_anc = collect_fullcov_backlinesafe_oracle_pb(args.base_dir, forb, spec_map)

    from train_optimal_v6_fortress import compute_asymmetric_box_alpha_3d
    extra_parent_pb = []
    extra_s2_nominal = []
    seen_rescue_cids = set()
    for hv_rel in ('resident_dagger_v19/round1_harvest.pt', 'resident_dagger_v9_r1to4/round3_harvest.pt'):
        hp = out_dir / hv_rel
        if not hp.exists():
            continue
        hv = torch.load(hp, map_location='cpu', weights_only=False)['cum_rescues']
        with torch.no_grad():
            for cid, v in hv.items():
                if cid in forb or cid not in spec_map or cid in seen_rescue_cids:
                    continue
                seen_rescue_cids.add(cid)
                c = spec_map[cid]; ip = c['prediction_only']['intercept_position_m']
                iy, iz = float(ip[1]), float(ip[2])
                ft = float(c['prediction_only']['flight_time_s'])
                ep_np = v['eps'][-1]
                ob_h = ep_np['obs'].float()
                ag_full = exp_a.approach_action_gate(ob_h.to(device)).cpu()
                is_a = bool(v['is_a'])
                hard_b = (not is_a) and (iz >= 1.825 or abs(iy) >= 0.13 or ft <= 0.695)
                extra_s2_nominal.append(dict(
                    case_id=cid,
                    is_a=is_a,
                    is_dag=False,
                    alpha=0.0 if is_a else compute_asymmetric_box_alpha_3d(iy, iz, ft),
                    hard_b=hard_b,
                    obs=ob_h.clone(),
                    gate=ag_full.clone(),
                    weight=(ep_np['weight'].float() * (1.10 if is_a else 1.20)).clamp_max(10.0).clone(),
                ))
                if is_a or box_alpha_pad110(iy, iz, ft) < 0.55:
                    continue
                n_h = exp_a.actor.normalizer(ob_h.to(device))
                req_leg = (exp_a.actor.base(n_h) + ag_full.to(device) * exp_a.actor.approach(n_h)).clamp(-1, 1)[:, :12].cpu()
                extra_parent_pb.append(dict(
                    obs=ob_h.clone(),
                    req=torch.cat([req_leg, ep_np['req_arm'].float()], dim=-1).clone(),
                    gate=ag_full.clone(),
                    weight=(ep_np['weight'].float() * 1.25).clamp_max(12.0).clone(),
                    use_fb=False,
                ))
    print(f'[V20] Deduped V8a rescues: Stage-1 PB={len(extra_parent_pb)}, Stage-2 PA+PB nominal trajs={len(extra_s2_nominal)}!', flush=True)

    cids = sorted(winners.keys())
    rng = np.random.default_rng(7101)
    val_cids = {cids[i] for i in rng.permutation(len(cids))[:int(0.10 * len(cids))]}
    trn_ep_list = [ep for c in cids if c not in val_cids for ep in winners[c]['eps']] + pa_anc + extra_parent_pb
    val_ep_list = [ep for c in cids if c in val_cids for ep in winners[c]['eps']]

    @torch.no_grad()
    def pack_pb(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        req = torch.cat([e['req'] for e in ep_list], 0).to(device)
        gate = torch.cat([e['gate'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        use_fb = torch.cat([torch.full((len(e['obs']),), e.get('use_fb', False), dtype=torch.bool) for e in ep_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs); base = exp_a.actor.base(norm); agate = exp_a.approach_action_gate(obs)
        req_a = (base + agate * exp_a.actor.approach(norm)).clamp(-1.0, 1.0)
        tgt = torch.cat([req_a[:, :12], torch.where(use_fb[:, None], req_a[:, 12:18], req[:, 12:18])], dim=-1)
        return dict(norm=norm, base=base, agate=agate, gate=gate, w=w, req_a=req_a, tgt=tgt)

    trn_pb, val_pb = pack_pb(trn_ep_list), pack_pb(val_ep_list)
    pb_experts = [ld_act({'actor': train_pb_specialist_v6(trn_pb, val_pb, ck_a, s_vec, j_mask, epochs=args.pb_epochs, seed=sd, device=device)})
                  for sd in (7101, 7102, 7103)]
    w_eq = [1.0 / 3.0] * 3

    eps_pad10 = load_wide_tube_stage2_pool(args.base_dir, forb, spec_map) + extra_s2_nominal
    eps_crisp, eps_cons = [], []
    for e in eps_pad10:
        c = spec_map[e['case_id']]
        ip = c['prediction_only']['intercept_position_m']
        al_c = 0.0 if e['is_a'] else box_alpha_crisp055(float(ip[1]), float(ip[2]), float(c['prediction_only']['flight_time_s']))
        eps_crisp.append(dict(e, alpha=al_c))
        eps_cons.append(dict(e, alpha=0.0 if e['is_a'] else 1.0))

    by_cid10, by_cid05, by_cid_cons = {}, {}, {}
    for e10, e05, ec in zip(eps_pad10, eps_crisp, eps_cons):
        by_cid10.setdefault(e10['case_id'], []).append(e10)
        by_cid05.setdefault(e05['case_id'], []).append(e05)
        by_cid_cons.setdefault(ec['case_id'], []).append(ec)
    pa_cids = sorted(c for c in by_cid10 if c.startswith('A-'))
    pb_cids = sorted(c for c in by_cid10 if not c.startswith('A-'))
    rng2 = np.random.default_rng(9201)
    val_set = ({pa_cids[i] for i in rng2.permutation(len(pa_cids))[:int(0.10 * len(pa_cids))]}
               | {pb_cids[i] for i in rng2.permutation(len(pb_cids))[:int(0.10 * len(pb_cids))]})

    @torch.no_grad()
    def pack_s2(ep_list, exps, exps_w):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] * (5.6 if e['is_a'] else (2.1 * (1.45 if e['hard_b'] else 1.0))) for e in ep_list], 0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in ep_list], 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        norm = exp_a.actor.normalizer(obs); base = exp_a.actor.base(norm); agate = exp_a.approach_action_gate(obs)
        req_a = (base + agate * exp_a.actor.approach(norm)).clamp(-1.0, 1.0)
        req_b = sum(wt * (base + agate * eb.actor.approach(norm)).clamp(-1.0, 1.0) for wt, eb in zip(exps_w, exps))
        torch.manual_seed(999)
        t_pa = torch.randn((int(is_a.sum()), 794), device=device) * endo_scale[None, :]
        return dict(norm=norm, base=base, agate=agate, w=w, alpha=alpha, is_a=is_a,
                    req_a=req_a, req_b=req_b, tube_noise_pa=t_pa)

    def save_cand(st_c, mv_c, fname):
        ck_c = copy.deepcopy(ck_v8a); ck_c['actor'] = st_c
        ck_c['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        p_c = out_dir / fname
        torch.save(ck_c, p_c)
        p_c.with_suffix('.json').write_text(json.dumps(mv_c, indent=2) + '\n')
        print(f'[SAVED] {p_c}!', flush=True)

    print('=== [V20a] PureV8 + BacklineSafe + Rescues + Pad10 + TightPA ===', flush=True)
    st_20a, mv_20a = train_v20_arm_on_v8legs(
        pack_s2([e for c, es in by_cid10.items() if c not in val_set for e in es], pb_experts, w_eq),
        pack_s2([e for c, es in by_cid10.items() if c in val_set for e in es], pb_experts, w_eq),
        ck_v8a, exp_a, pb_experts, w_eq, s_vec, j_mask, endo_scale,
        label='V20a Pad10', pa_deadzone=0.0022, epochs=args.fuse_epochs, seed=9201, device=device)
    save_cand(st_20a, mv_20a, 'optimal_v20a_purev8_backlinesafe_pad10_025.pt')

    print('=== [V20b] PureV8 + BacklineSafe + Rescues + Crisp055 (Near-Shell Un-Squashed!) ===', flush=True)
    st_20b, mv_20b = train_v20_arm_on_v8legs(
        pack_s2([e for c, es in by_cid05.items() if c not in val_set for e in es], pb_experts, w_eq),
        pack_s2([e for c, es in by_cid05.items() if c in val_set for e in es], pb_experts, w_eq),
        ck_v8a, exp_a, pb_experts, w_eq, s_vec, j_mask, endo_scale,
        label='V20b Crisp055', pa_deadzone=0.0020, epochs=args.fuse_epochs, seed=9202, device=device)
    save_cand(st_20b, mv_20b, 'optimal_v20b_purev8_crisp055_025.pt')

    print('=== [V20c] Crisp055 + 0.75*BacklineSafePB + 0.25*H8d (`96/128` PB Record!) ===', flush=True)
    exps_c = pb_experts + [act_h8d]
    w_c = [0.25, 0.25, 0.25, 0.25]
    st_20c, mv_20c = train_v20_arm_on_v8legs(
        pack_s2([e for c, es in by_cid05.items() if c not in val_set for e in es], exps_c, w_c),
        pack_s2([e for c, es in by_cid05.items() if c in val_set for e in es], exps_c, w_c),
        ck_v8a, exp_a, exps_c, w_c, s_vec, j_mask, endo_scale,
        label='V20c Crisp055_H8dBlend', pa_deadzone=0.0020, epochs=args.fuse_epochs, seed=9203, device=device)
    save_cand(st_20c, mv_20c, 'optimal_v20c_crisp055_h8d_blend_025.pt')

    print('=== [V20d] Zero-Variance Stage-2 Consensus (0.30*V20a + 0.40*V20b + 0.30*V20c on PB, 100% FB on PA) ===', flush=True)
    exps_d = [ld_act({'actor': st_20a}), ld_act({'actor': st_20b}), ld_act({'actor': st_20c})]
    w_d = [0.30, 0.40, 0.30]
    st_20d, mv_20d = train_v20_arm_on_v8legs(
        pack_s2([e for c, es in by_cid_cons.items() if c not in val_set for e in es], exps_d, w_d),
        pack_s2([e for c, es in by_cid_cons.items() if c in val_set for e in es], exps_d, w_d),
        ck_v8a, exp_a, exps_d, w_d, s_vec, j_mask, endo_scale,
        label='V20d Consensus', pa_deadzone=0.0018, epochs=args.fuse_epochs, seed=9204, device=device)
    save_cand(st_20d, mv_20d, 'optimal_v20d_consensus_fortress_025.pt')


if __name__ == '__main__':
    main()
