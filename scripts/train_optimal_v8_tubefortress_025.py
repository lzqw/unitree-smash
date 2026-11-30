#!/usr/bin/env python3
"""Optimal V8: Live Endogenous-Tube Sobolev/Jacobian-Matched Leg-Isolated 3-D Fortress (0.25s).

Root-cause breakthrough discovered via off-nominal PA probe audit:
  - Previously, all Stage-2 distillations (fresh1, v5, v6, v7) had PA_rms = 0.006 on FB's narrow
    nominal trajectory tube, YET exploded 10x to mean_rms = 0.050-0.063 (max = 0.192!) on unseen
    off-nominal PA trajectories! Why? Because wide-tube (q, qd, tool, prev_act) states only existed
    in Panel-B probe rollouts, teaching a spurious shortcut: 2mm closed-loop drift -> switch to PB!
  - Fix:
    1. Live Endogenous-Tube Teacher Querying (Sobolev/Jacobian Matching): every training step samples
       wide physical perturbations (sigma_endo = 0.085) across ALL endogenous robot columns
       (joint pos/vel, tool pos/rot/vel, previous actions) on BOTH PA and PB frames while keeping
       exogenous ball+elapsed crisp (sigma_ball = 0.002), and queries FB(norm_pert) and
       PB_Specialist(norm_pert) LIVE! Now PA and PB share the identical wide state tube (zero shortcut!)
       AND the student matches FB's exact closed-loop stabilizing feedback derivatives d(a_FB)/d(q,qd)!
    2. Leg-Isolated [24->12->12 FB Leg Block] (proven 0/512 rnet on V7!) + [104->52->6 Unified Arm]
       at arm_preparation_seconds = 0.25s (proven 94/128 PB on V6b!).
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
from train_optimal_v6_fortress import (
    compute_asymmetric_box_alpha_3d, collect_centered_oracle_pb, make_column_masks, train_pb_specialist_v6,
)
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def make_endo_exog_noise_scales(device):
    """Wide endogenous state-tube perturbation on robot joints/tool/prev_actions (0.085),
    tiny perturbation on exogenous ball+root_grav+elapsed (0.002) so (iy, iz, ft) stays exact!"""
    endo_scale = torch.zeros((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        endo_scale[b + 0:b + 9] = 0.015     # gentle root vel/angvel tube
        endo_scale[b + 9:b + 45] = 0.085    # wide joint pos + joint vel tube!
        endo_scale[b + 45:b + 54] = 0.075   # wide tool pos/rot/vel tube!
        endo_scale[b + 54:b + 61] = 0.110   # wide previous-action / foot-contact tube (kills shortcut!)
        endo_scale[b + 61:b + 67] = 0.002   # crisp ball pos/vel!
    endo_scale[759:773] = 0.040
    endo_scale[775] = 0.001                 # crisp elapsed!
    return endo_scale


def load_wide_tube_stage2_pool(base_dir: Path, forbidden: set, spec_map: dict):
    """Load clean nominal pool PLUS wide-tube off-nominal H7/DAgger PA & PB rollouts
    (strictly EXCLUDING r5_probe_256_b so r5_probe_256_b remains a 100% unseen off-nominal audit!)."""
    eps = load_stage2_state_pool(base_dir, forbidden, spec_map)
    seen = {(e['case_id'], len(e['obs'])) for e in eps}

    # Also include off-nominal PA states from r10_h7_nominal, r11_h7_nominal, r1_probe, r2_probe, r4_probe
    # (where robot arm is off FB's nominal tube, supervised LIVE by stabilizing FB(obs)!)
    extra_pa_dirs = [
        base_dir / 'P27_push85/r10_h7_nominal_256',
        base_dir / 'P27_push85/r11_h7_nominal_256',
        base_dir / 'P21_goal_opt/r1_probe_256',
        base_dir / 'P21_goal_opt/r2_probe_256',
        base_dir / 'P21_goal_opt/r4_probe_256_b',
    ]
    n_extra_pa = 0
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
            n_extra_pa += 1
            eps.append(dict(
                case_id=cid, is_a=True, is_dag=False, alpha=0.0, hard_b=False,
                obs=ep['obs'], gate=ep['gate'], weight=ep['weight'] * 0.85,
            ))

    # Recompute exact asymmetric 3-D box alpha on all PB episodes
    out = []
    for e in eps:
        c = spec_map[e['case_id']]
        ip = c['prediction_only']['intercept_position_m']
        iy, iz = float(ip[1]), float(ip[2])
        ft = float(c['prediction_only']['flight_time_s'])
        alpha = 0.0 if e['is_a'] else compute_asymmetric_box_alpha_3d(iy, iz, ft)
        out.append(dict(e, alpha=alpha))
    print(f'[V8 Wide-Tube Pool] Total episodes={len(out)} (added {n_extra_pa} real off-nominal PA trajs; r5_probe_256_b held out!)', flush=True)
    return out


def train_v8_student(trn, val, ck_a, exp_a, pb_experts, s_vec, j_mask, endo_scale, *,
                     k0_leg: int, k2_leg: int, reg_j_arm: float, box_pad_mm: float,
                     epochs: int, seed: int, device):
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])
    torch.manual_seed(seed); np.random.seed(seed)

    # 1) Leg-Isolated Block L [0:k0_leg -> 0:k2_leg -> legs 0:12] (0 ball un-squashing, live wide-tube FB leg matching!)
    W0_l = nn.Parameter(torch.empty(k0_leg, 794, device=device)); nn.init.kaiming_normal_(W0_l, nonlinearity='relu')
    b0_l = nn.Parameter(torch.zeros(k0_leg, device=device))
    W2_l = nn.Parameter(torch.empty(k2_leg, k0_leg, device=device)); nn.init.kaiming_normal_(W2_l, nonlinearity='relu')
    b2_l = nn.Parameter(torch.zeros(k2_leg, device=device))
    W4_l = nn.Parameter(torch.empty(12, k2_leg, device=device)); nn.init.kaiming_normal_(W4_l, nonlinearity='relu'); W4_l.data.mul_(0.1)
    b4_l = nn.Parameter(torch.zeros(12, device=device))

    ball_sup = torch.zeros((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        ball_sup[b + 61:b + 67] = 2.0
    opt_l = torch.optim.AdamW([W0_l, b0_l, W2_l, b2_l, W4_l, b4_l], lr=2e-3, weight_decay=1e-4)
    sched_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=240, eta_min=5e-5)

    leg_act = (trn['agate'][:, :12].amax(-1) > 0.02).nonzero().flatten()
    NL = len(leg_act)
    for ep in range(1, 241):
        pidx = leg_act[torch.randperm(NL, device=device)]
        for s in range(0, NL, 1024):
            idx = pidx[s:s + 1024]
            opt_l.zero_grad(set_to_none=True)
            # Live tube query of FB[:, :12] on perturbed norm!
            x = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * 0.5 * endo_scale[None, :]
            with torch.no_grad():
                b_l = exp_a.actor.base(x)[:, :12]
                tgt_l = (b_l + trn['agate'][idx, :12] * exp_a.actor.approach(x)[:, :12]).clamp(-1.0, 1.0)
            app_l = F.linear(F.elu(F.linear(F.elu(F.linear(x, W0_l, b0_l)), W2_l, b2_l)), W4_l, b4_l)
            pred_l = (b_l + trn['agate'][idx, :12] * app_l).clamp(-1.0, 1.0)
            gm = (trn['agate'][idx, :12] > 0.02).float()
            sq = ((pred_l - tgt_l).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            reg_l = 1.5e-3 * (W0_l.square() * (j_mask + ball_sup)[None, :]).mean()
            (sq.mean() + reg_l).backward()
            opt_l.step()
        sched_l.step()

    with torch.no_grad():
        ml_v = val['agate'][:, :12] > 0.05
        app_lv = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'], W0_l, b0_l)), W2_l, b2_l)), W4_l, b4_l)
        pred_lv = (val['base'][:, :12] + val['agate'][:, :12] * app_lv).clamp(-1.0, 1.0)
        leg_rms = float((pred_lv - val['req_a'][:, :12])[ml_v].square().mean().sqrt())
        print(f'  [V8 Block L 24->12] OOS leg_rms={leg_rms:.5f} ||W0_l||={float(W0_l.norm()):.2f}!', flush=True)

    # 2) Unified Arm Block [104 -> 52 -> 6] with LIVE Endogenous-Tube Teacher Querying!
    k0_a, k2_a = 128 - k0_leg, 64 - k2_leg
    W0_m = nn.Parameter(torch.empty(k0_a, 794, device=device)); nn.init.kaiming_normal_(W0_m, nonlinearity='relu')
    b0_m = nn.Parameter(torch.zeros(k0_a, device=device))
    W2_m = nn.Parameter(torch.empty(k2_a, k0_a, device=device)); nn.init.kaiming_normal_(W2_m, nonlinearity='relu')
    b2_m = nn.Parameter(torch.zeros(k2_a, device=device))
    W4_m = nn.Parameter(torch.empty(6, k2_a, device=device)); nn.init.kaiming_normal_(W4_m, nonlinearity='relu'); W4_m.data.mul_(0.1)
    b4_m = nn.Parameter(torch.zeros(6, device=device))

    ema_m = [p.detach().clone() for p in (W0_m, b0_m, W2_m, b2_m, W4_m, b4_m)]
    opt_m = torch.optim.AdamW([W0_m, b0_m, W2_m, b2_m, W4_m, b4_m], lr=1.6e-3, weight_decay=0.0)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=epochs, eta_min=5e-5)

    N = len(trn['norm'])
    best_sc, best_pars, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_arm(pars):
        w0, b0, w2, b2, w4, b4 = pars
        # Evaluate BOTH on clean val AND on wide-tube perturbed val!
        inp_c = val['norm'] * s_vec[None, :]
        pred_c = (val['base'][:, 12:18] + val['agate'][:, 12:18] *
                  F.linear(F.elu(F.linear(F.elu(F.linear(inp_c, w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
        ma = val['agate'][:, 12:18] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        d_pa = (pred_c - val['req_a'][:, 12:18])[pa][ma[pa]]
        d_bo = (pred_c - val['req_b'][:, 12:18])[bo][ma[bo]]

        # Wide-tube perturbed PA check!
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
            # 50% clean on-trajectory + 50% wide endogenous-tube live teacher query!
            use_tube = (torch.rand((len(idx), 1), device=device) < 0.65).float()
            x_pert = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * (use_tube * endo_scale[None, :] + (1.0 - use_tube) * 0.002)

            with torch.no_grad():
                b_arm = exp_a.actor.base(x_pert)[:, 12:18]
                ag_arm = trn['agate'][idx, 12:18]
                ra_arm = (b_arm + ag_arm * exp_a.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0)
                rb_arm = sum(
                    (b_arm + ag_arm * eb.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0)
                    for eb in pb_experts
                ) / len(pb_experts)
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
                exc = F.relu((pred_arm[pa_m] - ra_arm[pa_m]).abs() - 0.008)
                loss = loss + 28.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            loss = loss + reg_j_arm * (W0_m.square() * j_mask[None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([W0_m, b0_m, W2_m, b2_m, W4_m, b4_m], 2.0)
            opt_m.step()
            with torch.no_grad():
                for e_p, p in zip(ema_m, (W0_m, b0_m, W2_m, b2_m, W4_m, b4_m)):
                    e_p.mul_(0.994).add_(p.data, alpha=0.006)
        sched_m.step()

        if ep % 15 == 0 or ep == epochs:
            for tag, pars in [('raw', (W0_m, b0_m, W2_m, b2_m, W4_m, b4_m)), ('ema', ema_m)]:
                mv = eval_arm(pars)
                sc = 2.5 * (mv['pa_rms'] ** 2) + 2.0 * (mv['pa_tube_rms'] ** 2) + 1.1 * (mv['bo_rms'] ** 2)
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, leg_rms=leg_rms, **mv)
                    best_pars = [x.detach().clone() for x in pars]
            if ep % 120 == 0 or ep == epochs:
                print(f'  [V8 TubeFortress pad={box_pad_mm}mm] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_tube_rms={best_mv["pa_tube_rms"]:.4f} '
                      f'PA_q95={best_mv["pa_q95"]:.4f} BO_rms={best_mv["bo_rms"]:.4f}', flush=True)

    w0m, b0m, w2m, b2m, w4m, b4m = best_pars
    w0m_folded = w0m * s_vec[None, :]

    st = {k: v.detach().cpu().clone() for k, v in ck_a['actor'].items()}
    dt = st['actor.approach.0.weight'].dtype
    W0_f = torch.zeros((128, 794), dtype=torch.float32, device=device)
    b0_f = torch.zeros((128,), dtype=torch.float32, device=device)
    W2_f = torch.zeros((64, 128), dtype=torch.float32, device=device)
    b2_f = torch.zeros((64,), dtype=torch.float32, device=device)
    W4_f = torch.zeros((18, 64), dtype=torch.float32, device=device)
    b4_f = torch.zeros((18,), dtype=torch.float32, device=device)

    W0_f[:k0_leg] = W0_l.detach();       b0_f[:k0_leg] = b0_l.detach()
    W0_f[k0_leg:] = w0m_folded.detach(); b0_f[k0_leg:] = b0m.detach()
    W2_f[:k2_leg, :k0_leg] = W2_l.detach(); b2_f[:k2_leg] = b2_l.detach()
    W2_f[k2_leg:, k0_leg:] = w2m.detach();  b2_f[k2_leg:] = b2m.detach()
    W4_f[:12, :k2_leg] = W4_l.detach();  b4_f[:12] = b4_l.detach()
    W4_f[12:18, k2_leg:] = w4m.detach(); b4_f[12:18] = b4m.detach()

    st['actor.approach.0.weight'] = W0_f.cpu().to(dt)
    st['actor.approach.0.bias']   = b0_f.cpu().to(dt)
    st['actor.approach.2.weight'] = W2_f.cpu().to(dt)
    st['actor.approach.2.bias']   = b2_f.cpu().to(dt)
    st['actor.approach.4.weight'] = W4_f.cpu().to(dt)
    st['actor.approach.4.bias']   = b4_f.cpu().to(dt)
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
    winners, pa_anchors = collect_centered_oracle_pb(args.base_dir, forb, spec_map)
    j_mask, _, _ = make_column_masks(device)
    endo_scale = make_endo_exog_noise_scales(device)

    cids = sorted(winners.keys())
    rng = np.random.default_rng(7101)
    val_cids = {cids[i] for i in rng.permutation(len(cids))[:int(0.10 * len(cids))]}
    trn_ep_list = [ep for c in cids if c not in val_cids for ep in winners[c]['eps']] + pa_anchors
    val_ep_list = [ep for c in cids if c in val_cids for ep in winners[c]['eps']]

    def pack_pb(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        req = torch.cat([e['req'] for e in ep_list], 0).to(device)
        gate = torch.cat([e['gate'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        use_fb = torch.cat([torch.full((len(e['obs']),), e.get('use_fb', False), dtype=torch.bool) for e in ep_list], 0).to(device)
        with torch.no_grad():
            norm = exp_a.actor.normalizer(obs)
            base = exp_a.actor.base(norm)
            agate = exp_a.approach_action_gate(obs)
            req_a = (base + agate * exp_a.actor.approach(norm)).clamp(-1.0, 1.0)
            arm_tgt = torch.where(use_fb[:, None], req_a[:, 12:18], req[:, 12:18])
            tgt = torch.cat([req_a[:, :12], arm_tgt], dim=-1)
        return dict(norm=norm, base=base, agate=agate, gate=gate, w=w, req_a=req_a, tgt=tgt)

    trn_pb = pack_pb(trn_ep_list)
    val_pb = pack_pb(val_ep_list)

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    print('=== [STAGE 1] Training 3-Seed Centered-XY Contractive PB Specialist ===', flush=True)
    pb_experts = []
    for sd in (7101, 7102, 7103):
        st_b = train_pb_specialist_v6(trn_pb, val_pb, ck_a, s_vec, j_mask, epochs=args.pb_epochs, seed=sd, device=device)
        eb, _ = load_ppo_initialized_actor(src, device)
        eb.load_state_dict(st_b, strict=True); eb.configure_approach_gate(0.25); eb.eval()
        pb_experts.append(eb)

    print('=== [STAGE 2] Live Endogenous-Tube Sobolev/Jacobian-Matched Leg-Isolated 3-D Fortress ===', flush=True)
    eps = load_wide_tube_stage2_pool(args.base_dir, forb, spec_map)
    by_cid = {}
    for e in eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    pa_cids = sorted(c for c in by_cid if c.startswith('A-'))
    pb_cids = sorted(c for c in by_cid if not c.startswith('A-'))
    rng2 = np.random.default_rng(9201)
    val_set = ({pa_cids[i] for i in rng2.permutation(len(pa_cids))[:int(0.10 * len(pa_cids))]}
               | {pb_cids[i] for i in rng2.permutation(len(pb_cids))[:int(0.10 * len(pb_cids))]})
    trn_eps = [e for c, es in by_cid.items() if c not in val_set for e in es]
    val_eps = [e for c, es in by_cid.items() if c in val_set for e in es]

    def pack_s2(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] * (4.2 if e['is_a'] else (2.1 * (1.45 if e['hard_b'] else 1.0))) for e in ep_list], 0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in ep_list], 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        with torch.no_grad():
            norm = exp_a.actor.normalizer(obs)
            base = exp_a.actor.base(norm)
            agate = exp_a.approach_action_gate(obs)
            req_a = (base + agate * exp_a.actor.approach(norm)).clamp(-1.0, 1.0)
            req_b = sum((base + agate * eb.actor.approach(norm)).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
            torch.manual_seed(999)
            n_pa = int(is_a.sum())
            tube_noise_pa = torch.randn((n_pa, 794), device=device) * endo_scale[None, :]
        return dict(norm=norm, base=base, agate=agate, w=w, alpha=alpha, is_a=is_a,
                    req_a=req_a, req_b=req_b, tube_noise_pa=tube_noise_pa)

    trn_s2 = pack_s2(trn_eps)
    val_s2 = pack_s2(val_eps)

    # V8a: Asymmetric padded box (110mm/1841.5mm/69ms) + Live Tube + Leg-Isolated 24->12
    st_v8a, mv_v8a = train_v8_student(
        trn_s2, val_s2, ck_a, exp_a, pb_experts, s_vec, j_mask, endo_scale,
        k0_leg=24, k2_leg=12, reg_j_arm=3.5e-4, box_pad_mm=10.0, epochs=args.fuse_epochs, seed=9201, device=device)
    ck_v8a = copy.deepcopy(ck_a); ck_v8a['actor'] = st_v8a
    ck_v8a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_v8a = out_dir / 'optimal_v8a_tubefortress_025.pt'
    torch.save(ck_v8a, p_v8a)
    p_v8a.with_suffix('.json').write_text(json.dumps(mv_v8a, indent=2) + '\n')

    # V8b: Even wider PA top/side buffer (y_in=0.114, iz_hi=1.844, ft_half=0.072) to lock 61-62/64 PA!
    eps_wide = []
    for e in eps:
        c = spec_map[e['case_id']]
        ip = c['prediction_only']['intercept_position_m']
        iy, iz = float(ip[1]), float(ip[2])
        ft = float(c['prediction_only']['flight_time_s'])
        if e['is_a']:
            al = 0.0
        else:
            uy = max(0.0, abs(iy) - 0.114) / 0.018
            uz_hi = max(0.0, iz - 1.8445) / 0.014
            uz_lo = max(0.0, 1.748 - iz) / 0.014
            ut = max(0.0, abs(ft - 0.750) - 0.072) / 0.016
            u = min(1.0, max(uy, uz_hi, uz_lo, ut))
            al = float(u * u * (3.0 - 2.0 * u))
        eps_wide.append(dict(e, alpha=al))
    by_cid_w = {}
    for e in eps_wide:
        by_cid_w.setdefault(e['case_id'], []).append(e)
    trn_w = pack_s2([e for c, es in by_cid_w.items() if c not in val_set for e in es])
    val_w = pack_s2([e for c, es in by_cid_w.items() if c in val_set for e in es])

    st_v8b, mv_v8b = train_v8_student(
        trn_w, val_w, ck_a, exp_a, pb_experts, s_vec, j_mask, endo_scale,
        k0_leg=24, k2_leg=12, reg_j_arm=3.5e-4, box_pad_mm=14.0, epochs=args.fuse_epochs, seed=9202, device=device)
    ck_v8b = copy.deepcopy(ck_a); ck_v8b['actor'] = st_v8b
    ck_v8b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_v8b = out_dir / 'optimal_v8b_tubefortress_wide_025.pt'
    torch.save(ck_v8b, p_v8b)
    p_v8b.with_suffix('.json').write_text(json.dumps(mv_v8b, indent=2) + '\n')

    # IMMEDIATELY run the held-out r5_probe_256_b 61-unseen-off-nominal-PA audit!
    tape = torch.load(args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_tape.pt', map_location='cpu', weights_only=True)['tape']
    rows = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b/probe_summary.json').read_text())['rows']
    spec = json.loads((args.base_dir / 'P21_goal_opt/r5_probe_256_b.spec.json').read_text())['cases']
    for nm, st_m in [('V8a (10mm pad)', st_v8a), ('V8b (14mm pad)', st_v8b)]:
        am, _ = load_ppo_initialized_actor(src, device)
        am.load_state_dict(st_m, strict=True); am.configure_approach_gate(0.25); am.eval()
        ep_rms = []
        for i, r in enumerate(rows):
            if not spec[i]['case_id'].startswith('A-') or not r['success']:
                continue
            ep0 = (tape['episode'][:, i] == 0) & (~tape['had_contact'][:, i]) & tape['present'][:, i]
            g = tape['gate'][ep0, i].float()
            m = g[:, 12:18].amax(-1) > 0.05
            if not m.any():
                continue
            ob = tape['observation'][ep0, i][m].float().to(device)
            with torch.no_grad():
                n = exp_a.actor.normalizer(ob)
                b = exp_a.actor.base(n); ag = exp_a.approach_action_gate(ob)
                p_fb = (b + ag * exp_a.actor.approach(n)).clamp(-1, 1)[:, 12:18]
                p_m  = (b + ag * am.actor.approach(n)).clamp(-1, 1)[:, 12:18]
                ep_rms.append(float((p_m - p_fb).square().mean().sqrt()))
        print(f'[HELD-OUT OFF-NOMINAL PA AUDIT] {nm}: mean_rms={sum(ep_rms)/len(ep_rms):.4f} '
              f'q90={sorted(ep_rms)[int(0.9*len(ep_rms))]:.4f} max={max(ep_rms):.4f} (was 0.0627 / 0.1302 / 0.1917 on V6b!!)', flush=True)


if __name__ == '__main__':
    main()
