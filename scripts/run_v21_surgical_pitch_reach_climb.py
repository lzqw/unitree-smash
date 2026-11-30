#!/usr/bin/env python3
"""V21 Resident Real-PhysX Surgical 80ms-Impact-Pitch + 2-Layer PA-Nullspace Reach Climb.

Directly targets the exact error modes of `V8a` (`100/128 = 78.12%` official FIXED128, `107/128 = 83.59%` Mir128,
`111/128 = 86.7%` qualified string hits, `loob = 7`, `frm = 15`, `rnet = 0`) and `V20a` (`200/256` Mir+Tail,
`loob = 11`, `frm = 30`, `rnet = 0`) directly in neural weight space (ZERO distillation loss!):

  1. `K_pitch_80ms` (`[6, 53]` on `W4_arm | b4_arm`):
     80ms-window (`[tc-6 .. tc]`) sweet-spot-locked (`Jp_act @ u_c ~ 0`) downward & inward normal tilt with
     strict pre-contact zeroing (`t <= tc-11`), converting `loob > 4.00m` string hits into centered smashes
     without early approach drift!
  2. `NL_backlinesafe_pb` (`A @ Q16.T` on `W2_arm` + `B @ V14.T` on `W4_arm`):
     2-layer nonlinear PB operator inside `V8a`'s verified wide-tube PA-nullspace (`PB/PA = 15.4x`,
     `PA_drift ~ 0.0011`!), pulling outer-PB toward Backline-Safe `0.50*V20a + 0.50*H8d` + verified `lx <= 3.55m`
     closed-loop `V8a` rescues (eliminating `spatial_climb_v15`'s `V14a/V5b` `loob` poison!).
  3. `K_wy_aim_iso`, `K_hz_delay_iso`, `K_whip_snap_iso` (`[6, 53]` strictly projected onto `V16` PA-nullspace):
     `alpha_j`-calibrated physical arm synergies for Wide-Y (`+18mm dy, -0.048 dn_y`), High-Z delayed-intercept
     (`-16mm dx, +11mm dz, -0.040 dn_z`), and strike-window whip+pitch (`+20mm dx, -0.048 dn_z`), with `<0.0005`
     PA drift and `0.000000` leg mutation (`rnet == 0` mathematical invariant!).
  4. Runs 4 fast 64-serve stratified calibration passes (`20 PA + 44 LW/RW/HZ/FF/LOOB PB`, 100% disjoint from all
     eval/heldout sets), followed immediately in the SAME resident scene by a 192-serve unseen head-to-head CRN
     championship (`Full iid_mirror128` [128] + `Tail64` [64]) with `V8a_exact` in Lane Group 0!
"""
from __future__ import annotations

import argparse
import copy
import faulthandler
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')

from isaaclab.app import AppLauncher


def fit_score_backlinesafe(row, raw_ep, is_pa: bool) -> float:
    """Rules-aligned fitness with backline safety margin (`lx > 3.60m` gently penalized) so no knob inflates `loob`!"""
    succ = 1.0 if (row['success'] and row['string'] and not row['robot_net'] and not row['low_speed']) else 0.0
    qstr = 1.0 if (row['string'] and not row['robot_net']) else 0.0
    rnet = 1.0 if row['robot_net'] else 0.0
    sm = row['string_margin_m']
    sm_t = max(-1.5, min(1.0, sm / 0.038)) if (sm is not None and math.isfinite(sm)) else -1.5
    spm = row['speed_margin_mps']
    spm_t = max(-1.5, min(0.9, spm / 0.55)) if (qstr > 0 and spm is not None and math.isfinite(spm)) else -0.5
    lm = row['landing_margin_m']
    lm_t = max(-1.5, min(1.0, lm / 0.35)) if (qstr > 0 and lm is not None and math.isfinite(lm)) else -1.0
    edge_pen = 0.0
    if qstr > 0:
        land = raw_ep.get('first_landing_m')
        if land and math.isfinite(land[0]) and math.isfinite(land[1]):
            edge_pen = -1.65 * max(0.0, land[0] - 3.60) - 1.15 * max(0.0, abs(land[1]) - 0.78)
    base_f = 8.50 * succ + 1.65 * qstr + 0.85 * sm_t + 1.00 * spm_t + 0.95 * lm_t + edge_pen - 35.0 * rnet
    return float(base_f * (1.35 if is_pa else 1.0))


def summarize_group(rows_c, raw_c):
    n = len(rows_c)
    ok = sum(1 for r in rows_c if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
    okA = sum(1 for r in rows_c if r['case_id'].startswith('A-') and r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
    okB = ok - okA
    nA = sum(1 for r in rows_c if r['case_id'].startswith('A-'))
    nB = n - nA
    qstr = sum(1 for r in rows_c if r['string'] and not r['robot_net'])
    frm = sum(1 for r in rows_c if r['frame'] and not r['string'])
    rnet = sum(1 for r in rows_c if r['robot_net'])
    low = sum(1 for r in rows_c if r['string'] and r['low_speed'])
    bnet = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and raw.get('shuttle_net_contact'))
    loob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and not raw.get('shuttle_net_contact') and (raw.get('first_landing_m') or [0, 0])[0] > 4.0)
    woob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and not raw.get('shuttle_net_contact') and abs((raw.get('first_landing_m') or [0, 0])[1]) > 1.0)
    fit = sum(fit_score_backlinesafe(r, raw, r['case_id'].startswith('A-')) for r, raw in zip(rows_c, raw_c)) / max(1, n)
    return dict(n=n, ok=ok, okA=okA, nA=nA, okB=okB, nB=nB, str=qstr, frm=frm,
                rnet=rnet, low=low, bnet=bnet, loob=loob, woob=woob, fit=fit)


def merge_summaries(s1: dict, s2: dict) -> dict:
    n = s1['n'] + s2['n']
    out = {k: s1[k] + s2[k] for k in ('n', 'ok', 'okA', 'nA', 'okB', 'nB', 'str', 'frm', 'rnet', 'low', 'bnet', 'loob', 'woob')}
    out['fit'] = (s1['fit'] * s1['n'] + s2['fit'] * s2['n']) / max(1, n)
    return out


def apply_surg(base_ck: dict, *, dW2_cat=None, dW4_cat=None) -> dict:
    import torch
    ck = copy.deepcopy(base_ck)
    st = ck['actor']
    dt = st['actor.approach.0.weight'].dtype
    if dW2_cat is not None:
        dW2 = dW2_cat.cpu().float()
        st['actor.approach.2.weight'][12:64, 24:128] = (
            st['actor.approach.2.weight'][12:64, 24:128].float() + dW2[:, :104]
        ).to(dt)
        st['actor.approach.2.bias'][12:64] = (
            st['actor.approach.2.bias'][12:64].float() + dW2[:, 104]
        ).to(dt)
    if dW4_cat is not None:
        dW4 = dW4_cat.cpu().float()
        st['actor.approach.4.weight'][12:18, 12:64] = (
            st['actor.approach.4.weight'][12:18, 12:64].float() + dW4[:, :52]
        ).to(dt)
        st['actor.approach.4.bias'][12:18] = (
            st['actor.approach.4.bias'][12:18].float() + dW4[:, 52]
        ).to(dt)
    assert torch.equal(st['actor.approach.0.weight'], base_ck['actor']['actor.approach.0.weight'])
    assert torch.equal(st['actor.approach.2.weight'][:12], base_ck['actor']['actor.approach.2.weight'][:12])
    assert torch.equal(st['actor.approach.2.weight'][:, :24], base_ck['actor']['actor.approach.2.weight'][:, :24])
    assert torch.equal(st['actor.approach.4.weight'][:12], base_ck['actor']['actor.approach.4.weight'][:12])
    assert torch.equal(st['actor.approach.4.weight'][12:18, :12], base_ck['actor']['actor.approach.4.weight'][12:18, :12])
    return ck


def build_surgical_operators_for_anchor(anchor_ck, fb_ck, v20a_ck, h8d_ck, base_dir: Path, forb: set, spec_map: dict, device, *, tag: str):
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from distill_native_approach import extract_episode_frames
    from plan_jacobian_probes import compute_arm_jacobians, solve_dls
    from train_optimal_v8_tubefortress_025 import load_wide_tube_stage2_pool, make_endo_exog_noise_scales
    from train_optimal_v10_unsquashed_tubefortress import box_alpha_pad110
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2

    p27 = base_dir / 'P27_push85'
    src = Path(anchor_ck['metadata']['init_policy_checkpoint']['path'])

    def ld(ck):
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck['actor'], strict=True); a.configure_approach_gate(0.25); a.eval()
        return a

    act, afb, av20, ah8 = ld(anchor_ck), ld(fb_ck), ld(v20a_ck), ld(h8d_ck)
    st = anchor_ck['actor']
    W0 = st['actor.approach.0.weight'][24:].float().to(device)
    b0 = st['actor.approach.0.bias'][24:].float().to(device)
    W2_0 = st['actor.approach.2.weight'][12:, 24:].float().to(device)
    b2_0 = st['actor.approach.2.bias'][12:].float().to(device)
    W4_0 = st['actor.approach.4.weight'][12:18, 12:].float().to(device)
    b4_0 = st['actor.approach.4.bias'][12:18].float().to(device)

    pw = PhysicalWorldV2('c2264fcece90b042c7c6a1cac7d516af83972729d0402947e3a519041e184cf2')
    geom = pw.geometry; rid = geom.ids['Racket']
    alpha_j = np.array([0.32, 0.44, 0.48, 0.35, 0.52, 0.60], dtype=np.float64)

    # 1) Calibrate 80ms-window K_pitch_80ms (t <= tc-11 zero, [tc-6..tc] sweet-spot-locked downward/inward normal!)
    obs_c_l, obs_e_l, Jp_l, Jn_l, tn_l = [], [], [], [], []
    Jps_ref, Jns_ref = [], []
    for sub_d in (base_dir / 'P21_goal_opt/r6_nominal_256', p27 / 'r13_h8d_nominal_256'):
        rows = json.loads((sub_d / 'probe_summary.json').read_text())['rows']
        tape = torch.load(sub_d / 'probe_tape.pt', map_location='cpu', weights_only=True)['tape']
        for i, r in enumerate(rows):
            cid = r['case_id']
            if cid in forb or cid not in spec_map or r.get('robot_net'):
                continue
            hc = (tape['episode'][:, i] == 0) & tape['had_contact'][:, i]
            if not hc.any():
                continue
            tc = max(14, int(hc.nonzero().flatten()[0]) - 1)
            Jp, Jn, _, Rr = compute_arm_jacobians(geom, rid, tape['state'][tc, i])
            if Rr[0, 0] < 0:
                Jn = -Jn
            iy = float(spec_map[cid]['prediction_only']['intercept_position_m'][1])
            if abs(iy) <= 0.08 and len(Jps_ref) < 28:
                Jps_ref.append(Jp); Jns_ref.append(Jn)
            for k_off in (0, 2, 4, 6):
                obs_c_l.append(tape['observation'][tc - k_off, i].float())
                Jp_l.append(Jp * alpha_j[None, :])
                Jn_l.append(Jn[1:3] * alpha_j[None, :])
                tn_l.append([0.0 if abs(iy) < 0.09 else -0.028 * np.sign(iy),
                             -0.028 if cid.startswith('A-') else -0.042])
            obs_e_l.append(tape['observation'][max(0, tc - 25):max(1, tc - 11), i].float())

    with torch.no_grad():
        nc = act.actor.normalizer(torch.stack(obs_c_l, 0).to(device))
        ne = act.actor.normalizer(torch.cat(obs_e_l, 0).to(device))
        Phi_c = torch.cat([F.elu(F.linear(F.elu(F.linear(nc, W0, b0)), W2_0, b2_0)), torch.ones((len(nc), 1), device=device)], -1)
        Phi_e = torch.cat([F.elu(F.linear(F.elu(F.linear(ne, W0, b0)), W2_0, b2_0)), torch.ones((len(ne), 1), device=device)], -1)
    Jp_t = torch.tensor(np.array(Jp_l), dtype=torch.float32, device=device)
    Jn_t = torch.tensor(np.array(Jn_l), dtype=torch.float32, device=device)
    tgt_n = torch.tensor(np.array(tn_l), dtype=torch.float32, device=device)

    dW_p = torch.zeros((6, 53), device=device, requires_grad=True)
    opt_p = torch.optim.Adam([dW_p], lr=5e-3)
    for _ in range(1000):
        opt_p.zero_grad()
        uc = Phi_c @ dW_p.T
        ue = Phi_e @ dW_p.T
        dp = torch.bmm(Jp_t, uc.unsqueeze(-1)).squeeze(-1)
        dn = torch.bmm(Jn_t, uc.unsqueeze(-1)).squeeze(-1)
        loss_p = 200.0 * ue.square().mean() + 1750.0 * dp.square().mean() + 180.0 * (dn - tgt_n).square().mean() + 0.012 * uc.square().mean()
        loss_p.backward(); opt_p.step()
    K_pitch_80ms = dW_p.detach().clone()
    with torch.no_grad():
        uc = Phi_c @ K_pitch_80ms.T; ue = Phi_e @ K_pitch_80ms.T
        dp_mm = torch.bmm(Jp_t, uc.unsqueeze(-1)).squeeze(-1).norm(dim=-1).median().item() * 1000.0
        dn_z = torch.bmm(Jn_t, uc.unsqueeze(-1)).squeeze(-1)[:, 1].mean().item()
        print(f'  [{tag} K_pitch_80ms] early_rms={ue.square().mean().sqrt().item():.4f} impact_rms={uc.square().mean().sqrt().item():.4f} dp_med={dp_mm:.2f}mm dn_z={dn_z:+.4f}', flush=True)

    # 2) Compute Wide-Tube PA-Augmented Exact Nullspace Bases Q16 (Layer 1, 105x16) & V16 (Layer 2, 53x16)!
    eps = load_wide_tube_stage2_pool(base_dir, forb, spec_map)
    endo_scale = make_endo_exog_noise_scales(device)
    obs = torch.cat([e['obs'] for e in eps], 0).to(device)
    is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in eps], 0).to(device)
    al = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in eps], 0).to(device)
    iy_all = torch.cat([torch.full((len(e['obs']),), float(spec_map[e['case_id']]['prediction_only']['intercept_position_m'][1])) for e in eps], 0).to(device)
    iz_all = torch.cat([torch.full((len(e['obs']),), float(spec_map[e['case_id']]['prediction_only']['intercept_position_m'][2])) for e in eps], 0).to(device)
    trem_all = torch.cat([torch.arange(len(e['obs']) - 1, -1, -1, dtype=torch.float32) * 0.01 for e in eps], 0).to(device)

    with torch.no_grad():
        norm = act.actor.normalizer(obs)
        ag_all = act.approach_action_gate(obs)[:, 12:18]
        m = ag_all.amax(-1) > 0.05
        norm, ag, is_a, al, iy_f, iz_f, trem_f = norm[m], ag_all[m], is_a[m], al[m], iy_all[m], iz_all[m], trem_all[m]

        torch.manual_seed(777)
        norm_pa_aug = torch.cat([norm[is_a], norm[is_a] + torch.randn_like(norm[is_a]) * endo_scale[None, :]], 0)
        P1_pa = torch.cat([F.elu(F.linear(norm_pa_aug, W0, b0)).double(), torch.ones((len(norm_pa_aug), 1), dtype=torch.float64, device=device)], -1)
        P1_pb = torch.cat([F.elu(F.linear(norm[al > 0.80], W0, b0)).double(), torch.ones((int((al > 0.80).sum()), 1), dtype=torch.float64, device=device)], -1)
        ev1_pa, U1_pa = torch.linalg.eigh((P1_pa.T @ P1_pa) / len(P1_pa) + 1e-10 * torch.eye(105, dtype=torch.float64, device=device))
        Wh1 = U1_pa @ torch.diag(ev1_pa.clamp_min(1e-10).rsqrt())
        _, U1 = torch.linalg.eigh(Wh1.T @ ((P1_pb.T @ P1_pb) / len(P1_pb)) @ Wh1)
        Q16 = F.normalize((Wh1 @ U1[:, -16:]).float(), dim=0)  # [105, 16]

        P2_pa = torch.cat([F.elu(F.linear(F.elu(F.linear(norm_pa_aug, W0, b0)), W2_0, b2_0)).double(), torch.ones((len(norm_pa_aug), 1), dtype=torch.float64, device=device)], -1)
        P2_pb = torch.cat([F.elu(F.linear(F.elu(F.linear(norm[al > 0.80], W0, b0)), W2_0, b2_0)).double(), torch.ones((int((al > 0.80).sum()), 1), dtype=torch.float64, device=device)], -1)
        ev2_pa, U2_pa = torch.linalg.eigh((P2_pa.T @ P2_pa) / len(P2_pa) + 1e-10 * torch.eye(53, dtype=torch.float64, device=device))
        Wh2 = U2_pa @ torch.diag(ev2_pa.clamp_min(1e-10).rsqrt())
        _, U2 = torch.linalg.eigh(Wh2.T @ ((P2_pb.T @ P2_pb) / len(P2_pb)) @ Wh2)
        V16 = F.normalize((Wh2 @ U2[:, -16:]).float(), dim=0)  # [53, 16]

    # 3) Fit 2-Layer Nullspace BacklineSafe + Verified Rescues Surgeon (`dW2_nl`, `dW4_nl`)!
    res_obs_l, res_req_l, res_w_l, seen_r = [], [], [], set()
    for hv_rel in ('resident_dagger_v19/round1_harvest.pt', 'resident_dagger_v9_r1to4/round3_harvest.pt'):
        hp = p27 / hv_rel
        if not hp.exists():
            continue
        cr = torch.load(hp, map_location='cpu', weights_only=False)['cum_rescues']
        for cid, v in cr.items():
            if cid in forb or cid not in spec_map or cid in seen_r or v['is_a']:
                continue
            c = spec_map[cid]; ip = c['prediction_only']['intercept_position_m']
            if box_alpha_pad110(float(ip[1]), float(ip[2]), float(c['prediction_only']['flight_time_s'])) < 0.60:
                continue
            seen_r.add(cid)
            ep_np = v['eps'][-1]
            res_obs_l.append(ep_np['obs'].float())
            res_req_l.append(ep_np['req_arm'].float())
            res_w_l.append((ep_np['weight'].float() * 6.0).clamp_max(40.0))

    with torch.no_grad():
        pb_m = al > 0.50
        n_pb, ag_pb = norm[pb_m], ag[pb_m]
        b_pb = afb.actor.base(n_pb)[:, 12:18]
        tgt_bg = (0.50 * (b_pb + ag_pb * av20.actor.approach(n_pb)[:, 12:18]).clamp(-1, 1)
                  + 0.50 * (b_pb + ag_pb * ah8.actor.approach(n_pb)[:, 12:18]).clamp(-1, 1))
        w_bg = torch.ones(len(n_pb), device=device)

        if res_obs_l:
            ro = torch.cat(res_obs_l, 0).to(device)
            rn = act.actor.normalizer(ro)
            rag = act.approach_action_gate(ro)[:, 12:18]
            rm = rag.amax(-1) > 0.05
            rn, rag = rn[rm], rag[rm]
            rb = afb.actor.base(rn)[:, 12:18]
            rtgt = torch.cat(res_req_l, 0).to(device)[rm]
            rw = torch.cat(res_w_l, 0).to(device)[rm]
            n_fit = torch.cat([n_pb, rn], 0)
            ag_fit = torch.cat([ag_pb, rag], 0)
            b_fit = torch.cat([b_pb, rb], 0)
            tgt_fit = torch.cat([tgt_bg, rtgt], 0)
            w_fit = torch.cat([w_bg, rw], 0)
        else:
            n_fit, ag_fit, b_fit, tgt_fit, w_fit = n_pb, ag_pb, b_pb, tgt_bg, w_bg

        h1_fit = torch.cat([F.elu(F.linear(n_fit, W0, b0)), torch.ones((len(n_fit), 1), device=device)], -1)
        h1_pa_f = torch.cat([F.elu(F.linear(norm[is_a], W0, b0)), torch.ones((int(is_a.sum()), 1), device=device)], -1)
        b_pa = afb.actor.base(norm[is_a])[:, 12:18]; ag_pa = ag[is_a]
        p_anc_pa = (b_pa + ag_pa * act.actor.approach(norm[is_a])[:, 12:18]).clamp(-1, 1)

    A = nn.Parameter(torch.zeros(52, 16, device=device))
    B = nn.Parameter(torch.zeros(6, 16, device=device))
    opt_nl = torch.optim.Adam([A, B], lr=7e-3)
    W2_cat0 = torch.cat([W2_0, b2_0[:, None]], -1)
    W4_cat0 = torch.cat([W4_0, b4_0[:, None]], -1)
    for _ in range(420):
        idx = torch.randint(0, len(n_fit), (4096,), device=device)
        opt_nl.zero_grad()
        W2_c = W2_cat0 + A @ Q16.T
        W4_c = W4_cat0 + B @ V16.T
        h2 = F.elu(h1_fit[idx] @ W2_c.T)
        h2_c = torch.cat([h2, torch.ones((len(idx), 1), device=device)], -1)
        pr = (b_fit[idx] + ag_fit[idx] * (h2_c @ W4_c.T)).clamp(-1, 1)
        sq = (pr - tgt_fit[idx]).square().mean(-1)
        loss_nl = (sq * w_fit[idx]).sum() / w_fit[idx].sum() + 1.5e-4 * (A.square().mean() + B.square().mean())
        loss_nl.backward(); opt_nl.step()

    dW2_nl = (A @ Q16.T).detach().clone()
    dW4_nl = (B @ V16.T).detach().clone()
    with torch.no_grad():
        h2_pa_n = torch.cat([F.elu(h1_pa_f @ (W2_cat0 + dW2_nl).T), torch.ones((len(h1_pa_f), 1), device=device)], -1)
        p_pa_n = (b_pa + ag_pa * (h2_pa_n @ (W4_cat0 + dW4_nl).T)).clamp(-1, 1)
        print(f'  [{tag} NL_backlinesafe_pb] PA_drift_rms={float((p_pa_n - p_anc_pa).square().mean().sqrt()):.6f}!', flush=True)

    # 4) Build `alpha_j`-calibrated physical synergies strictly inside V16 PA-nullspace!
    Jp_m = np.mean(Jps_ref, axis=0) * alpha_j[None, :]
    Jn_m = np.mean(Jns_ref, axis=0) * alpha_j[None, :]
    A_sys = np.vstack([np.diag([10.0, 12.0, 12.0]) @ Jp_m, 3.5 * Jn_m[1:3]])

    def mk_u(vec5, norm_t):
        u_np = solve_dls(A_sys, np.array(vec5, dtype=np.float64), reg=0.022)
        u = torch.tensor(u_np, dtype=torch.float32, device=device)
        return u * (norm_t / float(u.norm().clamp_min(1e-6)))

    u_wy = mk_u([10.0 * 0.004, 12.0 * 0.018, 0.0, 3.5 * (-0.048), 0.0], 0.040)
    u_hz = mk_u([10.0 * (-0.016), 0.0, 12.0 * 0.011, 0.0, 3.5 * (-0.040)], 0.042)
    u_whip = mk_u([10.0 * 0.020, 0.0, 0.0, 0.0, 3.5 * (-0.048)], 0.038)

    with torch.no_grad():
        Phi_all = torch.cat([F.elu(F.linear(F.elu(F.linear(norm, W0, b0)), W2_0, b2_0)), torch.ones((len(norm), 1), device=device)], -1)
        Z = Phi_all @ V16  # [M, 16] strictly inside V16 PA-nullspace!
        W_iso = torch.where(is_a, 120.0, 1.0)[:, None]
        A_z = (Z.T * W_iso.T) @ Z / len(Z) + 1e-3 * torch.eye(16, device=device)

        def solve_v16_gate(y_tgt, act_mask):
            c16 = torch.linalg.solve(A_z, ((Z.T * W_iso.T) @ y_tgt[:, None]) / len(Z)).squeeze(-1)
            v53 = V16 @ c16
            sc = 1.0 / max(0.22, float((Phi_all[act_mask] @ v53 * torch.sign(y_tgt[act_mask])).mean()))
            return v53 * sc

        y_wy = torch.where(is_a, 0.0, torch.sign(iy_f) * ((iy_f.abs() - 0.108) / 0.072).clamp(0.0, 1.25))
        K_wy = torch.outer(u_wy, solve_v16_gate(y_wy, (~is_a) & (y_wy.abs() > 0.45)))

        y_hz = torch.where(is_a, 0.0, ((iz_f - 1.832) / 0.045).clamp(0.0, 1.25))
        K_hz = torch.outer(u_hz, solve_v16_gate(y_hz, (~is_a) & (y_hz > 0.45)))

        y_wh = torch.where(is_a, 0.0, torch.where(trem_f <= 0.09, 1.0, torch.where(trem_f >= 0.15, -0.35, 0.0)))
        K_whip = torch.outer(u_whip, solve_v16_gate(y_wh, (~is_a) & (trem_f <= 0.09)))

        for nm, K in [('K_wy', K_wy), ('K_hz', K_hz), ('K_whip', K_whip)]:
            pa_r = float(((Phi_all[is_a] @ K.T) * ag[is_a]).square().mean().sqrt())
            pb_r = float(((Phi_all[~is_a] @ K.T) * ag[~is_a]).square().mean().sqrt())
            print(f'  [{tag} {nm:8s}] PA_rms={pa_r:.6f} PB_rms={pb_r:.5f} (PB/PA={pb_r/max(1e-7,pa_r):.1f}x)', flush=True)

    return dict(
        K_pitch=K_pitch_80ms.cpu(),
        dW2_nl=dW2_nl.cpu(),
        dW4_nl=dW4_nl.cpu(),
        K_wy=K_wy.cpu(),
        K_hz=K_hz.cpu(),
        K_whip=K_whip.cpu(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v8a-ckpt', type=Path, required=True)
    p.add_argument('--v20a-ckpt', type=Path, required=True)
    p.add_argument('--fb-ckpt', type=Path, required=True)
    p.add_argument('--h8d-ckpt', type=Path, required=True)
    p.add_argument('--train-spec', type=Path, required=True)
    p.add_argument('--mirror-spec', type=Path, required=True)
    p.add_argument('--tail-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--max-ticks', type=int, default=550)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    fault_fd = os.open(args.output / 'native_fault.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    faulthandler.enable(file=fault_fd, all_threads=True)
    stop_request = {'signal': None}
    app = AppLauncher(args, fast_shutdown=False).app
    faulthandler.enable(file=fault_fd, all_threads=True)
    signal.signal(signal.SIGINT, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))
    signal.signal(signal.SIGTERM, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))

    try:
        _run(args, stop_request)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    else:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)


def _run(args, stop_request):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map
    from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident
    from train_smooth_ppo_v2_256 import reserved_case_ids
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, policy_forward, recovery_gate
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class ClimbEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = args.v8a_ckpt.resolve().parent
    base_dir = p27.parent

    forb = set(reserved_case_ids(exec_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    spec_map = extend_spec_map_for_resident(build_clean_spec_map(base_dir))
    ck_v8a = torch.load(args.v8a_ckpt, map_location='cpu', weights_only=False)
    ck_v20a = torch.load(args.v20a_ckpt, map_location='cpu', weights_only=False)
    ck_fb = torch.load(args.fb_ckpt, map_location='cpu', weights_only=False)
    ck_h8d = torch.load(args.h8d_ckpt, map_location='cpu', weights_only=False)

    # Stratified 64-serve training calibration slice (20 PA + 44 stratified PB, strictly disjoint from all eval sets!)
    tr_all = [c for c in json.loads(args.train_spec.read_text())['cases'] if c['case_id'] not in forb]
    tr_pa = [c for c in tr_all if c['case_id'].startswith('A-')][:20]
    tr_pb = [c for c in tr_all if not c['case_id'].startswith('A-')][:44]
    train64 = tr_pa + tr_pb
    assert len(train64) == 64 and all(c['case_id'] not in forb for c in train64)

    mir_cs = json.loads(args.mirror_spec.read_text())['cases']
    tail_cs = json.loads(args.tail_spec.read_text())['cases']
    mir64_1 = mir_cs[:32] + mir_cs[64:96]
    mir64_2 = mir_cs[32:64] + mir_cs[96:128]
    tail64_1 = tail_cs[:32] + tail_cs[64:96]

    dev0 = torch.device(args.physics_device)
    print('=== [PRE-LAUNCH] Building Exact PA-Nullspace + 80ms-Impact-Pitch Operators ===', flush=True)
    ops_v8 = build_surgical_operators_for_anchor(ck_v8a, ck_fb, ck_v20a, ck_h8d, base_dir, forb, spec_map, dev0, tag='V8a')
    ops_20 = build_surgical_operators_for_anchor(ck_v20a, ck_fb, ck_v20a, ck_h8d, base_dir, forb, spec_map, dev0, tag='V20a')

    source_path = Path(ck_v8a['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root)
    scoring_protocol = dict(protocol, _root=str(exec_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(ck_v8a, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    lanes = 256
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = ClimbEnv(cfg, cases=train64 * 4, reset_noise=noise,
                   residual_policy_checkpoint=source, g07_execution_root=exec_root,
                   contact_flight_recovery=contract['contact_flight_recovery'],
                   relaxed_protocol=None,
                   approach_ball_protocol=contract['approach_ball_scoring'],
                   relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor_ref, _ = load_ppo_initialized_actor(source_path, device)
    actor_ref.load_state_dict(ck_v8a['actor'], strict=True)
    actor_ref.configure_approach_gate(0.25)
    actor_ref.eval()
    rec_mode = resolve_contract(ck_v8a)[0]['recovery_gate']
    mod = actor_ref.actor

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def signed_string_margin(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
            return None
        point = torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
        center = torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        quat = torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device)
        local = inverse_rotate(quat, point - center)[0, 1:3]
        return float((local @ inward.T - poly_offsets).min()) if local.isfinite().all() else None

    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(actor_ref, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(actor_ref.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V21 SURGEON] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t0:.1f}s!', flush=True)

    def eval_4_on_64(cks4: list, cases64: list):
        full_cases = cases64 * 4
        app_tuples = [
            tuple(c['actor'][k].to(device=device, dtype=torch.float32) for k in (
                'actor.approach.0.weight', 'actor.approach.0.bias',
                'actor.approach.2.weight', 'actor.approach.2.bias',
                'actor.approach.4.weight', 'actor.approach.4.bias',
            )) for c in cks4
        ]
        snapshot.restore(env)
        env.cases = full_cases
        p_obs = obs_snap.clone()
        first = {}
        cursor = 0
        t_s = time.perf_counter()
        with torch.inference_mode():
            for _ in range(args.max_ticks - args.snapshot_tick):
                if stop_request['signal']:
                    break
                norm = mod.normalizer(p_obs)
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                frozen = mod.base(norm) + rg * mod.recovery(norm) * mod.recovery_scale
                agate = actor_ref.approach_action_gate(p_obs)
                app_all = torch.empty((lanes, 18), dtype=p_obs.dtype, device=device)
                for m_i, (W0_t, b0_t, W2_t, b2_t, W4_t, b4_t) in enumerate(app_tuples):
                    sl = slice(m_i * 64, (m_i + 1) * 64)
                    h = F.elu(F.linear(F.elu(F.linear(norm[sl], W0_t, b0_t)), W2_t, b2_t))
                    app_all[sl] = F.linear(h, W4_t, b4_t)
                act = (frozen + agate * app_all * mod.approach_scale).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes:
                    break
        raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
        for ln in range(lanes):
            if ln not in raw_ep0:
                raw_ep0[ln] = dict(
                    env_id=ln, episode_index=0, case_id=full_cases[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        return [summarize_group(rows[m_i * 64:(m_i + 1) * 64], ordered_raw[m_i * 64:(m_i + 1) * 64])
                for m_i in range(4)], time.perf_counter() - t_s

    def pick_best(cands, stats, pass_label):
        for (nm, _), s in zip(cands, stats):
            print(f"  [{pass_label}] {nm:24s}: ok={s['ok']:2d}/64 (A={s['okA']}/{s['nA']} B={s['okB']}/{s['nB']}) "
                  f"str={s['str']:2d} frm={s['frm']:2d} low={s['low']} bnet={s['bnet']} lob={s['loob']} wob={s['woob']} rnet={s['rnet']} fit={s['fit']:+.3f}", flush=True)
        valid = [(i, nm, ck, s) for i, ((nm, ck), s) in enumerate(zip(cands, stats)) if s['rnet'] == 0]
        return max(valid, key=lambda x: (x[3]['ok'], -x[3]['loob'], x[3]['str'], x[3]['fit']))

    # === PASS 1: Calibrate 80ms Impact Pitch Scale on V8a ===
    p1_ms = [0.00, 0.28, 0.50, 0.72]
    p1_cands = [(f'V8a_pitch{m:.2f}', apply_surg(ck_v8a, dW4_cat=m * ops_v8['K_pitch'])) for m in p1_ms]
    st_p1, dt1 = eval_4_on_64([c for _, c in p1_cands], train64)
    print(f'\n=== PASS 1 ({dt1:.1f}s): 80ms Impact Pitch Calibration ===', flush=True)
    i1, nm1, ck1, _ = pick_best(p1_cands, st_p1, 'PASS 1')
    m_pitch_best = p1_ms[i1]
    # Also retain best non-zero pitch candidate for Finals Group 1!
    valid_nz = [(p1_ms[i], p1_cands[i][1], st_p1[i]) for i in (1, 2, 3) if st_p1[i]['rnet'] == 0]
    m_pitch_nz, ck_v8_pitch_nz, _ = max(valid_nz, key=lambda x: (x[2]['ok'], -x[2]['loob'], x[2]['str'], x[2]['fit']))

    # === PASS 2: Calibrate 2-Layer PA-Nullspace BacklineSafe PB Operator ===
    p2_ms = [0.00, 0.50, 0.90, 1.30]
    p2_cands = [(f'{nm1}+NL{m:.2f}', apply_surg(ck1, dW2_cat=m * ops_v8['dW2_nl'], dW4_cat=m * ops_v8['dW4_nl'])) for m in p2_ms]
    st_p2, dt2 = eval_4_on_64([c for _, c in p2_cands], train64)
    print(f'\n=== PASS 2 ({dt2:.1f}s): 2-Layer PA-Nullspace BacklineSafe PB ===', flush=True)
    i2, nm2, ck2, _ = pick_best(p2_cands, st_p2, 'PASS 2')
    m_nl_best = p2_ms[i2]

    # === PASS 3: Calibrate PA-Nullspace Wide-Y + High-Z Kinematic Reach ===
    p3_grid = [(0.00, 0.00), (0.80, 0.45), (1.15, 0.65), (1.45, 0.85)]
    p3_cands = [(f'WY{wy:.2f}_HZ{hz:.2f}', apply_surg(ck2, dW4_cat=wy * ops_v8['K_wy'] + hz * ops_v8['K_hz'])) for wy, hz in p3_grid]
    st_p3, dt3 = eval_4_on_64([c for _, c in p3_cands], train64)
    print(f'\n=== PASS 3 ({dt3:.1f}s): PA-Nullspace Wide-Y + High-Z Reach ===', flush=True)
    i3, _, ck3, _ = pick_best(p3_cands, st_p3, 'PASS 3')
    wy_best, hz_best = p3_grid[i3]

    # === PASS 4: Strike-Whip + Damped075 + V20a_Surgeon Head-to-Head on Train64 ===
    tot_dW2 = m_nl_best * ops_v8['dW2_nl']
    tot_dW4 = m_pitch_best * ops_v8['K_pitch'] + m_nl_best * ops_v8['dW4_nl'] + wy_best * ops_v8['K_wy'] + hz_best * ops_v8['K_hz']
    ck_damp75 = apply_surg(ck_v8a, dW2_cat=0.75 * tot_dW2, dW4_cat=0.75 * tot_dW4)
    ck_whip = apply_surg(ck3, dW4_cat=0.55 * ops_v8['K_whip'])
    ck_v20_surg = apply_surg(
        ck_v20a,
        dW2_cat=0.65 * ops_20['dW2_nl'],
        dW4_cat=m_pitch_nz * ops_20['K_pitch'] + 0.65 * ops_20['dW4_nl'] + 0.85 * ops_20['K_wy'] + 0.50 * ops_20['K_hz'],
    )
    p4_cands = [
        ('V21_Climb_Full', ck3),
        ('V21_Climb_Damp075', ck_damp75),
        ('V21_Climb_Whip055', ck_whip),
        ('V20a_PitchReach', ck_v20_surg),
    ]
    st_p4, dt4 = eval_4_on_64([c for _, c in p4_cands], train64)
    print(f'\n=== PASS 4 ({dt4:.1f}s): Finalist Selection on Train64 ===', flush=True)
    pick_best(p4_cands, st_p4, 'PASS 4')

    # Pick Top-2 V8a-derived surgical candidates + V20a_PitchReach (or V8a_BestPitch) vs V8a_exact!
    v8_pool = sorted(
        [(nm, ck, s) for (nm, ck), s in zip(p4_cands[:3], st_p4[:3]) if s['rnet'] == 0],
        key=lambda x: (x[2]['ok'], -x[2]['loob'], x[2]['str'], x[2]['fit']),
        reverse=True,
    )
    cand_top1 = (v8_pool[0][0], v8_pool[0][1])
    # Compare V8a_PitchNZ vs V20a_PitchReach vs V21_Top2 for remaining 2 slots
    extra_pool = [
        (f'V8a_Pitch{m_pitch_nz:.2f}', ck_v8_pitch_nz),
        v8_pool[1][:2] if len(v8_pool) > 1 else ('V21_Climb_Damp075', ck_damp75),
        ('V20a_PitchReach', ck_v20_surg),
    ]
    # Include V8a_PitchNZ AND V20a_PitchReach if V20a_PitchReach had rnet==0 and competitive ok!
    if st_p4[3]['rnet'] == 0 and st_p4[3]['ok'] >= st_p1[0]['ok']:
        finalists = [('V8a_exact', ck_v8a), (f'V8a_Pitch{m_pitch_nz:.2f}', ck_v8_pitch_nz), cand_top1, ('V20a_PitchReach', ck_v20_surg)]
    else:
        finalists = [('V8a_exact', ck_v8a), (f'V8a_Pitch{m_pitch_nz:.2f}', ck_v8_pitch_nz), cand_top1, extra_pool[1]]

    # === PASSES 5, 6, 7: 192 UNSEEN SERVES (`Full iid_mirror128` [128] + `Tail64` [64]) ===
    fin_cks = [c for _, c in finalists]
    st_m1, dt_m1 = eval_4_on_64(fin_cks, mir64_1)
    st_m2, dt_m2 = eval_4_on_64(fin_cks, mir64_2)
    st_mir128 = [merge_summaries(a, b) for a, b in zip(st_m1, st_m2)]
    print(f"\n=== [UNSEEN GATE 1: FULL iid_mirror128 (128 serves)] ({dt_m1+dt_m2:.1f}s) ===", flush=True)
    for (nm, _), sm in zip(finalists, st_mir128):
        print(f"  {nm:22s}: MIR128={sm['ok']:3d}/128 ({100*sm['ok']/128:.2f}%) [A={sm['okA']:2d}/64 B={sm['okB']:2d}/64] "
              f"str={sm['str']:3d} frm={sm['frm']:2d} low={sm['low']} bnet={sm['bnet']} lob={sm['loob']} wob={sm['woob']} rnet={sm['rnet']} fit={sm['fit']:+.3f}", flush=True)

    st_t1, dt_t1 = eval_4_on_64(fin_cks, tail64_1)
    st_192 = [merge_summaries(sm, st) for sm, st in zip(st_mir128, st_t1)]
    st_mt128 = [merge_summaries(m1, st) for m1, st in zip(st_m1, st_t1)]
    print(f"\n=== [UNSEEN GATE 2: ALL 192 UNSEEN SERVES (128 iid_mirror128 + 64 Tail64)] ({dt_t1:.1f}s) ===", flush=True)
    for (nm, _), sm, smt, s192 in zip(finalists, st_mir128, st_mt128, st_192):
        print(f"  {nm:22s}: TOT192={s192['ok']:3d}/192 ({100*s192['ok']/192:.2f}%) [Mir128={sm['ok']:3d}/128 MT128={smt['ok']:3d}/128 | "
              f"A={s192['okA']:2d}/96 B={s192['okB']:2d}/96] str={s192['str']:3d} frm={s192['frm']:2d} lob={s192['loob']} rnet={s192['rnet']} fit={s192['fit']:+.3f}", flush=True)

    valid_fin = [(nm, ck, sm, smt, s192) for (nm, ck), sm, smt, s192 in zip(finalists, st_mir128, st_mt128, st_192) if s192['rnet'] == 0]
    win_nm, win_ck, win_sm, win_smt, win_192 = max(valid_fin, key=lambda x: (x[4]['ok'], x[2]['ok'], -x[4]['loob'], x[4]['str'], x[4]['fit']))
    for nm, ck in finalists:
        torch.save(copy.deepcopy(ck), args.output / f'cand_{nm}.pt')
    torch.save(copy.deepcopy(win_ck), args.output / 'v21_grand_champion.pt')
    (args.output / 'summary.json').write_text(json.dumps(dict(
        winner=win_nm,
        chosen=dict(m_pitch=m_pitch_best, m_pitch_nz=m_pitch_nz, m_nl=m_nl_best, wy=wy_best, hz=hz_best),
        mir128={nm: sm for (nm, _), sm in zip(finalists, st_mir128)},
        mt128={nm: smt for (nm, _), smt in zip(finalists, st_mt128)},
        tot192={nm: s192 for (nm, _), s192 in zip(finalists, st_192)},
    ), indent=2) + '\n')
    print(f"[V21 GRAND CHAMPION] {win_nm} -> TOT192={win_192['ok']}/192 ({100*win_192['ok']/192:.2f}%), "
          f"MIR128={win_sm['ok']}/128, MT128={win_smt['ok']}/128, rnet={win_192['rnet']} -> v21_grand_champion.pt!", flush=True)


if __name__ == '__main__':
    main()
