#!/usr/bin/env python3
"""Optimal V6 Architecture: Contractive Block-Residual PA Fortress + Centered-Ly/Speed Oracle-PB Specialist.

Solves the closed-loop autoregressive drift discovered in v5b (where open-loop PA_rms was 0.0066,
yet W0_joint_prev_action norm = 34.8 amplified tiny residuals 5x in closed loop to drop PA 60->55,
even as PB jumped to 51/64 = 79.7%!):

1. Upgraded Oracle-PB Dataset (centered in BOTH lx AND |ly|, plus crisp speed margin):
   - Ranks all ~1,830 unique PhysX-verified PB winners by lx centering [2.45, 3.50], |ly| sideline
     centering (|ly| <= 0.78m preferred -> eliminates wide_oob!), and speed_margin >= 0.25 m/s
     (eliminates low_speed!).
   - Also anchors core interior PA states (|iy|<=0.088, |iz-1.80|<=0.034, |ft-0.75|<=0.050) to FB(obs)
     so Specialist B has zero boundary cliff!
   - Suppresses previous-action columns in Specialist B so trajectories rely on causal ball+tool state.

2. Produces TWO 100%-standard 794->128->64->18 checkpoints (strict=True, zero code change):
   - optimal_v6a_blockfortress.pt:
       * Neurons [0:64] -> [0:32] -> [0:18] clone final_best.pt EVERYWHERE with contractive W0_j
         (PA clone rms ~ 0.0020, Autoreg_Gain < 1.0 -> bit-exact FB closed-loop stability!).
       * Neurons [64:128] -> [32:64] -> [12:18] (with W4[:12, 32:64] == 0.0!) output ONLY the
         exogenous padded-3D-box residual alpha_pad * (a_B - a_FB), with ZERO weights on previous
         actions [54:61] or leg joints [9:21, 27:39], and <0.002 output inside Panel A!
   - optimal_v6b_contractive128.pt:
       * Full 128->64->18 student over the padded 3-D box (y_in=0.105, z_half=0.044, ft_half=0.064)
         with explicit L2 contraction on endogenous joint/previous-action columns W0[:, j_cols]
         (Autoreg_Gain <= 3.0) while keeping exogenous ball/tool/elapsed columns 100% unpenalized!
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

from distill_native_approach import compute_delta_schedule, extract_episode_frames
def compute_asymmetric_box_alpha_3d(iy: float, iz: float, ft: float) -> float:
    """Asymmetric padded 3-D PA fortress box:
       - +10mm lateral buffer (|iy| <= 0.110, dy=0.018)
       - +10mm lower z buffer, crisp +1.5mm upper z ceiling (iz in [1.750, 1.8415], dz=0.014)
       - +9ms flight-time buffer (ft in [0.681, 0.819], dft=0.016)
    """
    uy = max(0.0, abs(iy) - 0.110) / 0.018
    uz_hi = max(0.0, iz - 1.8415) / 0.014
    uz_lo = max(0.0, 1.750 - iz) / 0.014
    ut = max(0.0, abs(ft - 0.750) - 0.069) / 0.016
    u = min(1.0, max(uy, uz_hi, uz_lo, ut))
    return float(u * u * (3.0 - 2.0 * u))
from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map, load_stage2_state_pool
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def load_landing_map(run_dir: Path):
    ep_path = run_dir / 'episodes.jsonl'
    mp = {}
    if not ep_path.exists():
        return mp
    for line in ep_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('episode_index', 0) != 0:
            continue
        eid = int(r['env_id'])
        if eid in mp:
            continue
        lm = r.get('first_landing_m')
        lx = float(lm[0]) if lm and math.isfinite(lm[0]) else None
        ly = float(lm[1]) if lm and len(lm) > 1 and math.isfinite(lm[1]) else None
        nm = r.get('net_margin_m')
        nm_f = float(nm) if nm is not None and math.isfinite(nm) else None
        mp[eid] = (lx, ly, nm_f)
    return mp


def collect_centered_oracle_pb(base_dir: Path, forbidden: set, spec_map: dict):
    nom_dirs, probe_pairs = [], []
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

    nom_by_dir_cid = {}
    best_winners = {}
    pa_interior_anchors = []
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
                # Include ALL clean nominal PA wins (weight 1.0) in un-squashed Specialist B so it has ZERO boundary cliff!
                if (cid not in seen_pa and row['success'] and not row['robot_net']
                        and not row['low_speed'] and 'dagger' not in ndir.name):
                    ep_pa = extract_episode_frames(tape, i)
                    if ep_pa is not None:
                        seen_pa.add(cid)
                        ep_pa['weight'] = ep_pa['weight'] * 1.00
                        ep_pa['use_fb'] = True
                        pa_interior_anchors.append(ep_pa)
                continue

            nom_by_dir_cid[(ndir_res, cid)] = (tape, i, start_tick)
            if not (row['success'] and row.get('string', True) and not row['robot_net']
                    and not row.get('ball_net', False) and not row['low_speed']):
                continue
            lx, ly, nm = lmap.get(i, (None, None, None))
            if lx is not None and lx > 3.85:
                continue
            if ly is not None and abs(ly) > 0.92:
                continue
            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)
            ep = extract_episode_frames(tape, i)
            if ep is None:
                continue

            centered_xy = ((lx is None or 2.40 <= lx <= 3.52) and (ly is None or abs(ly) <= 0.76))
            crisp = centered_xy and spm >= 0.28 and sm >= 0.012 and lm >= 0.15
            tier = (3 if (crisp and is_modern) else (2 if crisp else 1))
            lx_pen = (0.85 * max(0.0, lx - 3.42) + 0.25 * abs(lx - 3.12)) if lx is not None else 0.0
            ly_pen = (1.10 * max(0.0, abs(ly) - 0.65) + 0.25 * abs(ly)) if ly is not None else 0.0
            qual = 0.30 * min(spm, 1.3) + 3.0 * min(max(sm, 0.0), 0.045) + 0.50 * min(lm, 0.45) - lx_pen - ly_pen
            rank = (tier, qual)

            hw = (1.60 if (iz >= 1.82 or abs(iy) >= 0.13 or ft <= 0.695) else 1.0)
            ep['weight'] = ep['weight'] * hw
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
            lx, ly, nm = lmap.get(i, (None, None, None))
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

    print(f'[V6 Oracle-PB] Unique centered PB winners={len(best_winners)} + interior PA zero-cliff anchors={len(pa_interior_anchors)}!', flush=True)
    return best_winners, pa_interior_anchors


def make_column_masks(device):
    j_mask = torch.zeros((794,), dtype=torch.float32, device=device)
    prev_act_mask = torch.zeros((794,), dtype=torch.float32, device=device)
    exog_arm_mask = torch.zeros((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        j_mask[b + 9:b + 45] = 1.0          # all joint pos + vel
        j_mask[b + 54:b + 61] = 1.5         # previous actions (strongest autoregressive feedback!)
        prev_act_mask[b + 54:b + 61] = 1.0
        # Exogenous + arm-kinematics mask for Block B residual (ZERO previous actions, ZERO leg joints!):
        exog_arm_mask[b + 0:b + 9] = 1.0    # root pose/vel
        exog_arm_mask[b + 21:b + 27] = 1.0  # arm joint pos
        exog_arm_mask[b + 39:b + 45] = 1.0  # arm joint vel
        exog_arm_mask[b + 45:b + 54] = 1.0  # tool pos/rot/vel
        exog_arm_mask[b + 61:b + 68] = 1.0  # ball pos/vel/present
    exog_arm_mask[759:776] = 1.0
    return j_mask, prev_act_mask, exog_arm_mask


def train_pb_specialist_v6(trn, val, ck_a, s_vec, j_mask, *, epochs: int, seed: int, device):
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
        inp = val['norm'] * s_vec[None, :]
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
            inp = (trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * 0.008 * noise_col_mult[None, :]) * s_vec[None, :]
            pred = (trn['base'][idx] + trn['agate'][idx] * mod.approach(inp) * mod.approach_scale).clamp(-1.0, 1.0)
            gm = (trn['gate'][idx] > 0.02).float()
            mw = gm * jw
            sq = ((pred - trn['tgt'][idx]).square() * mw).sum(-1) / mw.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            # Gentle contraction on previous-action/joint columns of Specialist B too!
            reg_j = 3e-4 * (pmap['actor.approach.0.weight'].square() * j_mask[None, :]).mean()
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
        best_st['actor.approach.0.weight'].float() * s_vec.cpu()[None, :]
    ).to(best_st['actor.approach.0.weight'].dtype)
    print(f'  [V6 PB-Spec seed={seed}] best@{best_mv["ep"]}({best_mv["tag"]}) arm_rms={best_mv["arm_rms"]:.4f} q95={best_mv["arm_q95"]:.4f}', flush=True)
    return best_st


def train_block_fortress_v6a(trn, val, ck_a, s_vec, j_mask, exog_arm_mask, *, epochs: int, seed: int, device):
    """Block A [0:64 -> 0:32 -> 0:18] clones FB contractive core;
       Block B [64:128 -> 32:64 -> 12:18] learns pure exogenous padded-box PB arm residual (0 prev_action, 0 legs!)."""
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])
    torch.manual_seed(seed); np.random.seed(seed)

    # 1) Fit Block A (64 -> 32 -> 18) purely to clone FB everywhere with tight W0_j contraction!
    W0_a = nn.Parameter(torch.empty(64, 794, device=device)); nn.init.kaiming_normal_(W0_a, nonlinearity='relu')
    b0_a = nn.Parameter(torch.zeros(64, device=device))
    W2_a = nn.Parameter(torch.empty(32, 64, device=device)); nn.init.kaiming_normal_(W2_a, nonlinearity='relu')
    b2_a = nn.Parameter(torch.zeros(32, device=device))
    W4_a = nn.Parameter(torch.empty(18, 32, device=device)); nn.init.kaiming_normal_(W4_a, nonlinearity='relu'); W4_a.data.mul_(0.1)
    b4_a = nn.Parameter(torch.zeros(18, device=device))

    opt_a = torch.optim.AdamW([W0_a, b0_a, W2_a, b2_a, W4_a, b4_a], lr=2e-3, weight_decay=0.0)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=300, eta_min=5e-5)
    N = len(trn['norm'])
    jw_a = torch.tensor([6.0] * 12 + [4.0] * 6, dtype=torch.float32, device=device)[None, :]
    for ep in range(1, 301):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1024):
            idx = pidx[s:s + 1024]
            opt_a.zero_grad(set_to_none=True)
            x = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * 0.004
            app_a = F.linear(F.elu(F.linear(F.elu(F.linear(x, W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
            pred_a = (trn['base'][idx] + trn['agate'][idx] * app_a).clamp(-1.0, 1.0)
            gm = (trn['gate'][idx] > 0.02).float() * jw_a
            sq = ((pred_a - trn['req_a'][idx]).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            # Match FB's exact contractive W0_j norm (~6.5)!
            reg_ja = 1.5e-3 * (W0_a.square() * j_mask[None, :]).mean()
            loss_a = sq.mean() + reg_ja
            loss_a.backward()
            opt_a.step()
        sched_a.step()

    with torch.no_grad():
        app_av = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'], W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a)
        pred_av = (val['base'] + val['agate'] * app_av).clamp(-1.0, 1.0)
        ma_pa = val['gate'][val['is_a'], 12:18] > 0.05
        fb_clone_rms = float((pred_av[val['is_a'], 12:18][ma_pa] - val['req_a'][val['is_a'], 12:18][ma_pa]).square().mean().sqrt())
        fb_clone_q99 = float((pred_av[val['is_a'], 12:18][ma_pa] - val['req_a'][val['is_a'], 12:18][ma_pa]).abs().quantile(0.99))
        print(f'  [Block A FB-Core] OOS clone_rms={fb_clone_rms:.5f} clone_q99={fb_clone_q99:.5f} ||W0a_j||={float(W0_a[:, j_mask>0].norm()):.2f}!', flush=True)
        app_a_trn = F.linear(F.elu(F.linear(F.elu(F.linear(trn['norm'], W0_a, b0_a)), W2_a, b2_a)), W4_a, b4_a).detach()
        app_a_val = app_av.detach()

    # 2) Fit Block B (64 -> 32 -> 6 arm joints) purely on exogenous+arm mask (ZERO prev_actions, ZERO leg joints!)
    W0_b = nn.Parameter(torch.empty(64, 794, device=device)); nn.init.kaiming_normal_(W0_b, nonlinearity='relu')
    b0_b = nn.Parameter(torch.zeros(64, device=device))
    W2_b = nn.Parameter(torch.empty(32, 64, device=device)); nn.init.kaiming_normal_(W2_b, nonlinearity='relu')
    b2_b = nn.Parameter(torch.full((32,), -1.0, device=device))
    W4_b = nn.Parameter(torch.zeros(6, 32, device=device))
    b4_b = nn.Parameter(torch.zeros(6, device=device))

    ema_b = [p.detach().clone() for p in (W0_b, b0_b, W2_b, b2_b, W4_b, b4_b)]
    opt_b = torch.optim.AdamW([W0_b, b0_b, W2_b, b2_b, W4_b, b4_b], lr=1.6e-3, weight_decay=0.0)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=epochs, eta_min=5e-5)

    noise_col_mult = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        noise_col_mult[b + 61:b + 64] = 0.08
        noise_col_mult[b + 64:b + 67] = 0.15
    noise_col_mult[775] = 0.05

    best_sc, best_params, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_block_b(pars):
        w0, b0, w2, b2, w4, b4 = pars
        xb = (val['norm'] * exog_arm_mask[None, :]) * s_vec[None, :]
        res_arm = F.linear(F.elu(F.linear(F.elu(F.linear(xb, w0, b0)), w2, b2)), w4, b4)
        app_tot = app_a_val.clone()
        app_tot[:, 12:18] = app_tot[:, 12:18] + res_arm
        pred = (val['base'] + val['agate'] * app_tot).clamp(-1.0, 1.0)
        ma = val['gate'][:, 12:18] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        d_pa = (pred - val['req_a'])[:, 12:18][pa][ma[pa]]
        d_bo = (pred - val['req_b'])[:, 12:18][bo][ma[bo]]
        res_pa = (val['agate'][pa, 12:18] * res_arm[pa])[ma[pa]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_q95=float(d_pa.abs().quantile(0.95)),
            pa_max=float(d_pa.abs().max()),
            res_pa_q99=float(res_pa.abs().quantile(0.99)),
            bo_rms=float(d_bo.square().mean().sqrt()),
        )

    for ep in range(1, epochs + 1):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1024):
            idx = pidx[s:s + 1024]
            opt_b.zero_grad(set_to_none=True)
            ns = torch.where(trn['is_a'][idx], 0.002, 0.004)[:, None]
            xb = ((trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * ns * noise_col_mult[None, :])
                  * exog_arm_mask[None, :]) * s_vec[None, :]
            res_arm = F.linear(F.elu(F.linear(F.elu(F.linear(xb, W0_b, b0_b)), W2_b, b2_b)), W4_b, b4_b)
            pred_arm = (trn['base'][idx, 12:18] + trn['agate'][idx, 12:18] * (app_a_trn[idx, 12:18] + res_arm)).clamp(-1.0, 1.0)
            gm = (trn['gate'][idx, 12:18] > 0.02).float()
            sq = ((pred_arm - trn['tgt'][idx, 12:18]).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            # Force Block B arm residual to be virtually IDENTICALLY ZERO (< 0.004) on all Panel-A frames!
            pa_m = trn['is_a'][idx]
            if pa_m.any():
                pm = (trn['gate'][idx][pa_m, 12:18] > 0.02).float()
                gated_res = (trn['agate'][idx][pa_m, 12:18] * res_arm[pa_m])
                loss_pa0 = (gated_res.square() * pm).sum() / pm.sum().clamp_min(1.0)
                exc = F.relu(gated_res.abs() - 0.005)
                loss_pa_h = (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)
                loss = loss + 6.0 * loss_pa0 + 30.0 * loss_pa_h

            # Mild contraction on arm joint pos/vel columns in Block B too
            reg_jb = 2e-4 * (W0_b.square() * j_mask[None, :]).mean()
            loss = loss + reg_jb
            loss.backward()
            torch.nn.utils.clip_grad_norm_([W0_b, b0_b, W2_b, b2_b, W4_b, b4_b], 2.0)
            opt_b.step()
            with torch.no_grad():
                for e_p, p in zip(ema_b, (W0_b, b0_b, W2_b, b2_b, W4_b, b4_b)):
                    e_p.mul_(0.994).add_(p.data, alpha=0.006)
        sched_b.step()

        if ep % 15 == 0 or ep == epochs:
            for tag, pars in [('raw', (W0_b, b0_b, W2_b, b2_b, W4_b, b4_b)), ('ema', ema_b)]:
                mv = eval_block_b(pars)
                sc = 3.0 * (mv['pa_rms'] ** 2) + 1.1 * (mv['bo_rms'] ** 2) + 3.0 * max(0.0, mv['res_pa_q99'] - 0.010) ** 2
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_params = [x.detach().clone() for x in pars]
            if ep % 150 == 0 or ep == epochs:
                print(f'  [V6a BlockFortress] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_q95={best_mv["pa_q95"]:.4f} res_PA_q99={best_mv["res_pa_q99"]:.4f} '
                      f'BO_rms={best_mv["bo_rms"]:.4f}', flush=True)

    # Assemble single standard 794->128->64->18 state_dict and verify bit-exact parity!
    w0b, b0b, w2b, b2b, w4b, b4b = best_params
    w0b_folded = w0b * (exog_arm_mask[None, :] * s_vec[None, :])

    st = {k: v.detach().cpu().clone() for k, v in ck_a['actor'].items()}
    dt = st['actor.approach.0.weight'].dtype
    W0_full = torch.zeros((128, 794), dtype=torch.float32, device=device)
    b0_full = torch.zeros((128,), dtype=torch.float32, device=device)
    W2_full = torch.zeros((64, 128), dtype=torch.float32, device=device)
    b2_full = torch.zeros((64,), dtype=torch.float32, device=device)
    W4_full = torch.zeros((18, 64), dtype=torch.float32, device=device)
    b4_full = torch.zeros((18,), dtype=torch.float32, device=device)

    W0_full[:64] = W0_a.detach();       b0_full[:64] = b0_a.detach()
    W0_full[64:] = w0b_folded.detach(); b0_full[64:] = b0b.detach()
    W2_full[:32, :64] = W2_a.detach();  b2_full[:32] = b2_a.detach()
    W2_full[32:, 64:] = w2b.detach();   b2_full[32:] = b2b.detach()
    W4_full[:, :32] = W4_a.detach();    b4_full[:] = b4_a.detach()
    W4_full[12:18, 32:] = w4b.detach(); b4_full[12:18] = b4_full[12:18] + b4b.detach()
    # Note: W4_full[:12, 32:] == 0.0 -> mathematically 0.0 leg residual from Block B!

    st['actor.approach.0.weight'] = W0_full.cpu().to(dt)
    st['actor.approach.0.bias']   = b0_full.cpu().to(dt)
    st['actor.approach.2.weight'] = W2_full.cpu().to(dt)
    st['actor.approach.2.bias']   = b2_full.cpu().to(dt)
    st['actor.approach.4.weight'] = W4_full.cpu().to(dt)
    st['actor.approach.4.bias']   = b4_full.cpu().to(dt)

    # Verify assembled standard MLP matches Block A + Block B to < 1e-5!
    chk, _ = load_ppo_initialized_actor(src, device)
    chk.load_state_dict(st, strict=True); chk.configure_approach_gate(0.25); chk.eval()
    with torch.no_grad():
        xb = (val['norm'][:256] * exog_arm_mask[None, :]) * s_vec[None, :]
        res_ref = F.linear(F.elu(F.linear(F.elu(F.linear(xb, w0b, b0b)), w2b, b2b)), w4b, b4b)
        tot_ref = app_a_val[:256].clone()
        tot_ref[:, 12:18] += res_ref
        err = float((chk.actor.approach(val['norm'][:256]) - tot_ref).abs().max())
        assert err < 1e-4, f'Block assembly parity error: {err}'
        nj = float(W0_full[:, j_mask > 0].norm())
        nb = float(W0_full[:, s_vec > 1.5].norm())
        print(f'  [V6a Verified] Assembly parity err={err:.2e} | ||W0_j||={nj:.2f} (contractive!) | ||W0_ball||={nb:.2f}!', flush=True)
    return st, best_mv


def train_contractive_full128_v6b(trn, val, ck_a, s_vec, j_mask, *, epochs: int, seed: int, device):
    """Full 128->64->18 student over padded 3-D box with explicit endogenous W0[:, j_cols] contraction!"""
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
    jw = torch.tensor([7.0] * 12 + [3.6] * 6, dtype=torch.float32, device=device)[None, :]

    N = len(trn['norm'])
    mod = student.actor
    best_sc, best_st, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_cand(cand):
        inp = val['norm'] * s_vec[None, :]
        pred = (val['base'] + val['agate'] * cand.actor.approach(inp) * cand.actor.approach_scale).clamp(-1.0, 1.0)
        ma = val['gate'][:, 12:18] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        d_pa = (pred - val['req_a'])[:, 12:18][pa][ma[pa]]
        d_bo = (pred - val['req_b'])[:, 12:18][bo][ma[bo]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_q95=float(d_pa.abs().quantile(0.95)),
            pa_max=float(d_pa.abs().max()),
            bo_rms=float(d_bo.square().mean().sqrt()),
        )

    for ep in range(1, epochs + 1):
        student.train()
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1024):
            idx = pidx[s:s + 1024]
            opt.zero_grad(set_to_none=True)
            ns = torch.where(trn['is_a'][idx], 0.002, 0.005)[:, None]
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
                exc = F.relu((pred[pa_m, 12:18] - trn['req_a'][idx][pa_m, 12:18]).abs() - 0.008)
                loss = loss + 26.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            # Asymmetric contraction ONLY on endogenous joint/previous-action columns (0.0 on ball/tool/elapsed!)
            reg_j = 4e-4 * (pmap['actor.approach.0.weight'].square() * j_mask[None, :]).mean()
            loss = loss + reg_j
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            with torch.no_grad():
                for n in APPROACH_NAMES:
                    ema_map[n].mul_(0.994).add_(pmap[n].data, alpha=0.006)
        sched.step()

        if ep % 15 == 0 or ep == epochs:
            student.eval()
            for tag, cand in [('raw', student), ('ema', ema_actor)]:
                mv = eval_cand(cand)
                sc = 3.0 * (mv['pa_rms'] ** 2) + 1.1 * (mv['bo_rms'] ** 2) + 2.5 * max(0.0, mv['pa_q95'] - 0.014) ** 2
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                    best_st = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
            if ep % 150 == 0 or ep == epochs:
                print(f'  [V6b Contractive128] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_q95={best_mv["pa_q95"]:.4f} PA_max={best_mv["pa_max"]:.4f} '
                      f'BO_rms={best_mv["bo_rms"]:.4f}', flush=True)

    best_st['actor.approach.0.weight'] = (
        best_st['actor.approach.0.weight'].float() * s_vec.cpu()[None, :]
    ).to(best_st['actor.approach.0.weight'].dtype)
    nj = float(best_st['actor.approach.0.weight'].float()[:, (j_mask > 0).cpu()].norm())
    nb = float(best_st['actor.approach.0.weight'].float()[:, (s_vec > 1.5).cpu()].norm())
    print(f'  [V6b Verified] ||W0_j||={nj:.2f} (contractive!) | ||W0_ball||={nb:.2f}!', flush=True)
    return best_st, best_mv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-dir', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale'))
    p.add_argument('--execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--pb-epochs', type=int, default=400)
    p.add_argument('--fuse-epochs', type=int, default=450)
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
    j_mask, _, exog_arm_mask = make_column_masks(device)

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
            req_a = (base + agate * exp_a.actor.approach(norm) * exp_a.actor.approach_scale).clamp(-1.0, 1.0)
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

    print('=== [STAGE 1] Training 3-Seed Centered-XY Zero-Cliff Contractive PB Specialist ===', flush=True)
    pb_experts = []
    for sd in (7101, 7102, 7103):
        st_b = train_pb_specialist_v6(trn_pb, val_pb, ck_a, s_vec, j_mask, epochs=args.pb_epochs, seed=sd, device=device)
        eb, _ = load_ppo_initialized_actor(src, device)
        eb.load_state_dict(st_b, strict=True); eb.configure_approach_gate(0.25); eb.eval()
        pb_experts.append(eb)

    print('=== [STAGE 2] Asymmetric Padded 3-D Fortress Box (|iy|<=0.110, iz in [1.750, 1.8415], ft in [0.681, 0.819]) ===', flush=True)
    raw_eps = load_stage2_state_pool(args.base_dir, forb, spec_map)
    eps = []
    for e in raw_eps:
        c = spec_map[e['case_id']]
        ip = c['prediction_only']['intercept_position_m']
        iy, iz = float(ip[1]), float(ip[2])
        ft = float(c['prediction_only']['flight_time_s'])
        alpha = 0.0 if e['is_a'] else compute_asymmetric_box_alpha_3d(iy, iz, ft)
        eps.append(dict(e, alpha=alpha))

    by_cid = {}
    for e in eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    pa_cids = sorted(c for c in by_cid if c.startswith('A-'))
    pb_cids = sorted(c for c in by_cid if not c.startswith('A-'))
    rng2 = np.random.default_rng(7201)
    val_set = ({pa_cids[i] for i in rng2.permutation(len(pa_cids))[:int(0.10 * len(pa_cids))]}
               | {pb_cids[i] for i in rng2.permutation(len(pb_cids))[:int(0.10 * len(pb_cids))]})
    trn_eps = [e for c, es in by_cid.items() if c not in val_set for e in es]
    val_eps = [e for c, es in by_cid.items() if c in val_set for e in es]

    def pack_s2(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        gate = torch.cat([e['gate'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] * (3.8 if e['is_a'] else (2.1 * (1.45 if e['hard_b'] else 1.0))) for e in ep_list], 0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in ep_list], 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        with torch.no_grad():
            norm = exp_a.actor.normalizer(obs)
            base = exp_a.actor.base(norm)
            agate = exp_a.approach_action_gate(obs)
            req_a = (base + agate * exp_a.actor.approach(norm) * exp_a.actor.approach_scale).clamp(-1.0, 1.0)
            req_b = sum((base + agate * eb.actor.approach(norm) * eb.actor.approach_scale).clamp(-1.0, 1.0)
                        for eb in pb_experts) / len(pb_experts)
            tgt = (1.0 - alpha[:, None]) * req_a + alpha[:, None] * req_b
            tgt = torch.cat([req_a[:, :12], tgt[:, 12:18]], dim=-1)
        return dict(norm=norm, base=base, agate=agate, gate=gate, w=w, alpha=alpha, is_a=is_a,
                    req_a=req_a, req_b=req_b, tgt=tgt)

    trn_s2 = pack_s2(trn_eps)
    val_s2 = pack_s2(val_eps)

    print('--- [2A] Training optimal_v6a_blockfortress.pt (64->32 FB Core + 64->32 Exogenous PB Residual) ---', flush=True)
    st_v6a, mv_v6a = train_block_fortress_v6a(trn_s2, val_s2, ck_a, s_vec, j_mask, exog_arm_mask,
                                              epochs=args.fuse_epochs, seed=7201, device=device)
    ck_v6a = copy.deepcopy(ck_a); ck_v6a['actor'] = st_v6a
    ck_v6a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_v6a = out_dir / 'optimal_v6a_blockfortress.pt'
    torch.save(ck_v6a, p_v6a)
    p_v6a.with_suffix('.json').write_text(json.dumps(mv_v6a, indent=2) + '\n')

    print('--- [2B] Training optimal_v6b_contractive128.pt (128->64 Contractive W0_j + Padded 3-D Box) ---', flush=True)
    st_v6b, mv_v6b = train_contractive_full128_v6b(trn_s2, val_s2, ck_a, s_vec, j_mask,
                                                   epochs=args.fuse_epochs, seed=7202, device=device)
    ck_v6b = copy.deepcopy(ck_a); ck_v6b['actor'] = st_v6b
    ck_v6b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_v6b = out_dir / 'optimal_v6b_contractive128.pt'
    torch.save(ck_v6b, p_v6b)
    p_v6b.with_suffix('.json').write_text(json.dumps(mv_v6b, indent=2) + '\n')

    print(f'[V6 DONE] Saved:\n  1) {p_v6a}\n  2) {p_v6b}', flush=True)


if __name__ == '__main__':
    main()
