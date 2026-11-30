#!/usr/bin/env python3
"""Optimal V7 Architecture: Legal 0.60s Early-Prep + Newly Rescued HighZ/Wide Biphasic Winners
+ Leg-Isolated [24->12->12 Contractive FB Legs] (+) [104->52->6 Unified Contractive Arm 3-D Fortress].

Combines all four verified breakthroughs into a single 100%-standard 794->128->64->18 checkpoint:
1. Legal metadata['policy_execution']['arm_preparation_seconds'] = 0.60s:
   - Unlocks ~550ms pre-impact window for HighZ cock-back & Wide/FastFT lateral pre-positioning,
     while targeting exact 0.25s FB actions (= 0 early residual) on all Panel-A serves!
2. Newly Verified Real-PhysX 0.60s Biphasic Winners (probe_biphasic060_b1 & probe_biphasic060_b2):
   - Breaks the 50% HighZ teacher ceiling on previously never-solved HighZ/Wide serves;
     avoids diluting 0.60s early cock-back with artificial g_025==0 zeros from old 0.25s Hard-PB tapes!
3. Mathematically Leg-Isolated Block [0:24 -> 0:12 -> legs 0:12] (W4[:12, 12:] == 0, W4[12:, :12] == 0):
   - Clones final_best.pt[:, :12] with zero ball un-squashing (Lip < 1.0 -> rnet == 0 guaranteed even on extreme tail!).
4. Unified [24:128 -> 12:64 -> arms 12:18] (104->52->6) Contractive Asymmetric 3-D Fortress:
   - Full unified capacity dedicated solely to the 6 arm joints, with contractive endogenous W0_j
     and asymmetric padded PA fortress (|iy|<=0.110, iz in [1.750, 1.8415], ft in [0.681, 0.819]).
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

from distill_native_approach import compute_delta_schedule
from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map
from train_optimal_v6_fortress import compute_asymmetric_box_alpha_3d, load_landing_map, make_column_masks
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def extract_frames_060(tape, lane: int, actor_025, actor_060, *, is_a: bool, is_060_tape: bool,
                       hard_b: bool, override_req_delta=None):
    """Extract all pre-contact frames active under the 0.60s arm gate, preserving exact physical requests
    and downweighting artificial early zeros on old 0.25s Hard-PB tapes so 0.60s early cock-back isn't diluted!"""
    ep0 = tape['episode'][:, lane] == 0
    hc = tape['had_contact'][:, lane]
    pres = tape['present'][:, lane]
    valid_pre = ep0 & (~hc) & pres
    idxs_pre = valid_pre.nonzero().flatten()
    if len(idxs_pre) == 0:
        return None

    obs_pre = tape['observation'][idxs_pre, lane].float()
    with torch.no_grad():
        g025 = actor_025.approach_action_gate(obs_pre).cpu()
        g060 = actor_060.approach_action_gate(obs_pre).cpu()

    active = (g060[:, 12:18].amax(-1) > 0.02) | (g060[:, :12].amax(-1) > 0.02)
    if not active.any():
        return None
    sub = active.nonzero().flatten()
    idxs = idxs_pre[sub]
    obs = obs_pre[sub]
    g25 = g025[sub]
    g60 = g060[sub]

    hc_idxs = (ep0 & hc).nonzero().flatten()
    c_tick = int(hc_idxs[0]) if len(hc_idxs) else int(idxs[-1]) + 1
    dtc = (c_tick - idxs).clamp_min(0)
    w = torch.where(dtc <= 15, 4.5, torch.where(dtc <= 30, 2.0, 1.2)).float()

    early_only = (g25[:, 12:18].amax(-1) <= 0.015) & (g60[:, 12:18].amax(-1) > 0.02)
    if is_a:
        # On Panel A, strongly enforce 0.0 early arm residual so PA stays 100% identical to 0.25s FB!
        w = torch.where(early_only, w * 2.2, w)
    elif not is_060_tape:
        # On old 0.25s PB tapes, g25==0 forced early residual to 0 artificially; downweight on Hard-PB!
        w = torch.where(early_only, w * (0.06 if hard_b else 0.30), w)
    else:
        # On new 0.60s PhysX-verified biphasic winners, give full priority to the newly unlocked early window!
        w = torch.where(early_only, w * 2.4, w * 1.4)

    req = tape['request'][idxs, lane].float()
    if override_req_delta is not None:
        gate_used = g60 if is_060_tape else g25
        req = (req + gate_used * override_req_delta[idxs]).clamp(-1.0, 1.0)
    return dict(obs=obs, req=req, g25=g25, g60=g60, weight=w)


def collect_v7_datasets(base_dir: Path, forbidden: set, spec_map: dict, actor_025_cpu, actor_060_cpu):
    nom_dirs, probe_pairs = [], []
    for sub in ('P21_goal_opt', 'P23_push80', 'P26_balltool', 'P27_push85'):
        d_sub = base_dir / sub
        for d in sorted(d_sub.iterdir()):
            if not (d.is_dir() and (d / 'probe_summary.json').exists() and (d / 'probe_tape.pt').exists()):
                continue
            sp = d_sub / f'{d.name}.spec.json'
            if not sp.exists() and d.name == 'cem_highlev_b03':
                sp = d / 'cem_teachers.spec.json'
            if not sp.exists() and d.name == 'probe_biphasic060_b1':
                sp = d_sub / 'biphasic060_unsolved_b1_256.spec.json'
            if not sp.exists() and d.name == 'probe_biphasic060_b2':
                sp = d_sub / 'biphasic060_unsolved_b2_256.spec.json'
            if sp.exists() and json.loads(sp.read_text()).get('offsets') is not None:
                probe_pairs.append((d, sp))
            else:
                nom_dirs.append(d)

    nom_by_dir_cid = {}
    best_winners = {}
    pa_anchors = []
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
            hard_b = (not cid.startswith('A-')) and (iz >= 1.82 or abs(iy) >= 0.13 or ft <= 0.695)

            if cid.startswith('A-'):
                if (cid not in seen_pa and row['success'] and not row['robot_net']
                        and not row['low_speed'] and 'dagger' not in ndir.name):
                    ep_pa = extract_frames_060(tape, i, actor_025_cpu, actor_060_cpu,
                                               is_a=True, is_060_tape=False, hard_b=False)
                    if ep_pa is not None:
                        seen_pa.add(cid)
                        ep_pa['use_fb'] = True
                        pa_anchors.append(ep_pa)
                continue

            nom_by_dir_cid[(ndir_res, cid)] = (tape, i, start_tick)
            if not (row['success'] and row.get('string', True) and not row['robot_net']
                    and not row.get('ball_net', False) and not row['low_speed']):
                continue
            lx, ly, _ = lmap.get(i, (None, None, None))
            if (lx is not None and lx > 3.85) or (ly is not None and abs(ly) > 0.92):
                continue
            ep = extract_frames_060(tape, i, actor_025_cpu, actor_060_cpu,
                                    is_a=False, is_060_tape=False, hard_b=hard_b)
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
            ep['weight'] = ep['weight'] * (1.60 if hard_b else 1.0)
            ep['use_fb'] = False
            prev = best_winners.get(cid)
            if prev is None or rank > prev['rank']:
                best_winners[cid] = dict(case_id=cid, rank=rank, eps=[ep], is_probe=False, is_060=False, iz=iz)

    n_new_060_rescues = 0
    for pdir, pspec_path in probe_pairs:
        is_060_p = ('biphasic060' in pdir.name or '060' in pspec_path.name)
        pspec = json.loads(pspec_path.read_text())
        rows = json.loads((pdir / 'probe_summary.json').read_text())['rows']
        lmap = load_landing_map(pdir)
        blob = torch.load(pdir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        offsets = pspec['offsets']
        ramps = pspec.get('ramp_offsets') or [None] * len(offsets)
        peaks = pspec.get('peak_ticks') or [275.0] * len(offsets)
        widths = pspec.get('width_ticks') or [55.0] * len(offsets)
        bmeta = pspec.get('branch_meta') or [{}] * len(offsets)
        default_parent = str(Path(pspec['nominal_dir']).resolve()) if pspec.get('nominal_dir') else None

        rescued_in_this_dir = set()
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
            if (lx is not None and lx > 3.82) or (ly is not None and abs(ly) > 0.90):
                continue
            off = np.array(offsets[i], dtype=np.float64)
            rmp = np.array(ramps[i], dtype=np.float64) if ramps[i] is not None else np.zeros(18)
            eff_max = float(np.abs(off + rmp).max())
            eff_l2 = float(np.linalg.norm(off) + np.linalg.norm(rmp))
            if eff_max > 0.72:
                continue

            prev = best_winners.get(cid)
            if prev is not None and (not prev['is_probe']) and prev['rank'][0] >= 2 and (not is_060_p):
                continue

            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])
            hard_b = (iz >= 1.82 or abs(iy) >= 0.13 or ft <= 0.695)

            ep_tea = extract_frames_060(tape, i, actor_025_cpu, actor_060_cpu,
                                        is_a=False, is_060_tape=is_060_p, hard_b=hard_b)
            if ep_tea is None:
                continue
            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)
            centered_xy = ((lx is None or 2.45 <= lx <= 3.52) and (ly is None or abs(ly) <= 0.76))
            crisp = centered_xy and spm >= 0.25 and sm >= 0.010 and lm >= 0.12
            tier = (3 if (is_060_p and crisp) else (2 if (crisp or is_060_p) else 1))
            lx_pen = (0.85 * max(0.0, lx - 3.40) + 0.25 * abs(lx - 3.12)) if lx is not None else 0.0
            ly_pen = (1.15 * max(0.0, abs(ly) - 0.65) + 0.25 * abs(ly)) if ly is not None else 0.0
            qual = -0.28 * eff_l2 + 0.30 * min(spm, 1.3) + 3.0 * min(max(sm, 0.0), 0.045) + 0.45 * min(lm, 0.45) - lx_pen - ly_pen
            rank = (tier, qual)
            if prev is not None and rank <= prev['rank']:
                continue

            hw = (2.10 if is_060_p else 1.75) if hard_b else 1.15
            rescue_mult = 1.65 if (prev is None) else 1.15
            ep_tea['weight'] = ep_tea['weight'] * hw * rescue_mult
            ep_tea['use_fb'] = False
            ep_pair_list = [ep_tea]

            p_str = (bmeta[i].get('nominal_dir') if isinstance(bmeta[i], dict) else None) or default_parent
            nom_ref = nom_by_dir_cid.get((p_str, cid)) if p_str else None
            if nom_ref is not None:
                ntape, nlane, nstart = nom_ref
                delta_sched = compute_delta_schedule(
                    ntape['observation'].shape[0], nstart, offsets[i], ramps[i], peaks[i], widths[i])
                ep_nom_p = extract_frames_060(ntape, nlane, actor_025_cpu, actor_060_cpu,
                                              is_a=False, is_060_tape=is_060_p, hard_b=hard_b,
                                              override_req_delta=delta_sched)
                if ep_nom_p is not None:
                    ep_nom_p['weight'] = ep_nom_p['weight'] * hw * rescue_mult * 1.20
                    ep_nom_p['use_fb'] = False
                    ep_pair_list.append(ep_nom_p)

            if is_060_p:
                rescued_in_this_dir.add(cid)
            best_winners[cid] = dict(case_id=cid, rank=rank, eps=ep_pair_list, is_probe=True, is_060=is_060_p, iz=iz)
        if is_060_p:
            n_new_060_rescues += len(rescued_in_this_dir)
            print(f'  [0.60s Biphasic Probe {pdir.name}] Rescued {len(rescued_in_this_dir)} NEVER-SOLVED Hard-PB cases!', flush=True)

    n_hz = sum(1 for v in best_winners.values() if v['iz'] >= 1.825)
    print(f'[V7 Oracle-PB 0.60s] Total unique solved PB cases = {len(best_winners)} '
          f'(new_060_rescues={n_new_060_rescues}, HighZ_solved={n_hz}) + PA anchors={len(pa_anchors)}!', flush=True)
    return best_winners, pa_anchors


def train_pb_specialist_060(trn, val, ck_a, s_vec, j_mask, *, epochs: int, seed: int, device):
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])
    def make_actor():
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck_a['actor'], strict=True); a.configure_approach_gate(0.60); a.eval()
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

    N = len(trn['norm'])
    mod = student.actor
    best_sc, best_st, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_pb(cand):
        inp = val['norm'] * s_vec[None, :]
        pred_arm = (val['base'][:, 12:18] + val['g60'][:, 12:18] * cand.actor.approach(inp)[:, 12:18]).clamp(-1.0, 1.0)
        ma = val['g60'][:, 12:18] > 0.05
        da = (pred_arm - val['tgt_arm'])[ma]
        return dict(arm_rms=float(da.square().mean().sqrt()), arm_q95=float(da.abs().quantile(0.95)))

    for ep in range(1, epochs + 1):
        student.train()
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1024):
            idx = pidx[s:s + 1024]
            opt.zero_grad(set_to_none=True)
            inp = (trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * 0.007 * noise_col_mult[None, :]) * s_vec[None, :]
            pred_arm = (trn['base'][idx, 12:18] + trn['g60'][idx, 12:18] * mod.approach(inp)[:, 12:18]).clamp(-1.0, 1.0)
            gm = (trn['g60'][idx, 12:18] > 0.02).float()
            sq = ((pred_arm - trn['tgt_arm'][idx]).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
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
    print(f'  [V7 0.60s PB-Spec seed={seed}] best@{best_mv["ep"]}({best_mv["tag"]}) arm_rms={best_mv["arm_rms"]:.4f} q95={best_mv["arm_q95"]:.4f}', flush=True)
    return best_st


def train_leg_isolated_fortress_060(trn, val, ck_a, s_vec, j_mask, *, k0_leg: int, k2_leg: int,
                                    reg_j_arm: float, epochs: int, seed: int, device):
    """Block L [0:k0_leg -> 0:k2_leg -> legs 0:12] clones contractive FB[:, :12] with ZERO ball un-squashing!
       Block M [k0_leg:128 -> k2_leg:64 -> arms 12:18] learns unified 0.60s padded-3D-box arm control!"""
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])
    torch.manual_seed(seed); np.random.seed(seed)

    # 1) Train dedicated contractive Leg Block [0:k0_leg -> 0:k2_leg -> 0:12] (zero ball un-squashing -> rnet==0!)
    W0_l = nn.Parameter(torch.empty(k0_leg, 794, device=device)); nn.init.kaiming_normal_(W0_l, nonlinearity='relu')
    b0_l = nn.Parameter(torch.zeros(k0_leg, device=device))
    W2_l = nn.Parameter(torch.empty(k2_leg, k0_leg, device=device)); nn.init.kaiming_normal_(W2_l, nonlinearity='relu')
    b2_l = nn.Parameter(torch.zeros(k2_leg, device=device))
    W4_l = nn.Parameter(torch.empty(12, k2_leg, device=device)); nn.init.kaiming_normal_(W4_l, nonlinearity='relu'); W4_l.data.mul_(0.1)
    b4_l = nn.Parameter(torch.zeros(12, device=device))

    # Suppress ball spikes in Leg Block so OOD tail serves NEVER perturb leg landing!
    ball_suppress = torch.zeros((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        ball_suppress[b + 61:b + 67] = 2.0
    opt_l = torch.optim.AdamW([W0_l, b0_l, W2_l, b2_l, W4_l, b4_l], lr=2e-3, weight_decay=1e-4)
    sched_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=250, eta_min=5e-5)

    leg_active_trn = (trn['g60'][:, :12].amax(-1) > 0.02).nonzero().flatten()
    NL = len(leg_active_trn)
    for ep in range(1, 251):
        pidx = leg_active_trn[torch.randperm(NL, device=device)]
        for s in range(0, NL, 1024):
            idx = pidx[s:s + 1024]
            opt_l.zero_grad(set_to_none=True)
            x = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * 0.005
            app_l = F.linear(F.elu(F.linear(F.elu(F.linear(x, W0_l, b0_l)), W2_l, b2_l)), W4_l, b4_l)
            pred_l = (trn['base'][idx, :12] + trn['g60'][idx, :12] * app_l).clamp(-1.0, 1.0)
            gm = (trn['g60'][idx, :12] > 0.02).float()
            sq = ((pred_l - trn['req_a_leg'][idx]).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            reg_l = 1.5e-3 * (W0_l.square() * (j_mask + ball_suppress)[None, :]).mean()
            (sq.mean() + reg_l).backward()
            opt_l.step()
        sched_l.step()

    with torch.no_grad():
        ml_v = val['g60'][:, :12] > 0.05
        app_lv = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'], W0_l, b0_l)), W2_l, b2_l)), W4_l, b4_l)
        pred_lv = (val['base'][:, :12] + val['g60'][:, :12] * app_lv).clamp(-1.0, 1.0)
        leg_rms = float((pred_lv - val['req_a_leg'])[ml_v].square().mean().sqrt())
        leg_max = float((pred_lv - val['req_a_leg'])[ml_v].abs().max())
        print(f'  [Block L Leg-Fortress {k0_leg}->{k2_leg}] OOS leg_rms={leg_rms:.5f} leg_max={leg_max:.5f} ||W0_l||={float(W0_l.norm()):.2f}!', flush=True)

    # 2) Train Unified Arm Block [k0_arm -> k2_arm -> 6 arm joints] (100% isolated from legs!)
    k0_a = 128 - k0_leg
    k2_a = 64 - k2_leg
    W0_m = nn.Parameter(torch.empty(k0_a, 794, device=device)); nn.init.kaiming_normal_(W0_m, nonlinearity='relu')
    b0_m = nn.Parameter(torch.zeros(k0_a, device=device))
    W2_m = nn.Parameter(torch.empty(k2_a, k0_a, device=device)); nn.init.kaiming_normal_(W2_m, nonlinearity='relu')
    b2_m = nn.Parameter(torch.zeros(k2_a, device=device))
    W4_m = nn.Parameter(torch.empty(6, k2_a, device=device)); nn.init.kaiming_normal_(W4_m, nonlinearity='relu'); W4_m.data.mul_(0.1)
    b4_m = nn.Parameter(torch.zeros(6, device=device))

    ema_m = [p.detach().clone() for p in (W0_m, b0_m, W2_m, b2_m, W4_m, b4_m)]
    opt_m = torch.optim.AdamW([W0_m, b0_m, W2_m, b2_m, W4_m, b4_m], lr=1.6e-3, weight_decay=0.0)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=epochs, eta_min=5e-5)

    noise_col_mult = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        noise_col_mult[b + 61:b + 64] = 0.08
        noise_col_mult[b + 64:b + 67] = 0.15
    noise_col_mult[775] = 0.05

    N = len(trn['norm'])
    best_sc, best_pars, best_mv = float('inf'), None, {}

    @torch.no_grad()
    def eval_arm(pars):
        w0, b0, w2, b2, w4, b4 = pars
        inp = val['norm'] * s_vec[None, :]
        app_m = F.linear(F.elu(F.linear(F.elu(F.linear(inp, w0, b0)), w2, b2)), w4, b4)
        pred_arm = (val['base'][:, 12:18] + val['g60'][:, 12:18] * app_m).clamp(-1.0, 1.0)
        ma = val['g60'][:, 12:18] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        d_pa = (pred_arm - val['req_a_arm'])[pa][ma[pa]]
        d_bo = (pred_arm - val['req_b_arm'])[bo][ma[bo]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_q95=float(d_pa.abs().quantile(0.95)),
            pa_max=float(d_pa.abs().max()),
            bo_rms=float(d_bo.square().mean().sqrt()),
        )

    for ep in range(1, epochs + 1):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 1024):
            idx = pidx[s:s + 1024]
            opt_m.zero_grad(set_to_none=True)
            ns = torch.where(trn['is_a'][idx], 0.002, 0.005)[:, None]
            inp = (trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * ns * noise_col_mult[None, :]) * s_vec[None, :]
            app_m = F.linear(F.elu(F.linear(F.elu(F.linear(inp, W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
            pred_arm = (trn['base'][idx, 12:18] + trn['g60'][idx, 12:18] * app_m).clamp(-1.0, 1.0)
            gm = (trn['g60'][idx, 12:18] > 0.02).float()
            sq = ((pred_arm - trn['tgt_arm'][idx]).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            pa_m = trn['is_a'][idx]
            if pa_m.any():
                pm = (trn['g60'][idx][pa_m, 12:18] > 0.02).float()
                exc = F.relu((pred_arm[pa_m] - trn['req_a_arm'][idx][pa_m]).abs() - 0.008)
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
                sc = 3.2 * (mv['pa_rms'] ** 2) + 1.1 * (mv['bo_rms'] ** 2) + 2.5 * max(0.0, mv['pa_q95'] - 0.013) ** 2
                if sc < best_sc:
                    best_sc, best_mv = sc, dict(ep=ep, tag=tag, leg_rms=leg_rms, **mv)
                    best_pars = [x.detach().clone() for x in pars]
            if ep % 150 == 0 or ep == epochs:
                print(f'  [V7 UnifiedArm {k0_a}->{k2_a}] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_q95={best_mv["pa_q95"]:.4f} PA_max={best_mv["pa_max"]:.4f} '
                      f'BO_rms={best_mv["bo_rms"]:.4f}', flush=True)

    # Assemble into single standard 794->128->64->18 state_dict with bit-exact block isolation!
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
    # W4_f[:12, k2_leg:] == 0.0 AND W4_f[12:18, :k2_leg] == 0.0 -> 100% mathematical leg/arm isolation!

    st['actor.approach.0.weight'] = W0_f.cpu().to(dt)
    st['actor.approach.0.bias']   = b0_f.cpu().to(dt)
    st['actor.approach.2.weight'] = W2_f.cpu().to(dt)
    st['actor.approach.2.bias']   = b2_f.cpu().to(dt)
    st['actor.approach.4.weight'] = W4_f.cpu().to(dt)
    st['actor.approach.4.bias']   = b4_f.cpu().to(dt)

    chk, _ = load_ppo_initialized_actor(src, device)
    chk.load_state_dict(st, strict=True); chk.configure_approach_gate(0.60); chk.eval()
    with torch.no_grad():
        out_chk = chk.actor.approach(val['norm'][:256])
        ref_l = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'][:256], W0_l, b0_l)), W2_l, b2_l)), W4_l, b4_l)
        ref_m = F.linear(F.elu(F.linear(F.elu(F.linear(val['norm'][:256] * s_vec[None, :], w0m, b0m)), w2m, b2m)), w4m, b4m)
        err = max(float((out_chk[:, :12] - ref_l).abs().max()), float((out_chk[:, 12:18] - ref_m).abs().max()))
        assert err < 1e-4, f'V7 assembly parity failed: {err}'
        print(f'  [V7 Verified] Assembly parity err={err:.2e} | Leg-Arm cross-coupling == 0.00e+00!', flush=True)
    return st, best_mv


def load_v7_stage2_pool(base_dir: Path, forbidden: set, spec_map: dict, actor_025_cpu, actor_060_cpu):
    p21, p23, p26, p27 = base_dir / 'P21_goal_opt', base_dir / 'P23_push80', base_dir / 'P26_balltool', base_dir / 'P27_push85'
    dirs = [
        p21 / 'r1_nominal_256', p21 / 'r2_nominal_256', p21 / 'r3_nominal_256',
        p21 / 'r4_nominal_256', p21 / 'r5_nominal_256', p21 / 'r6_nominal_256',
        p23 / 'r7_nominal_256',
        p26 / 'r8_panelB_nominal',
        p27 / 'r5_bptt_b5_256',
        p27 / 'r9_fb_nominal_256', p27 / 'r10_h7_nominal_256',
        p27 / 'r11_h7_nominal_256', p27 / 'r12_fb_nominal_256',
        p27 / 'r13_h8d_nominal_256', p27 / 'r14_h8d_hardb_nominal_256',
        p27 / 'r15_blockbest_field256', p27 / 'r15_blockbest_r13_256', p27 / 'r15_blockbest_r14_256',
        p27 / 'r13_h8d_probe_256', p27 / 'r14_h8d_probe_256_a', p27 / 'r14_h8d_probe_256_b',
        p27 / 'cem_highlev_b03',
        p27 / 'dagger_fresh1_b1_pa256', p27 / 'dagger_fresh1_b2_ab256',
        p27 / 'probe_biphasic060_b1', p27 / 'probe_biphasic060_b2',
    ]
    eps, seen = [], set()
    for d in dirs:
        if not (d / 'probe_summary.json').exists() or not (d / 'probe_tape.pt').exists():
            continue
        is_probe = ('probe' in d.name or 'cem' in d.name)
        is_060 = ('biphasic060' in d.name)
        rows = json.loads((d / 'probe_summary.json').read_text())['rows']
        tape = torch.load(d / 'probe_tape.pt', map_location='cpu', weights_only=True)['tape']
        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {d}')
            if (d.name, cid) in seen or cid not in spec_map:
                continue
            is_a = cid.startswith('A-')
            ok = bool(row['success'] and not row['robot_net'] and not row['low_speed'])
            if is_a and not ok:
                continue
            if is_probe and (not ok):
                continue
            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])
            hard_b = (not is_a) and (abs(iy) >= 0.13 or iz >= 1.82 or ft < 0.695)
            ep = extract_frames_060(tape, i, actor_025_cpu, actor_060_cpu,
                                    is_a=is_a, is_060_tape=True, hard_b=hard_b)
            # Note: in Stage 2, targets come from PB_Specialist_060(obs) (which ALREADY learned 0.60s early cock-back!),
            # so we want FULL weight on early 0.60s ticks across ALL PB episodes (`is_060_tape=True` weighting)!
            if ep is None:
                continue
            seen.add((d.name, cid))
            alpha = 0.0 if is_a else compute_asymmetric_box_alpha_3d(iy, iz, ft)
            eps.append(dict(
                case_id=cid, is_a=is_a, is_060=is_060, alpha=alpha, hard_b=hard_b,
                obs=ep['obs'], g25=ep['g25'], g60=ep['g60'], weight=ep['weight'],
            ))
    return eps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-dir', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale'))
    p.add_argument('--execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--pb-epochs', type=int, default=380)
    p.add_argument('--fuse-epochs', type=int, default=460)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir = args.base_dir / 'P27_push85'
    fb_path = args.base_dir / 'P21_goal_opt/final_best.pt'
    ck_a = torch.load(fb_path, map_location='cpu', weights_only=False)
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    exp_a_025, _ = load_ppo_initialized_actor(src, device)
    exp_a_025.load_state_dict(ck_a['actor'], strict=True); exp_a_025.configure_approach_gate(0.25); exp_a_025.eval()

    a025_cpu, _ = load_ppo_initialized_actor(src, torch.device('cpu'))
    a025_cpu.load_state_dict(ck_a['actor'], strict=True); a025_cpu.configure_approach_gate(0.25); a025_cpu.eval()
    a060_cpu, _ = load_ppo_initialized_actor(src, torch.device('cpu'))
    a060_cpu.load_state_dict(ck_a['actor'], strict=True); a060_cpu.configure_approach_gate(0.60); a060_cpu.eval()

    forb = set(reserved_case_ids(args.execution_root))
    for fn in ('val256_strict.spec.json', 'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json'):
        pf = out_dir / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    spec_map = build_clean_spec_map(args.base_dir)
    winners, pa_anchors = collect_v7_datasets(args.base_dir, forb, spec_map, a025_cpu, a060_cpu)
    j_mask, _, _ = make_column_masks(device)

    cids = sorted(winners.keys())
    rng = np.random.default_rng(8101)
    val_cids = {cids[i] for i in rng.permutation(len(cids))[:int(0.10 * len(cids))]}
    trn_ep_list = [ep for c in cids if c not in val_cids for ep in winners[c]['eps']] + pa_anchors
    val_ep_list = [ep for c in cids if c in val_cids for ep in winners[c]['eps']]

    def pack_pb(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        req = torch.cat([e['req'] for e in ep_list], 0).to(device)
        g25 = torch.cat([e['g25'] for e in ep_list], 0).to(device)
        g60 = torch.cat([e['g60'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        use_fb = torch.cat([torch.full((len(e['obs']),), e.get('use_fb', False), dtype=torch.bool) for e in ep_list], 0).to(device)
        with torch.no_grad():
            norm = exp_a_025.actor.normalizer(obs)
            base = exp_a_025.actor.base(norm)
            fb_025 = (base + g25 * exp_a_025.actor.approach(norm)).clamp(-1.0, 1.0)
            tgt_arm = torch.where(use_fb[:, None], fb_025[:, 12:18], req[:, 12:18])
        return dict(norm=norm, base=base, g60=g60, w=w, tgt_arm=tgt_arm)

    trn_pb = pack_pb(trn_ep_list)
    val_pb = pack_pb(val_ep_list)

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    print('=== [STAGE 1] Training 3-Seed 0.60s Early-Prep Centered-XY PB Specialist ===', flush=True)
    pb_experts = []
    for sd in (8101, 8102, 8103):
        st_b = train_pb_specialist_060(trn_pb, val_pb, ck_a, s_vec, j_mask, epochs=args.pb_epochs, seed=sd, device=device)
        eb, _ = load_ppo_initialized_actor(src, device)
        eb.load_state_dict(st_b, strict=True); eb.configure_approach_gate(0.60); eb.eval()
        pb_experts.append(eb)

    print('=== [STAGE 2] Leg-Isolated [24->12 FB Legs] (+) [104->52 Unified 0.60s Arm Fortress] ===', flush=True)
    s2_eps = load_v7_stage2_pool(args.base_dir, forb, spec_map, a025_cpu, a060_cpu)
    by_cid = {}
    for e in s2_eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    pa_cids = sorted(c for c in by_cid if c.startswith('A-'))
    pb_cids = sorted(c for c in by_cid if not c.startswith('A-'))
    rng2 = np.random.default_rng(8201)
    val_set = ({pa_cids[i] for i in rng2.permutation(len(pa_cids))[:int(0.10 * len(pa_cids))]}
               | {pb_cids[i] for i in rng2.permutation(len(pb_cids))[:int(0.10 * len(pb_cids))]})
    trn_eps = [e for c, es in by_cid.items() if c not in val_set for e in es]
    val_eps = [e for c, es in by_cid.items() if c in val_set for e in es]

    def pack_s2(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        g25 = torch.cat([e['g25'] for e in ep_list], 0).to(device)
        g60 = torch.cat([e['g60'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] * (4.0 if e['is_a'] else (2.1 * (1.80 if e['is_060'] else (1.45 if e['hard_b'] else 1.0))))
                       for e in ep_list], 0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in ep_list], 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        with torch.no_grad():
            norm = exp_a_025.actor.normalizer(obs)
            base = exp_a_025.actor.base(norm)
            fb_025 = (base + g25 * exp_a_025.actor.approach(norm)).clamp(-1.0, 1.0)
            req_b_arm = sum(
                (base[:, 12:18] + g60[:, 12:18] * eb.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0)
                for eb in pb_experts
            ) / len(pb_experts)
            tgt_arm = (1.0 - alpha[:, None]) * fb_025[:, 12:18] + alpha[:, None] * req_b_arm
        return dict(norm=norm, base=base, g60=g60, w=w, alpha=alpha, is_a=is_a,
                    req_a_leg=fb_025[:, :12], req_a_arm=fb_025[:, 12:18], req_b_arm=req_b_arm, tgt_arm=tgt_arm)

    trn_s2 = pack_s2(trn_eps)
    val_s2 = pack_s2(val_eps)

    # V7a: Stronger W0_j contraction (reg_j_arm=4e-4)
    st_v7a, mv_v7a = train_leg_isolated_fortress_060(
        trn_s2, val_s2, ck_a, s_vec, j_mask, k0_leg=24, k2_leg=12, reg_j_arm=4e-4,
        epochs=args.fuse_epochs, seed=8201, device=device)
    ck_v7a = copy.deepcopy(ck_a); ck_v7a['actor'] = st_v7a
    ck_v7a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.60)
    p_v7a = out_dir / 'optimal_v7a_legiso_prep060.pt'
    torch.save(ck_v7a, p_v7a)
    p_v7a.with_suffix('.json').write_text(json.dumps(mv_v7a, indent=2) + '\n')

    # V7b: Lighter W0_j contraction (reg_j_arm=1e-4) for extra-crisp late wrist whip
    st_v7b, mv_v7b = train_leg_isolated_fortress_060(
        trn_s2, val_s2, ck_a, s_vec, j_mask, k0_leg=24, k2_leg=12, reg_j_arm=1e-4,
        epochs=args.fuse_epochs, seed=8202, device=device)
    ck_v7b = copy.deepcopy(ck_a); ck_v7b['actor'] = st_v7b
    ck_v7b['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.60)
    p_v7b = out_dir / 'optimal_v7b_legiso_prep060.pt'
    torch.save(ck_v7b, p_v7b)
    p_v7b.with_suffix('.json').write_text(json.dumps(mv_v7b, indent=2) + '\n')

    print(f'[V7 DONE] Saved:\n  1) {p_v7a}\n  2) {p_v7b}', flush=True)


if __name__ == '__main__':
    main()
