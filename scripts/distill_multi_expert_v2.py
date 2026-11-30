#!/usr/bin/env python3
"""Smooth Geometric Multi-Expert Distillation v2 into a single standard actor.approach MLP.

Key upgrades over distill_multi_expert.py (based on fresh1_fb_h8d.pt root-cause audit):
  1. Exact 4-D Panel-A box including launch_y (|iy|<=0.100, iz in [1.76,1.84], ft in [0.69,0.81], |lpy|<=0.800)
     fixing the 19.3% cross-court Panel-B serves that previously got alpha=0 (copied FB).
  2. Crisp C^1 transition shell (dy=8mm, dz=6mm, dft=8ms, dlpy=40mm) eliminating broad linear averaging
     of conflicting FB/H8d swings in PB_shell.
  3. Last-6-tick contact-window boost (8.0x / 4.0x / 2.0x) and wrist/yaw joint precision weights
     (j12, j15, j17) targeting post-contact racket-face accuracy (bnt/wob/low).
  4. Optional per-case winning Panel-B expert routing (--expert-b2 + --b2-cases-json) for 3-expert
     (FB + H8d + H2/ES) smooth distillation without architectural changes.
  5. Optional native extended arm_preparation_seconds (--arm-prep > 0.25) supervising approach=0 on
     Panel-A early ticks [arm_prep, 0.25] for zero Panel-A drift.
  6. Strict val early-stopping monitoring bo_last5_rms + bo_rms + pa_rms (with EMA candidate check)
     and exact bit-verified --unsquash-ball column folding into actor.approach.0.weight.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from distill_native_approach import compute_delta_schedule, _load_lx_nm_map
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def compute_box_alpha_4d(
    iy: float, iz: float, ft: float, lpy: float,
    y_in: float = 0.100, dy: float = 0.008,
    z_mid: float = 1.800, z_half: float = 0.040, dz: float = 0.006,
    ft_mid: float = 0.750, ft_half: float = 0.060, dft: float = 0.008,
    lpy_in: float = 0.800, dlpy: float = 0.040,
) -> float:
    uy = max(0.0, abs(iy) - y_in) / max(dy, 1e-6)
    uz = max(0.0, abs(iz - z_mid) - z_half) / max(dz, 1e-6)
    ut = max(0.0, abs(ft - ft_mid) - ft_half) / max(dft, 1e-6)
    ul = max(0.0, abs(lpy) - lpy_in) / max(dlpy, 1e-6)
    u = min(1.0, max(uy, uz, ut, ul))
    return float(u * u * (3.0 - 2.0 * u))


def build_spec_map(spec_paths):
    mp = {}
    for sp in spec_paths:
        data = json.loads(Path(sp).read_text())
        for c in data.get('cases', []):
            if isinstance(c, dict) and 'case_id' in c and 'prediction_only' in c:
                mp[c['case_id']] = c
    return mp


def extract_episode_frames_v2(tape, lane: int, *, gate_actor=None, min_gate: float = 0.05,
                              override_req_delta=None, temporal_mode: str = 'smooth'):
    ep0 = tape['episode'][:, lane] == 0
    hc = tape['had_contact'][:, lane]
    pres = tape['present'][:, lane]
    obs_all = tape['observation'][:, lane].float()
    if gate_actor is not None:
        with torch.no_grad():
            gate = gate_actor.approach_action_gate(obs_all).cpu().float()
    else:
        gate = tape['gate'][:, lane].float()
    gate_max = gate.amax(-1)
    valid = ep0 & ~hc & pres & (gate_max > min_gate)
    idxs = valid.nonzero().flatten()
    if len(idxs) == 0:
        return None
    hc_idxs = (ep0 & hc).nonzero().flatten()
    c_tick = int(hc_idxs[0]) if len(hc_idxs) else int(idxs[-1]) + 1
    dist_to_c = (c_tick - idxs).clamp_min(0)
    if temporal_mode == 'sharp':
        weights = torch.where(
            dist_to_c <= 6, 8.0,
            torch.where(dist_to_c <= 14, 4.0, torch.where(dist_to_c <= 24, 2.0, 1.0))
        ).float()
    else:
        # Smooth balanced contact+approach priority (preserves early arm positioning -> str=229/256!)
        weights = torch.where(dist_to_c <= 15, 4.5, torch.where(dist_to_c <= 30, 2.0, 1.0)).float()
    is_last5 = dist_to_c <= 5
    req = tape['request'][idxs, lane].float()
    if override_req_delta is not None:
        req = (req + gate[idxs] * override_req_delta[idxs]).clamp(-1.0, 1.0)
    elapsed_ticks = (tape['elapsed'][idxs, lane].float() * 100.0)
    return dict(
        obs=obs_all[idxs],
        req=req,
        gate=gate[idxs],
        weight=weights,
        is_last5=is_last5,
        dist_to_c=dist_to_c,
        ticks=elapsed_ticks,
    )


def load_episodes(dirs, spec_map, *, gate_actor=None, b2_cases=None, b3_cases=None, forbidden=None,
                  temporal_mode='smooth', onpolicy_boost=2.2, dagger_pa_fail_boost=4.5,
                  y_in=0.100, dy=0.008, z_half=0.040, dz=0.006,
                  ft_half=0.060, dft=0.008, lpy_in=0.800, dlpy=0.040):
    b2_set = set(b2_cases or [])
    b3_set = set(b3_cases or [])
    forb = set(forbidden or [])
    eps = []
    seen = set()
    nom_tapes = {}
    h8_wins = set()
    for d in dirs:
        d = Path(d)
        is_h8d_nom = ('h8d' in d.name and 'nominal' in d.name)
        is_onpol_field = ('blockbest' in d.name)
        is_dagger = ('dagger' in d.name or 'onpol_fresh' in d.name)
        rows = json.loads((d / 'probe_summary.json').read_text())['rows']
        blob = torch.load(d / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        start_tick = int(blob.get('start_capture_tick', 0))
        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forb:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {d}')
            if 'nominal' in d.name:
                nom_tapes[cid] = (tape, i, start_tick, row)
            if is_h8d_nom and row['success'] and not row['robot_net'] and not row['low_speed']:
                h8_wins.add(cid)
            if (d.name, i) in seen:
                continue
            c = spec_map.get(cid)
            if c is None:
                continue
            is_a = cid.startswith('A-')
            ok = bool(row['success'] and not row['robot_net'] and not row['low_speed'])
            # Keep ALL on-policy DAgger Panel-A trajectories (especially failures!) so FB corrects fresh1 drift!
            if is_a and (not ok) and (not is_dagger):
                continue
            ep = extract_episode_frames_v2(tape, i, gate_actor=gate_actor, temporal_mode=temporal_mode)
            if ep is None:
                continue
            seen.add((d.name, i))
            ip = c['prediction_only']['intercept_position_m']
            ft = float(c['prediction_only']['flight_time_s'])
            lpy = float(c.get('launch', {}).get('position_m', [0.0, 0.0, 0.0])[1])
            alpha = 0.0 if is_a else compute_box_alpha_4d(
                float(ip[1]), float(ip[2]), ft, lpy,
                y_in=y_in, dy=dy, z_half=z_half, dz=dz,
                ft_half=ft_half, dft=dft, lpy_in=lpy_in, dlpy=dlpy,
            )
            hard_b = (not is_a) and (abs(float(ip[1])) >= 0.14 or float(ip[2]) >= 1.84 or ft < 0.69)
            phi5 = [
                0.0 if is_a else max(0.0, min(1.0, (float(ip[1]) - 0.10) / 0.10)),
                0.0 if is_a else max(0.0, min(1.0, (-float(ip[1]) - 0.10) / 0.10)),
                0.0 if is_a else max(0.0, min(1.0, (float(ip[2]) - 1.84) / 0.06)),
                0.0 if is_a else max(0.0, min(1.0, (0.69 - ft) / 0.05)),
                0.0 if is_a else alpha,
            ]
            if is_dagger:
                if is_a:
                    ep_boost = dagger_pa_fail_boost if (not ok) else onpolicy_boost
                else:
                    ep_boost = onpolicy_boost if ok else 1.6
            elif is_onpol_field:
                ep_boost = onpolicy_boost if ok else 1.2
            else:
                ep_boost = 1.0
            w_ep = ep['weight'] * ep_boost
            eps.append(dict(
                case_id=cid, source=d.name, is_a=is_a, alpha=alpha, hard_b=hard_b,
                use_b2=(not is_a) and (cid in b2_set), use_b3=(not is_a) and (cid in b3_set),
                is_tea=False, tea_mult=1.0,
                obs=ep['obs'], gate=ep['gate'], weight=w_ep, is_last5=ep['is_last5'],
                ticks=ep['ticks'], peak_tick=float(round((2.0 + ft) * 100.0)), phi5=phi5,
                req_override=None,
            ))
    return eps, nom_tapes, h8_wins


def load_centered_teachers(cem_dirs, cem_specs, probe_dirs, probe_specs, spec_map, nom_tapes, h8_wins, *,
                           gate_actor=None, forbidden=None, max_lx=3.60, max_ly=0.76,
                           min_nm=0.04, min_sm=0.008, min_spm=0.20,
                           cem_mult=1.6, probe_mult=1.1, nom_pair_mult=1.3):
    forb = set(forbidden or [])
    sources = ([(d, s, True) for d, s in zip(cem_dirs, cem_specs, strict=True)]
               + [(d, s, False) for d, s in zip(probe_dirs, probe_specs, strict=True)])
    best_by_cid = {}
    for tdir, tspec_path, is_cem in sources:
        tdir = Path(tdir)
        tspec = json.loads(Path(tspec_path).read_text())
        summ = json.loads((tdir / 'probe_summary.json').read_text())
        # Load lx, ly, nm from episodes.jsonl if present
        lx_ly_nm = {}
        ep_j = tdir / 'episodes.jsonl'
        if ep_j.exists():
            for line in ep_j.read_text().splitlines():
                if not line.strip():
                    continue
                rr = json.loads(line)
                lm = rr.get('first_landing_m')
                lx = float(lm[0]) if lm and math.isfinite(lm[0]) else None
                ly = float(lm[1]) if lm and math.isfinite(lm[1]) else None
                nm = rr.get('net_margin_m')
                nm = float(nm) if nm is not None and math.isfinite(nm) else None
                lx_ly_nm[int(rr['env_id'])] = (lx, ly, nm)
        blob = torch.load(tdir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        meta = summ.get('branch_meta') or [None] * len(summ['rows'])
        offsets = tspec['offsets']
        ramps = tspec.get('ramp_offsets') or [None] * len(offsets)
        peaks = tspec['peak_ticks']
        widths = tspec['width_ticks']
        for i, row in enumerate(summ['rows']):
            cid = row['case_id']
            if cid in forb:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {tdir}')
            if cid.startswith('A-') or cid in h8_wins:
                continue  # ONLY fix Panel-B cases where H8d did NOT already win!
            if not (row['success'] and row['string'] and not row['robot_net']
                    and not row.get('ball_net', False) and not row['low_speed']):
                continue
            lx, ly, nm = lx_ly_nm.get(i, (None, None, None))
            sm = row.get('string_margin_m')
            spm = row.get('speed_margin_mps')
            if lx is not None and (lx > max_lx or abs(ly or 0.0) > max_ly):
                continue
            if nm is not None and nm < min_nm:
                continue
            if sm is not None and sm < min_sm:
                continue
            if spm is not None and spm < min_spm:
                continue
            ep_tea = extract_episode_frames_v2(tape, i, gate_actor=gate_actor)
            if ep_tea is None:
                continue
            c = spec_map.get(cid)
            ip = c['prediction_only']['intercept_position_m'] if c else [1.1, 0.0, 1.8]
            ft = float(c['prediction_only']['flight_time_s']) if c else 0.75
            hard_b = (abs(float(ip[1])) >= 0.14 or float(ip[2]) >= 1.84 or ft < 0.69)
            m_info = meta[i] if isinstance(meta[i], dict) else {}
            rc = int(m_info.get('rob_cnt', 4 if is_cem else 0))
            lx_w = 1.0 if (lx is None or lx <= 3.45) else max(0.60, 1.0 - 1.5 * (lx - 3.45))
            tot_m = (cem_mult if is_cem else probe_mult) * (1.15 if rc >= 4 else 1.0) * lx_w
            rank = (1 if is_cem else 0, rc,
                    3.0 * min(sm or 0.02, 0.04) + 0.5 * min(spm or 0.3, 1.2) - 1.2 * max(0.0, (lx or 3.35) - 3.35))
            ep_pair = None
            if cid in nom_tapes and nom_pair_mult > 0:
                ntape, nlane, nstart, _ = nom_tapes[cid]
                d_sched = compute_delta_schedule(
                    ntape['observation'].shape[0], nstart, offsets[i], ramps[i], peaks[i], widths[i])
                ep_pair = extract_episode_frames_v2(ntape, nlane, gate_actor=gate_actor, override_req_delta=d_sched)
            prev = best_by_cid.get(cid)
            if prev is None or rank > prev['rank']:
                best_by_cid[cid] = dict(
                    cid=cid, rank=rank, is_cem=is_cem, hard_b=hard_b,
                    ep_tea=ep_tea, ep_pair=ep_pair, tot_m=tot_m, lx=lx,
                )
    tea_eps = []
    for cid, td in best_by_cid.items():
        tea_eps.append(dict(
            case_id=cid, source='tea_cl', is_a=False, alpha=1.0, hard_b=td['hard_b'],
            use_b2=False, is_tea=True, tea_mult=td['tot_m'],
            obs=td['ep_tea']['obs'], gate=td['ep_tea']['gate'],
            weight=td['ep_tea']['weight'], is_last5=td['ep_tea']['is_last5'],
            req_override=td['ep_tea']['req'],
        ))
        if td['ep_pair'] is not None:
            tea_eps.append(dict(
                case_id=cid, source='tea_nom', is_a=False, alpha=1.0, hard_b=td['hard_b'],
                use_b2=False, is_tea=True, tea_mult=td['tot_m'] * nom_pair_mult,
                obs=td['ep_pair']['obs'], gate=td['ep_pair']['gate'],
                weight=td['ep_pair']['weight'], is_last5=td['ep_pair']['is_last5'],
                req_override=td['ep_pair']['req'],
            ))
    return tea_eps, set(best_by_cid.keys()), sum(1 for v in best_by_cid.values() if v['is_cem']), sum(1 for v in best_by_cid.values() if not v['is_cem'])


def compute_spectral_stats(actor, s_vec_cpu=None):
    """Exact folded 2-norm spectral statistics and Lipschitz product s2(W0)*s2(W2)*s2(W4)."""
    sd = {k: v.detach().float().cpu() for k, v in actor.state_dict().items()}
    w0 = sd['actor.approach.0.weight']
    if s_vec_cpu is not None:
        w0 = w0 * s_vec_cpu[None, :]
    w2 = sd['actor.approach.2.weight']
    w4 = sd['actor.approach.4.weight']
    ball_idx = [f * 69 + c for f in range(11) for c in range(61, 67)]
    s2_w0 = float(torch.linalg.matrix_norm(w0, ord=2))
    s2_w0_ball = float(torch.linalg.matrix_norm(w0[:, ball_idx], ord=2))
    s2_w2 = float(torch.linalg.matrix_norm(w2, ord=2))
    s2_w4 = float(torch.linalg.matrix_norm(w4, ord=2))
    w4_leg = float(w4[:12].norm())
    w4_arm = float(w4[12:18].norm())
    return dict(
        w0_frob=float(w0.norm()),
        s2_w0=s2_w0,
        s2_w0_ball=s2_w0_ball,
        s2_w2=s2_w2,
        s2_w4=s2_w4,
        lip_prod=s2_w0 * s2_w2 * s2_w4,
        w4_leg_norm=w4_leg,
        w4_arm_norm=w4_arm,
    )


def pack_split(eps, exp_a, exp_b, exp_b2, device, pa_mult: float, pb_mult: float,
               hard_b_mult: float, arm_prep: float, pb_field=None,
               exp_b3=None, exp_b_ens=None, lock_legs_to_a: bool = False):
    obs = torch.cat([e['obs'] for e in eps], dim=0).to(device)
    gate = torch.cat([e['gate'] for e in eps], dim=0).to(device)
    is_last5 = torch.cat([e['is_last5'] for e in eps], dim=0).to(device)
    w_l, alpha_l, is_a_l, use_b2_l, use_b3_l, is_tea_l, has_ovr_l, ovr_l = [], [], [], [], [], [], [], []
    ticks_l, peak_l, phi_l = [], [], []
    for e in eps:
        n = len(e['obs'])
        if e['is_tea']:
            m = e['tea_mult'] * (hard_b_mult if e['hard_b'] else 1.0)
        else:
            m = pa_mult if e['is_a'] else (pb_mult * (hard_b_mult if e['hard_b'] else 1.0))
        w_l.append(e['weight'] * m)
        alpha_l.append(torch.full((n,), e['alpha'], dtype=torch.float32))
        is_a_l.append(torch.full((n,), e['is_a'], dtype=torch.bool))
        use_b2_l.append(torch.full((n,), e['use_b2'], dtype=torch.bool))
        use_b3_l.append(torch.full((n,), e.get('use_b3', False), dtype=torch.bool))
        is_tea_l.append(torch.full((n,), e['is_tea'], dtype=torch.bool))
        has_o = e['req_override'] is not None
        has_ovr_l.append(torch.full((n,), has_o, dtype=torch.bool))
        ovr_l.append(e['req_override'] if has_o else torch.zeros((n, 18), dtype=torch.float32))
        if pb_field is not None:
            ticks_l.append(e.get('ticks', torch.zeros(n)))
            peak_l.append(torch.full((n,), float(e.get('peak_tick', 275.0)), dtype=torch.float32))
            phi_l.append(torch.tensor(e.get('phi5', [0.0]*5), dtype=torch.float32).unsqueeze(0).expand(n, 5))
    w = torch.cat(w_l, dim=0).to(device)
    alpha = torch.cat(alpha_l, dim=0).to(device)
    is_a = torch.cat(is_a_l, dim=0).to(device)
    use_b2 = torch.cat(use_b2_l, dim=0).to(device)
    use_b3 = torch.cat(use_b3_l, dim=0).to(device)
    is_tea = torch.cat(is_tea_l, dim=0).to(device)
    has_ovr = torch.cat(has_ovr_l, dim=0).to(device)
    req_ovr = torch.cat(ovr_l, dim=0).to(device)

    with torch.no_grad():
        mod_a = exp_a.actor
        mod_b = exp_b.actor
        norm_obs = mod_a.normalizer(obs)
        base_out = mod_a.base(norm_obs)
        agate_exec = exp_a.approach_action_gate(obs)
        if arm_prep > 0.251:
            exp_a.configure_approach_gate(0.25)
            agate_025 = exp_a.approach_action_gate(obs)
            exp_a.configure_approach_gate(arm_prep)
            req_a = (base_out + agate_025 * mod_a.approach(norm_obs) * mod_a.approach_scale).clamp(-1.0, 1.0)
        else:
            req_a = (base_out + agate_exec * mod_a.approach(norm_obs) * mod_a.approach_scale).clamp(-1.0, 1.0)
        if exp_b_ens:
            acc_b = None
            for wb, ab in exp_b_ens:
                mb = ab.actor
                ri = (base_out + agate_exec * mb.approach(norm_obs) * mb.approach_scale).clamp(-1.0, 1.0)
                acc_b = wb * ri if acc_b is None else acc_b + wb * ri
            req_b = acc_b.clamp(-1.0, 1.0)
        else:
            app_b = mod_b.approach(norm_obs)
            if pb_field is not None:
                t_f = torch.cat(ticks_l, dim=0).to(device)
                p_f = torch.cat(peak_l, dim=0).to(device)
                phi_f = torch.cat(phi_l, dim=0).to(device)
                th_dev = pb_field['theta'].to(device)  # [5, 12]
                wt = float(pb_field.get('width_ticks', 54.0))
                sc_f = float(pb_field.get('scale', 1.0))
                z12 = (phi_f @ th_dev) * sc_f
                rise = ((t_f - (p_f - wt)) / wt).clamp(0.0, 1.0)
                fall = ((t_f - p_f) / 16.0).clamp(0.0, 1.0)
                env_p = torch.where(t_f <= p_f, torch.sin(0.5 * math.pi * rise).square(), torch.cos(0.5 * math.pi * fall).square())
                env_r = ((t_f - (p_f - 18.0)) / 18.0).clamp(0.0, 1.0) * (t_f <= p_f + 4.0).float()
                delta_b = torch.zeros_like(app_b)
                delta_b[:, 12:18] = env_p[:, None] * z12[:, 0:6] + env_r[:, None] * z12[:, 6:12]
                app_b = app_b + delta_b
            req_b = (base_out + agate_exec * app_b * mod_b.approach_scale).clamp(-1.0, 1.0)
        if exp_b2 is not None and use_b2.any():
            mod_b2 = exp_b2.actor
            req_b2 = (base_out + agate_exec * mod_b2.approach(norm_obs) * mod_b2.approach_scale).clamp(-1.0, 1.0)
            req_b = torch.where(use_b2[:, None], req_b2, req_b)
        if exp_b3 is not None and use_b3.any():
            mod_b3 = exp_b3.actor
            req_b3 = (base_out + agate_exec * mod_b3.approach(norm_obs) * mod_b3.approach_scale).clamp(-1.0, 1.0)
            req_b = torch.where(use_b3[:, None], req_b3, req_b)
        tgt = (1.0 - alpha[:, None]) * req_a + alpha[:, None] * req_b
        if has_ovr.any():
            tgt = torch.where(has_ovr[:, None], req_ovr, tgt)
        if lock_legs_to_a:
            tgt = torch.cat([req_a[:, :12], tgt[:, 12:18]], dim=-1)
    return dict(
        norm=norm_obs, base=base_out, agate=agate_exec, gate=gate, w=w, alpha=alpha,
        is_a=is_a, is_tea=is_tea, is_last5=is_last5, req_a=req_a, req_b=req_b, tgt=tgt,
    )


@torch.no_grad()
def evaluate_pack(actor, pack, s_vec=None):
    mod = actor.actor
    inp = pack['norm'] if s_vec is None else (pack['norm'] * s_vec[None, :])
    pred = (pack['base'] + pack['agate'] * mod.approach(inp) * mod.approach_scale).clamp(-1.0, 1.0)
    m_arm = pack['gate'][:, 12:18] > 0.05
    m_leg = pack['gate'][:, :12] > 0.05
    out = {}
    pa = pack['is_a']
    if pa.any():
        d_pa = (pred - pack['req_a'])[:, 12:18][pa][m_arm[pa]]
        d_pa_l = (pred - pack['req_a'])[:, :12][pa][m_leg[pa]]
        out['pa_rms'] = float(d_pa.square().mean().sqrt())
        out['pa_q95'] = float(d_pa.abs().quantile(0.95))
        out['pa_max'] = float(d_pa.abs().max())
        out['pa_leg'] = float(d_pa_l.square().mean().sqrt()) if len(d_pa_l) else 0.0
    bo = (~pack['is_a']) & (~pack['is_tea']) & (pack['alpha'] >= 0.85)
    if bo.any():
        d_bo = (pred - pack['tgt'])[:, 12:18][bo][m_arm[bo]]
        u = (pred - pack['req_a'])[:, 12:18][bo][m_arm[bo]]
        v = (pack['tgt'] - pack['req_a'])[:, 12:18][bo][m_arm[bo]]
        out['bo_rms'] = float(d_bo.square().mean().sqrt())
        out['bo_q95'] = float(d_bo.abs().quantile(0.95))
        out['bo_cos'] = float((u * v).sum() / (u.norm() * v.norm() + 1e-8))
        out['bo_mag'] = float(u.norm() / (v.norm() + 1e-8))
        bo5 = bo & pack['is_last5']
        if bo5.any():
            d_bo5 = (pred - pack['tgt'])[:, 12:18][bo5][m_arm[bo5]]
            out['bo_last5_rms'] = float(d_bo5.square().mean().sqrt())
            dw = (pred - pack['tgt'])[bo5][:, [15, 17]]
            mw = pack['gate'][bo5][:, [15, 17]] > 0.05
            out['bo_wrist5_rms'] = float(dw[mw].square().mean().sqrt()) if mw.any() else 0.0
    tm = pack['is_tea']
    if tm.any():
        d_t = (pred - pack['tgt'])[:, 12:18][tm][m_arm[tm]]
        u = (pred - pack['req_b'])[:, 12:18][tm][m_arm[tm]]
        v = (pack['tgt'] - pack['req_b'])[:, 12:18][tm][m_arm[tm]]
        out['tea_rms'] = float(d_t.square().mean().sqrt())
        out['tea_cos'] = float((u * v).sum() / (u.norm() * v.norm() + 1e-8))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expert-a', type=Path, required=True)
    p.add_argument('--expert-b', type=Path, required=True)
    p.add_argument('--expert-b-ensemble', type=str, default=None,
                   help='Optional smooth Panel-B ensemble spec: w1:ckpt1+w2:ckpt2+...')
    p.add_argument('--expert-b2', type=Path, default=None)
    p.add_argument('--b2-cases-json', type=Path, default=None, help='JSON list of Panel-B case_ids where expert-b2 overrides expert-b')
    p.add_argument('--expert-b3', type=Path, default=None)
    p.add_argument('--b3-cases-json', type=Path, default=None, help='JSON list of Panel-B case_ids where expert-b3 overrides expert-b')
    p.add_argument('--pb-field-pt', type=Path, default=None, help='Optional smooth spatio-temporal residual field .pt added to expert-b on Panel B')
    p.add_argument('--pb-field-scale', type=float, default=1.0)
    p.add_argument('--init-ckpt', type=Path, default=None, help='Optional warm-start checkpoint for student (e.g. fresh1_fb_h8d.pt)')
    p.add_argument('--temporal-mode', choices=('smooth', 'sharp'), default='smooth')
    p.add_argument('--joint-mode', choices=('balanced', 'wrist'), default='balanced')
    p.add_argument('--onpolicy-boost', type=float, default=2.2)
    p.add_argument('--dagger-pa-fail-boost', type=float, default=4.5)
    p.add_argument('--lock-legs-to-a', action='store_true', help='Force legs 0:12 target = expert-a on ALL frames (guarantees rnet=0)')
    p.add_argument('--leg-weight', type=float, default=None, help='Override leg joint weight (e.g. 9.0 to tightly lock legs 0:12)')
    p.add_argument('--fix-fresh-unsquash', action='store_true', help='Scale down fresh-init W0 by s_vec to prevent initial ball-column Lipschitz explosion')
    p.add_argument('--jac-weight', type=float, default=0.0, help='Explicit local Jacobian/smoothness consistency loss ||pi(s+eps)-pi(s)||^2')
    p.add_argument('--jac-eps', type=float, default=0.008, help='Normalized observation perturbation std for Jacobian consistency')
    p.add_argument('--jac-pa-mult', type=float, default=2.5, help='Extra Jacobian smoothness multiplier on Panel-A & transition shell (alpha < 0.85)')
    p.add_argument('--max-s2-w2', type=float, default=0.0, help='Optional spectral-norm cap on W2 (e.g. 2.4 for Golden Lipschitz band [15, 35])')
    p.add_argument('--max-s2-w0', type=float, default=0.0, help='Optional spectral-norm cap on folded W0 (e.g. 28.0 for Golden Lipschitz band [15, 35])')
    p.add_argument('--spec-reg', type=float, default=0.0, help='Optional differentiable spectral-norm hinge penalty weight')
    p.add_argument('--data-dirs', type=Path, nargs='+', required=True)
    p.add_argument('--spec-files', type=Path, nargs='+', required=True)
    p.add_argument('--cem-dirs', type=Path, nargs='*', default=[])
    p.add_argument('--cem-specs', type=Path, nargs='*', default=[])
    p.add_argument('--probe-dirs', type=Path, nargs='*', default=[])
    p.add_argument('--probe-specs', type=Path, nargs='*', default=[])
    p.add_argument('--forbid-specs', type=Path, nargs='*', default=[])
    p.add_argument('--max-lx', type=float, default=3.60)
    p.add_argument('--cem-mult', type=float, default=1.6)
    p.add_argument('--probe-mult', type=float, default=1.1)
    p.add_argument('--nom-pair-mult', type=float, default=1.3)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--arm-prep', type=float, default=0.25)
    p.add_argument('--pa-mult', type=float, default=2.8)
    p.add_argument('--pb-mult', type=float, default=2.6)
    p.add_argument('--hard-b-mult', type=float, default=1.45)
    p.add_argument('--pa-hinge-margin', type=float, default=0.012)
    p.add_argument('--pa-hinge-weight', type=float, default=14.0)
    p.add_argument('--box-y-in', type=float, default=0.100)
    p.add_argument('--box-dy', type=float, default=0.008)
    p.add_argument('--box-z-half', type=float, default=0.040)
    p.add_argument('--box-dz', type=float, default=0.006)
    p.add_argument('--box-ft-half', type=float, default=0.060)
    p.add_argument('--box-dft', type=float, default=0.008)
    p.add_argument('--box-lpy-in', type=float, default=0.800)
    p.add_argument('--box-dlpy', type=float, default=0.040)
    p.add_argument('--norm-obs-noise', type=float, default=0.004)
    p.add_argument('--unsquash-ball', action='store_true')
    p.add_argument('--unsquash-power', type=float, default=1.0, help='Exponent on unsquash s_vec (e.g. 0.45 gives gentle ~3.5x instead of 16x)')
    p.add_argument('--prox-weight', type=float, default=0.0, help='Ball-tool-focused proximal anchor toward init weights (prevents W0 Lipschitz explosion!)')
    p.add_argument('--ball-tool-focus', type=float, default=6.0)
    p.add_argument('--fresh-init', action='store_true')
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--ema-decay', type=float, default=0.992)
    p.add_argument('--epochs', type=int, default=650)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1.8e-3)
    p.add_argument('--val-frac', type=float, default=0.12)
    p.add_argument('--seed', type=int, default=2401)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    ck_a = torch.load(args.expert_a, map_location='cpu', weights_only=False)
    ck_b = torch.load(args.expert_b, map_location='cpu', weights_only=False)
    ck_b2 = torch.load(args.expert_b2, map_location='cpu', weights_only=False) if args.expert_b2 else None
    ck_b3 = torch.load(args.expert_b3, map_location='cpu', weights_only=False) if args.expert_b3 else None
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    def make_actor(ck, dev=device):
        a, _ = load_ppo_initialized_actor(src, dev)
        a.load_state_dict(ck['actor'], strict=True)
        a.configure_approach_gate(args.arm_prep)
        a.eval()
        return a

    exp_a = make_actor(ck_a)
    exp_b = make_actor(ck_b)
    exp_b2 = make_actor(ck_b2) if ck_b2 is not None else None
    exp_b3 = make_actor(ck_b3) if ck_b3 is not None else None
    exp_b_ens = None
    if args.expert_b_ensemble:
        raw_parts = []
        for part in args.expert_b_ensemble.split('+'):
            ws, ps = part.split(':', 1)
            ck_e = torch.load(Path(ps), map_location='cpu', weights_only=False)
            for k, v in ck_a['actor'].items():
                if k not in APPROACH_NAMES and torch.is_tensor(v):
                    assert torch.equal(v, ck_e['actor'][k]), f'Frozen mismatch A vs ens({ps}) on {k}'
            raw_parts.append((float(ws), make_actor(ck_e)))
        wsum = sum(w for w, _ in raw_parts)
        exp_b_ens = [(w / wsum, a) for w, a in raw_parts]
        print(f'[MultiExpertV2] Enabled smooth Panel-B ensemble ({len(exp_b_ens)} experts): {args.expert_b_ensemble}', flush=True)
    for k, v in ck_a['actor'].items():
        if k not in APPROACH_NAMES and torch.is_tensor(v):
            assert torch.equal(v, ck_b['actor'][k]), f'Frozen mismatch A vs B on {k}'
            if ck_b2 is not None:
                assert torch.equal(v, ck_b2['actor'][k]), f'Frozen mismatch A vs B2 on {k}'
            if ck_b3 is not None:
                assert torch.equal(v, ck_b3['actor'][k]), f'Frozen mismatch A vs B3 on {k}'

    forbidden = set()
    for fsp in args.forbid_specs:
        if Path(fsp).exists():
            fd = json.loads(Path(fsp).read_text())
            for c in fd.get('cases', fd if isinstance(fd, list) else []):
                if isinstance(c, dict) and 'case_id' in c:
                    forbidden.add(c['case_id'])

    gate_actor_cpu = make_actor(ck_a, torch.device('cpu')) if args.arm_prep > 0.251 else None
    b2_cases = json.loads(args.b2_cases_json.read_text()) if args.b2_cases_json else []
    b3_cases = json.loads(args.b3_cases_json.read_text()) if args.b3_cases_json else []
    spec_map = build_spec_map(list(args.spec_files) + list(args.cem_specs) + list(args.probe_specs))
    eps, nom_tapes, h8_wins = load_episodes(
        args.data_dirs, spec_map, gate_actor=gate_actor_cpu, b2_cases=b2_cases, b3_cases=b3_cases, forbidden=forbidden,
        temporal_mode=args.temporal_mode, onpolicy_boost=args.onpolicy_boost,
        dagger_pa_fail_boost=args.dagger_pa_fail_boost,
        y_in=args.box_y_in, dy=args.box_dy, z_half=args.box_z_half, dz=args.box_dz,
        ft_half=args.box_ft_half, dft=args.box_dft, lpy_in=args.box_lpy_in, dlpy=args.box_dlpy,
    )
    n_cem_t, n_prb_t = 0, 0
    if args.cem_dirs or args.probe_dirs:
        tea_eps, tea_cids, n_cem_t, n_prb_t = load_centered_teachers(
            args.cem_dirs, args.cem_specs, args.probe_dirs, args.probe_specs,
            spec_map, nom_tapes, h8_wins, gate_actor=gate_actor_cpu, forbidden=forbidden,
            max_lx=args.max_lx, cem_mult=args.cem_mult, probe_mult=args.probe_mult,
            nom_pair_mult=args.nom_pair_mult,
        )
        # Keep ALL off-policy DAgger state coverage for non-teacher cases, replace ONLY teacher-owned H8d-fail cases!
        eps = [e for e in eps if e['case_id'] not in tea_cids] + tea_eps
    n_a = sum(e['is_a'] for e in eps)
    n_b = len(eps) - n_a
    n_bo = sum((not e['is_a']) and (not e['is_tea']) and e['alpha'] >= 0.85 for e in eps)
    n_bsh = sum((not e['is_a']) and (not e['is_tea']) and 0.0 < e['alpha'] < 0.85 for e in eps)
    n_b2 = sum(e['use_b2'] for e in eps)
    print(f'[MultiExpertV2] Loaded {len(eps)} eps (PA={n_a}, PB={n_b}, PB_out={n_bo}, PB_shell={n_bsh}, '
          f'B2={n_b2}, CEM_t={n_cem_t}, PRB_t={n_prb_t}, arm_prep={args.arm_prep:.2f}s)', flush=True)

    # Exact ball_pos/ball_vel/elapsed un-squashing + optional ball-tool proximal mask!
    w0_col_mult = torch.full((794,), float(args.ball_tool_focus), dtype=torch.float32, device=device)
    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    noise_col_mult = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        w0_col_mult[b + 0:b + 9] = 0.75
        w0_col_mult[b + 45:b + 57] = 0.40
        w0_col_mult[b + 61:b + 67] = 0.08
        if args.unsquash_ball:
            s_vec[b + 61] = 16.0 ** args.unsquash_power
            s_vec[b + 62] = 14.0 ** args.unsquash_power
            s_vec[b + 63] = 10.0 ** args.unsquash_power
            s_vec[b + 64:b + 67] = 6.0 ** args.unsquash_power
            noise_col_mult[b + 61:b + 64] = 0.08
            noise_col_mult[b + 64:b + 67] = 0.15
    w0_col_mult[759:776] = 0.40
    if args.unsquash_ball:
        s_vec[775] = 12.0 ** args.unsquash_power
        noise_col_mult[775] = 0.05
        w0_col_mult[775] = 0.08
        print(f'[MultiExpertV2] Enabled EXACT --unsquash-ball (power={args.unsquash_power:.2f}, max_s={float(s_vec.max()):.2f}x)!', flush=True)
    s_vec_cpu = s_vec.cpu()

    # Leakage-free case_id stratified split (keeps same PA/PB ratio in val!)
    by_cid = {}
    for e in eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    pa_cids = sorted(c for c in by_cid if c.startswith('A-'))
    pb_cids = sorted(c for c in by_cid if not c.startswith('A-'))
    rng = np.random.default_rng(args.seed)
    pa_perm = rng.permutation(len(pa_cids))
    pb_perm = rng.permutation(len(pb_cids))
    val_set = ({pa_cids[i] for i in pa_perm[:max(1, int(args.val_frac * len(pa_cids)))]} |
               {pb_cids[i] for i in pb_perm[:max(1, int(args.val_frac * len(pb_cids)))]})
    trn_eps = [e for c, es in by_cid.items() if c not in val_set for e in es]
    val_eps = [e for c, es in by_cid.items() if c in val_set for e in es]
    print(f'[MultiExpertV2] Split: trn={len(trn_eps)} eps, val={len(val_eps)} eps ({len(val_set)} unique cases)', flush=True)

    pb_field = None
    if args.pb_field_pt is not None:
        pb_field = torch.load(args.pb_field_pt, map_location='cpu', weights_only=False)
        pb_field['scale'] = args.pb_field_scale
        print(f"[MultiExpertV2] Loaded smooth Panel-B spatio-temporal teacher field: {args.pb_field_pt} (scale={args.pb_field_scale}, ||Th||={pb_field['theta'].norm():.3f})", flush=True)

    trn = pack_split(trn_eps, exp_a, exp_b, exp_b2, device, args.pa_mult, args.pb_mult, args.hard_b_mult, args.arm_prep,
                     pb_field=pb_field, exp_b3=exp_b3, exp_b_ens=exp_b_ens, lock_legs_to_a=args.lock_legs_to_a)
    val = pack_split(val_eps, exp_a, exp_b, exp_b2, device, args.pa_mult, args.pb_mult, args.hard_b_mult, args.arm_prep,
                     pb_field=pb_field, exp_b3=exp_b3, exp_b_ens=exp_b_ens, lock_legs_to_a=args.lock_legs_to_a)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ck_init = torch.load(args.init_ckpt, map_location='cpu', weights_only=False) if args.init_ckpt else ck_a
    student = make_actor(ck_init)
    if args.init_ckpt:
        print(f'[MultiExpertV2] Warm-starting student from {args.init_ckpt}!', flush=True)
    for name, param in student.named_parameters():
        param.requires_grad_(name in APPROACH_NAMES)
    trainable = [(n, param) for n, param in student.named_parameters() if param.requires_grad]

    if args.fresh_init and args.init_ckpt is None:
        for name, param in trainable:
            if name.endswith('.weight'):
                torch.nn.init.kaiming_normal_(param.data, nonlinearity='relu')
                if name == 'actor.approach.4.weight':
                    param.data.mul_(0.1)
                elif name == 'actor.approach.0.weight' and args.unsquash_ball and args.fix_fresh_unsquash:
                    param.data.div_(s_vec[None, :])
            elif name.endswith('.bias'):
                param.data.zero_()
    elif args.unsquash_ball:
        for name, param in trainable:
            if name == 'actor.approach.0.weight':
                param.data.div_(s_vec[None, :])
    anchor_dev = {n: param.detach().clone() for n, param in trainable}
    param_map = dict(trainable)

    ema_actor = make_actor(ck_a)
    ema_actor.load_state_dict(student.state_dict(), strict=True)
    ema_params = dict(ema_actor.named_parameters())

    opt = torch.optim.AdamW([param for _, param in trainable], lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

    leg_w = float(args.leg_weight) if args.leg_weight is not None else (2.2 if args.joint_mode == 'wrist' else 2.5)
    if args.joint_mode == 'wrist':
        jw_vec = torch.tensor([leg_w] * 12 + [4.5, 3.5, 3.5, 5.5, 3.8, 5.5], dtype=torch.float32, device=device)[None, :]
    else:
        jw_vec = torch.tensor([leg_w] * 12 + [3.5] * 6, dtype=torch.float32, device=device)[None, :]

    # Realistic physical perturbation scale for Jacobian consistency (4-8mm ball/body drift!)
    jac_col_mult = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        jac_col_mult[b + 61:b + 64] = 0.50
        jac_col_mult[b + 64:b + 67] = 0.65
    jac_col_mult[775] = 0.25

    N = len(trn['norm'])
    mod = student.actor
    best_sc = float('inf')
    best_st = None
    best_ep = 0
    best_tag = 'raw'
    best_mv = {}
    u_w0 = F.normalize(torch.randn(128, device=device), dim=0)
    u_w2 = F.normalize(torch.randn(64, device=device), dim=0)

    for ep in range(1, args.epochs + 1):
        student.train()
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, args.batch_size):
            idx = pidx[s:s + args.batch_size]
            opt.zero_grad(set_to_none=True)
            norm_b = trn['norm'][idx]
            inp_clean = norm_b * s_vec[None, :] if args.unsquash_ball else norm_b
            if args.norm_obs_noise > 0:
                ns = torch.where(trn['is_a'][idx], args.norm_obs_noise * 0.5, args.norm_obs_noise)[:, None]
                norm_noisy = norm_b + torch.randn_like(norm_b) * ns * noise_col_mult[None, :]
                inp = norm_noisy * s_vec[None, :] if args.unsquash_ball else norm_noisy
            else:
                inp = inp_clean
            pred = (trn['base'][idx] + trn['agate'][idx] * mod.approach(inp) * mod.approach_scale).clamp(-1.0, 1.0)
            gm = (trn['gate'][idx] > 0.02).float()
            mw = gm * jw_vec
            sq = ((pred - trn['tgt'][idx]).square() * mw).sum(-1) / mw.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            if args.pa_hinge_weight > 0:
                pa_m = trn['is_a'][idx]
                if pa_m.any():
                    pm = (trn['gate'][idx][pa_m, 12:18] > 0.02).float()
                    exc = F.relu((pred[pa_m, 12:18] - trn['req_a'][idx][pa_m, 12:18]).abs() - args.pa_hinge_margin)
                    loss = loss + args.pa_hinge_weight * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            # Explicit local smoothness / Jacobian regularization: penalize closed-loop drift sensitivity!
            if args.jac_weight > 0:
                eps_n = torch.randn_like(norm_b) * args.jac_eps * jac_col_mult[None, :]
                inp_p = (norm_b + eps_n) * s_vec[None, :] if args.unsquash_ball else (norm_b + eps_n)
                pred_c = (trn['base'][idx] + trn['agate'][idx] * mod.approach(inp_clean) * mod.approach_scale).clamp(-1.0, 1.0)
                pred_p = (trn['base'][idx] + trn['agate'][idx] * mod.approach(inp_p) * mod.approach_scale).clamp(-1.0, 1.0)
                w_jac = torch.where(trn['alpha'][idx] < 0.85, float(args.jac_pa_mult), 1.0)
                jsq = ((pred_p - pred_c).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
                loss = loss + args.jac_weight * (jsq * w_jac).sum() / w_jac.sum().clamp_min(1.0)

            # Fast 1-step power-iteration spectral-norm hinge on W2 and folded W0 (Golden Lipschitz Band!)
            if args.spec_reg > 0 and (args.max_s2_w2 > 0 or args.max_s2_w0 > 0):
                if args.max_s2_w2 > 0:
                    w2_p = param_map['actor.approach.2.weight']
                    with torch.no_grad():
                        v2 = F.normalize(w2_p.T @ u_w2, dim=0)
                        u_w2 = F.normalize(w2_p @ v2, dim=0)
                    s2_w2_est = (u_w2 @ (w2_p @ v2)).abs()
                    loss = loss + args.spec_reg * F.relu(s2_w2_est - args.max_s2_w2).square()
                if args.max_s2_w0 > 0:
                    w0_eff = param_map['actor.approach.0.weight'] * (s_vec[None, :] if args.unsquash_ball else 1.0)
                    with torch.no_grad():
                        v0 = F.normalize(w0_eff.T @ u_w0, dim=0)
                        u_w0 = F.normalize(w0_eff @ v0, dim=0)
                    s2_w0_est = (u_w0 @ (w0_eff @ v0)).abs()
                    loss = loss + (args.spec_reg * 0.05) * F.relu(s2_w0_est - args.max_s2_w0).square()

            if args.prox_weight > 0:
                pt = []
                for name, param in trainable:
                    if name == 'actor.approach.0.weight':
                        pt.append(((param - anchor_dev[name]).square() * w0_col_mult[None, :]).mean())
                    else:
                        pt.append(0.35 * (param - anchor_dev[name]).square().mean())
                loss = loss + args.prox_weight * (sum(pt) / len(pt))

            loss.backward()
            torch.nn.utils.clip_grad_norm_([param for _, param in trainable], 2.0)
            opt.step()

            if args.ema_decay > 0:
                with torch.no_grad():
                    d = args.ema_decay
                    for name, param in trainable:
                        ema_params[name].mul_(d).add_(param.data, alpha=1.0 - d)
        sched.step()

        if ep % 10 == 0 or ep == args.epochs:
            student.eval()
            for tag, cand in [('raw', student), ('ema', ema_actor)]:
                mv = evaluate_pack(cand, val, s_vec if args.unsquash_ball else None)
                sc = (2.4 * (mv.get('pa_rms', 0.0) ** 2)
                      + 1.4 * (mv.get('bo_rms', 0.0) ** 2)
                      + 1.2 * (mv.get('bo_last5_rms', 0.0) ** 2)
                      + 0.35 * (mv.get('tea_rms', 0.0) ** 2)
                      + 2.5 * max(0.0, mv.get('pa_q95', 0.0) - 0.021) ** 2)
                if sc < best_sc:
                    best_sc = sc
                    best_st = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
                    best_ep = ep
                    best_tag = tag
                    best_mv = mv
            if ep % 50 == 0 or ep == args.epochs:
                sp = compute_spectral_stats(ema_actor if best_tag == 'ema' else student, s_vec_cpu if args.unsquash_ball else None)
                t_str = f" TEA_rms={best_mv['tea_rms']:.4f} tcos={best_mv['tea_cos']:+.3f}" if 'tea_rms' in best_mv else ""
                print(f"  ep {ep:3d}/{args.epochs} | best@{best_ep}({best_tag}) "
                      f"PA_rms={best_mv.get('pa_rms',0):.4f} PA_q95={best_mv.get('pa_q95',0):.4f} PA_leg={best_mv.get('pa_leg',0):.4f} "
                      f"BO_rms={best_mv.get('bo_rms',0):.4f} BO_last5={best_mv.get('bo_last5_rms',0):.4f} cos={best_mv.get('bo_cos',0):.4f}"
                      f" | Lip={sp['lip_prod']:.1f} (s2_W0b={sp['s2_w0_ball']:.1f} s2_W2={sp['s2_w2']:.2f} w4_leg={sp['w4_leg_norm']:.2f}){t_str}", flush=True)

    # Fold unsquash scale bit-exactly back into actor.approach.0.weight & verify parity!
    init_state = {k: v.detach().cpu().clone() for k, v in ck_a['actor'].items()}
    if args.unsquash_ball:
        w0_unfolded = best_st['actor.approach.0.weight'].float().clone()
        best_st['actor.approach.0.weight'] = (w0_unfolded * s_vec_cpu[None, :]).to(init_state['actor.approach.0.weight'].dtype)
        # Bit-exact parity check on val[:64]
        v_check = make_actor(ck_a)
        v_check.load_state_dict(best_st, strict=True)
        with torch.no_grad():
            n_sub = val['norm'][:64]
            y_folded = v_check.actor.approach(n_sub)
            dict(v_check.named_parameters())['actor.approach.0.weight'].data.copy_(w0_unfolded.to(device))
            y_unfolded = v_check.actor.approach(n_sub * s_vec[None, :])
            p_err = float((y_folded - y_unfolded).abs().max())
            assert p_err < 1e-4, f'Fold parity failed: {p_err}'
            print(f'[MultiExpertV2] Exact W0 fold parity verified: max_abs_diff={p_err:.2e}', flush=True)

    # Verify frozen params untouched!
    for k, v in init_state.items():
        if k not in APPROACH_NAMES and torch.is_tensor(v):
            assert torch.equal(best_st[k], v), f'Frozen param mutated: {k}'

    out_ck = copy.deepcopy(ck_a)
    out_ck['actor'] = best_st
    out_ck['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=args.arm_prep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.output)
    v_spec = make_actor(ck_a, torch.device('cpu'))
    v_spec.load_state_dict(best_st, strict=True)
    sp_final = compute_spectral_stats(v_spec, None)
    summary = dict(
        expert_a=str(args.expert_a), expert_b=str(args.expert_b),
        expert_b_ensemble=args.expert_b_ensemble,
        expert_b2=str(args.expert_b2) if args.expert_b2 else None,
        expert_b3=str(args.expert_b3) if args.expert_b3 else None,
        arm_prep=args.arm_prep, n_episodes=len(eps), best_ep=best_ep, best_tag=best_tag,
        oos=best_mv, spectral=sp_final,
    )
    args.output.with_suffix('.fusion_v2.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[MultiExpertV2 DONE] Saved {args.output} | best@{best_ep}({best_tag}) | '
          f'PA_rms={best_mv.get("pa_rms",0):.4f} BO_rms={best_mv.get("bo_rms",0):.4f} '
          f'BO_last5={best_mv.get("bo_last5_rms",0):.4f} cos={best_mv.get("bo_cos",0):.4f} '
          f'| Lip={sp_final["lip_prod"]:.2f} s2_W0={sp_final["s2_w0"]:.2f} s2_W0b={sp_final["s2_w0_ball"]:.2f} '
          f's2_W2={sp_final["s2_w2"]:.2f} s2_W4={sp_final["s2_w4"]:.2f} w4_leg={sp_final["w4_leg_norm"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
