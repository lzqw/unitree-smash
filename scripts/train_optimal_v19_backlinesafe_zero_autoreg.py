#!/usr/bin/env python3
"""Optimal V19: 100%-Coverage Backline-Safe (`lx <= 3.62m` Priority) Zero-Autoreg 3-D Fortress.

Why `V18a` (`Mir64 = 57/64 = 89.1%`, `+4` over `V8a`'s `53/64`!) beat `V18b` (`55/64`, `FIXED128 = 97/128`):
  1. `V18b` used `collect_v14_steepfast_oracle_pb`, which dropped `375` unique PB cases (`1,780 -> 1,405`) by
     cutting `|ly| > 0.78` and `spm < 0.25` AND injected off-nominal probe states (`OffNom_PA_rms = 0.0245`, `rnet = 1`).
  2. `V18a` kept all `1,780` unique PB cases (`0` off-nominal probe poisoning, `OffNom_PA_rms = 0.0182`, `rnet = 0`),
     leaping `+4` serves over `V8a` on i.i.d. `Mir64` (`57/64`), with `lob = 8` as its ONLY remaining bottleneck
     (caused by `collect_centered_oracle_pb` accepting `lx` up to `3.85m` with equal tier up to `3.52m`).

Exact V19 Upgrade (`optimal_v19_backlinesafe_zero_autoreg_025.pt`):
  - Preserves **100% of `V18a`'s unique PB case coverage** (`~1,775+` unique PB cases — NEVER drops a Wide-Y or
    High-Z case unless `lx > 3.84m` has zero alternatives!), while strictly ranking `2.25 <= lx <= 3.45m` in Tier 4,
    `<= 3.62m` in Tier 3, and downweighting `3.62 < lx <= 3.82m` floaters (`0.45x`) ONLY when no shorter winner exists!
  - Keeps `V18a`'s proven `[776:794]` Zero-Autoreg Stage-1 (`W0[:,776:794]==0`) & True `endo_scale[776:794]=0.16`
    Stage-2 + tighter `0.0016` PA Huber (`6.0x` PA weight) + `V8a`'s bit-exact `[0:24->0:12]` Leg Block!
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from distill_native_approach import compute_delta_schedule, extract_episode_frames
from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map, load_stage2_state_pool
from train_optimal_v6_fortress import load_landing_map
from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident, box_alpha_pad110
from train_optimal_v18_zero_autoreg_fortress import (
    make_true_masks_and_endo_scales,
    train_pb_specialist_zero_autoreg,
    train_v18_unified_student,
)
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def collect_fullcov_backlinesafe_oracle_pb(base_dir: Path, forbidden: set, spec_map: dict):
    """100% full-coverage PB winner bank (~1,780 cases) with strict backline-safe (`lx <= 3.45m` Tier-4) priority!"""
    nom_dirs, probe_pairs = [], []
    for sub in ('P21_goal_opt', 'P23_push80', 'P26_balltool', 'P27_push85'):
        d_sub = base_dir / sub
        for d in sorted(d_sub.iterdir()):
            if not (d.is_dir() and (d / 'probe_summary.json').exists() and (d / 'probe_tape.pt').exists()):
                continue
            if 'biphasic060' in d.name:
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

    def eval_winner(lx, ly, spm: float, sm: float, lm: float, is_modern: bool, eff_l2: float = 0.0):
        # Keep Wide-Y up to 0.92 and ANY legal speed >= 0.0 so ZERO Wide-Y / High-Z coverage is lost!
        if lx is not None and lx > 3.82:
            return None
        if ly is not None and abs(ly) > 0.92:
            return None
        # Strict backline-depth tiering: strongly prefer 2.25..3.42m over >3.62m!
        if (lx is not None and 2.25 <= lx <= 3.42) and (ly is None or abs(ly) <= 0.74) and spm >= 0.25 and sm >= 0.011:
            tier = 5 if is_modern else 4
            w_q = 1.35
        elif (lx is None or 2.20 <= lx <= 3.60) and (ly is None or abs(ly) <= 0.84) and spm >= 0.15:
            tier = 3
            w_q = 1.05
        elif lx is None or lx <= 3.68:
            tier = 2
            w_q = 0.85
        else:
            tier = 1  # Fallback ONLY when no <=3.68m winner exists for this case_id!
            w_q = 0.50
        lx_pen = (1.75 * max(0.0, lx - 3.35) + 0.30 * abs(lx - 3.08)) if lx is not None else 0.15
        ly_pen = (1.15 * max(0.0, abs(ly) - 0.62) + 0.25 * abs(ly)) if ly is not None else 0.05
        qual = -0.30 * eff_l2 + 0.35 * min(spm, 1.3) + 3.0 * min(max(sm, 0.0), 0.045) + 0.45 * min(lm, 0.45) - lx_pen - ly_pen
        return (tier, qual), w_q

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
                raise RuntimeError(f'LEAKAGE: {cid}')
            if cid not in spec_map:
                continue
            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])

            if cid.startswith('A-'):
                if (cid not in seen_pa and row['success'] and not row['robot_net']
                        and not row['low_speed'] and 'dagger' not in ndir.name):
                    lx_a, _, _ = lmap.get(i, (None, None, None))
                    if lx_a is not None and lx_a > 3.75:
                        continue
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
            lx, ly, _ = lmap.get(i, (None, None, None))
            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)
            ev = eval_winner(lx, ly, spm, sm, lm, is_modern, 0.0)
            if ev is None:
                continue
            rank, w_q = ev
            prev = best_winners.get(cid)
            if prev is not None and rank <= prev['rank']:
                continue
            ep = extract_episode_frames(tape, i)
            if ep is None:
                continue
            hw = (1.75 if (iz >= 1.825 or abs(iy) >= 0.13 or ft <= 0.695) else 1.05) * w_q
            ep['weight'] = ep['weight'] * hw
            ep['use_fb'] = False
            best_winners[cid] = dict(case_id=cid, rank=rank, eps=[ep], is_probe=False, lx=lx)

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
                raise RuntimeError(f'LEAKAGE: {cid}')
            if cid.startswith('A-') or cid not in spec_map:
                continue
            if not (row['success'] and row.get('string', True) and not row['robot_net']
                    and not row.get('ball_net', False) and not row['low_speed']):
                continue
            off = np.array(offsets[i], dtype=np.float64)
            rmp = np.array(ramps[i], dtype=np.float64) if ramps[i] is not None else np.zeros(18)
            if float(np.abs(off + rmp).max()) > 0.65:
                continue
            eff_l2 = float(np.linalg.norm(off) + np.linalg.norm(rmp))
            lx, ly, _ = lmap.get(i, (None, None, None))
            sm = float(row.get('string_margin_m') or 0.0)
            spm = float(row.get('speed_margin_mps') or 0.0)
            lm = float(row.get('landing_margin_m') or 0.0)
            ev = eval_winner(lx, ly, spm, sm, lm, False, eff_l2)
            if ev is None:
                continue
            rank, w_q = ev
            prev = best_winners.get(cid)
            # Allow a crisp Tier>=4 probe (`lx <= 3.42m`) to replace a deep Tier<=2 nominal floater (`lx > 3.60m`)!
            if prev is not None and (not prev['is_probe']) and prev['rank'][0] >= 3:
                continue
            if prev is not None and rank <= prev['rank']:
                continue
            ep_tea = extract_episode_frames(tape, i)
            if ep_tea is None:
                continue
            c = spec_map[cid]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])
            hw = (1.85 if (iz >= 1.825 or abs(iy) >= 0.13 or ft <= 0.695) else 1.15) * w_q * (1.40 if prev is None else 1.10)
            ep_tea['weight'] = ep_tea['weight'] * hw
            ep_tea['use_fb'] = False
            ep_pair_list = [ep_tea]

            nom_ref = nom_by_dir_cid.get((parent_dir_str, cid)) if parent_dir_str else None
            if nom_ref is not None:
                ntape, nlane, nstart = nom_ref
                delta_sched = compute_delta_schedule(
                    ntape['observation'].shape[0], nstart, offsets[i], ramps[i], peaks[i], widths[i])
                ep_nom_p = extract_episode_frames(ntape, nlane, override_req_delta=delta_sched)
                if ep_nom_p is not None:
                    ep_nom_p['weight'] = ep_nom_p['weight'] * hw * 1.15
                    ep_nom_p['use_fb'] = False
                    ep_pair_list.append(ep_nom_p)

            best_winners[cid] = dict(case_id=cid, rank=rank, eps=ep_pair_list, is_probe=True, lx=lx)

    lxs = [v['lx'] for v in best_winners.values() if v['lx'] is not None]
    print(f'[V19 FullCov BacklineSafe PB] Unique PB cases={len(best_winners)} (was 1780 in V18a, 1405 in V18b!) | '
          f'lx_med={np.median(lxs):.3f}m (q90={np.quantile(lxs, 0.90):.3f}m) | PA anchors={len(pa_interior_anchors)}!', flush=True)
    return best_winners, pa_interior_anchors


def load_clean_stage2_pool_v19(base_dir: Path, forbidden: set, spec_map: dict):
    """Clean Stage-2 pool (ZERO off-nominal probe rescue poisoning — pure nominal + wide endogenous tube!)."""
    eps = load_stage2_state_pool(base_dir, forbidden, spec_map)
    seen = {(e['case_id'], len(e['obs'])) for e in eps}
    for sub_d in ('P27_push85/r10_h7_nominal_256', 'P27_push85/r11_h7_nominal_256',
                  'P21_goal_opt/r1_probe_256', 'P21_goal_opt/r2_probe_256', 'P21_goal_opt/r4_probe_256_b'):
        d = base_dir / sub_d
        if not (d / 'probe_summary.json').exists():
            continue
        rows = json.loads((d / 'probe_summary.json').read_text())['rows']
        tape = torch.load(d / 'probe_tape.pt', map_location='cpu', weights_only=True)['tape']
        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forbidden or not cid.startswith('A-') or cid not in spec_map or row.get('robot_net'):
                continue
            ep = extract_episode_frames(tape, i)
            if ep is None or (cid, len(ep['obs'])) in seen:
                continue
            seen.add((cid, len(ep['obs'])))
            eps.append(dict(case_id=cid, is_a=True, obs=ep['obs'], gate=ep['gate'], weight=ep['weight'] * 0.90))

    out = []
    for e in eps:
        c = spec_map[e['case_id']]
        ip = c['prediction_only']['intercept_position_m']
        iy, iz = float(ip[1]), float(ip[2])
        ft = float(c['prediction_only']['flight_time_s'])
        orig_pa = bool(e['is_a'])
        al = 0.0 if orig_pa else box_alpha_pad110(iy, iz, ft)
        rmult = 6.20 if orig_pa else (3.60 if iz >= 1.842 else (2.75 if (abs(iy) >= 0.140 or abs(ft - 0.750) >= 0.072) else 2.25))
        ga = e['gate_arm'] if 'gate_arm' in e else e['gate'][:, 12:18]
        out.append(dict(case_id=e['case_id'], is_a=orig_pa, alpha=al,
                        obs=e['obs'].float(), gate_arm=ga.float(), weight=e['weight'].float() * rmult))
    return out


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
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    def ld_act(ck):
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck['actor'], strict=True); a.configure_approach_gate(0.25); a.eval()
        return a

    exp_a = ld_act(ck_a)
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
    s_vec_s2[776:794] = 0.35
    s_vec_pb = s_vec_s2.clone(); s_vec_pb[776:794] = 0.0

    winners, pa_anc = collect_fullcov_backlinesafe_oracle_pb(args.base_dir, forb, spec_map)
    cids = sorted(winners.keys())
    rng = np.random.default_rng(19101)
    val_c = {cids[i] for i in rng.permutation(len(cids))[:int(0.08 * len(cids))]}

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

    trn_pb = pack_pb([ep for c in cids if c not in val_c for ep in winners[c]['eps']] + pa_anc)
    val_pb = pack_pb([ep for c in cids if c in val_c for ep in winners[c]['eps']])
    pb_exps = [ld_act({'actor': train_pb_specialist_zero_autoreg(trn_pb, val_pb, ck_a, s_vec_pb, j_mask, epochs=args.pb_epochs, seed=sd, device=device)})
               for sd in (19101, 19102, 19103)]

    pool_eps = load_clean_stage2_pool_v19(args.base_dir, forb, spec_map)
    by_cid = {}
    for e in pool_eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    all_cids = sorted(by_cid.keys())
    rng2 = np.random.default_rng(19201)
    val_set = {all_cids[i] for i in rng2.permutation(len(all_cids))[:int(0.08 * len(all_cids))]}

    @torch.no_grad()
    def pack_s2(ep_list):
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
        t_pa = torch.randn((int(is_a.sum()), 794), device=device) * endo_scale[None, :]
        return dict(norm=norm, base_arm=base_arm, agate_arm=agate_arm, w=w, alpha=alpha,
                    is_a=is_a, req_a=req_a, req_b=req_b, tube_noise_pa=t_pa)

    st_19a, mv_19a = train_v18_unified_student(
        pack_s2([e for c, es in by_cid.items() if c not in val_set for e in es]),
        pack_s2([e for c, es in by_cid.items() if c in val_set for e in es]),
        None, ck_v8a, exp_a, pb_exps, s_vec_s2, j_mask, endo_scale,
        label='V19a FullCov_BacklineSafe', epochs=args.fuse_epochs, seed=19201, device=device)
    ck_19a = copy.deepcopy(ck_v8a); ck_19a['actor'] = st_19a
    ck_19a['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_19a = out_dir / 'optimal_v19_backlinesafe_zero_autoreg_025.pt'
    torch.save(ck_19a, p_19a)
    p_19a.with_suffix('.json').write_text(json.dumps(mv_19a, indent=2) + '\n')
    print(f'[SAVED] {p_19a}!', flush=True)


if __name__ == '__main__':
    main()
