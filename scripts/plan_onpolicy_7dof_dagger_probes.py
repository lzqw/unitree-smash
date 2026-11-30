#!/usr/bin/env python3
"""On-Policy Closed-Loop 7-DoF Aim-Locked FK-IK Surgical Probe Planner (for 0.60s Leg-Isolated Policy).

Given an on-policy nominal rollout directory (e.g. 512 disjoint serves = 256 PA + 256 PB rolled out
by the current student policy itself), identifies all closed-loop failures & razor-edge marginals
(both PA and PB!) and plans 4 minimum-norm, court-centered (x=3.05m, y=0.00m) 7-DoF FK-IK +
pure-translational whip branches per case around the student's OWN trajectory!
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from plan_jacobian_probes import (
    quat_wxyz_to_rot, solve_nonlinear_ik, clip_action_vec, reserved_case_ids,
)
from plan_biphasic_cockwhip_probes import solve_aimlocked_dynamic_ik, pure_translational_whip
from quadsmash.rl.supermimic_physical_dataset_v1 import decode_physical
from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2


def generate_disjoint_ab_specs(out_dir: Path, execution_root: Path, seed_a: int, seed_b: int):
    from freeze_full_racket_protocol_v4 import incoming_cases
    forb = set(reserved_case_ids(execution_root))
    for fn in ('val256_strict.spec.json', 'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json'):
        pf = out_dir / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    ca = [c for c in incoming_cases(320, seed_a, 'A') if c['case_id'] not in forb][:256]
    cb = [c for c in incoming_cases(320, seed_b, 'B') if c['case_id'] not in forb][:256]
    assert len(ca) == 256 and len(cb) == 256
    # Two balanced 256-serve nominal specs (128 PA + 128 PB each = 512 fresh i.i.d. serves!)
    sp1 = out_dir / f'onpol_nom1_s{seed_a}.spec.json'
    sp2 = out_dir / f'onpol_nom2_s{seed_a}.spec.json'
    sp1.write_text(json.dumps(dict(mode='nominal', cases=ca[:128] + cb[:128], offsets=None, record_tape=True), indent=2) + '\n')
    sp2.write_text(json.dumps(dict(mode='nominal', cases=ca[128:] + cb[128:], offsets=None, record_tape=True), indent=2) + '\n')
    print(f'[OnPol Gen] Wrote 512 strictly disjoint i.i.d. serves -> {sp1.name}, {sp2.name}', flush=True)


def plan_from_nominals(nom_dirs, nom_specs, out_prefix: Path, max_batches: int = 2):
    pw = PhysicalWorldV2('c2264fcece90b042c7c6a1cac7d516af83972729d0402947e3a519041e184cf2')
    geom = pw.geometry
    racket_id = geom.ids['Racket']

    candidates = []
    tot_a, ok_a, tot_b, ok_b = 0, 0, 0, 0
    for ndir, nspec in zip(nom_dirs, nom_specs):
        ndir, nspec = Path(ndir), Path(nspec)
        cases = json.loads(nspec.read_text())['cases']
        rows = json.loads((ndir / 'probe_summary.json').read_text())['rows']
        eps = {}
        for line in (ndir / 'episodes.jsonl').read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('episode_index', 0) == 0 and r['env_id'] not in eps:
                eps[r['env_id']] = r
        blob = torch.load(ndir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        start_tick = int(blob.get('start_capture_tick', 200))

        for i, (c_obj, r) in enumerate(zip(cases, rows)):
            is_a = c_obj['case_id'].startswith('A-')
            ok = bool(r['success'] and r.get('string', True) and not r['robot_net'] and not r['low_speed'])
            if is_a:
                tot_a += 1; ok_a += int(ok)
            else:
                tot_b += 1; ok_b += int(ok)
            e = eps[i]
            land = e.get('first_landing_m') or [3.0, 0.0, 0.0]
            lx = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.0
            ly = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.0
            spm = float(r.get('speed_margin_mps') or 0.0)
            sm = float(r.get('string_margin_m') or 0.0)

            if ok:
                border_gap = min(4.0 - lx, lx - 2.0, 1.0 - abs(ly))
                if border_gap < 0.22 or spm < 0.22 or sm < 0.010:
                    candidates.append((2, 0 if is_a else 1, border_gap, ndir, tape, start_tick, i, c_obj, r, e, 'MARGINAL'))
                continue

            # Genuine closed-loop failure! Prioritize PA failures first (highest marginal value & easiest 10mm fix!),
            # then PB string-hit failures (LOW_SPD / BNET / OOB), then PB near-miss FRAME_HITs!
            if r['frame'] and not r['string']:
                kind = 'FRAME_HIT'
                prio = 0 if is_a else 1
                sub_m = abs(sm) if sm else 0.05
            elif r['string']:
                kind = 'LOW_SPD' if r['low_speed'] else ('BALL_NET' if (r.get('ball_net') or e.get('shuttle_net_contact') or not e.get('crossed_net')) else 'OOB')
                prio = 0
                sub_m = 0.0
            else:
                kind = 'NO_CONTACT'
                prio = 1 if is_a else 2
                sub_m = 0.10
            candidates.append((prio, 0 if is_a else 1, sub_m, ndir, tape, start_tick, i, c_obj, r, e, kind))

    tot = tot_a + tot_b
    ok_tot = ok_a + ok_b
    print(f'[OnPol Nominal Audit] Total={ok_tot}/{tot} ({100*ok_tot/max(1,tot):.2f}%) | '
          f'PA={ok_a}/{tot_a} ({100*ok_a/max(1,tot_a):.2f}%) | PB={ok_b}/{tot_b} ({100*ok_b/max(1,tot_b):.2f}%)!', flush=True)

    candidates.sort(key=lambda x: x[:3])
    n_batches = min(max_batches, max(1, len(candidates) // 64))
    out_paths = []

    for b_num in range(n_batches):
        sl = candidates[b_num * 64:(b_num + 1) * 64]
        if len(sl) < 64:
            sl = sl + candidates[:64 - len(sl)]
        out_cases, out_offsets, out_ramps, out_peaks, out_widths, branch_meta = [], [], [], [], [], []
        k_cnt = {}

        for _, _, _, ndir, tape, start_tick, i, c_obj, r, e, kind in sl:
            k_cnt[kind] = k_cnt.get(kind, 0) + 1
            ep0 = tape['episode'][:, i] == 0
            st = tape['state'][ep0, i].float()
            hc = tape['had_contact'][ep0, i].numpy()
            pres = tape['present'][ep0, i].numpy()
            v_in = np.array(c_obj['prediction_only']['incoming_velocity_mps'], dtype=np.float64)
            ip = c_obj['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])

            if hc.any():
                rel_idx = int(np.nonzero(hc)[0][0])
                c_idx = max(0, rel_idx - 1)
                c_tick = start_tick + rel_idx
            else:
                d_all = decode_physical(st)
                with torch.no_grad():
                    fk = geom.forward(d_all['joint_position'], d_all['joint_velocity'],
                                      d_all['root_position_w'], d_all['root_quaternion_w'],
                                      d_all['root_link_velocity_w'], d_all['root_angular_velocity_w'])
                    dists = np.linalg.norm(d_all['ball_position_w'].numpy() - fk['position'][:, racket_id].numpy(), axis=-1)
                    dists[~pres] = 9.9
                    c_idx = int(np.argmin(dists))
                    c_tick = start_tick + c_idx

            d0 = decode_physical(st[c_idx].float().unsqueeze(0))
            with torch.no_grad():
                fk0 = geom.forward(d0['joint_position'], d0['joint_velocity'], d0['root_position_w'],
                                   d0['root_quaternion_w'], d0['root_link_velocity_w'], d0['root_angular_velocity_w'])
                R0 = fk0['rotation'][0, racket_id].numpy().astype(np.float64)
            n0_pos = R0[:, 0].copy()
            if n0_pos[0] < 0:
                n0_pos = -n0_pos

            cm = e.get('first_approach_contact_motion')
            loc_z = 0.0
            if cm and all(k in cm for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
                Rc = quat_wxyz_to_rot(cm['racket_quaternion_w'])
                loc_z = float((Rc.T @ (np.array(cm['point_m']) - np.array(cm['racket_center_m'])))[2])

            t_ny_c = float(np.clip(0.00 - 0.38 * iy, -0.15, +0.15))
            t_ny_in = float(np.clip(-0.03 - 0.52 * iy, -0.20, +0.20))

            if kind in ('FRAME_HIT', 'NO_CONTACT'):
                # Mix 2 ultra-smooth minimum-norm static IK branches + 2 7-DoF Aim-Locked Dynamic Delayed-Intercept branches!
                da_g, dt_g = solve_nonlinear_ik(
                    geom, racket_id, st[c_idx], v_in,
                    target_yz=(0.0, float(np.clip(loc_z, -0.015, 0.015))), target_nyz=(t_ny_c, -0.02),
                    w_yz=130.0, w_n=28.0, w_dq=0.35, steps=40, dq_limit=0.24)
                da_s, dt_s = solve_nonlinear_ik(
                    geom, racket_id, st[c_idx], v_in,
                    target_yz=(0.0, 0.0), target_nyz=(t_ny_in, -0.05),
                    w_yz=155.0, w_n=40.0, w_dq=0.18, steps=45, dq_limit=0.32)
                dt_i1 = 0.020 if (loc_z > 0.050 or iz >= 1.825) else 0.006
                dt_i2 = 0.032 if (loc_z > 0.050 or iz >= 1.825) else 0.014
                dt_bd = (0.004, 0.054) if (loc_z > 0.050 or iz >= 1.825) else (-0.012, 0.032)
                da_d1, dt_d1, _, _, q_d1 = solve_aimlocked_dynamic_ik(
                    geom, racket_id, st[c_idx], v_in, target_yz=(0.0, -0.006), target_nyz=(t_ny_c, -0.02),
                    dt_init=dt_i1, dt_bounds=dt_bd, w_n=48.0, dq_limit=0.36)
                da_d2, dt_d2, _, _, q_d2 = solve_aimlocked_dynamic_ik(
                    geom, racket_id, st[c_idx], v_in, target_yz=(0.0, -0.014), target_nyz=(t_ny_in, -0.06),
                    dt_init=dt_i2, dt_bounds=dt_bd, w_n=75.0, dq_limit=0.40)
                t_dir1 = np.array([0.99, t_ny_c, -0.02])
                t_dir2 = np.array([0.99, t_ny_in, -0.06])
                w1 = pure_translational_whip(geom, racket_id, st[c_idx], q_d1, t_dir1)
                w2 = pure_translational_whip(geom, racket_id, st[c_idx], q_d2, t_dir2)
                branches = [
                    (clip_action_vec(1.00 * da_g, 0.36), [0.0] * 18, c_tick + dt_g, 50, 'onpol_frame_gentle'),
                    (clip_action_vec(1.05 * da_s, 0.46), clip_action_vec(0.18 * w1, 0.24), c_tick + dt_s, 52, 'onpol_frame_smash'),
                    (clip_action_vec(1.00 * da_d1, 0.52), clip_action_vec(0.28 * w1, 0.34), c_tick + dt_d1, 56, 'onpol_dyn7d_mild'),
                    (clip_action_vec(1.05 * da_d2, 0.58), clip_action_vec(0.38 * w2, 0.44), c_tick + dt_d2, 58, 'onpol_dyn7d_whip'),
                ]
            elif kind == 'LOW_SPD':
                # Pure translational whip (zero face twist!) + sweet-spot & inward-court aim lock!
                da_d1, dt_d1, _, _, q_d1 = solve_aimlocked_dynamic_ik(
                    geom, racket_id, st[c_idx], v_in, target_yz=(0.0, -0.005), target_nyz=(t_ny_c, 0.00),
                    dt_init=0.012, dt_bounds=(-0.004, 0.035), w_n=55.0, dq_limit=0.28)
                w_pure = pure_translational_whip(geom, racket_id, st[c_idx], q_d1, np.array([0.995, t_ny_c, 0.00]))
                branches = [
                    ([0.0] * 18, clip_action_vec(0.28 * w_pure, 0.32), c_tick, 46, 'onpol_spd_pure28'),
                    ([0.0] * 18, clip_action_vec(0.42 * w_pure, 0.46), c_tick, 48, 'onpol_spd_pure42'),
                    (clip_action_vec(0.95 * da_d1, 0.36), clip_action_vec(0.32 * w_pure, 0.38), c_tick + dt_d1, 52, 'onpol_spd_aim32'),
                    (clip_action_vec(1.00 * da_d1, 0.40), clip_action_vec(0.46 * w_pure, 0.50), c_tick + dt_d1, 54, 'onpol_spd_aim46'),
                ]
            else:
                # BALL_NET, OOB, MARGINAL: exact closed-loop Newton normal correction from measured landing!
                land = e.get('first_landing_m') or [3.0, 0.0, 0.0]
                lx = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.0
                ly = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.0
                is_short = (kind == 'BALL_NET') or (lx < 2.40)
                dn_y = -0.18 * float(np.clip(ly, -1.5, 1.5))
                dn_z = +0.14 if is_short else -float(np.clip((lx - 3.05) * 0.22, -0.12, 0.28))
                tny1 = float(np.clip(n0_pos[1] + dn_y, -0.24, 0.24))
                tnz1 = float(np.clip(n0_pos[2] + dn_z, -0.24, 0.34))
                tny2 = float(np.clip(n0_pos[1] + 1.50 * dn_y, -0.30, 0.30))
                tnz2 = float(np.clip(n0_pos[2] + 1.45 * dn_z, -0.30, 0.40))
                da_a1, dt_a1 = solve_nonlinear_ik(geom, racket_id, st[c_idx], v_in, target_yz=(0.0, 0.0), target_nyz=(tny1, tnz1), w_yz=100.0, w_n=45.0, w_dq=0.30, steps=40, dq_limit=0.26)
                da_a2, dt_a2 = solve_nonlinear_ik(geom, racket_id, st[c_idx], v_in, target_yz=(0.0, 0.0), target_nyz=(tny2, tnz2), w_yz=100.0, w_n=55.0, w_dq=0.20, steps=45, dq_limit=0.34)
                w_pure = pure_translational_whip(geom, racket_id, st[c_idx], d0['joint_position'][0, 12:18], np.array([0.99, tny1, tnz1]))
                branches = [
                    (clip_action_vec(1.0 * da_a1, 0.34), [0.0] * 18, c_tick + dt_a1, 48, f'onpol_{kind.lower()}_1x'),
                    (clip_action_vec(1.1 * da_a2, 0.44), [0.0] * 18, c_tick + dt_a2, 50, f'onpol_{kind.lower()}_1.5x'),
                    (clip_action_vec(1.0 * da_a1, 0.36), clip_action_vec(0.20 * w_pure, 0.26), c_tick + dt_a1, 50, f'onpol_{kind.lower()}_spd1'),
                    (clip_action_vec(1.05 * da_a2, 0.44), clip_action_vec(0.28 * w_pure, 0.32), c_tick + dt_a2, 52, f'onpol_{kind.lower()}_spd2'),
                ]

            for b_idx, (off, rmp, pt, wt, tag) in enumerate(branches):
                out_cases.append(c_obj)
                out_offsets.append(off)
                out_ramps.append(rmp)
                out_peaks.append(float(pt))
                out_widths.append(float(wt))
                branch_meta.append(dict(case_id=c_obj['case_id'], kind=kind, branch=b_idx, tag=tag,
                                        nominal_dir=str(ndir.resolve())))

        out_p = Path(f'{out_prefix}_b{b_num+1}.spec.json')
        out_p.write_text(json.dumps(dict(
            mode='onpolicy_7dof_dagger_probe',
            nominal_dir=str(Path(nom_dirs[0]).resolve()),
            cases=out_cases,
            offsets=out_offsets,
            ramp_offsets=out_ramps,
            peak_ticks=out_peaks,
            width_ticks=out_widths,
            branch_meta=branch_meta,
            gate_mode='approach_gate',
            record_tape=True,
        ), indent=2) + '\n')
        out_paths.append(out_p)
        print(f'[OnPol Plan] Wrote {out_p.name} (256 lanes) | breakdown={k_cnt}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--out-dir', type=Path, required=True)
    g.add_argument('--g07-execution-root', type=Path, required=True)
    g.add_argument('--seed-a', type=int, required=True)
    g.add_argument('--seed-b', type=int, required=True)

    pl = sub.add_parser('plan')
    pl.add_argument('--nom-dirs', type=Path, nargs='+', required=True)
    pl.add_argument('--nom-specs', type=Path, nargs='+', required=True)
    pl.add_argument('--out-prefix', type=Path, required=True)
    pl.add_argument('--max-batches', type=int, default=2)

    args = p.parse_args()
    if args.cmd == 'generate':
        generate_disjoint_ab_specs(args.out_dir, args.g07_execution_root, args.seed_a, args.seed_b)
    else:
        plan_from_nominals(args.nom_dirs, args.nom_specs, args.out_prefix, args.max_batches)


if __name__ == '__main__':
    main()
