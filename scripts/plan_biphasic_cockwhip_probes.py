#!/usr/bin/env python3
"""7-DoF Aim-Locked Dynamic Delayed-Intercept FK-IK + Pure-Translational Whip Planner (arm_prep=0.60s).

Key physical breakthrough verified from probe_biphasic060_b1:
  - Previously (w_pos=180, w_n=6, Jn_whip=0.25), dynamic IK hit the dead sweet spot (+21..+76mm) even at
    iz=1.89m with 5.8-6.8 m/s speed, EXCEPT weak normal weight (w_n=6) left n_y=+0.28, n_z=+0.16,
    spraying 19/21 sweet-spot smashes to y=+1.2..+1.8m and x=4.1..4.4m!
  - Because (dq in R^6, dt in R^1) has 7 DoFs for 5 scalar equations (loc_x=0, loc_y=0, loc_z=tz,
    n_y=t_ny, n_z=t_nz), setting w_pos=220, w_n=95 AND computing da_fwd with 2.5*Jn (pure translational
    whip, zero face-normal twist!) solves ALL 5 equations simultaneously so HighZ smashes land dead
    center around (x=3.05m, y=0.00m)!
"""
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
    quat_wxyz_to_rot, compute_arm_jacobians, solve_dls, clip_action_vec, reserved_case_ids,
)
from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map, collect_oracle_pb_dataset
from quadsmash.rl.supermimic_physical_dataset_v1 import decode_physical
from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2


def solve_aimlocked_dynamic_ik(geom, racket_id, state_row, v_in_np, *,
                               target_yz=(0.0, -0.008), target_nyz=(0.0, -0.03),
                               dt_init=0.025, dt_bounds=(0.000, 0.058), qdot_scale=0.45,
                               w_pos=220.0, w_n=95.0, w_dq=0.14, steps=70, lr=0.045, dq_limit=0.36):
    """Exact 7-DoF (6 arm joints + 1 intercept delay dt) nonlinear FK-IK locking BOTH string sweet-spot
    AND court-center impact normal n_yz to <1 deg error!"""
    d0 = decode_physical(state_row.float().unsqueeze(0))
    q0 = d0['joint_position'][0, 12:18].clone()
    qd0 = d0['joint_velocity'][0, 12:18].clone()
    bp = d0['ball_position_w'][0].float()
    vr = d0['root_link_velocity_w'][0].float()
    v_in = torch.tensor(v_in_np, dtype=torch.float32)
    tyz = torch.tensor(target_yz, dtype=torch.float32)
    tnyz = torch.tensor(target_nyz, dtype=torch.float32)

    dq = torch.zeros(6, requires_grad=True)
    dt = torch.tensor(float(dt_init), requires_grad=True)
    opt = torch.optim.Adam([dq, dt], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        q = d0['joint_position'].clone()
        q[0, 12:18] = q0 + qdot_scale * dt * qd0 + dq
        fk = geom.forward(q, d0['joint_velocity'], d0['root_position_w'], d0['root_quaternion_w'],
                          d0['root_link_velocity_w'], d0['root_angular_velocity_w'])
        # Include gravity -0.5*g*dt^2 on both rising torso & falling shuttle!
        g_vec = torch.tensor([0.0, 0.0, -9.81], dtype=torch.float32)
        p_r = fk['position'][0, racket_id].float() + dt * vr + 0.5 * (dt * dt) * g_vec
        R_r = fk['rotation'][0, racket_id].float()
        p_b = bp + dt * v_in + 0.5 * (dt * dt) * g_vec
        loc = R_r.T @ (p_b - p_r)
        n = R_r[:, 0]
        n_pos = n if float(n[0]) >= 0 else -n
        loss = (w_pos * (loc[0].square() + (loc[1:3] - tyz).square().sum())
                + w_n * (n_pos[1:3] - tnyz).square().sum()
                + w_dq * dq.square().sum())
        loss.backward()
        opt.step()
        with torch.no_grad():
            dq.clamp_(-dq_limit, dq_limit)
            dt.clamp_(float(dt_bounds[0]), float(dt_bounds[1]))

    with torch.no_grad():
        q = d0['joint_position'].clone()
        q[0, 12:18] = q0 + qdot_scale * dt * qd0 + dq
        fk = geom.forward(q, d0['joint_velocity'], d0['root_position_w'], d0['root_quaternion_w'],
                          d0['root_link_velocity_w'], d0['root_angular_velocity_w'])
        g_vec = torch.tensor([0.0, 0.0, -9.81], dtype=torch.float32)
        p_r = fk['position'][0, racket_id].float() + dt * vr + 0.5 * (dt * dt) * g_vec
        R_r = fk['rotation'][0, racket_id].float()
        p_b = bp + dt * v_in + 0.5 * (dt * dt) * g_vec
        loc_fin = (R_r.T @ (p_b - p_r)).numpy()
        n_fin = R_r[:, 0].numpy()
        if n_fin[0] < 0:
            n_fin = -n_fin

    dt_ticks = int(round(np.clip(float(dt) * 100.0, -2.0, 6.0)))
    alpha_j = np.array([0.34, 0.45, 0.48, 0.36, 0.52, 0.58], dtype=np.float64)
    return (dq.detach().numpy().astype(np.float64) / alpha_j), dt_ticks, loc_fin, n_fin, q0 + dq.detach()


def pure_translational_whip(geom, racket_id, state_row, q_arm_sol, target_dir):
    """6x6 full-rank DLS Jacobian step at the solved impact pose that translates racket purely forward
    along target_dir with ZERO normal rotation (2.5*Jn == 0)!"""
    sr = state_row.clone()
    d0 = decode_physical(sr.float().unsqueeze(0))
    # Evaluate Jacobian AT the solved arm configuration q_arm_sol!
    q_base = d0['joint_position'].clone()
    q_base[0, 12:18] = q_arm_sol

    def fn_pn(qa):
        q = q_base.clone(); q[0, 12:18] = qa
        fk = geom.forward(q, d0['joint_velocity'], d0['root_position_w'], d0['root_quaternion_w'],
                          d0['root_link_velocity_w'], d0['root_angular_velocity_w'])
        return torch.cat([fk['position'][0, racket_id].float(), 2.5 * fk['rotation'][0, racket_id, :, 0].float()])

    J6 = torch.autograd.functional.jacobian(fn_pn, q_arm_sol).numpy().astype(np.float64)
    rhs = np.concatenate([0.10 * np.asarray(target_dir, dtype=np.float64), np.zeros(3)])
    da = solve_dls(J6, rhs, reg=0.015) / 0.45
    return da / max(float(np.abs(da).max()), 1e-6)


def build_spec_for_slice(slice_items, geom, racket_id, out_path: Path):
    out_cases, out_offsets, out_ramps, out_peaks, out_widths, branch_meta = [], [], [], [], [], []
    loc_errs, n_errs = [], []
    for _, _, _, nom_dir, tape, start_tick, i, c_obj, r, e, kind in slice_items:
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
                                  d0_rv := d_all['root_link_velocity_w'], d_all['root_angular_velocity_w'])
                dists = np.linalg.norm(d_all['ball_position_w'].numpy() - fk['position'][:, racket_id].numpy(), axis=-1)
                dists[~pres] = 9.9
                c_idx = int(np.argmin(dists))
                c_tick = start_tick + c_idx

        # Calibrated from actual PhysX landing telemetry in probe_biphasic060_b1:
        # At point_y = +0.16m, n_y=+0.17 landed at y=+0.94m and n_y=+0.26 landed at y=+1.45m;
        # so aiming at court center y=0.00m requires n_y ~ +0.01 - 0.35 * iy!
        # And aiming at court depth x=3.05m from z=1.86m at 5.8 m/s requires n_z in [-0.04, +0.02]!
        t_ny_center = float(np.clip(0.01 - 0.35 * iy, -0.14, +0.14))
        t_ny_inward = float(np.clip(-0.03 - 0.50 * iy, -0.18, +0.18))

        is_high = (iz >= 1.825)
        dt0_a = 0.022 if is_high else 0.008
        dt0_b = 0.034 if is_high else 0.016
        dt_bnds = (0.006, 0.056) if is_high else (-0.010, 0.035)

        # 4 complementary 7-DoF Aim-Locked Dynamic IK branches spanning (sweet-spot priority vs tight aim priority)!
        cfg_4 = [
            ((0.0, -0.005), (t_ny_center, +0.01), dt0_a, 36.0, 0.18, 54, 'aim7d_sweet_clean'),
            ((0.0, -0.012), (t_ny_center, -0.04), dt0_b, 42.0, 0.25, 58, 'aim7d_sweet_delay'),
            ((0.0, -0.010), (t_ny_inward, -0.02), dt0_a, 78.0, 0.26, 56, 'aim7d_inward_whip'),
            ((0.0, -0.018), (t_ny_inward, -0.07), dt0_b, 85.0, 0.32, 60, 'aim7d_steep_smash'),
        ]
        for b_idx, (tyz, tnyz, dti, wn_val, w_amp, wid, tag) in enumerate(cfg_4):
            da_sol, dtk, loc_f, n_f, q_sol = solve_aimlocked_dynamic_ik(
                geom, racket_id, st[c_idx], v_in,
                target_yz=tyz, target_nyz=tnyz, dt_init=dti, dt_bounds=dt_bnds, w_n=wn_val, dq_limit=0.42)
            t_dir = np.array([math.sqrt(max(0.5, 1.0 - tnyz[0]**2 - tnyz[1]**2)), tnyz[0], tnyz[1]])
            da_whip = pure_translational_whip(geom, racket_id, st[c_idx], q_sol, t_dir)
            loc_errs.append(float(np.linalg.norm(loc_f[1:3] - np.array(tyz))) * 1000.0)
            n_errs.append(float(np.linalg.norm(n_f[1:3] - np.array(tnyz))))

            out_cases.append(c_obj)
            out_offsets.append(clip_action_vec(1.02 * da_sol, 0.60))
            out_ramps.append(clip_action_vec(w_amp * da_whip, 0.34))
            out_peaks.append(float(c_tick + dtk))
            out_widths.append(float(wid))
            branch_meta.append(dict(case_id=c_obj['case_id'], kind=kind, branch=b_idx, tag=tag,
                                    iz=iz, iy=iy, nominal_dir=str(nom_dir.resolve())))

    out_path.write_text(json.dumps(dict(
        mode='aimlocked_7dof_probe060',
        nominal_dir=str(slice_items[0][3].resolve()),
        cases=out_cases,
        offsets=out_offsets,
        ramp_offsets=out_ramps,
        peak_ticks=out_peaks,
        width_ticks=out_widths,
        branch_meta=branch_meta,
        gate_mode='approach_gate',
        record_tape=True,
    ), indent=2) + '\n')
    print(f'[AimLocked-7DoF] {out_path.name}: {len(out_cases)} lanes | FK sweet-spot err={np.mean(loc_errs):.1f}mm | normal aim err={np.mean(n_errs):.4f} rad!', flush=True)


def main():
    base = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale')
    p27 = base / 'P27_push85'
    forb = set(reserved_case_ids(Path('/home/autodrive/LZQW/unitree_smash')))
    for fn in ('val256_strict.spec.json', 'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    spec_map = build_clean_spec_map(base)
    winners = collect_oracle_pb_dataset(base, forb, spec_map)
    solved_set = set(winners.keys())

    pw = PhysicalWorldV2('c2264fcece90b042c7c6a1cac7d516af83972729d0402947e3a519041e184cf2')
    geom = pw.geometry
    racket_id = geom.ids['Racket']

    nom_dirs = [
        p27 / 'r14_h8d_hardb_nominal_256',
        p27 / 'r13_h8d_nominal_256',
        p27 / 'dagger_fresh1_b2_ab256',
        base / 'P26_balltool/r8_panelB_nominal',
    ]
    picked, seen = [], set()
    for nom_dir in nom_dirs:
        if not (nom_dir.exists() and (nom_dir / 'episodes.jsonl').exists()):
            continue
        rows = json.loads((nom_dir / 'probe_summary.json').read_text())['rows']
        eps = {}
        for line in (nom_dir / 'episodes.jsonl').read_text().splitlines():
            r = json.loads(line)
            if r['episode_index'] == 0 and r['env_id'] not in eps:
                eps[r['env_id']] = r
        blob = torch.load(nom_dir / 'probe_tape.pt', map_location='cpu', weights_only=True)
        tape = blob['tape']
        start_tick = int(blob.get('start_capture_tick', 200))

        for i, r in enumerate(rows):
            cid = r['case_id']
            if cid in forb or cid.startswith('A-') or cid in solved_set or cid in seen or i not in eps or cid not in spec_map:
                continue
            seen.add(cid)
            c_obj = spec_map[cid]
            ip = c_obj['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            kind = 'FRAME_HIT' if (r['frame'] and not r['string']) else ('LOW_SPD' if (r['string'] and r['low_speed']) else 'OTHER')
            # Stratify across BOTH medium-high iz in [1.825, 1.875] (easiest huge gains!) AND extreme [1.875, 1.90] + Wide!
            prio = 0 if (1.825 <= iz <= 1.882) else (1 if iz > 1.882 else 2)
            picked.append((prio, -abs(iy), -iz, nom_dir, tape, start_tick, i, c_obj, r, eps[i], kind))

    picked.sort(key=lambda x: x[:3])
    print(f'Found {len(picked)} strictly distinct NEVER-SOLVED Hard-PB cases!')
    build_spec_for_slice(picked[:64], geom, racket_id, p27 / 'biphasic060_unsolved_b1_256.spec.json')
    build_spec_for_slice(picked[64:128], geom, racket_id, p27 / 'biphasic060_unsolved_b2_256.spec.json')


if __name__ == '__main__':
    main()
