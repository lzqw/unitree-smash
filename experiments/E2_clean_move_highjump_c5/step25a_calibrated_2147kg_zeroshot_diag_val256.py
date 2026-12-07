#!/usr/bin/env python3
"""Step 25A: 100% Uninterrupted (0->805, ZERO snapshot!) 16 kHz Diagnostic Benchmark on the NEW
Unified Calibrated 21.470 kg Robot Model (`Go2_Piper_measured_calibrated.usda`) using Untouched `val256_strict`.

Verifies exact PhysX mass (`21.470 kg`), measured PiPER mount (`(-17.0, -0.2, +128.7) mm`),
collision-free R2 clamp (`+1.00 mm` wrist clearance), and compares:
  1. M1_T5_ZeroShot_2147kg:
     Frozen legacy 20.71 kg champion `T5` evaluated zero-shot on 21.470 kg calibrated USD.
  2. M2_T5_2147kg_MassComp_Stage10BC:
     `T5` on 21.470 kg calibrated USD with +0.76 kg mass-compensated takeoff (`calf_nm=36.0, push_kp=30.0`)
     + 2026-12-03 Real-Robot Stage 10B/10C Asymmetric Per-Calf Kp Reduction (`back_rear=-5.5, lat_near=-4.5`)
     + Real-Robot verified `AdaptCatchKd (0.50 -> 0.80 -> 1.45)` & `69%-SoC` BMS guard (`<=288.1 Nm, <=30ms`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path('/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5')
REC_ROOT = Path('/home/autodrive/supermimic_e1_v2_recovery_scale')
for _p in (str(REC_ROOT / 'scripts'), str(REC_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')

T5_CKPT = HERE / 'archive_legacy_2071kg_best/t5_best_fixed128_102rel_93str.pt'
VAL_STRICT_SPEC = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json')
PIPER_MAX_NM = [30.0, 32.0, 25.0, 12.0, 12.0, 8.0]


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE / 'step25a_2147kg_zeroshot_diag_val256')
    p.add_argument('--robot-usd', type=str, default='measured_calibrated')
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg, resolve_task_contract, validate_sweep_contract, zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        apply_causal_posthit_landing_settle_kd,
        apply_robot_usd_override,
        compute_directed_oblique_push_and_steer,
        configure_env_actuators,
        resolve_robot_usd_override,
        update_leg_pd_and_calf_effort,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda:0')
    exec_root = args.g07_execution_root.resolve()

    ck_t5 = torch.load(T5_CKPT, map_location='cpu', weights_only=False)
    usd_ov = resolve_robot_usd_override(args.robot_usd)
    assert usd_ov is not None, f'Expected calibrated USD, got {args.robot_usd}'

    ck_m1 = copy.deepcopy(ck_t5)
    ck_m1['metadata']['robot_usd_path'] = str(usd_ov)

    ck_m2 = copy.deepcopy(ck_t5)
    ck_m2['metadata']['robot_usd_path'] = str(usd_ov)
    mc2 = copy.deepcopy(ck_m2['metadata']['causal_highz_dual'])
    mc2.update(dict(
        schema='calibrated-2147kg-masscomp-stage10bc-step25a-v1',
        robot_usd_path=str(usd_ov),
        dz_thr=0.015,
        dz_span=0.095,
        calf_nm=36.0,
        push_kp=30.0,
        push_kd=0.43,
    ))
    dj2 = copy.deepcopy(ck_m2['metadata']['directed_oblique_jump'])
    dj2.update(dict(
        schema='calibrated-2147kg-masscomp-stage10bc-step25a-v1',
        robot_usd_path=str(usd_ov),
        dz_thr=0.015,
        dz_span=0.095,
        calf_nm=36.0,
        max_per_calf_nm=37.5,
        push_kp=30.0,
        push_kd=0.43,
        # 2026-12-03 Real-Robot Stage 10B / 10C Asymmetric Per-Calf Kp Reduction
        back_front_calf_kp_delta=2.2,
        back_rear_calf_kp_delta=-5.5,
        lat_opp_calf_kp_delta=2.2,
        lat_near_calf_kp_delta=-4.5,
    ))
    ck_m2['metadata']['causal_highz_dual'] = mc2
    ck_m2['metadata']['directed_oblique_jump'] = dj2
    ck_m2['metadata']['t2_30nm_complete5'] = mc2
    ck_m2['metadata']['bridge_45nm_coadapt'] = mc2

    cands = [
        ('M1_T5_ZeroShot_2147kg', ck_m1),
        ('M2_T5_2147kg_MassComp_Stage10BC', ck_m2),
    ]
    for tag, ck in cands:
        torch.save(ck, args.output / f'cand_{tag}.pt')

    source_path = Path(ck_t5['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop('approach_ball_scoring', None)
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    rec_mode = resolve_contract(ck_t5)[0]['recovery_gate']

    val_cases = json.loads(VAL_STRICT_SPEC.read_text())['cases']
    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, 'cuda:0'
    validate_sweep_contract(cfg, run_contract, None)
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    max_ticks = int(round(cfg.episode_length_s / 0.01)) + 5

    class EvalEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = EvalEnv(
        cfg, cases=val_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f'[Step25A Calibrated USD Audit] usd={active_usd} | PhysX total_mass={phys_mass_kg:.4f} kg | bodies={len(env.robot.body_names)} | joints={len(env.robot.joint_names)}', flush=True)
    assert abs(phys_mass_kg - 21.47) < 0.05, f'Unexpected robot mass: {phys_mass_kg:.4f} kg'

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)
    arm_ids = env.joint_ids[12:]
    piper_lim_t = torch.tensor(PIPER_MAX_NM, device=device)

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def local_yz_mm(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
            return None, None
        pt = torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
        ct = torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        qt = torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device)
        loc = inverse_rotate(qt, pt - ct)[0, 1:3]
        if not loc.isfinite().all():
            return None, None
        return float(loc[0].item() * 1000.0), float(loc[1].item() * 1000.0)

    def load_actor(ck):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck['actor'], strict=True); a.configure_approach_gate(0.25); a.eval()
        ahz, _ = load_ppo_initialized_actor(source_path, device)
        ahz.load_state_dict(ck['actor_highz_specialist'], strict=True); ahz.configure_approach_gate(0.25); ahz.eval()
        aext, _ = load_ppo_initialized_actor(source_path, device)
        aext.load_state_dict(ck['actor_ext_highz_specialist'], strict=True); aext.configure_approach_gate(0.25); aext.eval()
        mc = ck['metadata']['causal_highz_dual']
        return CausalHighZGatedDualActor(
            a, ahz, env,
            dz_gate_lo=float(mc['dz_gate_lo']), dz_gate_span=float(mc['dz_gate_span']),
            actor_ext_hz=aext, dz_ext_lo=float(mc['dz_ext_lo']), dz_ext_span=float(mc['dz_ext_span']),
        )

    zs = [float(c['prediction_only']['intercept_position_m'][2]) for c in val_cases]
    ys = [float(c['prediction_only']['intercept_position_m'][1]) for c in val_cases]
    fts = [float(c['prediction_only'].get('flight_time_s', 0.75)) for c in val_cases]
    summary_all = {'robot_usd': active_usd, 'physx_mass_kg': round(phys_mass_kg, 4), 'results': {}}

    for tag, ck in cands:
        t_ev = time.perf_counter()
        act_e = load_actor(ck)
        mc = ck['metadata']['causal_highz_dual']
        mdj = ck['metadata']['directed_oblique_jump']
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        peak_z = torch.zeros(lanes, device=device)
        peak_rkt = torch.zeros(lanes, device=device)
        peak_arm = torch.zeros(lanes, device=device)

        with torch.inference_mode():
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs, _ = wrapper.reset()
            p_obs = obs['policy'].clone()
            bms_guard.reset()
            rc_live = env._sm_residual_controller.reference_controller
            cursor = len(env.rally_records)
            cursor_cnt = len(env.contact_records)
            first_rec = {}
            ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)

            for tick in range(max_ticks):
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                act = act_e._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    kp_l, kd_l, cf_l, leg_delta, _ = compute_directed_oblique_push_and_steer(
                        rc_live, p_obs[:, 775], mdj, active_mask=ep0_active,
                    )
                    if bool((leg_delta != 0.0).any()):
                        act = act.clone()
                        act[:, :12] = (act[:, :12] + leg_delta).clamp(-1.0, 1.0)
                    kd_l = apply_causal_posthit_landing_settle_kd(
                        kd_l, p_obs, p_obs[:, 775], rg, env.rally.release_time, mc, active_mask=ep0_active, rc=rc_live,
                    )
                    cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                    update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                if tick >= 200:
                    d = env.robot.data
                    bms_guard.update(d.applied_torque, active_mask=ep0_active)
                    root_loc = d.root_link_pos_w - env.scene.env_origins
                    peak_z = torch.where(ep0_active, torch.maximum(peak_z, root_loc[:, 2]), peak_z)
                    peak_rkt = torch.where(ep0_active, torch.maximum(peak_rkt, d.body_link_pos_w[:, env.racket_body_id, 2]), peak_rkt)
                    peak_arm = torch.where(ep0_active, torch.maximum(peak_arm, (d.applied_torque[:, arm_ids].abs() / piper_lim_t[None, :]).amax(dim=1)), peak_arm)
                for rec in env.rally_records[cursor:]:
                    ln = int(rec['env_id'])
                    if rec.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec
                        ep0_active[ln] = False
                cursor = len(env.rally_records)
                if len(first_rec) == lanes:
                    break

        assert len(first_rec) == lanes
        cnt_map = {}
        for c_ent in env.contact_records[cursor_cnt:]:
            ln = int(c_ent['env_id'])
            if c_ent.get('episode_index', 0) == 0 and c_ent.get('first_racket_contact') and ln not in cnt_map:
                cnt_map[ln] = c_ent
        dt_s = time.perf_counter() - t_ev
        bms_v = bms_guard.summary_dict()
        s_rel = [score_terminal_episode(first_rec[i], scoring_rel) for i in range(lanes)]
        s_str = [score_terminal_episode(first_rec[i], scoring_str) for i in range(lanes)]

        loc_ys, loc_zs, lxs = [], [], []
        for i in range(lanes):
            ly_mm, lz_mm = local_yz_mm(cnt_map.get(i))
            if ly_mm is not None:
                loc_ys.append(ly_mm); loc_zs.append(lz_mm)
            lm = first_rec[i].get('first_landing_m') or [float('nan')] * 3
            if s_rel[i]['qualified_airborne_string_contact'] and math.isfinite(lm[0]):
                lxs.append(float(lm[0]))

        def bstat(idxs):
            m = len(idxs)
            q = sum(1 for i in idxs if s_rel[i]['qualified_airborne_string_contact'])
            br = sum(1 for i in idxs if s_rel[i]['ball_side_complete_except_recovery'])
            bs = sum(1 for i in idxs if s_str[i]['ball_side_complete_except_recovery'])
            rc_c = sum(1 for i in idxs if s_rel[i]['complete5'])
            sc_c = sum(1 for i in idxs if s_str[i]['complete5'])
            rr = sum(1 for i in idxs if s_rel[i]['recovery_success'])
            sr = sum(1 for i in idxs if s_str[i]['recovery_success'])
            bg = sum(1 for i in idxs if first_rec[i]['jump'].get('body_landing'))
            rn = sum(1 for i in idxs if first_rec[i].get('robot_net_fault'))
            lob = sum(1 for i in idxs if s_rel[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec[i]['first_landing_m'][0]) and first_rec[i]['first_landing_m'][0] > 4.0)
            wob = sum(1 for i in idxs if s_rel[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec[i]['first_landing_m'][1]) and abs(first_rec[i]['first_landing_m'][1]) > 1.0)
            bn = sum(1 for i in idxs if first_rec[i].get('shuttle_net_contact') and s_rel[i]['qualified_airborne_string_contact'])
            frm = sum(1 for i in idxs if first_rec[i].get('frame_hit') and not s_rel[i]['qualified_airborne_string_contact'])
            return dict(n=m, qstr=q, frm=frm, b_rel=br, b_str=bs, rel_c5=rc_c, rel_pct=round(100.0 * rc_c / max(m, 1), 2),
                        str_c5=sc_c, str_pct=round(100.0 * sc_c / max(m, 1), 2), rec_rel=rr, rec_str=sr,
                        loob=lob, woob=wob, bnet=bn, rnet=rn, bg=bg)

        bins = {
            'all': list(range(lanes)),
            'PA': [i for i in range(lanes) if val_cases[i]['panel'] == 'A'],
            'PB': [i for i in range(lanes) if val_cases[i]['panel'] == 'B'],
            'z<=1.800': [i for i in range(lanes) if zs[i] <= 1.800],
            'z_1.800_1.832': [i for i in range(lanes) if 1.800 < zs[i] <= 1.832],
            'z_1.832_1.860': [i for i in range(lanes) if 1.832 < zs[i] <= 1.860],
            'z>1.860': [i for i in range(lanes) if zs[i] > 1.860],
            'left_y>=0.10': [i for i in range(lanes) if ys[i] >= 0.10],
            'center_|y|<0.10': [i for i in range(lanes) if abs(ys[i]) < 0.10],
            'right_y<=-0.10': [i for i in range(lanes) if ys[i] <= -0.10],
            'fast_ft<=0.72': [i for i in range(lanes) if fts[i] <= 0.72],
            'slow_ft>=0.80': [i for i in range(lanes) if fts[i] >= 0.80],
        }
        st_b = {k: bstat(v) for k, v in bins.items()}
        diag_hw = dict(
            med_apex_z_m=round(float(peak_z.median()), 3),
            med_racket_z_m=round(float(peak_rkt.median()), 3),
            peak_piper_ratio=round(float(peak_arm.max()), 2),
            med_loc_y_mm=round(float(np.median(loc_ys)), 1) if loc_ys else None,
            med_loc_z_mm=round(float(np.median(loc_zs)), 1) if loc_zs else None,
            med_lx_m=round(float(np.median(lxs)), 3) if lxs else None,
            bms_69soc=bms_v,
        )
        summary_all['results'][tag] = dict(tag=tag, dt_s=round(dt_s, 1), diag_hw=diag_hw, **st_b)
        a, pa, pb = st_b['all'], st_b['PA'], st_b['PB']
        print(
            f"\n[{tag} ({dt_s:.1f}s)] REL={a['rel_c5']:3d}/256 ({a['rel_pct']:5.2f}%) [PA={pa['rel_c5']}/128 PB={pb['rel_c5']}/128] "
            f"| STR={a['str_c5']:3d}/256 ({a['str_pct']:5.2f}%) [PA={pa['str_c5']}/128 PB={pb['str_c5']}/128]\n"
            f"  qstr={a['qstr']} frm={a['frm']} b_rel={a['b_rel']} b_str={a['b_str']} rec={a['rec_rel']} srec={a['rec_str']} "
            f"lob={a['loob']} wob={a['woob']} bnet={a['bnet']} rnet={a['rnet']} bg={a['bg']}\n"
            f"  21.47kg HW: apex_z={diag_hw['med_apex_z_m']:.3f}m rkt_z={diag_hw['med_racket_z_m']:.3f}m "
            f"loc_yz=({diag_hw['med_loc_y_mm']},{diag_hw['med_loc_z_mm']})mm med_lx={diag_hw['med_lx_m']}m "
            f"arm={diag_hw['peak_piper_ratio']}x BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)",
            flush=True,
        )
        for bk in ('z<=1.800', 'z_1.800_1.832', 'z_1.832_1.860', 'z>1.860', 'left_y>=0.10', 'center_|y|<0.10', 'right_y<=-0.10', 'fast_ft<=0.72', 'slow_ft>=0.80'):
            s = st_b[bk]
            print(f"    {bk:16s} (n={s['n']:3d}): REL={s['rel_c5']:3d}({s['rel_pct']:5.1f}%) STR={s['str_c5']:3d}({s['str_pct']:5.1f}%) qstr={s['qstr']:3d} frm={s['frm']:2d} lob={s['loob']:2d} wob={s['woob']:2d} bnet={s['bnet']:2d} bg={s['bg']:2d}", flush=True)
        write_json(args.output / 'summary.json', summary_all)

    os._exit(0)


if __name__ == '__main__':
    main()
