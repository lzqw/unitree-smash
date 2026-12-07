#!/usr/bin/env python3
"""Step 22A: 100% Uninterrupted (0->805, ZERO snapshot!) Verification of:
  1. T1_TriBand_S20CKd080_145:
     3-Band Smooth Causal Height-Gated Actor (`actor_nom` V37App+S10cRec for z<=1.800,
     `CleanSoup134` for z in (1.800, 1.828], `S19BEMA` for z>1.838)
     + S20C 33.5 Nm smooth takeoff + S20C catch_kd=0.80 -> settle_kd=1.45.
  2. T2_TriBand_PureSettleKd050_145:
     Same 3-Band Actor & 33.5 Nm takeoff + Pure Standing Damping
     (`catch_kd=0.50` zero midair damping -> `settle_kd=1.45` at dt_rel>=0.48s, >=3 feet, |rp|<=20deg).
  3. T3_TriBand_MildDirectedOblique_Kd080_145:
     Same 3-Band Actor + S20C catch_kd=0.80 -> settle_kd=1.45 + Mild Causal Directed Oblique Push
     (Fast-Ball Early Trigger ev_t<2.71s + High-Z Backward Oblique dz>0.048m + Wide-Y Lateral |dy|>0.115m).

Evaluates strictly on untouched `val256_strict.spec.json` (0 overlap with FIXED128/INDEPENDENT512)
and prints full (z, y, flight_time) regime breakdown + 69%-SoC BMS safety audit.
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

S19B_CKPT = HERE / 'step19b_uninterrupted_highz_run1/step19b_grand_champion.pt'
R3_CKPT = HERE / 'step20b_cleansoup_strictrec_val256/cand_R3_CleanSoup134_s10c_33.5Nm.pt'
VAL_STRICT_SPEC = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json')


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def build_triband_ckpt(
    ck_r3: dict,
    ck_s19b: dict,
    *,
    tag: str,
    catch_kd: float,
    settle_kd: float,
    settle_delay_s: float = 0.52,
    use_directed_oblique: bool = False,
) -> dict:
    out = copy.deepcopy(ck_r3)
    out['actor_ext_highz_specialist'] = copy.deepcopy(ck_s19b['actor_highz_specialist'])
    meta = copy.deepcopy(out['metadata']['causal_highz_dual'])
    meta.update(dict(
        schema='monotonic-causal-triband-highz-step22a-v1',
        dual_name=tag,
        hw_unlocked=True,
        phase_scheduled_calf_effort=True,
        causal_height_adaptive=True,
        dz_thr=0.020,
        dz_span=0.095,
        dz_gate_lo=0.020,
        dz_gate_span=0.014,
        dz_ext_lo=0.048,
        dz_ext_span=0.010,
        hip_thigh_nm=23.5,
        base_calf_nm=23.5,
        calf_nm=33.5,
        hip_thigh_vel=30.0,
        calf_vel=30.0,
        push_kp=28.8,
        push_kd=0.44,
        push_local_lo=1.04,
        push_local_hi=1.21,
        posthit_settle_kd_enabled=True,
        catch_delay_s=0.16,
        catch_ramp_s=0.14,
        catch_kd=float(catch_kd),
        settle_delay_s=float(settle_delay_s),
        settle_ramp_s=0.25,
        settle_kd=float(settle_kd),
        settle_upright_deg=20.0,
    ))
    if use_directed_oblique:
        dj = copy.deepcopy(meta)
        dj.update(dict(
            enabled=True,
            max_per_calf_nm=35.5,
            fast_ev_thr_s=2.710,
            fast_ev_span_s=0.075,
            fast_local_lead=0.026,
            fast_ext_res=0.0,
            fast_calf_boost_nm=2.4,
            extreme_dz_thr_m=0.068,
            highz_local_hold=0.008,
            back_dz_thr_m=0.048,
            back_dz_span_m=0.045,
            back_dx_thr_m=0.040,
            back_calf_diff_nm=2.0,
            back_fthigh_res=0.05,
            back_rthigh_res=0.03,
            back_res_lo=1.045,
            back_res_hi=1.168,
            lat_dy_thr_m=0.115,
            lat_dy_span_m=0.110,
            left_lat_scale=1.15,
            right_lat_scale=0.85,
            lat_hip_res=0.065,
            lat_calf_diff_nm=2.2,
            lat_res_lo=1.045,
            lat_res_hi=1.168,
        ))
        out['metadata']['directed_oblique_jump'] = dj
    else:
        out['metadata'].pop('directed_oblique_jump', None)
    out['metadata']['causal_highz_dual'] = meta
    out['metadata']['t2_30nm_complete5'] = meta
    out['metadata']['bridge_45nm_coadapt'] = meta
    return out


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE / 'step22a_triband_oblique_val256')
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg, resolve_task_contract, validate_sweep_contract, zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        apply_causal_posthit_landing_settle_kd,
        compute_causal_height_adaptive_push,
        compute_directed_oblique_push_and_steer,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda:0')
    exec_root = args.g07_execution_root.resolve()

    ck_r3 = torch.load(R3_CKPT, map_location='cpu', weights_only=False)
    ck_s19b = torch.load(S19B_CKPT, map_location='cpu', weights_only=False)

    # Verify nominal actor is bit-identical across both checkpoints
    max_nom_diff = max(
        float((ck_r3['actor'][k].float() - ck_s19b['actor'][k].float()).abs().max().item())
        for k in ck_r3['actor']
    )
    print(f'[Step22A Audit] Nominal actor max diff (R3 vs S19B) = {max_nom_diff:.3e}', flush=True)
    assert max_nom_diff < 1e-6, f'Nominal actor mismatch: {max_nom_diff}'

    ck_t1 = build_triband_ckpt(
        ck_r3, ck_s19b, tag='T1_TriBand_S20CKd080_145',
        catch_kd=0.80, settle_kd=1.45, settle_delay_s=0.52, use_directed_oblique=False,
    )
    ck_t2 = build_triband_ckpt(
        ck_r3, ck_s19b, tag='T2_TriBand_PureSettleKd050_145',
        catch_kd=0.50, settle_kd=1.45, settle_delay_s=0.48, use_directed_oblique=False,
    )
    ck_t3 = build_triband_ckpt(
        ck_r3, ck_s19b, tag='T3_TriBand_MildDirectedOblique_Kd080_145',
        catch_kd=0.80, settle_kd=1.45, settle_delay_s=0.52, use_directed_oblique=True,
    )
    cands = [
        ('T1_TriBand_S20CKd080_145', ck_t1),
        ('T2_TriBand_PureSettleKd050_145', ck_t2),
        ('T3_TriBand_MildDirectedOblique_Kd080_145', ck_t3),
    ]
    for tag, ck in cands:
        torch.save(ck, args.output / f'cand_{tag}.pt')

    source_path = Path(ck_s19b['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop('approach_ball_scoring', None)
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    rec_mode = resolve_contract(ck_s19b)[0]['recovery_gate']

    val_cases = json.loads(VAL_STRICT_SPEC.read_text())['cases']
    assert len(val_cases) == 256
    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, 'cuda:0'
    validate_sweep_contract(cfg, run_contract, None)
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
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)
    leg_ids_t = torch.tensor(env.joint_ids[:12], dtype=torch.long, device=device)

    def load_actor(ck):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck['actor'], strict=True)
        a.configure_approach_gate(0.25)
        a.eval()
        ahz, _ = load_ppo_initialized_actor(source_path, device)
        ahz.load_state_dict(ck['actor_highz_specialist'], strict=True)
        ahz.configure_approach_gate(0.25)
        ahz.eval()
        aext, _ = load_ppo_initialized_actor(source_path, device)
        aext.load_state_dict(ck['actor_ext_highz_specialist'], strict=True)
        aext.configure_approach_gate(0.25)
        aext.eval()
        mc = ck['metadata']['causal_highz_dual']
        return CausalHighZGatedDualActor(
            a, ahz, env,
            dz_gate_lo=float(mc['dz_gate_lo']),
            dz_gate_span=float(mc['dz_gate_span']),
            actor_ext_hz=aext,
            dz_ext_lo=float(mc['dz_ext_lo']),
            dz_ext_span=float(mc['dz_ext_span']),
        )

    zs = [float(c['prediction_only']['intercept_position_m'][2]) for c in val_cases]
    ys = [float(c['prediction_only']['intercept_position_m'][1]) for c in val_cases]
    fts = [float(c['prediction_only'].get('flight_time_s', 0.75)) for c in val_cases]
    summary_all = {'val_spec': str(VAL_STRICT_SPEC), 'results': {}}

    for tag, ck in cands:
        t_ev = time.perf_counter()
        act_e = load_actor(ck)
        mc = ck['metadata']['causal_highz_dual']
        mdj = ck['metadata'].get('directed_oblique_jump')
        use_dj = bool(mdj and mdj.get('enabled', False))
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        late_max_qdl = torch.zeros(lanes, device=device)

        with torch.inference_mode():
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs, _ = wrapper.reset()
            p_obs = obs['policy'].clone()
            bms_guard.reset()
            rc_live = env._sm_residual_controller.reference_controller
            cursor = len(env.rally_records)
            first_rec = {}
            ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)

            for tick in range(max_ticks):
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                act = act_e._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    if use_dj:
                        kp_l, kd_l, cf_l, leg_delta, _ = compute_directed_oblique_push_and_steer(
                            rc_live, p_obs[:, 775], mdj, active_mask=ep0_active,
                        )
                        if bool((leg_delta != 0.0).any()):
                            act = act.clone()
                            act[:, :12] = (act[:, :12] + leg_delta).clamp(-1.0, 1.0)
                    else:
                        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                            rc_live, p_obs[:, 775], active_mask=ep0_active,
                            dz_thr_m=float(mc['dz_thr']), dz_span_m=float(mc['dz_span']),
                            base_calf_nm=23.5, max_calf_nm=float(mc['calf_nm']),
                            base_kp=25.0, max_kp=float(mc['push_kp']),
                            base_kd=0.50, min_kd=float(mc['push_kd']),
                            push_lo=float(mc.get('push_local_lo', 1.04)),
                            push_hi=float(mc.get('push_local_hi', 1.21)),
                        )
                    kd_l = apply_causal_posthit_landing_settle_kd(
                        kd_l, p_obs, p_obs[:, 775], rg, env.rally.release_time, mc, active_mask=ep0_active,
                    )
                    cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                    update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                if tick >= 200:
                    bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)
                if tick >= 450:
                    qdl = env.robot.data.joint_vel[:, leg_ids_t].abs().amax(dim=-1)
                    late_max_qdl = torch.where(ep0_active, torch.maximum(late_max_qdl, qdl), late_max_qdl)
                for rec in env.rally_records[cursor:]:
                    ln = int(rec['env_id'])
                    if rec.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec
                        ep0_active[ln] = False
                cursor = len(env.rally_records)
                if len(first_rec) == lanes:
                    break

        assert len(first_rec) == lanes
        dt_s = time.perf_counter() - t_ev
        bms_v = bms_guard.summary_dict()
        s_rel = [score_terminal_episode(first_rec[i], scoring_rel) for i in range(lanes)]
        s_str = [score_terminal_episode(first_rec[i], scoring_str) for i in range(lanes)]

        n_bstr_fail = sum(1 for i in range(lanes) if s_str[i]['ball_side_complete_except_recovery'] and not s_str[i]['complete5'])
        n_bstr_bg = sum(1 for i in range(lanes) if s_str[i]['ball_side_complete_except_recovery'] and not s_str[i]['complete5'] and first_rec[i]['jump'].get('body_landing'))
        n_bstr_up = n_bstr_fail - n_bstr_bg
        n_bstr_qdl = sum(1 for i in range(lanes) if s_str[i]['ball_side_complete_except_recovery'] and not s_str[i]['complete5'] and not first_rec[i]['jump'].get('body_landing') and float(late_max_qdl[i]) > 1.0)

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
            return dict(n=m, qstr=q, b_rel=br, b_str=bs, rel_c5=rc_c, rel_pct=round(100.0 * rc_c / max(m, 1), 2),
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
            'norm_ft': [i for i in range(lanes) if 0.72 < fts[i] < 0.80],
            'slow_ft>=0.80': [i for i in range(lanes) if fts[i] >= 0.80],
        }
        st_b = {k: bstat(v) for k, v in bins.items()}
        out = dict(tag=tag, dt_s=round(dt_s, 1), bms_69soc=bms_v,
                   strict_rec_autopsy=dict(n_bstr_fail=n_bstr_fail, body_landing=n_bstr_bg, upright_fail=n_bstr_up, max_qdl_gt1=n_bstr_qdl),
                   **st_b)
        summary_all['results'][tag] = out
        a, pa, pb = st_b['all'], st_b['PA'], st_b['PB']
        print(
            f"\n[{tag} ({dt_s:.1f}s)] REL={a['rel_c5']:3d}/256 ({a['rel_pct']:5.2f}%) [PA={pa['rel_c5']}/128 PB={pb['rel_c5']}/128] "
            f"| STR={a['str_c5']:3d}/256 ({a['str_pct']:5.2f}%) [PA={pa['str_c5']}/128 PB={pb['str_c5']}/128]\n"
            f"  qstr={a['qstr']} b_rel={a['b_rel']} b_str={a['b_str']} rec={a['rec_rel']} srec={a['rec_str']} "
            f"lob={a['loob']} wob={a['woob']} bnet={a['bnet']} rnet={a['rnet']} bg={a['bg']} | "
            f"BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)\n"
            f"  STR_rec_autopsy: fail={n_bstr_fail} (bg={n_bstr_bg}, upright={n_bstr_up}, qdl>1={n_bstr_qdl})",
            flush=True,
        )
        for bk in ('z<=1.800', 'z_1.800_1.832', 'z_1.832_1.860', 'z>1.860', 'left_y>=0.10', 'center_|y|<0.10', 'right_y<=-0.10', 'fast_ft<=0.72', 'slow_ft>=0.80'):
            s = st_b[bk]
            print(f"    {bk:16s} (n={s['n']:3d}): REL={s['rel_c5']:3d}({s['rel_pct']:5.1f}%) STR={s['str_c5']:3d}({s['str_pct']:5.1f}%) qstr={s['qstr']:3d} lob={s['loob']:2d} wob={s['woob']:2d} bnet={s['bnet']:2d} bg={s['bg']:2d}", flush=True)
        write_json(args.output / 'summary.json', summary_all)

    win_tag, win_ck = max(
        cands,
        key=lambda x: (
            -summary_all['results'][x[0]]['all']['rnet'],
            1.35 * summary_all['results'][x[0]]['all']['rel_c5']
            + 1.25 * summary_all['results'][x[0]]['all']['str_c5']
            - 0.35 * summary_all['results'][x[0]]['all']['bg'],
        ),
    )
    summary_all['winner'] = win_tag
    torch.save(win_ck, args.output / 'step22a_grand_champion.pt')
    write_json(args.output / 'summary.json', summary_all)
    w = summary_all['results'][win_tag]['all']
    print(f"\n=== [STEP 22A GRAND CHAMPION] {win_tag}: REL={w['rel_c5']}/256 ({w['rel_pct']}%) STR={w['str_c5']}/256 ({w['str_pct']}%) ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    main()
