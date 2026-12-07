#!/usr/bin/env python3
"""Step 20B: 100% Uninterrupted (0->805, ZERO snapshot!) Recovery + CleanSoup134 Screening
& Strict-Recovery Channel Autopsy on Completely Untouched `val256_strict.spec.json`.

Step 20A proved 36.5 Nm / Kp=30.0 over-jumped (bg doubled 6->12, rnet 0->2), confirming Step 19B's
33.5 Nm / Kp=28.8 as the optimal 20.71 kg Go2 takeoff sweet spot (FIXED128: b_rel=106/128, b_str=100/128,
REL_c5=100/128, STR_c5=84/128, bg=6).

Two immediate high-leverage discoveries on Step 19B:
  1. `Step19B_EMASoup` used `S10cRec` (relaxed-only recovery -> lost 21 strict ball wins on val256_strict
     and 16 on FIXED128!). We test `V30_iter06` (V33d strict-trained recovery) and `Soup50(S10cRec, V30_iter06)`
     directly on Step19B_EMA while recording exact strict-recovery violation channels!
  2. `Step19B_EMASoup` was 35% diluted by the late `it=05` dip (`rnet=3, b_str=32/64`), whereas `it=04` hit
     `EXP b_str=112/192 (+18!), lob=2, shVZ=0, bg=1, rnet=0`! We construct `CleanSoup134`
     (`0.45*it04 + 0.35*it03 + 0.20*it01`, ZERO `it=05` contamination!) paired with the winning Recovery head
     and evaluate at BOTH `33.5 Nm` (`dz_thr=0.025, span=0.090`) and gentle `34.5 Nm` (`dz_thr=0.020, span=0.078`).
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

V33D_CKPT = Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt')
S19B_DIR = HERE / 'step19b_uninterrupted_highz_run1'
VAL_STRICT_SPEC = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json')


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def swap_recovery_in_dual(dual_ck: dict, v33d_ck: dict, mode: str) -> dict:
    out = copy.deepcopy(dual_ck)
    if mode == 's10c':
        return out
    for key_slot in ('actor', 'actor_highz_specialist'):
        if key_slot not in out:
            continue
        sd = out[key_slot]
        if mode == 'v30it06':
            for k in list(sd.keys()):
                if k.startswith('release_arm_reference.'):
                    del sd[k]
            for k, v in v33d_ck['actor'].items():
                if k.startswith('actor.recovery.'):
                    sd[k] = v.clone()
        elif mode == 'soup50':
            for k, v in v33d_ck['actor'].items():
                if k.startswith('actor.recovery.'):
                    sd[k] = (0.50 * sd[k].float() + 0.50 * v.float()).to(sd[k].dtype)
        else:
            raise ValueError(mode)
    return out


def build_cleansoup134(base_dual: dict, ck_it1: dict, ck_it3: dict, ck_it4: dict, *,
                       dz_thr: float, dz_span: float, calf_nm: float, push_kp: float, push_kd: float,
                       dz_gate_lo: float, dz_gate_span: float, tag: str) -> dict:
    out = copy.deepcopy(base_dual)
    st_hz = out['actor_highz_specialist']
    for k in st_hz:
        if k.startswith('actor.approach.'):
            st_hz[k] = (
                0.45 * ck_it4['actor_highz_specialist'][k].float()
                + 0.35 * ck_it3['actor_highz_specialist'][k].float()
                + 0.20 * ck_it1['actor_highz_specialist'][k].float()
            ).to(st_hz[k].dtype)
    meta = copy.deepcopy(out['metadata']['causal_highz_dual'])
    meta.update(dict(
        schema='monotonic-causal-highz-dual-cleansoup-step20b-v1',
        dual_name=tag,
        dz_thr=float(dz_thr),
        dz_span=float(dz_span),
        dz_gate_lo=float(dz_gate_lo),
        dz_gate_span=float(dz_gate_span),
        calf_nm=float(calf_nm),
        push_kp=float(push_kp),
        push_kd=float(push_kd),
    ))
    out['metadata']['causal_highz_dual'] = meta
    out['metadata']['t2_30nm_complete5'] = meta
    out['metadata']['bridge_45nm_coadapt'] = meta
    return out


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE / 'step20b_cleansoup_strictrec_val256')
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
        compute_causal_height_adaptive_push,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda:0')
    exec_root = args.g07_execution_root.resolve()

    ck_v33d = torch.load(V33D_CKPT, map_location='cpu', weights_only=False)
    ck_s19b = torch.load(S19B_DIR / 'step19b_grand_champion.pt', map_location='cpu', weights_only=False)
    ck_it1 = torch.load(S19B_DIR / 'iter_01.pt', map_location='cpu', weights_only=False)
    ck_it3 = torch.load(S19B_DIR / 'iter_03.pt', map_location='cpu', weights_only=False)
    ck_it4 = torch.load(S19B_DIR / 'iter_04.pt', map_location='cpu', weights_only=False)

    ck_r1_v30 = swap_recovery_in_dual(ck_s19b, ck_v33d, 'v30it06')
    ck_r2_soup = swap_recovery_in_dual(ck_s19b, ck_v33d, 'soup50')
    torch.save(ck_r1_v30, args.output / 'cand_R1_S19BEMA_V30it06Rec.pt')
    torch.save(ck_r2_soup, args.output / 'cand_R2_S19BEMA_Soup50Rec.pt')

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
    arm_ids_t = torch.tensor(env.joint_ids[12:], dtype=torch.long, device=device)

    def load_actor(ck):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck['actor'], strict=True)
        a.configure_approach_gate(0.25)
        a.eval()
        ahz, _ = load_ppo_initialized_actor(source_path, device)
        ahz.load_state_dict(ck['actor_highz_specialist'], strict=True)
        ahz.configure_approach_gate(0.25)
        ahz.eval()
        mc = ck['metadata']['causal_highz_dual']
        return CausalHighZGatedDualActor(
            a, ahz, env,
            dz_gate_lo=float(mc['dz_gate_lo']),
            dz_gate_span=float(mc['dz_gate_span']),
        )

    zs = [c['prediction_only']['intercept_position_m'][2] for c in val_cases]

    def eval_candidate(tag: str, ck: dict) -> dict:
        t_ev = time.perf_counter()
        act_e = load_actor(ck)
        mc = ck['metadata']['causal_highz_dual']
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        # Track post-landing (t >= 4.0 s) steady-state violations for strict-recovery autopsy!
        late_max_rp_deg = torch.zeros(lanes, device=device)
        late_max_vxy = torch.zeros(lanes, device=device)
        late_max_w = torch.zeros(lanes, device=device)
        late_max_qd_leg = torch.zeros(lanes, device=device)
        late_max_qd_arm = torch.zeros(lanes, device=device)
        late_min_rp_deg = torch.full((lanes,), 99.0, device=device)
        late_min_vxy = torch.full((lanes,), 99.0, device=device)
        late_min_qd_leg = torch.full((lanes,), 99.0, device=device)
        late_min_qd_arm = torch.full((lanes,), 99.0, device=device)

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
                    kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                        rc_live, p_obs[:, 775], active_mask=ep0_active,
                        dz_thr_m=float(mc['dz_thr']), dz_span_m=float(mc['dz_span']),
                        base_calf_nm=23.5, max_calf_nm=float(mc['calf_nm']),
                        base_kp=25.0, max_kp=float(mc['push_kp']),
                        base_kd=0.50, min_kd=float(mc['push_kd']),
                        push_lo=float(mc.get('push_local_lo', 1.04)),
                        push_hi=float(mc.get('push_local_hi', 1.21)),
                    )
                    cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                    update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                if tick >= 200:
                    bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)
                if tick >= 450:
                    d = env.robot.data
                    gb = d.projected_gravity_b
                    rp = torch.maximum(
                        torch.atan2(gb[:, 1].abs(), (-gb[:, 2]).clamp_min(1e-4)),
                        torch.asin(gb[:, 0].abs().clamp(0.0, 1.0)),
                    ) * (180.0 / math.pi)
                    vxy = d.root_com_lin_vel_w[:, :2].norm(dim=-1)
                    wang = d.root_com_ang_vel_w.norm(dim=-1)
                    qdl = d.joint_vel[:, leg_ids_t].abs().amax(dim=-1)
                    qda = d.joint_vel[:, arm_ids_t].abs().amax(dim=-1)
                    late_max_rp_deg = torch.where(ep0_active, torch.maximum(late_max_rp_deg, rp), late_max_rp_deg)
                    late_max_vxy = torch.where(ep0_active, torch.maximum(late_max_vxy, vxy), late_max_vxy)
                    late_max_w = torch.where(ep0_active, torch.maximum(late_max_w, wang), late_max_w)
                    late_max_qd_leg = torch.where(ep0_active, torch.maximum(late_max_qd_leg, qdl), late_max_qd_leg)
                    late_max_qd_arm = torch.where(ep0_active, torch.maximum(late_max_qd_arm, qda), late_max_qd_arm)
                    late_min_rp_deg = torch.where(ep0_active, torch.minimum(late_min_rp_deg, rp), late_min_rp_deg)
                    late_min_vxy = torch.where(ep0_active, torch.minimum(late_min_vxy, vxy), late_min_vxy)
                    late_min_qd_leg = torch.where(ep0_active, torch.minimum(late_min_qd_leg, qdl), late_min_qd_leg)
                    late_min_qd_arm = torch.where(ep0_active, torch.minimum(late_min_qd_arm, qda), late_min_qd_arm)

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

        # Strict-recovery failure autopsy on episodes that achieved `b_str` yet failed `STR_c5`!
        srec_fail_autopsy = dict(n_bstr_fail_srec=0, body_landing=0, upright_but_fail_srec=0,
                                 min_rp_gt15=0, min_vxy_gt03=0, min_qdl_gt1=0, min_qda_gt1=0,
                                 max_rp_gt15=0, max_vxy_gt03=0, max_w_gt1=0, max_qdl_gt1=0, max_qda_gt1=0)
        for i in range(lanes):
            if s_str[i]['ball_side_complete_except_recovery'] and not s_str[i]['complete5']:
                srec_fail_autopsy['n_bstr_fail_srec'] += 1
                if first_rec[i]['jump'].get('body_landing'):
                    srec_fail_autopsy['body_landing'] += 1
                else:
                    srec_fail_autopsy['upright_but_fail_srec'] += 1
                    srec_fail_autopsy['min_rp_gt15'] += int(float(late_min_rp_deg[i]) > 15.0)
                    srec_fail_autopsy['min_vxy_gt03'] += int(float(late_min_vxy[i]) > 0.30)
                    srec_fail_autopsy['min_qdl_gt1'] += int(float(late_min_qd_leg[i]) > 1.0)
                    srec_fail_autopsy['min_qda_gt1'] += int(float(late_min_qd_arm[i]) > 1.0)
                    srec_fail_autopsy['max_rp_gt15'] += int(float(late_max_rp_deg[i]) > 15.0)
                    srec_fail_autopsy['max_vxy_gt03'] += int(float(late_max_vxy[i]) > 0.30)
                    srec_fail_autopsy['max_w_gt1'] += int(float(late_max_w[i]) > 1.0)
                    srec_fail_autopsy['max_qdl_gt1'] += int(float(late_max_qd_leg[i]) > 1.0)
                    srec_fail_autopsy['max_qda_gt1'] += int(float(late_max_qd_arm[i]) > 1.0)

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
        }
        st_b = {k: bstat(v) for k, v in bins.items()}
        out = dict(tag=tag, dt_s=round(dt_s, 1), bms_69soc=bms_v, strict_rec_autopsy=srec_fail_autopsy, **st_b)
        a, pa, pb = st_b['all'], st_b['PA'], st_b['PB']
        print(
            f"\n[{tag} ({dt_s:.1f}s)] REL={a['rel_c5']:3d}/256 ({a['rel_pct']:5.2f}%) [PA={pa['rel_c5']}/128 PB={pb['rel_c5']}/128] "
            f"| STR={a['str_c5']:3d}/256 ({a['str_pct']:5.2f}%) [PA={pa['str_c5']}/128 PB={pb['str_c5']}/128]\n"
            f"  qstr={a['qstr']} b_rel={a['b_rel']} b_str={a['b_str']} rec={a['rec_rel']} srec={a['rec_str']} "
            f"lob={a['loob']} wob={a['woob']} bnet={a['bnet']} rnet={a['rnet']} bg={a['bg']} | "
            f"BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)\n"
            f"  STR_rec_autopsy: {srec_fail_autopsy}",
            flush=True,
        )
        for bk in ('z<=1.800', 'z_1.800_1.832', 'z_1.832_1.860', 'z>1.860'):
            s = st_b[bk]
            print(f"    {bk:14s} (n={s['n']:3d}): REL={s['rel_c5']:3d}({s['rel_pct']:5.1f}%) STR={s['str_c5']:3d}({s['str_pct']:5.1f}%) qstr={s['qstr']:3d} lob={s['loob']:2d} wob={s['woob']:2d} bnet={s['bnet']:2d} bg={s['bg']:2d}", flush=True)
        return out

    summary_all = {'val_spec': str(VAL_STRICT_SPEC), 'results': {}}

    # Step 1: Test V30_iter06 and Soup50 recovery heads on Step19B_EMA (compare against known S10cRec = 217 REL / 187 STR!)
    res_r1 = eval_candidate('R1_S19BEMA_V30it06Rec', ck_r1_v30)
    summary_all['results']['R1_S19BEMA_V30it06Rec'] = res_r1
    write_json(args.output / 'summary.json', summary_all)

    res_r2 = eval_candidate('R2_S19BEMA_Soup50Rec', ck_r2_soup)
    summary_all['results']['R2_S19BEMA_Soup50Rec'] = res_r2
    write_json(args.output / 'summary.json', summary_all)

    # Pick the best Recovery mode among {s10c (217, 187), v30it06, soup50}
    rec_scores = {
        's10c': (217, 187, 1.2 * 217 + 1.3 * 187),
        'v30it06': (res_r1['all']['rel_c5'], res_r1['all']['str_c5'], 1.2 * res_r1['all']['rel_c5'] + 1.3 * res_r1['all']['str_c5']),
        'soup50': (res_r2['all']['rel_c5'], res_r2['all']['str_c5'], 1.2 * res_r2['all']['rel_c5'] + 1.3 * res_r2['all']['str_c5']),
    }
    best_rec_mode = max(rec_scores, key=lambda k: rec_scores[k][2])
    print(f"\n[Best Recovery Mode on val256_strict] {best_rec_mode} -> scores={rec_scores}", flush=True)
    summary_all['best_rec_mode'] = best_rec_mode

    base_with_best_rec = swap_recovery_in_dual(ck_s19b, ck_v33d, best_rec_mode)
    ck_r3 = build_cleansoup134(
        base_with_best_rec, ck_it1, ck_it3, ck_it4,
        dz_thr=0.025, dz_span=0.090, calf_nm=33.5, push_kp=28.8, push_kd=0.44,
        dz_gate_lo=0.022, dz_gate_span=0.014, tag=f'R3_CleanSoup134_{best_rec_mode}_33.5Nm',
    )
    ck_r4 = build_cleansoup134(
        base_with_best_rec, ck_it1, ck_it3, ck_it4,
        dz_thr=0.020, dz_span=0.078, calf_nm=34.5, push_kp=29.0, push_kd=0.44,
        dz_gate_lo=0.020, dz_gate_span=0.014, tag=f'R4_CleanSoup134_{best_rec_mode}_34.5Nm',
    )
    torch.save(ck_r3, args.output / f'cand_R3_CleanSoup134_{best_rec_mode}_33.5Nm.pt')
    torch.save(ck_r4, args.output / f'cand_R4_CleanSoup134_{best_rec_mode}_34.5Nm.pt')

    res_r3 = eval_candidate(f'R3_CleanSoup134_{best_rec_mode}_33.5Nm', ck_r3)
    summary_all['results'][res_r3['tag']] = res_r3
    write_json(args.output / 'summary.json', summary_all)

    res_r4 = eval_candidate(f'R4_CleanSoup134_{best_rec_mode}_34.5Nm', ck_r4)
    summary_all['results'][res_r4['tag']] = res_r4

    cand_map = {
        'R1_S19BEMA_V30it06Rec': ck_r1_v30,
        'R2_S19BEMA_Soup50Rec': ck_r2_soup,
        res_r3['tag']: ck_r3,
        res_r4['tag']: ck_r4,
    }
    win_tag = max(
        cand_map.keys(),
        key=lambda k: (
            -summary_all['results'][k]['all']['rnet'],
            1.25 * summary_all['results'][k]['all']['rel_c5'] + 1.25 * summary_all['results'][k]['all']['str_c5'] - 0.3 * summary_all['results'][k]['all']['bg'],
        ),
    )
    summary_all['winner'] = win_tag
    torch.save(cand_map[win_tag], args.output / 'step20b_grand_champion.pt')
    write_json(args.output / 'summary.json', summary_all)
    w = summary_all['results'][win_tag]['all']
    print(f"\n=== [STEP 20B GRAND CHAMPION] {win_tag}: REL={w['rel_c5']}/256 ({w['rel_pct']}%) STR={w['str_c5']}/256 ({w['str_pct']}%) ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    main()
