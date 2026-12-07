#!/usr/bin/env python3
"""Reusable Exact 16 kHz (62.5 us / 8.05 s) Uninterrupted `val256_strict` Evaluator
for Calibrated 21.4696 kg (or legacy 20.71 kg) Policies — 100% Bit-Aligned with `step10d_eval_official_fixed128_t2.py`."""
from __future__ import annotations

import argparse
import builtins
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REC_ROOT = Path('/home/autodrive/supermimic_e1_v2_recovery_scale')
for _p in (str(HERE), str(REC_ROOT), str(REC_ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')
signal.signal(signal.SIGPIPE, signal.SIG_IGN)


def print(*args, **kwargs):
    try:
        builtins.print(*args, **kwargs)
    except BrokenPipeError:
        pass


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy-ckpt', type=Path, required=True)
    p.add_argument('--robot-usd', type=str, default='auto')
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    import numpy as np
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, validate_sweep_contract, zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1)

    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd,
        apply_robot_usd_override,
        compute_causal_height_adaptive_push,
        compute_directed_oblique_push_and_steer,
        configure_env_actuators,
        resolve_robot_usd_override,
        update_leg_pd_and_calf_effort,
    )

    t0 = time.perf_counter()
    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()

    trained = torch.load(args.policy_ckpt, map_location='cpu', weights_only=False)
    meta_dir = trained.get('metadata', {}).get('directed_oblique_jump')
    use_directed_jump = bool(meta_dir and meta_dir.get('enabled', True))
    meta_c = (
        meta_dir
        or trained.get('metadata', {}).get('causal_highz_dual')
        or trained.get('metadata', {}).get('t2_30nm_complete5')
        or trained.get('metadata', {}).get('bridge_45nm_coadapt')
        or {}
    )
    source_path = Path(trained['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract['relaxed_scoring'])
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

    val256 = json.loads(args.val_spec.read_text())['cases']
    assert len(val256) == 256
    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    usd_ov = resolve_robot_usd_override(args.robot_usd, trained)
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    class EvalEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = EvalEnv(
        cfg, cases=val256, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[VAL256_16kHz] ckpt={args.policy_ckpt.name} | usd={active_usd} | mass={phys_mass_kg:.4f} kg | dt={cfg.sim.dt}", flush=True)

    hw_unlocked = bool(meta_c.get('hw_unlocked', True))
    base_calf_nm = float(meta_c.get('base_calf_nm', 23.5))
    calf_nm = float(meta_c.get('calf_nm', 35.0))
    push_kp = float(meta_c.get('push_kp', 29.2))
    push_kd = float(meta_c.get('push_kd', 0.44))
    push_lo = float(meta_c.get('push_local_lo', 1.04))
    push_hi = float(meta_c.get('push_local_hi', 1.21))
    dz_thr = float(meta_c.get('dz_thr', 0.020))
    dz_span = float(meta_c.get('dz_span', 0.095))

    act_state = configure_env_actuators(
        env, hw_unlocked=hw_unlocked,
        hip_thigh_nm=float(meta_c.get('hip_thigh_nm', 23.5)), calf_nm=base_calf_nm,
        hip_thigh_vel=float(meta_c.get('hip_thigh_vel', 30.0)), calf_vel=float(meta_c.get('calf_vel', 30.0)),
        leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)

    rec_mode = resolve_contract(trained)[0]['recovery_gate']
    arm_prep = float(resolve_contract(trained)[0].get('arm_preparation_seconds', 0.25))
    actor_nom, _ = load_ppo_initialized_actor(source_path, device)
    actor_nom.load_state_dict(trained['actor'], strict=True)
    actor_nom.configure_approach_gate(arm_prep); actor_nom.eval()
    if 'actor_highz_specialist' in trained or 'actor_lf_specialist' in trained:
        actor_hz, _ = load_ppo_initialized_actor(source_path, device)
        actor_hz.load_state_dict(trained.get('actor_highz_specialist', trained['actor']), strict=True)
        actor_hz.configure_approach_gate(arm_prep); actor_hz.eval()
        actor_ext = None
        if 'actor_ext_highz_specialist' in trained:
            actor_ext, _ = load_ppo_initialized_actor(source_path, device)
            actor_ext.load_state_dict(trained['actor_ext_highz_specialist'], strict=True)
            actor_ext.configure_approach_gate(arm_prep); actor_ext.eval()
        actor_lf = None
        if 'actor_lf_specialist' in trained:
            actor_lf, _ = load_ppo_initialized_actor(source_path, device)
            actor_lf.load_state_dict(trained['actor_lf_specialist'], strict=True)
            actor_lf.configure_approach_gate(arm_prep); actor_lf.eval()
        actor = CausalHighZGatedDualActor(
            actor_nom, actor_hz, env,
            dz_gate_lo=float(meta_c.get('dz_gate_lo', 0.022)),
            dz_gate_span=float(meta_c.get('dz_gate_span', 0.014)),
            actor_ext_hz=actor_ext,
            dz_ext_lo=float(meta_c.get('dz_ext_lo', 0.050)),
            dz_ext_span=float(meta_c.get('dz_ext_span', 0.010)),
            actor_lf=actor_lf,
            dy_lf_lo=float(meta_c.get('dy_lf_lo', 0.085)),
            dy_lf_span=float(meta_c.get('dy_lf_span', 0.030)),
            fast_lf_hi=float(meta_c.get('fast_lf_hi', 2.715)),
            fast_lf_span=float(meta_c.get('fast_lf_span', 0.035)),
        )
    else:
        actor = actor_nom

    obs0, _ = wrapper.reset()
    pub = obs0['policy'].clone()
    rc = env._sm_residual_controller.reference_controller
    ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
    first_rec = {}
    cursor = len(env.rally_records)
    peak_z = torch.zeros(lanes, device=device)
    arm_ids = torch.tensor(env.joint_ids[12:], dtype=torch.long, device=device)
    piper_lim = torch.tensor([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], device=device)
    peak_arm = torch.zeros(lanes, device=device)

    with torch.inference_mode():
        for tick in range(820):
            rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
            res = actor._gated_distribution(pub, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
            if hw_unlocked and tick >= 200:
                j_clock = pub[:, 775]
                if use_directed_jump:
                    kp_l, kd_l, cf_l, leg_d, _ = compute_directed_oblique_push_and_steer(rc, j_clock, meta_dir, active_mask=ep0_active)
                    if bool((leg_d != 0.0).any()):
                        res = res.clone()
                        res[:, :12] = (res[:, :12] + leg_d).clamp(-1.0, 1.0)
                else:
                    kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                        rc, j_clock, dz_thr_m=dz_thr, dz_span_m=dz_span,
                        base_calf_nm=base_calf_nm, max_calf_nm=calf_nm,
                        base_kp=25.0, max_kp=push_kp, base_kd=0.50, min_kd=push_kd,
                        push_lo=push_lo, push_hi=push_hi, active_mask=ep0_active,
                    )
                kd_l = apply_causal_posthit_landing_settle_kd(
                    kd_l, pub, j_clock, rg, env.rally.release_time, meta_c, active_mask=ep0_active, rc=rc,
                )
                res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(
                    rc, j_clock, res, kp_l, kd_l, cf_l, meta_c, active_mask=ep0_active,
                )
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=base_calf_nm)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
            obs_n, _, _, _ = wrapper.step(res)
            pub = obs_n['policy'].clone()
            if tick >= 200:
                d = env.robot.data
                bms_guard.update(d.applied_torque, active_mask=ep0_active)
                peak_z = torch.where(ep0_active, torch.maximum(peak_z, (d.root_pos_w - env.scene.env_origins)[:, 2]), peak_z)
                peak_arm = torch.where(ep0_active, torch.maximum(peak_arm, (d.applied_torque[:, arm_ids].abs() / piper_lim[None, :]).amax(dim=1)), peak_arm)
            for rec in env.rally_records[cursor:]:
                ln = int(rec['env_id'])
                if rec.get('episode_index', 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec; ep0_active[ln] = False
            cursor = len(env.rally_records)
            if len(first_rec) == lanes:
                break

    assert len(first_rec) == lanes
    dt_s = time.perf_counter() - t0
    sr = [score_terminal_episode(first_rec[i], scoring_rel) for i in range(lanes)]
    ss = [score_terminal_episode(first_rec[i], scoring_str) for i in range(lanes)]
    bms_s = bms_guard.summary_dict()

    def bucket_stats(idxs):
        n = len(idxs)
        if n == 0: return dict(n=0)
        rc5 = sum(1 for i in idxs if sr[i]['complete5'])
        sc5 = sum(1 for i in idxs if ss[i]['complete5'])
        q = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'])
        br = sum(1 for i in idxs if sr[i]['ball_side_complete_except_recovery'])
        bs = sum(1 for i in idxs if ss[i]['ball_side_complete_except_recovery'])
        rr = sum(1 for i in idxs if sr[i]['recovery_success'])
        rs = sum(1 for i in idxs if ss[i]['recovery_success'])
        lo = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec[i]['first_landing_m'][0]) and first_rec[i]['first_landing_m'][0] > 4.0)
        wo = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec[i]['first_landing_m'][1]) and abs(first_rec[i]['first_landing_m'][1]) > 1.0)
        bn = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'] and first_rec[i].get('shuttle_net_contact'))
        rn = sum(1 for i in idxs if first_rec[i].get('robot_net_fault'))
        bg = sum(1 for i in idxs if first_rec[i]['jump'].get('body_landing'))
        return dict(
            n=n, rel_c5=rc5, rel_pct=round(100*rc5/n, 2), str_c5=sc5, str_pct=round(100*sc5/n, 2),
            qstr=q, b_rel=br, b_str=bs, rec=rr, srec=rs, loob=lo, woob=wo, bnet=bn, rnet=rn, bg=bg,
        )

    zs = [float(c['prediction_only']['intercept_position_m'][2]) for c in val256]
    ys = [float(c['prediction_only']['intercept_position_m'][1]) for c in val256]
    fts = [float(c['prediction_only']['flight_time_s']) for c in val256]
    buckets = {
        'all': list(range(256)),
        'PA': [i for i, c in enumerate(val256) if c['panel'] == 'A'],
        'PB': [i for i, c in enumerate(val256) if c['panel'] == 'B'],
        'z<=1.800': [i for i in range(256) if zs[i] <= 1.800],
        'z_1.800_1.832': [i for i in range(256) if 1.800 < zs[i] <= 1.832],
        'z_1.832_1.860': [i for i in range(256) if 1.832 < zs[i] <= 1.860],
        'z>1.860': [i for i in range(256) if zs[i] > 1.860],
        'left_y>=0.10': [i for i in range(256) if ys[i] >= 0.10],
        'right_y<=-0.10': [i for i in range(256) if ys[i] <= -0.10],
        'fast_ft<=0.72': [i for i in range(256) if fts[i] <= 0.72],
        'slow_ft>=0.78': [i for i in range(256) if fts[i] >= 0.78],
    }
    res = {k: bucket_stats(v) for k, v in buckets.items()}
    summary = dict(
        policy_ckpt=str(args.policy_ckpt),
        robot_usd=active_usd,
        physx_mass_kg=round(phys_mass_kg, 4),
        dt_s=round(dt_s, 1),
        med_apex_z=round(float(peak_z.median()), 3),
        peak_arm_ratio=round(float(peak_arm.max()), 2),
        bms=bms_s,
        buckets=res,
    )
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    a = res['all']; pa = res['PA']; pb = res['PB']
    print(f"\n=== [EXACT 16 kHz VAL256_STRICT ({dt_s:.1f}s) | mass={phys_mass_kg:.4f} kg] ===")
    print(f"  ALL: REL_c5={a['rel_c5']:3d}/256 ({a['rel_pct']:5.2f}%) [PA={pa['rel_c5']} PB={pb['rel_c5']}] | STR_c5={a['str_c5']:3d}/256 ({a['str_pct']:5.2f}%) [PA={pa['str_c5']} PB={pb['str_c5']}]")
    print(f"       qstr={a['qstr']} b_rel={a['b_rel']} b_str={a['b_str']} rec={a['rec']} srec={a['srec']} | lob={a['loob']} wob={a['woob']} bnet={a['bnet']} rnet={a['rnet']} bg={a['bg']}")
    print(f"       med_z={summary['med_apex_z']}m arm={summary['peak_arm_ratio']}x BMS={bms_s['bms_69soc_safe_count']}/256({bms_s['peak_sum12_tau_nm']}Nm,{bms_s['max_cont_gt230nm_ms']}ms)")
    for bk in ('z<=1.800', 'z_1.800_1.832', 'z_1.832_1.860', 'z>1.860', 'left_y>=0.10', 'right_y<=-0.10', 'fast_ft<=0.72', 'slow_ft>=0.78'):
        b = res[bk]
        print(f"  {bk:14s} (n={b['n']:3d}): REL={b['rel_c5']:3d} ({b['rel_pct']:5.1f}%) STR={b['str_c5']:3d} ({b['str_pct']:5.1f}%) | q={b['qstr']:3d} br={b['b_rel']:3d} rec={b['rec']:3d} lob={b['loob']:2d} wob={b['woob']:2d} bnet={b['bnet']:2d} rn={b['rnet']} bg={b['bg']:2d}")
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
