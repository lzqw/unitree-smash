#!/usr/bin/env python3
"""Resident 256-Lane Closed-Loop Multi-Expert + 7-DoF Aim-Locked FK-IK On-Policy DAgger Loop.

Why this breaks past the ~76% Generation-0 offline distillation plateau:
  1. Persistent Isaac Sim + NativeApproachRestart @ tick 197 (~7-8 min per 256-lane rollout,
     ZERO app restart overhead, ZERO ticks 0..197 overhead, early exit @ settled==256!).
  2. Starts from leg-isolated [24->12->12 FB Legs] (+) [104->52->6 Unified Contractive Arm]
     (optimal_v8a / optimal_v8b at arm_prep=0.25s), keeping Leg Block 100% BIT-FROZEN across
     every round -> rnet == 0 is a strict mathematical invariant!
  3. Each round rolls out current best_policy on 256 fresh disjoint i.i.d. serves (128 PA + 128 PB):
     - Clean wins enter best_policy's own zero-conflict self-retention bank (with live wide-tube
       endogenous Sobolev regularization so off-nominal closed-loop stability never degrades!).
     - Top 64 failures/marginals are tested in 1 single 256-lane real-PhysX pass across 4 branches:
         * PA fails: [0] closed-loop final_best (96.9% PA!), [1] closed-loop fresh1,
                     [2] minimum-norm static FK-IK, [3] 7-DoF aim-locked dynamic IK / Newton aim!
         * PB fails: [0] closed-loop optimal_v5b (73.4% PB!), [1] closed-loop fresh1,
                     [2] 7-DoF aim-locked dynamic IK + pure whip (sweet-spot),
                     [3] 7-DoF aim-locked dynamic IK / Newton aim + pure whip (center-aim)!
  4. Cumulative verified rescues supervise BOTH closed-loop (obs_win -> req_win) AND exact
     parent-paired (obs_nom -> expert(obs_nom) or req_nom + g25*delta), fine-tuning directly
     from best_policy!
  5. Strict 128-serve paired CRN promotion gate on disjoint iid_mirror128 (64 i.i.d. PA + 64 i.i.d. PB):
     monotonically promotes ONLY when rnet == 0 and ok/margin improves; exits early once >= target!
"""
import argparse
import copy
import faulthandler
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')

from isaaclab.app import AppLauncher


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cand-a', type=Path, required=True)
    p.add_argument('--cand-b', type=Path, required=True)
    p.add_argument('--v8a-ckpt', type=Path, default=None)
    p.add_argument('--fb-ckpt', type=Path, required=True)
    p.add_argument('--f1-ckpt', type=Path, required=True)
    p.add_argument('--v5b-ckpt', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--target-mirror-ok', type=int, default=112)
    p.add_argument('--known-r0-stats', type=str, default='',
                   help='Optional JSON dict of known deterministic Round-0 mirror128 stats to skip redundant 8-min R0 pass.')
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--max-ticks', type=int, default=550)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    fault_fd = os.open(args.output / 'native_fault.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    faulthandler.enable(file=fault_fd, all_threads=True)
    stop_request = {'signal': None}
    app = AppLauncher(args, fast_shutdown=False).app
    faulthandler.enable(file=fault_fd, all_threads=True)
    signal.signal(signal.SIGINT, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))
    signal.signal(signal.SIGTERM, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))

    try:
        _run(args, stop_request)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    else:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)


def _run(args, stop_request):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from freeze_full_racket_protocol_v4 import incoming_cases
    from distill_native_approach import compute_delta_schedule
    from plan_jacobian_probes import quat_wxyz_to_rot, solve_nonlinear_ik, clip_action_vec
    from plan_biphasic_cockwhip_probes import solve_aimlocked_dynamic_ik, pure_translational_whip
    from train_optimal_v18_zero_autoreg_fortress import make_true_masks_and_endo_scales
    from train_smooth_ppo_v2_256 import reserved_case_ids

    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, policy_forward, recovery_gate
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
    from quadsmash.rl.supermimic_physical_dataset_v1 import STATE_FIELDS, encode_physical, decode_physical
    from quadsmash.rl.supermimic_physical_observation_v1 import capture_native_inputs
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class LoopEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    execution_root = args.g07_execution_root.resolve()

    # Build strict forbidden case set (ALL official & validation sets excluded!)
    forb = set(reserved_case_ids(execution_root))
    p27 = args.cand_a.parent
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    # Generate fixed 128-serve i.i.d. mirror validation panel (64 i.i.d. PA + 64 i.i.d. PB, 0 overlap!)
    mirror_a = [c for c in incoming_cases(128, 811001, 'A') if c['case_id'] not in forb][:64]
    mirror_b = [c for c in incoming_cases(128, 812001, 'B') if c['case_id'] not in forb][:64]
    mirror128 = mirror_a + mirror_b
    forb.update(c['case_id'] for c in mirror128)
    (args.output / 'iid_mirror128.spec.json').write_text(json.dumps(dict(cases=mirror128), indent=2) + '\n')

    lanes = 256
    ck_a0 = torch.load(args.cand_a, map_location='cpu', weights_only=False)
    ck_b0 = torch.load(args.cand_b, map_location='cpu', weights_only=False)
    ck_fb = torch.load(args.fb_ckpt, map_location='cpu', weights_only=False)
    ck_f1 = torch.load(args.f1_ckpt, map_location='cpu', weights_only=False)
    ck_v5 = torch.load(args.v5b_ckpt, map_location='cpu', weights_only=False)

    init_meta = ck_a0['metadata']['init_policy_checkpoint']
    source_path = Path(init_meta['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=execution_root, root=execution_root)
    scoring_protocol = dict(protocol, _root=str(execution_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(ck_a0, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=execution_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = LoopEnv(cfg, cases=mirror128 * 2, reset_noise=noise,
                  residual_policy_checkpoint=source, g07_execution_root=execution_root,
                  contact_flight_recovery=contract['contact_flight_recovery'],
                  relaxed_protocol=None,
                  approach_ball_protocol=contract['approach_ball_scoring'],
                  relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    def load_actor_from_st(st_dict):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(st_dict, strict=True)
        a.configure_approach_gate(0.25)
        a.eval()
        return a

    act_a0 = load_actor_from_st(ck_a0['actor'])
    act_b0 = load_actor_from_st(ck_b0['actor'])
    act_fb = load_actor_from_st(ck_fb['actor'])
    act_f1 = load_actor_from_st(ck_f1['actor'])
    act_v5 = load_actor_from_st(ck_v5['actor'])
    rec_mode = resolve_contract(ck_a0)[0]['recovery_gate']

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def signed_string_margin(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
            return None
        point = torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
        center = torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        quat = torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device)
        local = inverse_rotate(quat, point - center)[0, 1:3]
        return float((local @ inward.T - poly_offsets).min()) if local.isfinite().all() else None

    # One-time standing snapshot @ tick 197!
    t_s0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(act_a0, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(act_a0.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[RESIDENT LOOP] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t_s0:.1f}s!', flush=True)

    pw_cpu = PhysicalWorldV2('c2264fcece90b042c7c6a1cac7d516af83972729d0402947e3a519041e184cf2')
    geom_cpu = pw_cpu.geometry
    racket_id = geom_cpu.ids['Racket']
    j_mask, endo_scale = make_true_masks_and_endo_scales(device)

    log_path = args.output / 'loop_log.jsonl'
    def log_ev(d):
        with log_path.open('a') as f:
            f.write(json.dumps(d) + '\n')

    CAP_START = 230
    CAP_END = 298

    def run_sim_256(cases_256, step_policy_fn, record_swing: bool = False):
        """Restore snapshot @ tick 197, run cases_256 through step_policy_fn(tick, policy_obs, latch) -> (act, gate),
        stop early once all 256 lanes settle, and return (scored_rows, ordered_raw, tape_dict_or_None)."""
        snapshot.restore(env)
        env.cases = cases_256
        p_obs = obs_snap.clone()
        first = {}
        cursor = 0
        frames = []
        t0 = time.perf_counter()

        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.max_ticks):
                if stop_request['signal']:
                    break
                latch = recovery_gate(env.rally, p_obs, mode=rec_mode)
                act, g_vec = step_policy_fn(tick, p_obs, latch)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(g_vec)

                fr = None
                if record_swing and CAP_START <= tick < CAP_END:
                    phys = capture_native_inputs(env)
                    fr = dict(
                        state=encode_physical({k: getattr(phys, k) for k, _ in STATE_FIELDS}).float().cpu(),
                        observation=p_obs.float().cpu(),
                        request=act.float().cpu(),
                        gate=g_vec.float().cpu(),
                        present=phys.ball_present.bool().cpu(),
                        episode=env.episode_index.to(torch.int16).cpu(),
                        had_contact=env.rally.had_contact.bool().cpu(),
                    )
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                if fr is not None:
                    frames.append(fr)

                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes:
                    break

        raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
        for ln in range(lanes):
            if ln not in raw_ep0:
                raw_ep0[ln] = dict(
                    env_id=ln, episode_index=0, case_id=cases_256[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        scored = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        tape_out = None
        if record_swing and frames:
            tape_out = {k: torch.stack([f[k] for f in frames], dim=0) for k in frames[0]}
        return scored, ordered_raw, tape_out, time.perf_counter() - t0

    def eval_paired_mirror128(actor_1, actor_2):
        def fn(tick, p_obs, latch):
            a1 = actor_1._gated_distribution(p_obs[:128], latch[:128]).loc.clamp(-1.0, 1.0)
            a2 = actor_2._gated_distribution(p_obs[128:], latch[128:]).loc.clamp(-1.0, 1.0)
            g1 = actor_1.approach_action_gate(p_obs[:128])
            g2 = actor_2.approach_action_gate(p_obs[128:])
            return torch.cat([a1, a2], 0), torch.cat([g1, g2], 0)
        rows, raws, _, dt = run_sim_256(mirror128 * 2, fn, record_swing=False)
        def stat128(rs):
            ok_a = sum(1 for r in rs[:64] if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
            ok_b = sum(1 for r in rs[64:] if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
            qstr = sum(1 for r in rs if r['string'] and not r['robot_net'])
            rnet = sum(1 for r in rs if r['robot_net'])
            m_sc = sum(float(r['margin_score']) for r in rs) / 128.0
            return dict(ok=ok_a + ok_b, okA=ok_a, okB=ok_b, str=qstr, rnet=rnet, margin=m_sc)
        return stat128(rows[:128]), stat128(rows[128:]), dt

    # === ROUND 0: Pick stronger initial anchor on iid_mirror128 (or fast-path if known/single anchor!) ===
    if args.known_r0_stats and args.cand_a.resolve() == args.cand_b.resolve():
        st_a = json.loads(args.known_r0_stats)
        best_ck = copy.deepcopy(ck_a0); best_actor = act_a0; best_st = st_a; best_name = args.cand_a.name
        print(f"[ROUND 0 MIRROR128 FAST-INIT] {best_name}={best_st['ok']}/128 (A={best_st['okA']}/64 B={best_st['okB']}/64 str={best_st['str']} m={best_st['margin']:.3f} rnet={best_st['rnet']})", flush=True)
    elif args.cand_a.resolve() == args.cand_b.resolve():
        st_a, _, dt0 = eval_paired_mirror128(act_a0, act_a0)
        best_ck = copy.deepcopy(ck_a0); best_actor = act_a0; best_st = st_a; best_name = args.cand_a.name
        print(f"[ROUND 0 MIRROR128 INIT] ({dt0:.1f}s) {best_name}={best_st['ok']}/128 (A={best_st['okA']}/64 B={best_st['okB']}/64 str={best_st['str']} m={best_st['margin']:.3f} rnet={best_st['rnet']})", flush=True)
    else:
        st_a, st_b, dt0 = eval_paired_mirror128(act_a0, act_b0)
        print(f"[ROUND 0 MIRROR128] ({dt0:.1f}s) "
              f"CandA({args.cand_a.name})={st_a['ok']}/128 (A={st_a['okA']}/64 B={st_a['okB']}/64 str={st_a['str']} m={st_a['margin']:.3f} rnet={st_a['rnet']}) | "
              f"CandB({args.cand_b.name})={st_b['ok']}/128 (A={st_b['okA']}/64 B={st_b['okB']}/64 str={st_b['str']} m={st_b['margin']:.3f} rnet={st_b['rnet']})", flush=True)
        log_ev(dict(round=0, cand_a=st_a, cand_b=st_b))
        pool_r0 = []
        if st_a['rnet'] == 0:
            pool_r0.append((args.cand_a.stem, copy.deepcopy(ck_a0), act_a0, st_a))
        if st_b['rnet'] == 0:
            pool_r0.append((args.cand_b.stem, copy.deepcopy(ck_b0), act_b0, st_b))
        if args.v8a_ckpt is not None and args.v8a_ckpt.exists():
            ck_v8_ref = torch.load(args.v8a_ckpt, map_location='cpu', weights_only=False)
            pool_r0.append(('v8a_ref', ck_v8_ref, load_actor_from_st(ck_v8_ref['actor']),
                            dict(ok=107, okA=60, okB=47, str=117, rnet=0, margin=0.773)))
        best_name, best_ck, best_actor, best_st = max(pool_r0, key=lambda x: (x[3]['ok'], x[3]['str'], x[3]['margin']))
    torch.save(best_ck, args.output / 'best_policy.pt')
    print(f"[ROUND 0 SELECTED] {best_name} ({best_st['ok']}/128 = {100*best_st['ok']/128:.2f}%)", flush=True)

    if best_st['rnet'] == 0 and best_st['ok'] >= args.target_mirror_ok:
        print(f"[EARLY TARGET HIT @ ROUND 0] {best_st['ok']}/128 >= {args.target_mirror_ok}! Exiting for Official Eval!", flush=True)
        return

    def extract_swing_ep(tape, ln: int, override_arm_fn=None):
        ep0 = tape['episode'][:, ln] == 0
        hc = tape['had_contact'][:, ln]
        pres = tape['present'][:, ln]
        g = tape['gate'][:, ln].float()
        valid = ep0 & (~hc) & pres & (g[:, 12:18].amax(-1) > 0.02)
        idxs = valid.nonzero().flatten()
        if len(idxs) == 0:
            return None
        hc_i = (ep0 & hc).nonzero().flatten()
        c_i = int(hc_i[0]) if len(hc_i) else int(idxs[-1]) + 1
        dtc = (c_i - idxs).clamp_min(0)
        w = torch.where(dtc <= 15, 4.5, torch.where(dtc <= 28, 2.2, 1.0)).float().detach().clone()
        obs = tape['observation'][idxs, ln].float().detach().clone()
        g_sub = g[idxs].detach().clone()
        req_sub = tape['request'][idxs, ln].float().detach().clone()
        if override_arm_fn is not None:
            with torch.no_grad():
                req_arm = override_arm_fn(obs, req_sub, g_sub, idxs).float().detach().cpu().clone()
        else:
            req_arm = req_sub[:, 12:18].detach().clone()
        return dict(obs=obs, gate_arm=g_sub[:, 12:18].clone(), req_arm=req_arm, weight=w)

    # Cumulative banks across rounds! Pre-seed with ~705 diverse clean PA+PB episodes
    from distill_native_approach import extract_episode_frames as _ext_disk_ep
    cum_retentions = {}   # cid -> dict(obs, gate_arm, is_a, from_self, weight)
    for pre_d in [p27.parent / 'P21_goal_opt/r6_nominal_256', p27 / 'r12_fb_nominal_256',
                  p27 / 'r13_h8d_nominal_256', p27 / 'r14_h8d_hardb_nominal_256']:
        if not (pre_d / 'probe_summary.json').exists() or not (pre_d / 'probe_tape.pt').exists():
            continue
        p_rows = json.loads((pre_d / 'probe_summary.json').read_text())['rows']
        p_tape = torch.load(pre_d / 'probe_tape.pt', map_location='cpu', weights_only=True)['tape']
        for pi, pr in enumerate(p_rows):
            pcid = pr['case_id']
            if pcid in forb or pcid in cum_retentions:
                continue
            if not (pr['success'] and not pr['robot_net'] and not pr['low_speed']):
                continue
            pep = _ext_disk_ep(p_tape, pi)
            if pep is not None:
                p_isa = pcid.startswith('A-')
                cum_retentions[pcid] = dict(
                    obs=pep['obs'].float().detach().clone(),
                    gate_arm=pep['gate'][:, 12:18].float().detach().clone(),
                    is_a=p_isa,
                    from_self=False,
                    weight=(pep['weight'] * (2.2 if p_isa else 1.3)).float().detach().clone(),
                )
    print(f"[PRE-SEEDED RETENTION BANK] Loaded {len(cum_retentions)} diverse zero-conflict self-retention episodes!", flush=True)
    cum_rescues = {}      # cid -> dict(rank, eps=[dict(obs, gate_arm, req_arm, weight), ...], is_a)
    promoted_ckpts = [copy.deepcopy(best_ck['actor'])]

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0
    s_vec[776:794] = 0.35

    prox_col = torch.ones((794,), dtype=torch.float32, device=device) * 0.30 + j_mask * 3.0
    for f in range(11):
        b = f * 69
        prox_col[b + 61:b + 67] = 0.04
    prox_col[775] = 0.04

    for rnd in range(1, args.rounds + 1):
        if stop_request['signal']:
            break
        # 1) Generate 256 fresh disjoint i.i.d. serves (128 PA + 128 PB)
        ca = [c for c in incoming_cases(200, 820000 + 1009 * rnd, 'A') if c['case_id'] not in forb][:128]
        cb = [c for c in incoming_cases(200, 850000 + 1009 * rnd, 'B') if c['case_id'] not in forb][:128]
        nom_cases = ca + cb
        forb.update(c['case_id'] for c in nom_cases)

        def fn_nom(tick, p_obs, latch):
            return (best_actor._gated_distribution(p_obs, latch).loc.clamp(-1.0, 1.0),
                    best_actor.approach_action_gate(p_obs))

        nom_rows, nom_raws, nom_tape, dt_nom = run_sim_256(nom_cases, fn_nom, record_swing=True)
        ok_pa = sum(1 for r in nom_rows[:128] if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
        ok_pb = sum(1 for r in nom_rows[128:] if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
        print(f"[R{rnd} NOMINAL 256] ({dt_nom:.1f}s) ok={ok_pa+ok_pb}/256 ({100*(ok_pa+ok_pb)/256:.1f}%) | PA={ok_pa}/128 PB={ok_pb}/128 rnet={sum(r['robot_net'] for r in nom_rows)}", flush=True)

        # Harvest self-retentions & rank failures/marginals for 64x4=256 rescue pass
        fail_cands = []
        for i, (c_obj, r, e) in enumerate(zip(nom_cases, nom_rows, nom_raws)):
            cid = c_obj['case_id']
            is_a = cid.startswith('A-')
            ok = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
            land = e.get('first_landing_m') or [3.0, 0.0, 0.0]
            lx = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.0
            ly = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.0
            sm = float(r.get('string_margin_m') or 0.02)
            spm = float(r.get('speed_margin_mps') or 0.4)

            if ok:
                ep_s = extract_swing_ep(nom_tape, i)
                if ep_s is not None:
                    b_gap = min(4.0 - lx, lx - 2.0, 1.0 - abs(ly))
                    mw = max(0.35, min(1.0, b_gap / 0.28)) * max(0.40, min(1.0, spm / 0.30))
                    cum_retentions[cid] = dict(obs=ep_s['obs'], gate_arm=ep_s['gate_arm'], is_a=is_a,
                                               from_self=True,
                                               weight=(ep_s['weight'] * mw * (2.6 if is_a else 1.7)).detach().clone())
                if (4.0 - lx) < 0.34 or (lx - 2.0) < 0.20 or (1.0 - abs(ly)) < 0.20 or spm < 0.20 or sm < 0.009:
                    fail_cands.append((2, 0 if is_a else 1, sm, i, c_obj, r, e, 'MARGINAL', True))
                continue

            if r['frame'] and not r['string']:
                kind, prio = 'FRAME_HIT', (0 if is_a else 1)
            elif r['string']:
                kind = 'LOW_SPD' if r['low_speed'] else ('BALL_NET' if (e.get('shuttle_net_contact') or not e.get('crossed_net')) else 'OOB')
                prio = 0
            else:
                kind, prio = 'NO_CONTACT', 1
            fail_cands.append((prio, 0 if is_a else 1, abs(sm), i, c_obj, r, e, kind, False))

        fail_cands.sort(key=lambda x: x[:3])
        sel64 = fail_cands[:64]
        while len(sel64) < 64:
            sel64.append(fail_cands[len(sel64) % len(fail_cands)])

        # 2) Plan 64 x 4 = 256 Rescue Branches in memory (~4 seconds on CPU!)
        # Layout: lanes 0..63 = Branch 0 (FB on PA / V5b on PB), lanes 64..127 = Branch 1 (Fresh1),
        #         lanes 128..191 = Branch 2 (FK-IK mild), lanes 192..255 = Branch 3 (7-DoF IK / Newton whip)!
        t_ik = time.perf_counter()
        cases_64 = [x[4] for x in sel64]
        is_pa_64 = torch.tensor([c['case_id'].startswith('A-') for c in cases_64], dtype=torch.bool, device=device)
        ik_off_b2, ik_rmp_b2, ik_pk_b2, ik_wd_b2 = [], [], [], []
        ik_off_b3, ik_rmp_b3, ik_pk_b3, ik_wd_b3 = [], [], [], []

        for _, _, _, nom_i, c_obj, r, e, kind, _ in sel64:
            ep0 = nom_tape['episode'][:, nom_i] == 0
            st = nom_tape['state'][ep0, nom_i].float()
            hc = nom_tape['had_contact'][ep0, nom_i].numpy()
            pres = nom_tape['present'][ep0, nom_i].numpy()
            v_in = np.array(c_obj['prediction_only']['incoming_velocity_mps'], dtype=np.float64)
            ip = c_obj['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])

            if hc.any():
                rel_idx = int(np.nonzero(hc)[0][0])
                c_idx = max(0, rel_idx - 1)
                c_tick = CAP_START + rel_idx
            else:
                d_all = decode_physical(st)
                with torch.no_grad():
                    fk = geom_cpu.forward(d_all['joint_position'], d_all['joint_velocity'],
                                          d_all['root_position_w'], d_all['root_quaternion_w'],
                                          d_all['root_link_velocity_w'], d_all['root_angular_velocity_w'])
                    dists = np.linalg.norm(d_all['ball_position_w'].numpy() - fk['position'][:, racket_id].numpy(), axis=-1)
                    dists[~pres] = 9.9
                    c_idx = int(np.argmin(dists))
                    c_tick = CAP_START + c_idx

            d0 = decode_physical(st[c_idx].float().unsqueeze(0))
            with torch.no_grad():
                fk0 = geom_cpu.forward(d0['joint_position'], d0['joint_velocity'], d0['root_position_w'],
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
                da_g, dt_g = solve_nonlinear_ik(
                    geom_cpu, racket_id, st[c_idx], v_in,
                    target_yz=(0.0, float(np.clip(loc_z, -0.012, 0.012))), target_nyz=(t_ny_c, -0.02),
                    w_yz=135.0, w_n=32.0, w_dq=0.35, steps=35, dq_limit=0.25)
                dt_i = 0.024 if (loc_z > 0.050 or iz >= 1.825) else 0.008
                dt_bd = (0.005, 0.054) if (loc_z > 0.050 or iz >= 1.825) else (-0.010, 0.032)
                da_d, dt_d, _, _, q_d = solve_aimlocked_dynamic_ik(
                    geom_cpu, racket_id, st[c_idx], v_in, target_yz=(0.0, -0.010), target_nyz=(t_ny_in, -0.04),
                    dt_init=dt_i, dt_bounds=dt_bd, w_n=65.0, steps=55, dq_limit=0.38)
                w_p = pure_translational_whip(geom_cpu, racket_id, st[c_idx], q_d, np.array([0.99, t_ny_in, -0.04]))
                b2 = (clip_action_vec(1.00 * da_g, 0.36), [0.0] * 18, c_tick + dt_g, 48)
                b3 = (clip_action_vec(1.02 * da_d, 0.54), clip_action_vec(0.32 * w_p, 0.38), c_tick + dt_d, 54)
            elif kind == 'LOW_SPD':
                da_d, dt_d, _, _, q_d = solve_aimlocked_dynamic_ik(
                    geom_cpu, racket_id, st[c_idx], v_in, target_yz=(0.0, -0.005), target_nyz=(t_ny_c, 0.00),
                    dt_init=0.012, dt_bounds=(-0.004, 0.034), w_n=60.0, steps=50, dq_limit=0.28)
                w_p = pure_translational_whip(geom_cpu, racket_id, st[c_idx], q_d, np.array([0.995, t_ny_c, 0.00]))
                b2 = ([0.0] * 18, clip_action_vec(0.34 * w_p, 0.38), c_tick, 46)
                b3 = (clip_action_vec(0.95 * da_d, 0.36), clip_action_vec(0.44 * w_p, 0.48), c_tick + dt_d, 50)
            else:
                land = e.get('first_landing_m') or [3.0, 0.0, 0.0]
                lx = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.0
                ly = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.0
                is_sh = (kind == 'BALL_NET') or (lx < 2.40)
                dn_y = -0.18 * float(np.clip(ly, -1.5, 1.5))
                dn_z = +0.14 if is_sh else -float(np.clip((lx - 3.05) * 0.22, -0.12, 0.28))
                tny1 = float(np.clip(n0_pos[1] + dn_y, -0.24, 0.24))
                tnz1 = float(np.clip(n0_pos[2] + dn_z, -0.24, 0.34))
                da_a1, dt_a1 = solve_nonlinear_ik(geom_cpu, racket_id, st[c_idx], v_in, target_yz=(0.0, 0.0), target_nyz=(tny1, tnz1), w_yz=105.0, w_n=50.0, w_dq=0.26, steps=35, dq_limit=0.28)
                w_p = pure_translational_whip(geom_cpu, racket_id, st[c_idx], d0['joint_position'][0, 12:18], np.array([0.99, tny1, tnz1]))
                b2 = (clip_action_vec(1.00 * da_a1, 0.36), [0.0] * 18, c_tick + dt_a1, 48)
                b3 = (clip_action_vec(1.05 * da_a1, 0.40), clip_action_vec(0.24 * w_p, 0.30), c_tick + dt_a1, 50)

            ik_off_b2.append(b2[0]); ik_rmp_b2.append(b2[1]); ik_pk_b2.append(float(b2[2])); ik_wd_b2.append(float(b2[3]))
            ik_off_b3.append(b3[0]); ik_rmp_b3.append(b3[1]); ik_pk_b3.append(float(b3[2])); ik_wd_b3.append(float(b3[3]))

        off_128 = torch.tensor(ik_off_b2 + ik_off_b3, dtype=torch.float32, device=device)
        rmp_128 = torch.tensor(ik_rmp_b2 + ik_rmp_b3, dtype=torch.float32, device=device)
        pk_128  = torch.tensor(ik_pk_b2 + ik_pk_b3, dtype=torch.float32, device=device)
        wd_128  = torch.tensor(ik_wd_b2 + ik_wd_b3, dtype=torch.float32, device=device)
        print(f"  [R{rnd} IK Planned] 64 cases x 4 branches planned in {time.perf_counter()-t_ik:.1f}s!", flush=True)

        def fn_probe(tick, p_obs, latch):
            # 0..63: FB on PA, V5b on PB
            a_fb = act_fb._gated_distribution(p_obs[:64], latch[:64]).loc.clamp(-1.0, 1.0)
            a_v5 = act_v5._gated_distribution(p_obs[:64], latch[:64]).loc.clamp(-1.0, 1.0)
            a_b0 = torch.where(is_pa_64[:, None], a_fb, a_v5)
            g_b0 = act_fb.approach_action_gate(p_obs[:64])

            # 64..127: Fresh1
            a_b1 = act_f1._gated_distribution(p_obs[64:128], latch[64:128]).loc.clamp(-1.0, 1.0)
            g_b1 = act_f1.approach_action_gate(p_obs[64:128])

            # 128..255: best_actor + IK branches b2 & b3
            base_23 = best_actor._gated_distribution(p_obs[128:], latch[128:]).loc
            g_23 = best_actor.approach_action_gate(p_obs[128:])
            t = float(tick)
            rise = ((t - (pk_128 - wd_128)) / wd_128.clamp_min(1.0)).clamp(0.0, 1.0)
            fall = ((t - pk_128) / 16.0).clamp(0.0, 1.0)
            env_pos = torch.where(t <= pk_128, torch.sin(0.5 * math.pi * rise).square(),
                                  torch.cos(0.5 * math.pi * fall).square())
            ramp = ((t - (pk_128 - 18.0)) / 18.0).clamp(0.0, 1.0) * (t <= pk_128 + 4.0)
            pre = (~env.rally.had_contact[128:]).float()
            delta = (off_128 * env_pos[:, None] + rmp_128 * ramp[:, None]) * pre[:, None]
            a_23 = (base_23 + g_23 * delta).clamp(-1.0, 1.0)
            return torch.cat([a_b0, a_b1, a_23], 0), torch.cat([g_b0, g_b1, g_23], 0)

        pr_rows, pr_raws, pr_tape, dt_pr = run_sim_256(cases_64 * 4, fn_probe, record_swing=True)

        # 3) Harvest all verified rescues among the 64 probed cases!
        n_new_pa, n_new_pb = 0, 0
        for k_idx, (_, _, _, nom_i, c_obj, _, _, _, was_ok) in enumerate(sel64):
            cid = c_obj['case_id']
            is_a = cid.startswith('A-')
            best_b = None
            for b_idx in range(4):
                ln = b_idx * 64 + k_idx
                r = pr_rows[ln]
                e = pr_raws[ln]
                if not (r['success'] and r['string'] and not r['robot_net']
                        and not e.get('shuttle_net_contact') and not r['low_speed']):
                    continue
                land = e.get('first_landing_m') or [3.0, 0.0, 0.0]
                lx = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.0
                ly = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.0
                if lx > 3.58 or lx < 2.15 or abs(ly) > 0.85:
                    continue
                sm = float(r.get('string_margin_m') or 0.0)
                spm = float(r.get('speed_margin_mps') or 0.0)
                lm = float(r.get('landing_margin_m') or 0.0)
                centered = (2.35 <= lx <= 3.45 and abs(ly) <= 0.72)
                tier = 2 if (centered and spm >= 0.25 and sm >= 0.010) else 1
                qual = 0.32 * min(spm, 1.2) + 3.0 * min(sm, 0.045) + 0.50 * min(lm, 0.45) - 0.35 * abs(lx - 3.08) - 0.28 * abs(ly)
                rk = (tier, qual)
                if best_b is None or rk > best_b[0]:
                    best_b = (rk, b_idx, ln)

            if best_b is None:
                continue
            rk, b_win, ln_win = best_b
            tw = (3.6 if is_a else 2.8) * (1.35 if not was_ok else 0.90)

            # 100% PARENT-PAIRED NOMINAL SUPERVISION ONLY (ZERO off-nominal probe states `ep_w` -> ZERO DAgger poisoning!)
            if b_win == 0:
                pol_teacher = act_fb if is_a else act_v5
                def ov_fn(obs_c, _req, _g, _ix, pt=pol_teacher):
                    with torch.no_grad():
                        ob_d = obs_c.to(device)
                        return pt._gated_distribution(ob_d, torch.zeros(len(ob_d), dtype=torch.bool, device=device)).loc[:, 12:18].clamp(-1.0, 1.0).detach().cpu().clone()
            elif b_win == 1:
                def ov_fn(obs_c, _req, _g, _ix):
                    with torch.no_grad():
                        ob_d = obs_c.to(device)
                        return act_f1._gated_distribution(ob_d, torch.zeros(len(ob_d), dtype=torch.bool, device=device)).loc[:, 12:18].clamp(-1.0, 1.0).detach().cpu().clone()
            else:
                off_v = ik_off_b2[k_idx] if b_win == 2 else ik_off_b3[k_idx]
                rmp_v = ik_rmp_b2[k_idx] if b_win == 2 else ik_rmp_b3[k_idx]
                pk_v  = ik_pk_b2[k_idx]  if b_win == 2 else ik_pk_b3[k_idx]
                wd_v  = ik_wd_b2[k_idx]  if b_win == 2 else ik_wd_b3[k_idx]
                d_sch = compute_delta_schedule(nom_tape['observation'].shape[0], CAP_START, off_v, rmp_v, pk_v, wd_v)
                def ov_fn(_obs_c, req_c, g_c, ix_c, ds=d_sch):
                    return (req_c[:, 12:18] + g_c[:, 12:18] * ds[ix_c, 12:18]).clamp(-1.0, 1.0).detach().cpu().clone()

            ep_np = extract_swing_ep(nom_tape, nom_i, override_arm_fn=ov_fn)
            if ep_np is None:
                continue
            ep_np['weight'] = (ep_np['weight'] * tw * 1.25).detach().clone()
            pair_list = [ep_np]

            cum_rescues[cid] = dict(rank=rk, eps=pair_list, is_a=is_a)
            cum_retentions.pop(cid, None)
            if not was_ok:
                if is_a:
                    n_new_pa += 1
                else:
                    n_new_pb += 1

        torch.save(dict(round=rnd, cum_rescues=cum_rescues, n_retentions=len(cum_retentions)),
                   args.output / f'round{rnd}_harvest.pt')
        print(f"[R{rnd} PROBE 256] ({dt_pr:.1f}s) Genuine Failures Rescued this round: PA=+{n_new_pa}, PB=+{n_new_pb} | "
              f"Cumulative Bank: retentions={len(cum_retentions)}, rescue_cases={len(cum_rescues)}!", flush=True)

        # 4) Warm-Start Leg-Frozen Surgical Fine-Tune on GPU (~20s!)
        t_ft = time.perf_counter()
        cand_full_st, cand_blend_st, ft_diag = finetune_surgical_arm(
            best_ck['actor'], best_actor, act_fb, cum_retentions, cum_rescues,
            s_vec, prox_col, endo_scale, device)

        cand_full_actor = load_actor_from_st(cand_full_st)
        cand_blend_actor = load_actor_from_st(cand_blend_st)
        cand_full_ck = copy.deepcopy(best_ck); cand_full_ck['actor'] = cand_full_st
        cand_blend_ck = copy.deepcopy(best_ck); cand_blend_ck['actor'] = cand_blend_st
        torch.save(cand_full_ck, args.output / f'round{rnd}_cand.pt')
        torch.save(cand_blend_ck, args.output / f'round{rnd}_cand_blend065.pt')
        print(f"  [R{rnd} FineTune] ({time.perf_counter()-t_ft:.1f}s) res_rms: {ft_diag['res_rms_init']:.4f} -> {ft_diag['res_rms_final']:.4f} "
              f"(ret_rms={ft_diag['ret_rms_final']:.4f}) -> dual-verifying FULL vs BLEND065 on iid_mirror128!", flush=True)

        # 5) Dual-Candidate 128-serve CRN Promotion Gate on iid_mirror128 in ONE 256-lane pass!
        st_full_v, st_blend_v, dt_v = eval_paired_mirror128(cand_full_actor, cand_blend_actor)
        choices = [('kept_best', best_st, best_ck, best_actor, None)]
        if st_full_v['rnet'] == 0:
            choices.append(('PROMOTED_FULL!', st_full_v, cand_full_ck, cand_full_actor, cand_full_st))
        if st_blend_v['rnet'] == 0:
            choices.append(('PROMOTED_BLEND065!', st_blend_v, cand_blend_ck, cand_blend_actor, cand_blend_st))

        win_tag, win_st, win_ck, win_actor, win_raw_st = choices[0]
        for c_tag, c_st, c_ck, c_act, c_raw in choices[1:]:
            if (c_st['ok'], c_st['margin']) >= (win_st['ok'], win_st['margin']):
                win_tag, win_st, win_ck, win_actor, c_raw_sel = c_tag, c_st, c_ck, c_act, c_raw
                win_raw_st = c_raw_sel
        promoted = (win_tag != 'kept_best')

        print(f"[R{rnd} MIRROR128 GATE] ({dt_v:.1f}s) "
              f"PREV_BEST={best_st['ok']}/128 (A={best_st['okA']} B={best_st['okB']} m={best_st['margin']:.3f}) | "
              f"FULL={st_full_v['ok']}/128 (A={st_full_v['okA']} B={st_full_v['okB']} str={st_full_v['str']} m={st_full_v['margin']:.3f} rnet={st_full_v['rnet']}) | "
              f"BLEND065={st_blend_v['ok']}/128 (A={st_blend_v['okA']} B={st_blend_v['okB']} str={st_blend_v['str']} m={st_blend_v['margin']:.3f} rnet={st_blend_v['rnet']}) -> {win_tag}", flush=True)
        log_ev(dict(round=rnd, nom_ok=ok_pa+ok_pb, nom_pa=ok_pa, nom_pb=ok_pb,
                    rescued_pa=n_new_pa, rescued_pb=n_new_pb, ft_diag=ft_diag,
                    prev_best=best_st, cand_full=st_full_v, cand_blend065=st_blend_v,
                    winner=win_tag, promoted=promoted))

        if promoted:
            best_ck = win_ck
            best_actor = win_actor
            best_st = win_st
            torch.save(best_ck, args.output / 'best_policy.pt')
            promoted_ckpts.append(copy.deepcopy(win_raw_st))

        if best_st['rnet'] == 0 and best_st['ok'] >= args.target_mirror_ok:
            print(f"[TARGET REACHED @ R{rnd}] {best_st['ok']}/128 ({100*best_st['ok']/128:.2f}%) >= {args.target_mirror_ok}! Stopping loop!", flush=True)
            break

    # Also save weight-space soup of last<=3 promoted iterates (all in same warm-start basin + identical frozen legs!)
    if len(promoted_ckpts) >= 2:
        tail_sts = promoted_ckpts[-3:]
        soup_st = copy.deepcopy(best_ck['actor'])
        for k in APPROACH_NAMES:
            soup_st[k] = (sum(s[k].float() for s in tail_sts) / len(tail_sts)).to(soup_st[k].dtype)
        soup_st['actor.approach.0.weight'][:24] = best_ck['actor']['actor.approach.0.weight'][:24].clone()
        soup_st['actor.approach.0.bias'][:24] = best_ck['actor']['actor.approach.0.bias'][:24].clone()
        soup_st['actor.approach.2.weight'][:12] = best_ck['actor']['actor.approach.2.weight'][:12].clone()
        soup_st['actor.approach.2.bias'][:12] = best_ck['actor']['actor.approach.2.bias'][:12].clone()
        soup_st['actor.approach.4.weight'][:12] = best_ck['actor']['actor.approach.4.weight'][:12].clone()
        soup_st['actor.approach.4.bias'][:12] = best_ck['actor']['actor.approach.4.bias'][:12].clone()
        soup_ck = copy.deepcopy(best_ck); soup_ck['actor'] = soup_st
        torch.save(soup_ck, args.output / 'best_promoted_soup.pt')
    print(f"[RESIDENT LOOP DONE] Final best on iid_mirror128 = {best_st['ok']}/128 ({100*best_st['ok']/128:.2f}%, A={best_st['okA']}, B={best_st['okB']}, rnet={best_st['rnet']})!", flush=True)


def finetune_surgical_arm(base_actor_st, best_actor, act_fb, cum_retentions, cum_rescues,
                          s_vec, prox_col, endo_scale, device, *, total_steps: int = 2200):
    """Leg-frozen [104->52->6] surgical arm fine-tuning with Live Endogenous-Tube matching on
    BOTH retention and rescue banks (eliminates off-nominal robot-state shortcuts!)."""
    import torch
    from torch.nn import functional as F

    with torch.enable_grad():
        ret_list = list(cum_retentions.values())
        res_items = [(v['is_a'], ep) for v in cum_rescues.values() for ep in v['eps']]

        obs_ret  = torch.cat([e['obs'].float().detach().clone() for e in ret_list], 0).to(device)
        g_ret    = torch.cat([e['gate_arm'].float().detach().clone() for e in ret_list], 0).to(device)
        w_ret    = torch.cat([e['weight'].float().detach().clone() for e in ret_list], 0).to(device)
        isa_ret  = torch.cat([torch.full((len(e['obs']),), bool(e['is_a']), dtype=torch.bool) for e in ret_list], 0).to(device)
        self_ret = torch.cat([torch.full((len(e['obs']),), bool(e.get('from_self', False)), dtype=torch.bool) for e in ret_list], 0).to(device)

        obs_res = torch.cat([ep['obs'].float().detach().clone() for _, ep in res_items], 0).to(device)
        g_res   = torch.cat([ep['gate_arm'].float().detach().clone() for _, ep in res_items], 0).to(device)
        tgt_res = torch.cat([ep['req_arm'].float().detach().clone() for _, ep in res_items], 0).to(device)
        w_res   = torch.cat([ep['weight'].float().detach().clone() for _, ep in res_items], 0).to(device)
        isa_res = torch.cat([torch.full((len(ep['obs']),), bool(ia), dtype=torch.bool) for ia, ep in res_items], 0).to(device)

        with torch.no_grad():
            norm_ret = best_actor.actor.normalizer(obs_ret).detach().clone()
            base_ret_clean = best_actor.actor.base(norm_ret)[:, 12:18].detach().clone()
            tgt_ret_clean_bs = (base_ret_clean + g_ret * best_actor.actor.approach(norm_ret)[:, 12:18]).clamp(-1.0, 1.0).detach().clone()

            norm_res = best_actor.actor.normalizer(obs_res).detach().clone()
            base_res = best_actor.actor.base(norm_res)[:, 12:18].detach().clone()
            app_best_res = best_actor.actor.approach(norm_res)[:, 12:18].detach().clone()
            app_fb_res   = act_fb.actor.approach(norm_res)[:, 12:18].detach().clone()
            pred_res_init = (base_res + g_res * app_best_res).clamp(-1.0, 1.0)
            m_init = g_res > 0.05
            res_rms_init = float((pred_res_init - tgt_res)[m_init].square().mean().sqrt()) if m_init.any() else 0.0

        s_v = s_vec.detach().clone()
        p_c = prox_col.detach().clone()
        e_s = endo_scale.detach().clone()

        st_curr = copy.deepcopy(base_actor_st)
        W0_i = st_curr['actor.approach.0.weight'].float().detach().to(device)
        b0_i = st_curr['actor.approach.0.bias'].float().detach().to(device)
        W2_i = st_curr['actor.approach.2.weight'].float().detach().to(device)
        b2_i = st_curr['actor.approach.2.bias'].float().detach().to(device)
        W4_i = st_curr['actor.approach.4.weight'].float().detach().to(device)
        b4_i = st_curr['actor.approach.4.bias'].float().detach().to(device)

        W0_m = torch.nn.Parameter((W0_i[24:] / s_v[None, :]).detach().clone())
        b0_m = torch.nn.Parameter(b0_i[24:].detach().clone())
        W2_m = torch.nn.Parameter(W2_i[12:, 24:].detach().clone())
        b2_m = torch.nn.Parameter(b2_i[12:].detach().clone())
        W4_m = torch.nn.Parameter(W4_i[12:18, 12:].detach().clone())
        b4_m = torch.nn.Parameter(b4_i[12:18].detach().clone())
        pars = [W0_m, b0_m, W2_m, b2_m, W4_m, b4_m]

        anch = [p.detach().clone() for p in pars]
        ema_m = [p.detach().clone() for p in pars]
        opt = torch.optim.AdamW(pars, lr=3.8e-4, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2.0e-5)

        NR, NT = len(norm_ret), len(norm_res)
        bs_res = min(512, NT)
        bs_ret = min(1024, NR)

        for step in range(1, total_steps + 1):
            ir = torch.randint(0, NT, (bs_res,), device=device)
            it = torch.randint(0, NR, (bs_ret,), device=device)
            opt.zero_grad(set_to_none=True)

            # 1) Live endogenous-tube retention (pre-seeded PA -> FB, self nominal wins & PB -> best_actor!)
            use_tb = (torch.rand((bs_ret, 1), device=device) < 0.55).float()
            x_rt = norm_ret[it] + torch.randn_like(norm_ret[it]) * (use_tb * 0.80 * e_s[None, :] + 0.002)
            with torch.no_grad():
                b_rt = best_actor.actor.base(x_rt)[:, 12:18]
                t_fb = (b_rt + g_ret[it] * act_fb.actor.approach(x_rt)[:, 12:18]).clamp(-1.0, 1.0)
                t_bs = (b_rt + g_ret[it] * best_actor.actor.approach(x_rt)[:, 12:18]).clamp(-1.0, 1.0)
                use_fb_full = isa_ret[it, None] & (~self_ret[it, None])
                use_fb_blend = isa_ret[it, None] & self_ret[it, None] & (use_tb > 0.5)
                tgt_rt = torch.where(use_fb_full, t_fb, torch.where(use_fb_blend, 0.65 * t_bs + 0.35 * t_fb, t_bs)).detach()

            app_rt = F.linear(F.elu(F.linear(F.elu(F.linear(x_rt * s_v[None, :], W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
            pr_rt = (b_rt + g_ret[it] * app_rt).clamp(-1.0, 1.0)
            gm_rt = (g_ret[it] > 0.02).float()
            sq_rt = ((pr_rt - tgt_rt).square() * gm_rt).sum(-1) / gm_rt.sum(-1).clamp_min(1.0)
            loss_rt = (sq_rt * w_ret[it]).sum() / w_ret[it].sum().clamp_min(1.0)
            exc_rt = F.relu((pr_rt - tgt_rt).abs() - 0.010)
            loss_h = 22.0 * (exc_rt.square() * gm_rt).sum() / gm_rt.sum().clamp_min(1.0)

            # 2) Live endogenous-tube rescue matching (kills endogenous state shortcut!)
            use_tb_rs = (torch.rand((bs_res, 1), device=device) < 0.55).float()
            dx_rs = torch.randn_like(norm_res[ir]) * (use_tb_rs * 0.65 * e_s[None, :] + 0.002)
            x_rs = norm_res[ir] + dx_rs
            with torch.no_grad():
                b_rs = best_actor.actor.base(x_rs)[:, 12:18]
                ref_clean = torch.where(isa_res[ir, None], app_fb_res[ir], app_best_res[ir])
                ref_pert  = torch.where(isa_res[ir, None], act_fb.actor.approach(x_rs)[:, 12:18], best_actor.actor.approach(x_rs)[:, 12:18])
                act_clean = (base_res[ir] + g_res[ir] * ref_clean).clamp(-1.0, 1.0)
                act_pert  = (b_rs + g_res[ir] * ref_pert).clamp(-1.0, 1.0)
                tgt_rs_pert = (tgt_res[ir] + (act_pert - act_clean)).clamp(-1.0, 1.0).detach()

            app_rs = F.linear(F.elu(F.linear(F.elu(F.linear(x_rs * s_v[None, :], W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
            pr_rs = (b_rs + g_res[ir] * app_rs).clamp(-1.0, 1.0)
            gm_rs = (g_res[ir] > 0.02).float()
            sq_rs = ((pr_rs - tgt_rs_pert).square() * gm_rs).sum(-1) / gm_rs.sum(-1).clamp_min(1.0)
            loss_rs = (sq_rs * w_res[ir]).sum() / w_res[ir].sum().clamp_min(1.0)

            loss_px = (((W0_m - anch[0]).square() * p_c[None, :]).mean()
                       + 0.25 * sum((p - a).square().mean() for p, a in zip(pars[1:], anch[1:])))
            loss = 1.55 * loss_rt + 1.15 * loss_rs + loss_h + 0.014 * loss_px
            assert loss.ndim == 0 and torch.isfinite(loss), f'Invalid loss: {loss}'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.5)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ep_ema, p in zip(ema_m, pars):
                    ep_ema.mul_(0.990).add_(p.data, alpha=0.010)

        with torch.no_grad():
            ew0, eb0, ew2, eb2, ew4, eb4 = ema_m
            pred_res_fin = (base_res + g_res * F.linear(F.elu(F.linear(F.elu(F.linear(norm_res * s_v[None, :], ew0, eb0)), ew2, eb2)), ew4, eb4)).clamp(-1.0, 1.0)
            res_rms_final = float((pred_res_fin - tgt_res)[m_init].square().mean().sqrt()) if m_init.any() else 0.0
            pred_ret_fin = (base_ret_clean + g_ret * F.linear(F.elu(F.linear(F.elu(F.linear(norm_ret * s_v[None, :], ew0, eb0)), ew2, eb2)), ew4, eb4)).clamp(-1.0, 1.0)
            m_ret = g_ret > 0.05
            ret_rms_final = float((pred_ret_fin - tgt_ret_clean_bs)[m_ret].square().mean().sqrt()) if m_ret.any() else 0.0

        def _pack_st(alpha_step: float):
            st_out = copy.deepcopy(base_actor_st)
            dt_w = st_out['actor.approach.0.weight'].dtype
            p_bl = [alpha_step * e + (1.0 - alpha_step) * a for e, a in zip(ema_m, anch)]
            st_out['actor.approach.0.weight'][24:] = (p_bl[0] * s_v[None, :]).cpu().to(dt_w)
            st_out['actor.approach.0.bias'][24:]   = p_bl[1].cpu().to(dt_w)
            st_out['actor.approach.2.weight'][12:, 24:] = p_bl[2].cpu().to(dt_w)
            st_out['actor.approach.2.bias'][12:]   = p_bl[3].cpu().to(dt_w)
            st_out['actor.approach.4.weight'][12:18, 12:] = p_bl[4].cpu().to(dt_w)
            st_out['actor.approach.4.bias'][12:18] = p_bl[5].cpu().to(dt_w)
            assert torch.equal(st_out['actor.approach.0.weight'][:24], base_actor_st['actor.approach.0.weight'][:24])
            assert torch.equal(st_out['actor.approach.0.bias'][:24], base_actor_st['actor.approach.0.bias'][:24])
            assert torch.equal(st_out['actor.approach.2.weight'][:12], base_actor_st['actor.approach.2.weight'][:12])
            assert torch.equal(st_out['actor.approach.2.bias'][:12], base_actor_st['actor.approach.2.bias'][:12])
            assert torch.equal(st_out['actor.approach.4.weight'][:12], base_actor_st['actor.approach.4.weight'][:12])
            assert torch.equal(st_out['actor.approach.4.bias'][:12], base_actor_st['actor.approach.4.bias'][:12])
            assert float(st_out['actor.approach.2.weight'][12:, :24].abs().max()) == 0.0
            assert float(st_out['actor.approach.4.weight'][12:, :12].abs().max()) == 0.0
            return st_out

        return _pack_st(1.00), _pack_st(0.65), dict(
            res_rms_init=res_rms_init, res_rms_final=res_rms_final, ret_rms_final=ret_rms_final,
            n_ret_frames=NR, n_res_frames=NT,
        )


if __name__ == '__main__':
    main()
