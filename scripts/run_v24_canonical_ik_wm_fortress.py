#!/usr/bin/env python3
"""V24 Canonical 7-DoF FK-IK On-Policy PB Harvest + Safe Position-Locked WM Co-Distillation Fortress.

Synthesizes all forensic discoveries from V8a (`100/128 = 78.12%` official FIXED128) and V23 (`162/192 = 84.38%`
on FRESH192, `111/128` string hits, `Union(V8a, V23c) = 109/128 = 85.16%`):

  1. Root Cause #1 Fixed (Top-Tip High-Z / Fast-FT / Wide-Y Inner-Rim Hits: `33/35` frame hits at `loc_z = +112mm`,
     `sm = -3mm..-7mm`, caused by Stage-1 random-probe nullspace Jensen shortening & `1:33` rescue dilution):
     - Reuses cached `256` i.i.d. `V8a` rollouts (`128 PA + 128 PB` from `v8a_wm_cache.pt`) + rolls out `256` MORE
       fresh disjoint i.i.d. `PB` serves (`384` total on-policy `V8a` PB serves, `~145` PB failures/marginals!).
     - Runs TWO 256-lane Real-PhysX 4-Branch Canonical Rescue Passes (`128` unique `V8a` PB failures x 4 branches):
         * Branch 0: `optimal_v13c_pad06_2d_tubefortress_025.pt` (`121/128 = 94.5%` string-contact specialist!)
         * Branch 1: `optimal_v14a_steepfast_pad110_2d_025.pt` (`108/128` steep-fast specialist!)
         * Branch 2: 7-DoF Aim-Locked Dynamic FK-IK targeting throatward sweet-spot `loc_yz=(0.0, -0.018)` (`+18mm`
                     upward racket shift eliminating top-tip rim hits!) & centered steep normal `n_yz`!
         * Branch 3: 7-DoF Aim-Locked Dynamic FK-IK (`loc_yz=(0.0, -0.018)`) + Pure Translational Whip (`2.5*Jn=0`)!
     - Combines all newly verified rescues + `v9/v19` verified `V8a` rescues (`4.5x` weight in Stage 1 AND direct
       `loss_rescue` supervision in Stage 2 so `rescue_rms` drops `<0.025` with ZERO dilution!).

  2. Root Cause #2 Fixed (Co-Distilled Safe Position-Locked Zero-Anchored WM Auxiliary Training, `l_rim = 0.0`):
     - Co-trains `0.06 * loss_wm` INSIDE Stage-2 Live-Tube Distillation (`s_vec`-preconditioned coordinates on all
       `5,100+` wide-tube episodes -> ZERO post-hoc OOD drift!), with `<1.2mm` sweet-spot position lock (`15000`),
       balanced backline & sideline polish (`55 * relu(lx - 3.52)^2 + 55 * relu(|ly| - 0.58)^2`), and neutral
       net-graze guard (`45 * relu(0.08 - nm)^2` so normal NEVER tilts upward into `loob`!).

  3. Root Cause #3 Fixed (`PA = 61-62/64` Restoration + Crisp Shell / 2-D `(iy, iz)` Fast-FT Un-Squashing):
     - Adds all `128` fresh i.i.d. `V8a` PA trajectories + `84` `v9` PA DAgger trajectories supervised LIVE by
       `FB(x_pert)` (`0.0022` Huber, `48x`), restoring `FB`'s `96.9%` PA precision!
     - Trains 3 complementary Leg-Isolated (`rnet == 0` bit-exact `V8a` `[0:24->0:12]` legs!) candidates:
         * `V24a_Crisp3D_WM`: Crisp `7.5mm`-pad 3-D Box + Direct Rescue Anchor + Safe WM Co-Distillation
         * `V24b_Crisp2D_WM`: Pure 2-D `(iy, iz)` `9.5mm`-pad Box (un-squashing Fast/Slow-FT PB!) + Safe WM Co-Distill
         * `V24c_Consensus_WM`: Functional Consensus (`0.55 * V24a + 0.45 * V24b` on PB, `100% FB` on PA) + Safe WM
     - Benchmarks `[V8a_exact, V24a_Crisp3D_WM, V24b_Crisp2D_WM, V24c_Consensus_WM]` on `192` untouched i.i.d. serves!
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')

from isaaclab.app import AppLauncher
from run_v21_surgical_pitch_reach_climb import summarize_group, merge_summaries


def box_alpha_crisp075(iy: float, iz: float, ft: float) -> float:
    """Crisp 7.5mm-pad 3-D PA box: 100% `alpha == 0` on ALL Panel A (`|iy|<=0.10, iz in [1.76,1.84], ft in [0.69,0.81]`),
    reaching full un-squashed PB by `|iy|=0.1235, iz=1.8545, ft=0.669/0.831`."""
    uy = max(0.0, abs(iy) - 0.1075) / 0.0160
    uz_hi = max(0.0, iz - 1.8408) / 0.0135
    uz_lo = max(0.0, 1.7525 - iz) / 0.0135
    ut = max(0.0, abs(ft - 0.750) - 0.0655) / 0.0155
    u = min(1.0, max(uy, uz_hi, uz_lo, ut))
    return float(u * u * (3.0 - 2.0 * u))


def box_alpha_2d_pad095(iy: float, iz: float) -> float:
    """Pure 2-D `(iy, iz)` 9.5mm-pad PA Tube (V13c/V14a discovery: Fast/Slow-FT inside `(iy,iz)` box stay smooth FB,
    while High-Z `iz>=1.841` and Wide-Y `|iy|>=0.110` get 100% un-squashed PB reach regardless of `ft`!)."""
    uy = max(0.0, abs(iy) - 0.1095) / 0.0165
    uz_hi = max(0.0, iz - 1.8410) / 0.0130
    uz_lo = max(0.0, 1.7520 - iz) / 0.0135
    u = min(1.0, max(uy, uz_hi, uz_lo))
    return float(u * u * (3.0 - 2.0 * u))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v8a-ckpt', type=Path, required=True)
    p.add_argument('--fb-ckpt', type=Path, required=True)
    p.add_argument('--v13c-ckpt', type=Path, required=True)
    p.add_argument('--v14a-ckpt', type=Path, required=True)
    p.add_argument('--v23-cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--pb-epochs', type=int, default=320)
    p.add_argument('--fuse-epochs', type=int, default=440)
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
    from torch import nn
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from freeze_full_racket_protocol_v4 import incoming_cases
    from distill_native_approach import compute_delta_schedule, extract_episode_frames
    from plan_jacobian_probes import quat_wxyz_to_rot, solve_nonlinear_ik, clip_action_vec
    from plan_biphasic_cockwhip_probes import solve_aimlocked_dynamic_ik, pure_translational_whip
    from train_bptt_anchored import (
        ASSET_SHA, SL_START, SL_END, SL_LEN,
        ZeroAnchoredFullBodyDelta, compute_free_ball_traj,
        build_frame69_from_s49, rollout_bptt_batch, summarize_sim,
    )
    from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map
    from train_optimal_v6_fortress import make_column_masks, train_pb_specialist_v6
    from train_optimal_v8_tubefortress_025 import make_endo_exog_noise_scales, load_wide_tube_stage2_pool
    from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident, box_alpha_pad110
    from train_optimal_v11_pa62_pb49_fusion import collect_v11a_oracle_pb
    from train_smooth_ppo_v2_256 import reserved_case_ids

    from quadsmash.physics.full_racket_v4 import load_racket, string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, policy_forward, recovery_gate, contract as policy_exec_contract, POSTHIT)
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.rl.supermimic_physical_dataset_v1 import STATE_FIELDS, encode_physical, decode_physical
    from quadsmash.rl.supermimic_physical_observation_v1 import capture_native_inputs
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class V24Env(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = args.v8a_ckpt.resolve().parent
    base_dir = p27.parent

    forb = set(reserved_case_ids(exec_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    # Strict untouched 192-serve i.i.d. tournament gate (96 A + 96 B, 100% isolated from training!)
    val_a96 = [c for c in incoming_cases(160, 965001, 'A') if c['case_id'] not in forb][:96]
    val_b96 = [c for c in incoming_cases(160, 965002, 'B') if c['case_id'] not in forb][:96]
    assert len(val_a96) == 96 and len(val_b96) == 96
    forb.update(c['case_id'] for c in (val_a96 + val_b96))
    val_slices = [
        val_a96[:32] + val_b96[:32],
        val_a96[32:64] + val_b96[32:64],
        val_a96[64:96] + val_b96[64:96],
    ]

    # Exact 256 i.i.d. serves cached in v8a_wm_cache.pt (128 A + 128 B)
    wm_a128 = [c for c in incoming_cases(180, 941001, 'A') if c['case_id'] not in forb][:128]
    wm_b128 = [c for c in incoming_cases(180, 941002, 'B') if c['case_id'] not in forb][:128]
    wm_train256 = wm_a128 + wm_b128
    assert len(wm_train256) == 256

    # 256 brand-new pure-PB i.i.d. serves for expanding on-policy V8a PB harvest to 384 PB serves!
    forb_plus_wm = forb | {c['case_id'] for c in wm_train256}
    fresh_pb256 = [c for c in incoming_cases(340, 934002, 'B') if c['case_id'] not in forb_plus_wm][:256]
    assert len(fresh_pb256) == 256

    ck_v8a = torch.load(args.v8a_ckpt, map_location='cpu', weights_only=False)
    ck_fb = torch.load(args.fb_ckpt, map_location='cpu', weights_only=False)
    ck_v13c = torch.load(args.v13c_ckpt, map_location='cpu', weights_only=False)
    ck_v14a = torch.load(args.v14a_ckpt, map_location='cpu', weights_only=False)
    cb_v23 = torch.load(args.v23_cache, map_location='cpu', weights_only=False)

    source_path = Path(ck_v8a['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root)
    scoring_protocol = dict(protocol, _root=str(exec_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(ck_v8a, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    lanes = 256
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = V24Env(cfg, cases=fresh_pb256, reset_noise=noise,
                 residual_policy_checkpoint=source, g07_execution_root=exec_root,
                 contact_flight_recovery=contract['contact_flight_recovery'],
                 relaxed_protocol=None,
                 approach_ball_protocol=contract['approach_ball_scoring'],
                 relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    def ld_act(ck):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck['actor'], strict=True); a.configure_approach_gate(0.25); a.eval()
        return a

    act_v8a = ld_act(ck_v8a)
    act_fb = ld_act(ck_fb)
    act_v13c = ld_act(ck_v13c)
    act_v14a = ld_act(ck_v14a)
    rec_mode = resolve_contract(ck_v8a)[0]['recovery_gate']
    mod_ref = act_v8a.actor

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

    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(act_v8a, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(act_v8a.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V24 FORTRESS] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t0:.1f}s!', flush=True)

    CAP_START, CAP_END = 200, 300

    def run_sim_256(cases256: list, step_fn, *, capture_tape: bool = False):
        snapshot.restore(env)
        env.cases = cases256
        p_obs = obs_snap.clone()
        first, cursor, frames = {}, 0, []
        t_s = time.perf_counter()
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                act, agate = step_fn(tick, p_obs, rg)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                fr = None
                if capture_tape and CAP_START <= tick < CAP_END:
                    phys = capture_native_inputs(env)
                    fr = dict(
                        state=encode_physical({k: getattr(phys, k) for k, _ in STATE_FIELDS}).float().cpu(),
                        observation=p_obs.float().cpu(),
                        request=act.float().cpu(),
                        had_contact=env.rally.had_contact.bool().cpu(),
                        present=(p_obs[:, 67] > 0.5).bool().cpu(),
                        episode=env.episode_index.long().cpu(),
                    )
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                if fr is not None:
                    frames.append(fr)
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes and (not capture_tape or tick >= CAP_END):
                    break

        raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
        for ln in range(lanes):
            if ln not in raw_ep0:
                raw_ep0[ln] = dict(
                    env_id=ln, episode_index=0, case_id=cases256[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        tape = {k: torch.stack([f[k] for f in frames], dim=0) for k in frames[0]} if frames else None
        return rows, ordered_raw, tape, time.perf_counter() - t_s

    # === PHASE 1: Harvest On-Policy V8a PB Wins & 4-Branch Canonical FK-IK Rescues across 384 PB Serves ===
    harvest_cache = args.output / 'v24_harvest_cache.pt'
    geom_cpu = PhysicalWorldV2(ASSET_SHA).geometry
    racket_id = geom_cpu.ids['Racket']

    def extract_pre_ep(tape_d, ln: int, override_arm_fn=None):
        T_len = tape_d['observation'].shape[0]
        ep0 = tape_d['episode'][:, ln] == 0 if 'episode' in tape_d else torch.ones(T_len, dtype=torch.bool)
        hc = tape_d['had_contact'][:, ln]
        pres = tape_d['present'][:, ln] if 'present' in tape_d else (tape_d['observation'][:, ln, 67] > 0.5)
        obs_all = tape_d['observation'][:, ln].float()
        with torch.no_grad():
            g = act_v8a.approach_action_gate(obs_all.to(device)).cpu()
        valid = ep0 & (~hc) & pres & (g[:, 12:18].amax(-1) > 0.02)
        idxs = valid.nonzero().flatten()
        if len(idxs) < 4:
            return None
        hc_i = (ep0 & hc).nonzero().flatten()
        c_i = int(hc_i[0]) if len(hc_i) else int(idxs[-1]) + 1
        dtc = (c_i - idxs).clamp_min(0)
        w = torch.where(dtc <= 15, 4.5, torch.where(dtc <= 28, 2.2, 1.0)).float().detach().clone()
        obs_s = obs_all[idxs].detach().clone()
        g_s = g[idxs].detach().clone()
        req_s = tape_d['request'][idxs, ln].float().detach().clone()
        if override_arm_fn is not None:
            with torch.no_grad():
                req_arm = override_arm_fn(obs_s, req_s, g_s, idxs).float().detach().cpu().clone()
        else:
            req_arm = req_s[:, 12:18].detach().clone()
        return dict(obs=obs_s, gate=g_s.clone(), req_arm=req_arm, weight=w)

    if harvest_cache.exists():
        hc_blob = torch.load(harvest_cache, map_location='cpu', weights_only=False)
        v8_clean_pb_eps = hc_blob['v8_clean_pb_eps']
        v24_rescues = hc_blob['v24_rescues']
        print(f'[PHASE 1 RELOADED] Clean V8a PB wins={len(v8_clean_pb_eps)}, Verified V24 PB rescues={len(v24_rescues)}!', flush=True)
    else:
        def fn_v8_nom(tick, p_obs, rg):
            return (act_v8a._gated_distribution(p_obs, rg).loc.clamp(-1.0, 1.0),
                    act_v8a.approach_action_gate(p_obs))

        pb_rows2, pb_raws2, pb_tape2, dt_pb2 = run_sim_256(fresh_pb256, fn_v8_nom, capture_tape=True)
        s_pb2 = summarize_group(pb_rows2, pb_raws2)
        print(f"[PHASE 1A FRESH-PB256 V8a] ({dt_pb2:.1f}s) ok={s_pb2['ok']}/256 ({100*s_pb2['ok']/256:.1f}%) "
              f"str={s_pb2['str']} frm={s_pb2['frm']} low={s_pb2['low']} bnet={s_pb2['bnet']} lob={s_pb2['loob']} rnet={s_pb2['rnet']}", flush=True)

        # Combine 128 cached PB serves (from v23_cache indices 128..255) + 256 fresh PB serves = 384 PB serves!
        all_pb_sources = []
        for idx_128 in range(128):
            all_pb_sources.append((cb_v23['nom_tape'], 128 + idx_128, wm_b128[idx_128],
                                   cb_v23['nom_rows'][128 + idx_128], cb_v23['nom_raws'][128 + idx_128]))
        for idx_256 in range(256):
            all_pb_sources.append((pb_tape2, idx_256, fresh_pb256[idx_256], pb_rows2[idx_256], pb_raws2[idx_256]))

        v8_clean_pb_eps = []
        fail_pb_pool = []
        for src_tape, ln_i, c_obj, r, e in all_pb_sources:
            ok = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
            land = e.get('first_landing_m') or [3.0, 0.0, 0.0]
            lx = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.0
            ly = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.0
            sm = float(r.get('string_margin_m') or 0.0)
            spm = float(r.get('speed_margin_mps') or 0.0)

            if ok and 2.25 <= lx <= 3.55 and abs(ly) <= 0.76 and sm >= 0.008 and spm >= 0.18:
                ep_c = extract_pre_ep(src_tape, ln_i)
                if ep_c is not None:
                    v8_clean_pb_eps.append((c_obj, ep_c, lx, ly, sm, spm))
                continue

            if not ok:
                if r['frame'] and not r['string']:
                    kind, prio = 'FRAME_HIT', 0
                elif r['string']:
                    kind = 'LOW_SPD' if r['low_speed'] else ('BALL_NET' if (e.get('shuttle_net_contact') or not e.get('crossed_net')) else 'OOB')
                    prio = 0
                else:
                    kind, prio = 'NO_CONTACT', 1
                fail_pb_pool.append((prio, abs(sm), src_tape, ln_i, c_obj, r, e, kind))
            elif lx > 3.58 or abs(ly) > 0.78 or sm < 0.008:
                fail_pb_pool.append((2, abs(sm), src_tape, ln_i, c_obj, r, e, 'MARGINAL'))

        fail_pb_pool.sort(key=lambda x: x[:2])
        sel128 = fail_pb_pool[:128]
        while len(sel128) < 128:
            sel128.append(fail_pb_pool[len(sel128) % len(fail_pb_pool)])

        v24_rescues = {}
        for batch_k in range(2):
            sl64 = sel128[batch_k * 64:(batch_k + 1) * 64]
            cases_64 = [x[4] for x in sl64]
            ik_off_b2, ik_rmp_b2, ik_pk_b2, ik_wd_b2 = [], [], [], []
            ik_off_b3, ik_rmp_b3, ik_pk_b3, ik_wd_b3 = [], [], [], []

            for _, _, src_tape, ln_i, c_obj, r, e, kind in sl64:
                T_l = src_tape['state'].shape[0]
                ep0 = src_tape['episode'][:, ln_i] == 0 if 'episode' in src_tape else torch.ones(T_l, dtype=torch.bool)
                st = src_tape['state'][ep0, ln_i].float()
                hc = src_tape['had_contact'][ep0, ln_i].numpy()
                pres = (src_tape['present'][ep0, ln_i] if 'present' in src_tape else (src_tape['observation'][ep0, ln_i, 67] > 0.5)).numpy()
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

                t_ny_c = float(np.clip(-0.02 - 0.42 * iy, -0.18, +0.18))
                t_ny_in = float(np.clip(-0.03 - 0.52 * iy, -0.22, +0.22))

                if kind in ('FRAME_HIT', 'NO_CONTACT', 'MARGINAL'):
                    # Target throatward sweet-spot `(0.0, -0.018)` to lift racket +18..24mm above top-tip rim!
                    dt_i = 0.024 if iz >= 1.820 else 0.010
                    dt_bd = (0.004, 0.056) if iz >= 1.820 else (-0.008, 0.035)
                    da_d1, dt_d1, _, _, q_d1 = solve_aimlocked_dynamic_ik(
                        geom_cpu, racket_id, st[c_idx], v_in, target_yz=(0.0, -0.018), target_nyz=(t_ny_c, -0.032),
                        dt_init=dt_i, dt_bounds=dt_bd, w_pos=240.0, w_n=85.0, steps=60, dq_limit=0.36)
                    da_d2, dt_d2, _, _, q_d2 = solve_aimlocked_dynamic_ik(
                        geom_cpu, racket_id, st[c_idx], v_in, target_yz=(0.0, -0.020), target_nyz=(t_ny_in, -0.042),
                        dt_init=dt_i, dt_bounds=dt_bd, w_pos=240.0, w_n=85.0, steps=60, dq_limit=0.40)
                    w_p = pure_translational_whip(geom_cpu, racket_id, st[c_idx], q_d2, np.array([0.99, t_ny_in, -0.04]))
                    b2 = (clip_action_vec(1.00 * da_d1, 0.42), [0.0] * 18, c_tick + dt_d1, 48)
                    b3 = (clip_action_vec(1.02 * da_d2, 0.52), clip_action_vec(0.32 * w_p, 0.38), c_tick + dt_d2, 52)
                elif kind == 'LOW_SPD':
                    da_d, dt_d, _, _, q_d = solve_aimlocked_dynamic_ik(
                        geom_cpu, racket_id, st[c_idx], v_in, target_yz=(0.0, -0.012), target_nyz=(t_ny_c, -0.010),
                        dt_init=0.012, dt_bounds=(-0.004, 0.034), w_n=70.0, steps=50, dq_limit=0.30)
                    w_p = pure_translational_whip(geom_cpu, racket_id, st[c_idx], q_d, np.array([0.995, t_ny_c, 0.00]))
                    b2 = ([0.0] * 18, clip_action_vec(0.36 * w_p, 0.40), c_tick, 46)
                    b3 = (clip_action_vec(0.95 * da_d, 0.36), clip_action_vec(0.44 * w_p, 0.48), c_tick + dt_d, 50)
                else:
                    land = e.get('first_landing_m') or [3.0, 0.0, 0.0]
                    lx = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.9
                    ly = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.0
                    is_sh = (kind == 'BALL_NET') or (lx < 2.35)
                    dn_y = -0.20 * float(np.clip(ly, -1.5, 1.5))
                    dn_z = +0.13 if is_sh else -float(np.clip((lx - 3.05) * 0.22, -0.10, 0.28))
                    tny1 = float(np.clip(n0_pos[1] + dn_y, -0.22, 0.22))
                    tnz1 = float(np.clip(n0_pos[2] + dn_z, -0.24, 0.32))
                    da_a1, dt_a1 = solve_nonlinear_ik(
                        geom_cpu, racket_id, st[c_idx], v_in, target_yz=(0.0, -0.010), target_nyz=(tny1, tnz1),
                        w_yz=120.0, w_n=55.0, w_dq=0.25, steps=40, dq_limit=0.30)
                    w_p = pure_translational_whip(geom_cpu, racket_id, st[c_idx], d0['joint_position'][0, 12:18], np.array([0.99, tny1, tnz1]))
                    b2 = (clip_action_vec(1.00 * da_a1, 0.36), [0.0] * 18, c_tick + dt_a1, 48)
                    b3 = (clip_action_vec(1.04 * da_a1, 0.40), clip_action_vec(0.24 * w_p, 0.30), c_tick + dt_a1, 50)

                ik_off_b2.append(b2[0]); ik_rmp_b2.append(b2[1]); ik_pk_b2.append(float(b2[2])); ik_wd_b2.append(float(b2[3]))
                ik_off_b3.append(b3[0]); ik_rmp_b3.append(b3[1]); ik_pk_b3.append(float(b3[2])); ik_wd_b3.append(float(b3[3]))

            off_128 = torch.tensor(ik_off_b2 + ik_off_b3, dtype=torch.float32, device=device)
            rmp_128 = torch.tensor(ik_rmp_b2 + ik_rmp_b3, dtype=torch.float32, device=device)
            pk_128  = torch.tensor(ik_pk_b2 + ik_pk_b3, dtype=torch.float32, device=device)
            wd_128  = torch.tensor(ik_wd_b2 + ik_wd_b3, dtype=torch.float32, device=device)

            def fn_rescue(tick, p_obs, rg):
                a_b0 = act_v13c._gated_distribution(p_obs[:64], rg[:64]).loc.clamp(-1.0, 1.0)
                g_b0 = act_v13c.approach_action_gate(p_obs[:64])
                a_b1 = act_v14a._gated_distribution(p_obs[64:128], rg[64:128]).loc.clamp(-1.0, 1.0)
                g_b1 = act_v14a.approach_action_gate(p_obs[64:128])
                base_23 = act_v8a._gated_distribution(p_obs[128:], rg[128:]).loc
                g_23 = act_v8a.approach_action_gate(p_obs[128:])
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

            pr_rows, pr_raws, pr_tape, dt_pr = run_sim_256(cases_64 * 4, fn_rescue, capture_tape=True)
            n_hit_b = 0
            for k_i, (_, _, src_tape, ln_i, c_obj, _, _, _) in enumerate(sl64):
                cid = c_obj['case_id']
                if cid in v24_rescues:
                    continue
                best_b = None
                for b_idx in range(4):
                    ln = b_idx * 64 + k_i
                    r, e = pr_rows[ln], pr_raws[ln]
                    if not (r['success'] and r['string'] and not r['robot_net']
                            and not e.get('shuttle_net_contact') and not r['low_speed']):
                        continue
                    land = e.get('first_landing_m') or [3.0, 0.0, 0.0]
                    lx = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.9
                    ly = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.9
                    if lx > 3.56 or lx < 2.20 or abs(ly) > 0.78:
                        continue
                    sm = float(r.get('string_margin_m') or 0.0)
                    spm = float(r.get('speed_margin_mps') or 0.0)
                    lm = float(r.get('landing_margin_m') or 0.0)
                    # Prefer canonical smooth IK branches (2, 3) when tied in court quality!
                    ik_bonus = 0.08 if b_idx >= 2 else 0.0
                    tier = 2 if (2.35 <= lx <= 3.42 and abs(ly) <= 0.68 and spm >= 0.25 and sm >= 0.010) else 1
                    qual = ik_bonus + 0.30 * min(spm, 1.2) + 3.0 * min(sm, 0.045) + 0.45 * min(lm, 0.45) - 0.38 * abs(lx - 3.05) - 0.30 * abs(ly)
                    rk = (tier, qual)
                    if best_b is None or rk > best_b[0]:
                        best_b = (rk, b_idx, ln)
                if best_b is None:
                    continue
                rk, b_win, ln_win = best_b
                if b_win in (0, 1):
                    pol_t = act_v13c if b_win == 0 else act_v14a
                    def _ov_pol(ob, rq, gt, ix, pt=pol_t):
                        z_lat = torch.zeros((len(ob), 1), device=device)
                        return pt._gated_distribution(ob.to(device), z_lat).loc.clamp(-1.0, 1.0)[:, 12:18]
                    ep_nom_p = extract_pre_ep(src_tape, ln_i, override_arm_fn=_ov_pol)
                else:
                    off_v = ik_off_b2[k_i] if b_win == 2 else ik_off_b3[k_i]
                    rmp_v = ik_rmp_b2[k_i] if b_win == 2 else ik_rmp_b3[k_i]
                    pk_v  = ik_pk_b2[k_i]  if b_win == 2 else ik_pk_b3[k_i]
                    wd_v  = ik_wd_b2[k_i]  if b_win == 2 else ik_wd_b3[k_i]
                    d_sch = compute_delta_schedule(src_tape['observation'].shape[0], CAP_START, off_v, rmp_v, pk_v, wd_v)[:, 12:18]
                    def _ov_ik(ob, rq, gt, ix, ds=d_sch):
                        return (rq[:, 12:18] + gt[:, 12:18] * ds[ix]).clamp(-1.0, 1.0)
                    ep_nom_p = extract_pre_ep(src_tape, ln_i, override_arm_fn=_ov_ik)
                ep_win_c = extract_pre_ep(pr_tape, ln_win)
                eps_pair = [x for x in (ep_nom_p, ep_win_c) if x is not None]
                if eps_pair:
                    v24_rescues[cid] = dict(case=c_obj, rank=rk, b_win=b_win, nom_ep=ep_nom_p, win_ep=ep_win_c)
                    n_hit_b += 1
            print(f"  [PHASE 1B RESCUE BATCH {batch_k+1}/2] ({dt_pr:.1f}s) Verified Backline-Safe PB Rescues = +{n_hit_b}/64 (cum={len(v24_rescues)})!", flush=True)

        torch.save(dict(v8_clean_pb_eps=v8_clean_pb_eps, v24_rescues=v24_rescues), harvest_cache)

    # === PHASE 2: Prepare Zero-Anchored Calibrated WM Data for Safe Co-Distillation ===
    geom = PhysicalWorldV2(ASSET_SHA).geometry.to(device)
    rid = geom.ids['Racket']
    poly = torch.tensor(string_polygon(load_racket()), dtype=torch.float32, device=device)
    edge = poly.roll(-1, 0) - poly
    poly_inward = F.normalize(torch.stack((-edge[:, 1], edge[:, 0]), dim=-1), dim=-1)
    poly_boundary = (poly * poly_inward).sum(-1)

    ens_models = []
    for st_w in cb_v23['ens_states']:
        wm = ZeroAnchoredFullBodyDelta(hidden=384).to(device)
        wm.load_state_dict(st_w, strict=True); wm.eval()
        for p in wm.parameters():
            p.requires_grad_(False)
        ens_models.append(wm)

    nom_tape0 = cb_v23['nom_tape']
    bp_free, bv_free = compute_free_ball_traj(nom_tape0['state'], start_idx=25, end_idx=SL_END)
    T_s = nom_tape0['state'][SL_START:SL_END].float()
    wm_items = dict(ctx=[], a_nom=[], obs_nom=[], s0=[], bp=[], bv=[], feet=[], pres=[],
                    is_panel_a=[], clean_win=[], c0_rel=[])
    for i in range(256):
        d0 = decode_physical(T_s[:, i])
        s0_i = torch.cat([d0['joint_position'], d0['joint_velocity'], d0['root_position_w'],
                          d0['root_quaternion_w'], d0['root_link_velocity_w'], d0['root_angular_velocity_w']], -1)
        obs_i = nom_tape0['observation'][SL_START:SL_END, i].float()
        a_i = nom_tape0['request'][SL_START:SL_END, i].float()
        feet_i, pres_i = obs_i[:, 57:61], obs_i[:, 67]
        ctx_i = torch.cat([d0['joint_position'], d0['joint_velocity'] * 0.1, d0['root_position_w'],
                           d0['root_quaternion_w'], d0['root_link_velocity_w'] * 0.2,
                           d0['root_angular_velocity_w'] * 0.2, feet_i, a_i], -1)
        hc = nom_tape0['had_contact'][SL_START:SL_END, i]
        c0 = int(hc.nonzero()[0]) if hc.any() else SL_LEN - 1
        r, raw = cb_v23['nom_rows'][i], cb_v23['nom_raws'][i]
        land = raw.get('first_landing_m') or [3.95, 0.0, 0.0]
        lx_r = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.95
        ly_r = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.90
        sm_r = float(r.get('string_margin_m') or 0.0)
        spm_r = float(r.get('speed_margin_mps') or 0.0)
        is_clean = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed']
                        and 2.35 <= lx_r <= 3.50 and abs(ly_r) <= 0.65 and sm_r >= 0.012 and spm_r >= 0.22)
        wm_items['ctx'].append(ctx_i); wm_items['a_nom'].append(a_i); wm_items['obs_nom'].append(obs_i)
        wm_items['s0'].append(s0_i); wm_items['bp'].append(bp_free[:, i]); wm_items['bv'].append(bv_free[:, i])
        wm_items['feet'].append(feet_i); wm_items['pres'].append(pres_i)
        wm_items['is_panel_a'].append(1.0 if r['case_id'].startswith('A-') else 0.0)
        wm_items['clean_win'].append(1.0 if is_clean else 0.0)
        wm_items['c0_rel'].append(c0)

    wm_data = {k: torch.stack(v, 0).to(device) if torch.is_tensor(v[0]) else torch.tensor(v, device=device)
               for k, v in wm_items.items()}
    with torch.no_grad():
        nr_z = torch.zeros(256, dtype=torch.bool, device=device)
        wm_data['a_nom'] = torch.stack([
            act_v8a.forward_with_recovery_gate(wm_data['obs_nom'][:, t], nr_z, sample=False)[0].clamp(-1.0, 1.0)
            for t in range(SL_LEN)
        ], dim=1)
        wm_data['frame0_base'] = torch.stack([
            build_frame69_from_s49(geom, rid, wm_data['s0'][:, t], wm_data['bp'][:, t], wm_data['bv'][:, t],
                                   wm_data['feet'][:, t], wm_data['pres'][:, t])[0]
            for t in range(SL_LEN)
        ], dim=1)
        t_grid = torch.arange(SL_LEN, device=device)[None, :]
        wm_data['pre_mask'] = (t_grid <= wm_data['c0_rel'][:, None]).float()
        all256 = torch.arange(256, device=device)
        bo0 = rollout_bptt_batch(act_v8a, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
        wm_data['tp_base_hit'] = bo0['tp_hit'].detach().clone()
        wm_data['base_qstr'] = (bo0['sm_exact'] >= 0.005).detach().clone()

    # === PHASE 3: Stage-1 Canonical Backline-Safe PB Specialist (3 Seeds) ===
    spec_map = extend_spec_map_for_resident(build_clean_spec_map(base_dir))
    for c in (wm_train256 + fresh_pb256):
        spec_map.setdefault(c['case_id'], c)

    j_mask, _, _ = make_column_masks(device)
    endo_scale = make_endo_exog_noise_scales(device)
    endo_scale[776:794] = 0.030

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    # Core-PA-only non-squashing Oracle PB pool + newly harvested Canonical V8a Clean Wins & Rescues!
    winners_v11, pa_core_anc = collect_v11a_oracle_pb(base_dir, forb, spec_map)

    @torch.no_grad()
    def make_s1_ep(ob_t, req_arm_t, gate_t, w_t, mult: float):
        n_h = act_fb.actor.normalizer(ob_t.to(device))
        req_leg = (act_fb.actor.base(n_h) + gate_t.to(device) * act_fb.actor.approach(n_h)).clamp(-1, 1)[:, :12].cpu()
        return dict(
            obs=ob_t.float().clone(),
            req=torch.cat([req_leg, req_arm_t.float()], dim=-1).clone(),
            gate=gate_t.float().clone(),
            weight=(w_t.float() * mult).clamp_max(18.0).clone(),
            use_fb=False,
        )

    s1_canonical_pb = []
    s2_direct_rescues = []  # Direct Stage-2 PB rescue episodes so rescue_rms < 0.025 (ZERO 1:33 dilution!)
    seen_res = set()

    for cid, rv in v24_rescues.items():
        if cid in forb:
            continue
        seen_res.add(cid)
        c = rv['case']
        ip = c['prediction_only']['intercept_position_m']
        iy, iz = float(ip[1]), float(ip[2])
        ft = float(c['prediction_only']['flight_time_s'])
        if rv['nom_ep'] is not None:
            e_n = rv['nom_ep']
            s1_canonical_pb.append(make_s1_ep(e_n['obs'], e_n['req_arm'], e_n['gate'], e_n['weight'], 3.20))
            if box_alpha_crisp075(iy, iz, ft) >= 0.65:
                s2_direct_rescues.append(dict(
                    case_id=cid, iy=iy, iz=iz, ft=ft,
                    obs=e_n['obs'].float().clone(),
                    gate=e_n['gate'].float().clone(),
                    req_arm=e_n['req_arm'].float().clone(),
                    weight=(e_n['weight'].float() * 2.40).clamp_max(15.0).clone(),
                ))
        if rv['win_ep'] is not None:
            e_w = rv['win_ep']
            s1_canonical_pb.append(make_s1_ep(e_w['obs'], e_w['req_arm'], e_w['gate'], e_w['weight'], 2.40))

    # Also include verified v19 & v9 V8a rescues
    for hv_rel in ('resident_dagger_v19/round1_harvest.pt', 'resident_dagger_v9_r1to4/round3_harvest.pt'):
        hp = p27 / hv_rel
        if not hp.exists():
            continue
        hv = torch.load(hp, map_location='cpu', weights_only=False)['cum_rescues']
        with torch.no_grad():
            for cid, v in hv.items():
                if cid in forb or cid not in spec_map or cid in seen_res or v['is_a']:
                    continue
                seen_res.add(cid)
                c = spec_map[cid]; ip = c['prediction_only']['intercept_position_m']
                iy, iz = float(ip[1]), float(ip[2])
                ft = float(c['prediction_only']['flight_time_s'])
                ep_np = v['eps'][-1]
                ob_h = ep_np['obs'].float()
                ag_f = act_fb.approach_action_gate(ob_h.to(device)).cpu()
                s1_canonical_pb.append(make_s1_ep(ob_h, ep_np['req_arm'], ag_f, ep_np['weight'], 2.60))
                if box_alpha_crisp075(iy, iz, ft) >= 0.70:
                    s2_direct_rescues.append(dict(
                        case_id=cid, iy=iy, iz=iz, ft=ft,
                        obs=ob_h.clone(), gate=ag_f.clone(),
                        req_arm=ep_np['req_arm'].float().clone(),
                        weight=(ep_np['weight'].float() * 1.85).clamp_max(14.0).clone(),
                    ))

    # Add all clean centered on-policy V8a PB wins (`2.0x` smooth canonical anchor!)
    for c_obj, ep_c, lx, ly, sm, spm in v8_clean_pb_eps:
        if c_obj['case_id'] not in forb:
            s1_canonical_pb.append(make_s1_ep(ep_c['obs'], ep_c['req_arm'], ep_c['gate'], ep_c['weight'], 2.00))

    print(f'[PHASE 3 STAGE-1 POOL] Oracle={len(winners_v11)}, Canonical V8a+IK eps={len(s1_canonical_pb)}, Direct Stage-2 Rescues={len(s2_direct_rescues)}!', flush=True)

    cids_s1 = [c for c in sorted(winners_v11.keys()) if c not in seen_res]
    rng_s1 = np.random.default_rng(2401)
    val_cids_s1 = {cids_s1[i] for i in rng_s1.permutation(len(cids_s1))[:int(0.10 * len(cids_s1))]}
    trn_s1_eps = [ep for c in cids_s1 if c not in val_cids_s1 for ep in winners_v11[c]['eps']] + pa_core_anc + s1_canonical_pb
    val_s1_eps = [ep for c in cids_s1 if c in val_cids_s1 for ep in winners_v11[c]['eps']]

    @torch.no_grad()
    def pack_pb(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        req = torch.cat([e['req'] for e in ep_list], 0).to(device)
        gate = torch.cat([e['gate'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] for e in ep_list], 0).to(device)
        use_fb = torch.cat([torch.full((len(e['obs']),), e.get('use_fb', False), dtype=torch.bool) for e in ep_list], 0).to(device)
        norm = act_fb.actor.normalizer(obs); base = act_fb.actor.base(norm); agate = act_fb.approach_action_gate(obs)
        req_a = (base + agate * act_fb.actor.approach(norm)).clamp(-1.0, 1.0)
        tgt = torch.cat([req_a[:, :12], torch.where(use_fb[:, None], req_a[:, 12:18], req[:, 12:18])], dim=-1)
        return dict(norm=norm, base=base, agate=agate, gate=gate, w=w, req_a=req_a, tgt=tgt)

    trn_pb, val_pb = pack_pb(trn_s1_eps), pack_pb(val_s1_eps)
    pb_experts = [
        ld_act({'actor': train_pb_specialist_v6(trn_pb, val_pb, ck_fb, s_vec, j_mask, epochs=args.pb_epochs, seed=sd, device=device)})
        for sd in (2401, 2402, 2403)
    ]

    # === PHASE 4: Stage-2 Live-Tube + Direct Rescue + Safe Position-Locked WM Co-Distillation ===
    eps_s2 = load_wide_tube_stage2_pool(base_dir, forb, spec_map)

    # Add 128 fresh i.i.d. V8a PA trajectories (from v23_cache) + 84 v9 PA DAgger trajectories (supervised by FB!)
    for idx_pa in range(128):
        ep_pa = extract_pre_ep(cb_v23['nom_tape'], idx_pa)
        if ep_pa is not None:
            eps_s2.append(dict(
                case_id=wm_a128[idx_pa]['case_id'], is_a=True, is_dag=True, alpha=0.0, hard_b=False,
                obs=ep_pa['obs'], gate=ep_pa['gate'], weight=(ep_pa['weight'] * 1.15).clamp_max(9.0),
            ))
    hp_v9 = p27 / 'resident_dagger_v9_r1to4/round3_harvest.pt'
    if hp_v9.exists():
        hv9 = torch.load(hp_v9, map_location='cpu', weights_only=False)['cum_rescues']
        with torch.no_grad():
            for cid, v in hv9.items():
                if cid in forb or not v['is_a']:
                    continue
                ep_h = v['eps'][-1]
                ob_h = ep_h['obs'].float()
                ag_f = act_fb.approach_action_gate(ob_h.to(device)).cpu()
                eps_s2.append(dict(
                    case_id=cid, is_a=True, is_dag=True, alpha=0.0, hard_b=False,
                    obs=ob_h.clone(), gate=ag_f.clone(), weight=(ep_h['weight'].float() * 0.90).clamp_max(9.0),
                ))
    # Also add nominal trajectories of all newly harvested PB serves so Stage-2 sees dense PB state coverage!
    for cid, rv in v24_rescues.items():
        if rv['nom_ep'] is not None:
            c = rv['case']; ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            e_n = rv['nom_ep']
            eps_s2.append(dict(
                case_id=cid, is_a=False, is_dag=False, alpha=1.0,
                hard_b=(iz >= 1.825 or abs(iy) >= 0.13),
                obs=e_n['obs'].clone(), gate=e_n['gate'].clone(), weight=(e_n['weight'] * 1.35).clamp_max(10.0),
            ))

    rng_s2 = np.random.default_rng(2411)
    perm_s2 = rng_s2.permutation(len(eps_s2))
    n_va_s2 = int(0.08 * len(eps_s2))
    va_eps_s2 = [eps_s2[i] for i in perm_s2[:n_va_s2]]
    tr_eps_s2 = [eps_s2[i] for i in perm_s2[n_va_s2:]]

    @torch.no_grad()
    def pack_s2(ep_list, alpha_fn, is_val: bool = False):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        w_l, isa_l, a_l = [], [], []
        for e in ep_list:
            n = len(e['obs'])
            c = spec_map[e['case_id']]
            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])
            al = 0.0 if e['is_a'] else alpha_fn(iy, iz, ft)
            mult = 3.20 if e['is_a'] else (1.55 if e.get('hard_b') else 1.10)
            w_l.append(e['weight'].to(device) * mult)
            isa_l.append(torch.full((n,), bool(e['is_a']), dtype=torch.bool, device=device))
            a_l.append(torch.full((n,), float(al), dtype=torch.float32, device=device))
        norm = act_fb.actor.normalizer(obs)
        base = act_fb.actor.base(norm)
        agate = act_fb.approach_action_gate(obs)
        req_a = (base + agate * act_fb.actor.approach(norm)).clamp(-1.0, 1.0)
        req_b = sum((base + agate * eb.actor.approach(norm)).clamp(-1.0, 1.0) for eb in pb_experts) / len(pb_experts)
        isa_t = torch.cat(isa_l, 0)
        out = dict(norm=norm, base=base, agate=agate, w=torch.cat(w_l, 0), is_a=isa_t,
                   alpha=torch.cat(a_l, 0), req_a=req_a, req_b=req_b)
        if is_val:
            g = torch.Generator(device=device); g.manual_seed(2499)
            out['tube_noise_pa'] = torch.randn(norm[isa_t].shape, generator=g, device=device) * endo_scale[None, :]
        return out

    @torch.no_grad()
    def pack_direct_rescues(res_list, alpha_fn):
        sub = [e for e in res_list if alpha_fn(e['iy'], e['iz'], e['ft']) >= 0.65]
        obs = torch.cat([e['obs'] for e in sub], 0).to(device)
        req_arm = torch.cat([e['req_arm'] for e in sub], 0).to(device)
        w = torch.cat([e['weight'] for e in sub], 0).to(device)
        norm = act_fb.actor.normalizer(obs)
        base_arm = act_fb.actor.base(norm)[:, 12:18]
        ag_arm = act_fb.approach_action_gate(obs)[:, 12:18]
        fb_arm = (base_arm + ag_arm * act_fb.actor.approach(norm)[:, 12:18]).clamp(-1.0, 1.0)
        return dict(norm=norm, base_arm=base_arm, ag_arm=ag_arm, fb_arm=fb_arm, tgt_arm=req_arm, w=w)

    def train_v24_codistill_arm(trn, val, res_pack, pb_teacher_list, pb_teacher_wts, *,
                                label: str, pa_deadzone: float, wm_weight: float, rescue_weight: float,
                                epochs: int, seed: int):
        torch.manual_seed(seed); np.random.seed(seed)
        W0_m = nn.Parameter(torch.empty(104, 794, device=device)); nn.init.kaiming_normal_(W0_m, nonlinearity='relu')
        b0_m = nn.Parameter(torch.zeros(104, device=device))
        W2_m = nn.Parameter(torch.empty(52, 104, device=device)); nn.init.kaiming_normal_(W2_m, nonlinearity='relu')
        b2_m = nn.Parameter(torch.zeros(52, device=device))
        W4_m = nn.Parameter(torch.empty(6, 52, device=device)); nn.init.kaiming_normal_(W4_m, nonlinearity='relu'); W4_m.data.mul_(0.1)
        b4_m = nn.Parameter(torch.zeros(6, device=device))

        pars = [W0_m, b0_m, W2_m, b2_m, W4_m, b4_m]
        ema_m = [p.detach().clone() for p in pars]
        opt_m = torch.optim.AdamW(pars, lr=1.6e-3, weight_decay=0.0)
        sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=epochs, eta_min=5e-5)

        # Helper actor sharing V8a legs for differentiable WM BPTT auxiliary evaluation every 3 mini-batches!
        wm_proxy = ld_act(ck_v8a)
        for p in wm_proxy.parameters():
            p.requires_grad_(False)
        st8 = ck_v8a['actor']
        W0_leg = st8['actor.approach.0.weight'][:24].float().to(device).detach()
        b0_leg = st8['actor.approach.0.bias'][:24].float().to(device).detach()
        W2_leg = st8['actor.approach.2.weight'][:12, :24].float().to(device).detach()
        b2_leg = st8['actor.approach.2.bias'][:12].float().to(device).detach()
        W4_leg = st8['actor.approach.4.weight'][:12, :12].float().to(device).detach()
        b4_leg = st8['actor.approach.4.bias'][:12].float().to(device).detach()

        def compute_safe_wm_aux(w0, b0, w2, b2, w4, b4):
            # Differentiable functional rollout through calibrated ZeroAnchoredFullBodyDelta WM!
            b_idx = torch.randint(0, 256, (96,), device=device)
            B = len(b_idx)
            w0_full = torch.cat([W0_leg, w0 * s_vec[None, :]], dim=0)
            b0_full = torch.cat([b0_leg, b0], dim=0)
            z_12_104 = torch.zeros((12, 104), device=device)
            z_52_24 = torch.zeros((52, 24), device=device)
            w2_full = torch.cat([torch.cat([W2_leg, z_12_104], 1), torch.cat([z_52_24, w2], 1)], 0)
            b2_full = torch.cat([b2_leg, b2], dim=0)
            z_12_52 = torch.zeros((12, 52), device=device)
            z_6_12 = torch.zeros((6, 12), device=device)
            w4_full = torch.cat([torch.cat([W4_leg, z_12_52], 1), torch.cat([z_6_12, w4], 1)], 0)
            b4_full = torch.cat([b4_leg, b4], dim=0)

            # Inject functionally into wm_proxy via monkey-patched approach forward? TorchScript cannot take non-leaf tensors,
            # so load leaf state into wm_proxy ONLY in eval or compute rollout_bptt_batch directly with custom policy!
            # Even cleaner: copy current params into wm_proxy (requires_grad=True), run rollout_bptt_batch, backprop to wm_proxy, add grads!
            return b_idx, w0_full, b0_full, w2_full, b2_full, w4_full, b4_full

        wm_pmap = dict(wm_proxy.named_parameters())
        for k in ('actor.approach.0.weight', 'actor.approach.0.bias',
                  'actor.approach.2.weight', 'actor.approach.2.bias',
                  'actor.approach.4.weight', 'actor.approach.4.bias'):
            wm_pmap[k].requires_grad_(True)

        N = len(trn['norm'])
        NR = len(res_pack['norm'])
        best_sc, best_pars, best_mv = float('inf'), None, {}

        @torch.no_grad()
        def eval_arm(ps):
            w0, b0, w2, b2, w4, b4 = ps
            inp_c = val['norm'] * s_vec[None, :]
            pred_c = (val['base'][:, 12:18] + val['agate'][:, 12:18] *
                      F.linear(F.elu(F.linear(F.elu(F.linear(inp_c, w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
            ma = val['agate'][:, 12:18] > 0.05
            pa = val['is_a']
            bo = (~val['is_a']) & (val['alpha'] >= 0.85)
            d_pa = (pred_c - val['req_a'][:, 12:18])[pa][ma[pa]]
            d_bo = (pred_c - val['req_b'][:, 12:18])[bo][ma[bo]]

            x_pt = val['norm'][pa] + val['tube_noise_pa']
            b_pt = act_fb.actor.base(x_pt)[:, 12:18]
            fb_pt = (b_pt + val['agate'][pa, 12:18] * act_fb.actor.approach(x_pt)[:, 12:18]).clamp(-1.0, 1.0)
            pr_pt = (b_pt + val['agate'][pa, 12:18] *
                     F.linear(F.elu(F.linear(F.elu(F.linear(x_pt * s_vec[None, :], w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
            d_tube = (pr_pt - fb_pt)[ma[pa]]

            pr_res = (res_pack['base_arm'] + res_pack['ag_arm'] *
                      F.linear(F.elu(F.linear(F.elu(F.linear(res_pack['norm'] * s_vec[None, :], w0, b0)), w2, b2)), w4, b4)).clamp(-1.0, 1.0)
            mr = res_pack['ag_arm'] > 0.05
            d_res = (pr_res - res_pack['tgt_arm'])[mr]
            return dict(
                pa_rms=float(d_pa.square().mean().sqrt()),
                pa_tube_rms=float(d_tube.square().mean().sqrt()),
                bo_rms=float(d_bo.square().mean().sqrt()),
                res_rms=float(d_res.square().mean().sqrt()),
            )

        step_cnt = 0
        for ep in range(1, epochs + 1):
            pidx = torch.randperm(N, device=device)
            for s in range(0, N, 1536):
                step_cnt += 1
                idx = pidx[s:s + 1536]
                opt_m.zero_grad(set_to_none=True)
                use_tube = (torch.rand((len(idx), 1), device=device) < 0.65).float()
                x_pert = trn['norm'][idx] + torch.randn_like(trn['norm'][idx]) * (use_tube * endo_scale[None, :] + (1.0 - use_tube) * 0.002)

                with torch.no_grad():
                    b_arm = act_fb.actor.base(x_pert)[:, 12:18]
                    ag_arm = trn['agate'][idx, 12:18]
                    ra_arm = (b_arm + ag_arm * act_fb.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0)
                    rb_arm = sum(
                        wt * (b_arm + ag_arm * eb.actor.approach(x_pert)[:, 12:18]).clamp(-1.0, 1.0)
                        for wt, eb in zip(pb_teacher_wts, pb_teacher_list)
                    )
                    al = trn['alpha'][idx, None]
                    tgt_arm = (1.0 - al) * ra_arm + al * rb_arm

                inp = x_pert * s_vec[None, :]
                app_m = F.linear(F.elu(F.linear(F.elu(F.linear(inp, W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
                pred_arm = (b_arm + ag_arm * app_m).clamp(-1.0, 1.0)
                gm = (ag_arm > 0.02).float()
                sq = ((pred_arm - tgt_arm).square() * gm).sum(-1) / gm.sum(-1).clamp_min(1.0)
                wb = trn['w'][idx]
                loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

                # Strict PA Huber Lock to FB (`61-62/64` PA guarantee!)
                pa_m = trn['is_a'][idx]
                if pa_m.any():
                    pm = gm[pa_m]
                    exc = F.relu((pred_arm[pa_m] - ra_arm[pa_m]).abs() - pa_deadzone)
                    loss = loss + 48.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

                # Direct Canonical Rescue Supervision (eliminates 1:33 dilution!)
                if rescue_weight > 0.0 and NR > 0:
                    r_idx = torch.randint(0, NR, (min(512, NR),), device=device)
                    use_rt = (torch.rand((len(r_idx), 1), device=device) < 0.50).float()
                    xr_p = res_pack['norm'][r_idx] + torch.randn_like(res_pack['norm'][r_idx]) * (use_rt * 0.45 * endo_scale[None, :] + 0.002)
                    with torch.no_grad():
                        br_p = act_fb.actor.base(xr_p)[:, 12:18]
                        agr = res_pack['ag_arm'][r_idx]
                        fbr_p = (br_p + agr * act_fb.actor.approach(xr_p)[:, 12:18]).clamp(-1.0, 1.0)
                        tgtr_p = (res_pack['tgt_arm'][r_idx] + 0.55 * (fbr_p - res_pack['fb_arm'][r_idx])).clamp(-1.0, 1.0)
                    appr = F.linear(F.elu(F.linear(F.elu(F.linear(xr_p * s_vec[None, :], W0_m, b0_m)), W2_m, b2_m)), W4_m, b4_m)
                    pr_r = (br_p + agr * appr).clamp(-1.0, 1.0)
                    gmr = (agr > 0.02).float()
                    sqr = ((pr_r - tgtr_p).square() * gmr).sum(-1) / gmr.sum(-1).clamp_min(1.0)
                    wr = res_pack['w'][r_idx]
                    loss = loss + rescue_weight * (sqr * wr).sum() / wr.sum().clamp_min(1.0)

                loss = loss + 3.5e-4 * (W0_m.square() * j_mask[None, :]).mean()
                loss.backward()

                # Co-Distilled Safe Position-Locked Zero-Anchored WM Auxiliary Gradient (every 8 steps after warmup ep >= 80!)
                if wm_weight > 0.0 and ep >= 80 and (step_cnt % 8 == 0):
                    with torch.no_grad():
                        wm_pmap['actor.approach.0.weight'][:24].copy_(W0_leg)
                        wm_pmap['actor.approach.0.weight'][24:].copy_(W0_m.data * s_vec[None, :])
                        wm_pmap['actor.approach.0.bias'][:24].copy_(b0_leg)
                        wm_pmap['actor.approach.0.bias'][24:].copy_(b0_m.data)
                        wm_pmap['actor.approach.2.weight'].zero_()
                        wm_pmap['actor.approach.2.weight'][:12, :24].copy_(W2_leg)
                        wm_pmap['actor.approach.2.weight'][12:, 24:].copy_(W2_m.data)
                        wm_pmap['actor.approach.2.bias'][:12].copy_(b2_leg)
                        wm_pmap['actor.approach.2.bias'][12:].copy_(b2_m.data)
                        wm_pmap['actor.approach.4.weight'].zero_()
                        wm_pmap['actor.approach.4.weight'][:12, :12].copy_(W4_leg)
                        wm_pmap['actor.approach.4.weight'][12:18, 12:].copy_(W4_m.data)
                        wm_pmap['actor.approach.4.bias'][:12].copy_(b4_leg)
                        wm_pmap['actor.approach.4.bias'][12:18].copy_(b4_m.data)
                    for k in ('actor.approach.0.weight', 'actor.approach.0.bias',
                              'actor.approach.2.weight', 'actor.approach.2.bias',
                              'actor.approach.4.weight', 'actor.approach.4.bias'):
                        if wm_pmap[k].grad is not None:
                            wm_pmap[k].grad.zero_()

                    b_wm = torch.randint(0, 256, (96,), device=device)
                    out_w = rollout_bptt_batch(wm_proxy, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, b_wm,
                                               use_all_ens=False, obs_noise=0.005)
                    qm = wm_data['base_qstr'][b_wm].float()
                    cm = wm_data['clean_win'][b_wm]
                    np_m = qm * (1.0 - cm)
                    # <1.2mm sweet-spot lock, l_rim == 0, balanced backline/sideline polish, neutral 8cm net-graze guard!
                    l_plk = 15000.0 * (out_w['tp_hit'] - wm_data['tp_base_hit'][b_wm]).square().sum(-1) * qm
                    l_skp = 1400.0 * F.relu(0.016 - out_w['sm_smooth']).square() * qm
                    l_flt = (55.0 * F.relu(out_w['lx'] - 3.52).square()
                             + 25.0 * F.relu(2.38 - out_w['lx']).square()
                             + 55.0 * F.relu(out_w['ly'].abs() - 0.58).square()
                             + 18.0 * F.relu(5.10 - out_w['spd']).square()
                             + 45.0 * F.relu(0.08 - out_w['nm']).square()) * np_m
                    l_wm = (wm_weight * (((l_plk + l_skp + l_flt).clamp(max=12.0)).mean() + 80.0 * out_w['ens_var']))
                    l_wm.backward()
                    with torch.no_grad():
                        # Chain rule from folded W0_full[24:] = W0_m * s_vec back to W0_m!
                        W0_m.grad.add_(wm_pmap['actor.approach.0.weight'].grad[24:] * s_vec[None, :])
                        b0_m.grad.add_(wm_pmap['actor.approach.0.bias'].grad[24:])
                        W2_m.grad.add_(wm_pmap['actor.approach.2.weight'].grad[12:, 24:])
                        b2_m.grad.add_(wm_pmap['actor.approach.2.bias'].grad[12:])
                        W4_m.grad.add_(wm_pmap['actor.approach.4.weight'].grad[12:18, 12:])
                        b4_m.grad.add_(wm_pmap['actor.approach.4.bias'].grad[12:18])

                torch.nn.utils.clip_grad_norm_(pars, 2.0)
                opt_m.step()
                with torch.no_grad():
                    for e_p, p in zip(ema_m, pars):
                        e_p.mul_(0.994).add_(p.data, alpha=0.006)
            sched_m.step()

            if ep % 20 == 0 or ep == epochs:
                for tag, ps in [('raw', pars), ('ema', ema_m)]:
                    mv = eval_arm(ps)
                    sc = 3.6 * (mv['pa_rms'] ** 2) + 3.0 * (mv['pa_tube_rms'] ** 2) + 1.10 * (mv['bo_rms'] ** 2) + 0.65 * (mv['res_rms'] ** 2)
                    if (ep >= 180 or best_pars is None) and sc < best_sc:
                        if ep == 180 and best_mv.get('ep', 0) < 180:
                            best_sc = float('inf')
                        if sc < best_sc:
                            best_sc, best_mv = sc, dict(ep=ep, tag=tag, **mv)
                            best_pars = [x.detach().clone() for x in ps]
                if ep % 140 == 0 or ep == epochs:
                    print(f'  [{label}] ep {ep:3d}/{epochs} | best@{best_mv["ep"]}({best_mv["tag"]}) '
                          f'PA_rms={best_mv["pa_rms"]:.4f} PA_tube={best_mv["pa_tube_rms"]:.4f} '
                          f'BO_rms={best_mv["bo_rms"]:.4f} RES_rms={best_mv["res_rms"]:.4f}', flush=True)

        w0m, b0m, w2m, b2m, w4m, b4m = best_pars
        ck_out = copy.deepcopy(ck_v8a)
        st = ck_out['actor']
        dt = st['actor.approach.0.weight'].dtype
        st['actor.approach.0.weight'][24:] = (w0m * s_vec[None, :]).detach().cpu().to(dt)
        st['actor.approach.0.bias'][24:]   = b0m.detach().cpu().to(dt)
        st['actor.approach.2.weight'][12:, :24] = 0.0
        st['actor.approach.2.weight'][:12, 24:] = 0.0
        st['actor.approach.2.weight'][12:, 24:] = w2m.detach().cpu().to(dt)
        st['actor.approach.2.bias'][12:]   = b2m.detach().cpu().to(dt)
        st['actor.approach.4.weight'][:12, 12:] = 0.0
        st['actor.approach.4.weight'][12:18, :12] = 0.0
        st['actor.approach.4.weight'][12:18, 12:] = w4m.detach().cpu().to(dt)
        st['actor.approach.4.bias'][12:18] = b4m.detach().cpu().to(dt)
        ck_out['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        assert torch.equal(st['actor.approach.0.weight'][:24], ck_v8a['actor']['actor.approach.0.weight'][:24])
        assert torch.equal(st['actor.approach.4.weight'][:12], ck_v8a['actor']['actor.approach.4.weight'][:12])
        return ck_out, best_mv

    # Candidate A: Crisp 7.5mm 3-D Box + Direct Canonical Rescue + Safe WM Co-Distillation
    trn_3d = pack_s2(tr_eps_s2, box_alpha_crisp075, is_val=False)
    val_3d = pack_s2(va_eps_s2, box_alpha_crisp075, is_val=True)
    res_3d = pack_direct_rescues(s2_direct_rescues, box_alpha_crisp075)
    ck_24a, mv_24a = train_v24_codistill_arm(
        trn_3d, val_3d, res_3d, pb_experts, [1.0 / 3, 1.0 / 3, 1.0 / 3],
        label='V24a_Crisp3D_WM', pa_deadzone=0.0022, wm_weight=0.015, rescue_weight=0.45,
        epochs=args.fuse_epochs, seed=2421)

    # Candidate B: Pure 2-D `(iy, iz)` 9.5mm Box (Fast/Slow-FT un-squashed!) + Direct Rescue + Safe WM Co-Distillation
    fn_2d = lambda iy, iz, ft: box_alpha_2d_pad095(iy, iz)
    trn_2d = pack_s2(tr_eps_s2, fn_2d, is_val=False)
    val_2d = pack_s2(va_eps_s2, fn_2d, is_val=True)
    res_2d = pack_direct_rescues(s2_direct_rescues, fn_2d)
    ck_24b, mv_24b = train_v24_codistill_arm(
        trn_2d, val_2d, res_2d, pb_experts, [1.0 / 3, 1.0 / 3, 1.0 / 3],
        label='V24b_Crisp2D_WM', pa_deadzone=0.0022, wm_weight=0.015, rescue_weight=0.45,
        epochs=args.fuse_epochs, seed=2422)

    # Candidate C: Functional Variance-Reduced Consensus (`0.50*V24a + 0.50*V24b` on PB, `100% FB` on PA) + Safe WM
    act_24a = ld_act(ck_24a)
    act_24b = ld_act(ck_24b)
    ck_24c, mv_24c = train_v24_codistill_arm(
        trn_3d, val_3d, res_3d, [act_24a, act_24b], [0.50, 0.50],
        label='V24c_Consensus_WM', pa_deadzone=0.0020, wm_weight=0.012, rescue_weight=0.30,
        epochs=380, seed=2423)

    # === PHASE 5: Head-to-Head Verification on 192 Untouched I.I.D. Serves (`96 A + 96 B`) ===
    finalists = [
        ('V8a_exact', ck_v8a),
        ('V24a_Crisp3D_WM', ck_24a),
        ('V24b_Crisp2D_WM', ck_24b),
        ('V24c_Consensus_WM', ck_24c),
    ]
    app_tuples = [
        tuple(c['actor'][k].to(device=device, dtype=torch.float32) for k in (
            'actor.approach.0.weight', 'actor.approach.0.bias',
            'actor.approach.2.weight', 'actor.approach.2.bias',
            'actor.approach.4.weight', 'actor.approach.4.bias',
        )) for _, c in finalists
    ]

    def eval_64_fresh(cases64: list):
        def fn_4(tick, p_obs, rg):
            norm = mod_ref.normalizer(p_obs)
            frozen = mod_ref.base(norm) + rg * mod_ref.recovery(norm) * mod_ref.recovery_scale
            agate = act_v8a.approach_action_gate(p_obs)
            app_all = torch.empty((lanes, 18), dtype=p_obs.dtype, device=device)
            for m_i, (W0_t, b0_t, W2_t, b2_t, W4_t, b4_t) in enumerate(app_tuples):
                sl = slice(m_i * 64, (m_i + 1) * 64)
                h = F.elu(F.linear(F.elu(F.linear(norm[sl], W0_t, b0_t)), W2_t, b2_t))
                app_all[sl] = F.linear(h, W4_t, b4_t)
            return (frozen + agate * app_all * mod_ref.approach_scale).clamp(-1.0, 1.0), agate

        rows, ordered_raw, _, dt = run_sim_256(cases64 * 4, fn_4, capture_tape=False)
        return [summarize_group(rows[m_i * 64:(m_i + 1) * 64], ordered_raw[m_i * 64:(m_i + 1) * 64])
                for m_i in range(4)], dt

    s_v1, dt1 = eval_64_fresh(val_slices[0])
    s_v2, dt2 = eval_64_fresh(val_slices[1])
    s_v3, dt3 = eval_64_fresh(val_slices[2])
    st_192 = [merge_summaries(merge_summaries(a, b), c) for a, b, c in zip(s_v1, s_v2, s_v3)]

    print(f"\n=== [PHASE 5: V24 UNTOUCHED FRESH192 CHAMPIONSHIP (96 A + 96 B)] ({dt1+dt2+dt3:.1f}s) ===", flush=True)
    for (nm, _), s in zip(finalists, st_192):
        print(f"  {nm:20s}: FRESH192={s['ok']:3d}/192 ({100*s['ok']/192:.2f}%) [A={s['okA']:2d}/96 B={s['okB']:2d}/96] "
              f"str={s['str']:3d} frm={s['frm']:2d} low={s['low']} bnet={s['bnet']} lob={s['loob']} wob={s['woob']} rnet={s['rnet']} fit={s['fit']:+.3f}", flush=True)

    valid_fin = [(nm, ck, s) for (nm, ck), s in zip(finalists, st_192) if s['rnet'] == 0]
    win_nm, win_ck, win_s = max(valid_fin, key=lambda x: (x[2]['ok'], -x[2]['loob'] - x[2]['woob'] - x[2]['bnet'], x[2]['str'], x[2]['fit']))
    valid_new = [(nm, ck, s) for (nm, ck), s in zip(finalists[1:], st_192[1:]) if s['rnet'] == 0]
    new_nm, new_ck, new_s = max(valid_new, key=lambda x: (x[2]['ok'], -x[2]['loob'] - x[2]['woob'] - x[2]['bnet'], x[2]['str'], x[2]['fit']))

    for nm, ck in finalists:
        torch.save(copy.deepcopy(ck), args.output / f'cand_{nm}.pt')
    torch.save(copy.deepcopy(win_ck), args.output / 'v24_grand_champion.pt')
    torch.save(copy.deepcopy(new_ck), args.output / 'v24_best_new_candidate.pt')
    (args.output / 'summary.json').write_text(json.dumps(dict(
        winner=win_nm,
        best_new=new_nm,
        n_v8_clean_pb=len(v8_clean_pb_eps),
        n_v24_rescues=len(v24_rescues),
        n_direct_s2_rescues=len(s2_direct_rescues),
        fit_metrics=dict(V24a=mv_24a, V24b=mv_24b, V24c=mv_24c),
        fresh_iid_192={nm: s for (nm, _), s in zip(finalists, st_192)},
    ), indent=2) + '\n')
    print(f"[V24 GRAND CHAMPION] {win_nm} ({win_s['ok']}/192 = {100*win_s['ok']/192:.2f}%) | "
          f"Best New={new_nm} ({new_s['ok']}/192 = {100*new_s['ok']/192:.2f}%, A={new_s['okA']}/96, B={new_s['okB']}/96, rnet={new_s['rnet']})!", flush=True)


if __name__ == '__main__':
    main()
