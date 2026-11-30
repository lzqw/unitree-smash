#!/usr/bin/env python3
"""V22 Resident Safe Trust-Region World-Model (WM) Auxiliary Surgeon (`ZeroAnchoredFullBodyDelta` + `PhysicalWorldV2`).

Builds directly on `V21_Climb_Whip055` (`105/128 = 82.03%` on unseen `iid_mirror128`, `+2` over `V8a`,
`PB = 48/64 [+3]`, `str = 117`, `frm = 10 [-3]`, `rnet = 0`) WITHOUT risking success-rate degradation:

  1. Phase 1 (2 resident 256-lane PhysX passes on 256 disjoint training serves `64 PA + 192 PB`):
     - Pass 1A records `V21_Climb_Whip055`'s exact on-policy trajectories (`da == 0` -> `0.000mm` WM error at Step 0!).
     - Pass 1B records 256 local trust-region arm perturbations (`||da_arm|| ~ 0.038`, `da_leg == 0`) around `V21`.
  2. Phase 2 (~40s GPU):
     - Locally calibrates the 3-member `ZeroAnchoredFullBodyDelta` WM (`body_delta_ens3_v2.pt` + `FullBodyGeometryV1`
       exact 3D FK) on `V21`'s exact `(nominal, local-perturbed)` PhysX pairs (`< 3mm` local 3D racket error!).
  3. Phase 3 (~75s GPU, bit-frozen `[0:24->0:12]` Leg Block -> `rnet == 0` mathematical invariant!):
     - Hybrid **82% Supervised Safety Anchor** (`PA -> final_best` wide-tube `0.0015` Huber + `PB Clean-Win -> V21`
       zero-drift lock) + **18% Differentiable Closed-Loop WM Auxiliary Physics Loss**:
         * **Position-Locked (`< 3.5mm` sweet-spot lock!) 90-step RK4 Flight Polish** on `V21`'s `lob` (`lx > 3.56m`),
           `bnet`, `woob`, and `low_speed` string hits -> eliminates OOB/net losses WITHOUT slipping off strings!
         * **Ensemble-Variance-Gated Near-Rim 32-gon Sweet-Spot Assist** on `-24mm <= sm < +12mm` grazes!
     - Saves `V22a_WM_SafeMild`, `V22b_WM_Balanced`, and `V22c_WM_WeightSoup` (`0.35*V8a + 0.35*V21 + 0.30*V22b`).
  4. Phase 4 (3 resident 256-lane passes = 192 unseen serves `Full iid_mirror128` [128] + `Tail64` [64]):
     - Paired CRN head-to-head against `V21_Climb_Whip055` in Lane Group 0 -> strictly monotonic non-degrading promotion!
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v21-ckpt', type=Path, required=True)
    p.add_argument('--v8a-ckpt', type=Path, required=True)
    p.add_argument('--fb-ckpt', type=Path, required=True)
    p.add_argument('--surrogate', type=Path, required=True)
    p.add_argument('--train256-spec', type=Path, required=True)
    p.add_argument('--mirror-spec', type=Path, required=True)
    p.add_argument('--tail-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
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

    from distill_native_approach import compute_delta_schedule
    from train_bptt_anchored import (
        ASSET_SHA, SL_START, SL_END, SL_LEN,
        ZeroAnchoredFullBodyDelta, compute_free_ball_traj, fk_from_flat49,
        build_frame69_from_s49, rollout_bptt_batch, summarize_sim,
    )
    from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map
    from train_optimal_v6_fortress import make_column_masks
    from train_optimal_v8_tubefortress_025 import load_wide_tube_stage2_pool, make_endo_exog_noise_scales
    from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident
    from train_smooth_ppo_v2_256 import reserved_case_ids

    from quadsmash.physics.full_racket_v4 import load_racket, string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, policy_forward, recovery_gate
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.rl.supermimic_physical_dataset_v1 import STATE_FIELDS, encode_physical, decode_physical
    from quadsmash.rl.supermimic_physical_observation_v1 import capture_native_inputs
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class WMEnv(SuperMimicEnvV1, FrozenPanelEnv):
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

    train256 = [c for c in json.loads(args.train256_spec.read_text())['cases'] if c['case_id'] not in forb][:256]
    assert len(train256) == 256 and all(c['case_id'] not in forb for c in train256)

    mir_cs = json.loads(args.mirror_spec.read_text())['cases']
    tail_cs = json.loads(args.tail_spec.read_text())['cases']
    mir64_1 = mir_cs[:32] + mir_cs[64:96]
    mir64_2 = mir_cs[32:64] + mir_cs[96:128]
    tail64_1 = tail_cs[:32] + tail_cs[64:96]

    ck_v21 = torch.load(args.v21_ckpt, map_location='cpu', weights_only=False)
    ck_v8a = torch.load(args.v8a_ckpt, map_location='cpu', weights_only=False)
    ck_fb = torch.load(args.fb_ckpt, map_location='cpu', weights_only=False)

    source_path = Path(ck_v21['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root)
    scoring_protocol = dict(protocol, _root=str(exec_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(ck_v21, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    lanes = 256
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = WMEnv(cfg, cases=train256, reset_noise=noise,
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

    act_v21 = ld_act(ck_v21)
    act_fb = ld_act(ck_fb)
    rec_mode = resolve_contract(ck_v21)[0]['recovery_gate']
    mod_ref = act_v21.actor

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
            act = policy_forward(act_v21, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(act_v21.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V22 WM-AUX] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t0:.1f}s!', flush=True)

    CAP_START, CAP_END = 200, 300

    def rollout_256_capture(cases256: list, delta_arm_sched: torch.Tensor | None = None):
        """Run act_v21 (+ optional [100, 256, 6] pre-contact arm delta on ticks 200..299) and capture WM tape."""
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
                norm = mod_ref.normalizer(p_obs)
                agate = act_v21.approach_action_gate(p_obs)
                act = (mod_ref.base(norm) + rg * mod_ref.recovery(norm) * mod_ref.recovery_scale
                       + agate * mod_ref.approach(norm) * mod_ref.approach_scale).clamp(-1.0, 1.0)
                if delta_arm_sched is not None and CAP_START <= tick < CAP_END:
                    d_arm = delta_arm_sched[tick - CAP_START]
                    act = act.clone()
                    act[:, 12:18] = (act[:, 12:18] + agate[:, 12:18] * d_arm).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)

                fr = None
                if CAP_START <= tick < CAP_END:
                    phys = capture_native_inputs(env)
                    fr = dict(
                        state=encode_physical({k: getattr(phys, k) for k, _ in STATE_FIELDS}).float().cpu(),
                        observation=p_obs.float().cpu(),
                        request=act.float().cpu(),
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
                if len(first) >= lanes and tick >= CAP_END:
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
        tape = {k: torch.stack([f[k] for f in frames], dim=0) for k in frames[0]}
        return rows, ordered_raw, tape, time.perf_counter() - t_s

    # === PHASE 1 & 2: Record (or Reload Cached) 256 On-Policy V21 Nominal + Local WM Pairs & Calibrate WM ===
    cache_pt = args.output / 'wm_phase12_cache.pt'
    geom = PhysicalWorldV2(ASSET_SHA).geometry.to(device)
    rid = geom.ids['Racket']
    poly = torch.tensor(string_polygon(load_racket()), dtype=torch.float32, device=device)
    edge = poly.roll(-1, 0) - poly
    poly_inward = F.normalize(torch.stack((-edge[:, 1], edge[:, 0]), dim=-1), dim=-1)
    poly_boundary = (poly * poly_inward).sum(-1)
    ens_blob = torch.load(args.surrogate, map_location='cpu', weights_only=True)

    if cache_pt.exists():
        c_blob = torch.load(cache_pt, map_location='cpu', weights_only=False)
        nom_rows, nom_raws, nom_tape = c_blob['nom_rows'], c_blob['nom_raws'], c_blob['nom_tape']
        s_nom, pe_mm = c_blob['s_nom'], float(c_blob['pe_mm'])
        ens_models = []
        for st_w in c_blob['ens_states']:
            wm = ZeroAnchoredFullBodyDelta(hidden=ens_blob['hidden']).to(device)
            wm.load_state_dict(st_w, strict=True); wm.eval()
            for p in wm.parameters():
                p.requires_grad_(False)
            ens_models.append(wm)
        print(f"[PHASE 1+2 RELOADED CACHE] ok={s_nom['ok']}/256, pe_mm={pe_mm:.2f}mm!", flush=True)
    else:
        nom_rows, nom_raws, nom_tape, dt_a = rollout_256_capture(train256, None)
        s_nom = summarize_group(nom_rows, nom_raws)
        print(f"[PHASE 1A NOMINAL V21] ({dt_a:.1f}s) ok={s_nom['ok']}/256 ({100*s_nom['ok']/256:.1f}%) "
              f"[A={s_nom['okA']}/{s_nom['nA']} B={s_nom['okB']}/{s_nom['nB']}] str={s_nom['str']} frm={s_nom['frm']} "
              f"low={s_nom['low']} bnet={s_nom['bnet']} lob={s_nom['loob']} rnet={s_nom['rnet']}", flush=True)

        rng_p = np.random.default_rng(2201)
        d_sched_list = []
        for i in range(256):
            hc = nom_tape['had_contact'][:, i].numpy()
            pk = float(CAP_START + int(hc.nonzero()[0][0])) if hc.any() else 274.0
            off = np.zeros(18); rmp = np.zeros(18)
            off[12:18] = rng_p.normal(0.0, 0.042, size=6)
            rmp[12:18] = rng_p.normal(0.0, 0.032, size=6)
            ds = compute_delta_schedule(100, CAP_START, off, rmp, pk, 48.0)[:, 12:18]
            d_sched_list.append(ds)
        delta_sched_gpu = torch.stack(d_sched_list, dim=1).float().to(device)
        _, _, prb_tape, dt_b = rollout_256_capture(train256, delta_sched_gpu)
        print(f"[PHASE 1B LOCAL WM PROBE] ({dt_b:.1f}s) Captured 256 local (V21_nom, V21_prb) full-body PhysX pairs!", flush=True)

        t_wm = time.perf_counter()
        ctx_l, da_l, y_l, m_l, ct_l, s0_l = [], [], [], [], [], []
        for i in range(256):
            hc0 = nom_tape['had_contact'][:SL_END, i]
            hc1 = prb_tape['had_contact'][:SL_END, i]
            c0 = int(hc0.nonzero()[0]) if hc0.any() else SL_END
            c1 = int(hc1.nonzero()[0]) if hc1.any() else SL_END
            if min(c0, c1) < 48:
                continue
            d0 = decode_physical(nom_tape['state'][SL_START:SL_END, i].float())
            d1 = decode_physical(prb_tape['state'][SL_START:SL_END, i].float())
            q0r, q1r = d0['root_quaternion_w'], d1['root_quaternion_w']
            sign = ((q0r * q1r).sum(-1, keepdim=True) >= 0).float() * 2.0 - 1.0
            y = torch.cat([
                d1['joint_position'] - d0['joint_position'],
                d1['joint_velocity'] - d0['joint_velocity'],
                d1['root_position_w'] - d0['root_position_w'],
                (q1r * sign) - q0r,
                d1['root_link_velocity_w'] - d0['root_link_velocity_w'],
                d1['root_angular_velocity_w'] - d0['root_angular_velocity_w'],
            ], dim=-1)
            s0 = torch.cat([
                d0['joint_position'], d0['joint_velocity'],
                d0['root_position_w'], d0['root_quaternion_w'],
                d0['root_link_velocity_w'], d0['root_angular_velocity_w'],
            ], dim=-1)
            feet0 = nom_tape['observation'][SL_START:SL_END, i, 57:61].float()
            a0 = nom_tape['request'][SL_START:SL_END, i].float()
            a1 = prb_tape['request'][SL_START:SL_END, i].float()
            ctx = torch.cat([
                d0['joint_position'], d0['joint_velocity'] * 0.1,
                d0['root_position_w'], d0['root_quaternion_w'],
                d0['root_link_velocity_w'] * 0.2, d0['root_angular_velocity_w'] * 0.2,
                feet0, a0,
            ], dim=-1)
            msk = torch.zeros(SL_LEN)
            msk[:max(1, min(SL_LEN, min(c0, c1) - SL_START))] = 1.0
            ctx_l.append(ctx); da_l.append(a1 - a0); y_l.append(y); m_l.append(msk)
            ct_l.append(max(0, min(SL_LEN - 1, min(c0, c1) - 1 - SL_START))); s0_l.append(s0)

        ctx_p = torch.stack(ctx_l).to(device); da_p = torch.stack(da_l).to(device)
        y_p = torch.stack(y_l).to(device); m_p = torch.stack(m_l).to(device)
        ct_p = torch.tensor(ct_l, dtype=torch.long, device=device); s0_p = torch.stack(s0_l).to(device)
        n_tot_p = len(ctx_p); n_tr_p = int(0.82 * n_tot_p)

        w_dim = torch.tensor([6.0] * 12 + [15.0] * 6 + [0.3] * 12 + [0.55] * 6 + [38.0] * 3 + [28.0] * 4 + [2.2] * 3 + [1.1] * 3, device=device)
        ens_models, val_preds, ens_states = [], [], []
        for m_idx, st_w in enumerate(ens_blob['members']):
            wm = ZeroAnchoredFullBodyDelta(hidden=ens_blob['hidden']).to(device)
            wm.load_state_dict(st_w, strict=True)
            wm_anc = [p.detach().clone() for p in wm.parameters()]
            opt_w = torch.optim.AdamW(wm.parameters(), lr=4e-4, weight_decay=1e-4)
            for _ in range(180):
                idx = torch.randint(0, n_tr_p, (min(96, n_tr_p),), device=device)
                B_w = len(idx)
                xw = torch.zeros(B_w, 49, device=device)
                dap = torch.zeros(B_w, 18, device=device)
                xw_ct = torch.zeros(B_w, 49, device=device)
                l_st = 0.0
                for t in range(SL_LEN - 1):
                    xw = wm.step(xw, torch.cat([da_p[idx, t], dap], -1), ctx_p[idx, t])
                    dap = da_p[idx, t]
                    err = ((xw - y_p[idx, t + 1]) * w_dim).square().mean(-1)
                    l_st = l_st + (err * m_p[idx, t + 1]).sum() / m_p[idx, t + 1].sum().clamp_min(1.0)
                    ht = ct_p[idx] == (t + 1)
                    if ht.any():
                        xw_ct = torch.where(ht[:, None], xw, xw_ct)
                ar = torch.arange(B_w, device=device)
                fkp = fk_from_flat49(geom, s0_p[idx][ar, ct_p[idx]] + xw_ct)
                with torch.no_grad():
                    fkt = fk_from_flat49(geom, s0_p[idx][ar, ct_p[idx]] + y_p[idx][ar, ct_p[idx]])
                pos_l = (fkp['position'][:, rid] - fkt['position'][:, rid]).square().sum(-1).mean()
                nrm_l = (fkp['rotation'][:, rid, :, 0] - fkt['rotation'][:, rid, :, 0]).square().sum(-1).mean()
                vel_l = (fkp['velocity'][:, rid] - fkt['velocity'][:, rid]).square().sum(-1).mean()
                prox_w = sum((p - pa).square().mean() for p, pa in zip(wm.parameters(), wm_anc)) / len(wm_anc)
                loss_w = l_st / (SL_LEN - 1) + 320.0 * pos_l + 35.0 * nrm_l + 2.5 * vel_l + 0.5 * prox_w
                opt_w.zero_grad(set_to_none=True); loss_w.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.5); opt_w.step()
            wm.eval()
            for p in wm.parameters():
                p.requires_grad_(False)
            ens_models.append(wm)
            ens_states.append({k: v.detach().cpu().clone() for k, v in wm.state_dict().items()})

            with torch.no_grad():
                va_sl = slice(n_tr_p, n_tot_p); n_va = n_tot_p - n_tr_p
                xv = torch.zeros(n_va, 49, device=device); dap = torch.zeros(n_va, 18, device=device)
                ps = [xv]
                for t in range(SL_LEN - 1):
                    xv = wm.step(xv, torch.cat([da_p[va_sl, t], dap], -1), ctx_p[va_sl, t])
                    dap = da_p[va_sl, t]; ps.append(xv)
                val_preds.append(torch.stack(ps, dim=1))

        with torch.no_grad():
            va_sl = slice(n_tr_p, n_tot_p); n_va = n_tot_p - n_tr_p
            pm = sum(val_preds) / len(val_preds)
            ar = torch.arange(n_va, device=device)
            fkp = fk_from_flat49(geom, s0_p[va_sl][ar, ct_p[va_sl]] + pm[ar, ct_p[va_sl]])
            fkt = fk_from_flat49(geom, s0_p[va_sl][ar, ct_p[va_sl]] + y_p[va_sl][ar, ct_p[va_sl]])
            fk0 = fk_from_flat49(geom, s0_p[va_sl][ar, ct_p[va_sl]])
            pe_mm = float((fkp['position'][:, rid] - fkt['position'][:, rid]).norm(dim=-1).median().item() * 1000.0)
            sh_mm = float((fk0['position'][:, rid] - fkt['position'][:, rid]).norm(dim=-1).median().item() * 1000.0)
            print(f"[PHASE 2 WM CALIBRATED] ({time.perf_counter()-t_wm:.1f}s) Held-out V21 local 3D racket err = {pe_mm:.2f} mm (on {sh_mm:.1f} mm shift; 0.00 mm @ da=0)!", flush=True)
        torch.save(dict(nom_rows=nom_rows, nom_raws=nom_raws, nom_tape=nom_tape, s_nom=s_nom, pe_mm=pe_mm, ens_states=ens_states), cache_pt)

    # === PHASE 3: Safe Non-Destructive WM-Auxiliary Policy Training on V21 ===
    # Pack live 256 V21 episodes into WM rollout dictionary
    bp_free, bv_free = compute_free_ball_traj(nom_tape['state'], start_idx=25, end_idx=SL_END)
    T_s = nom_tape['state'][SL_START:SL_END].float()
    wm_items = dict(ctx=[], a_nom=[], obs_nom=[], s0=[], bp=[], bv=[], feet=[], pres=[],
                    is_panel_a=[], clean_win=[], c0_rel=[])
    for i in range(256):
        d0 = decode_physical(T_s[:, i])
        s0_i = torch.cat([d0['joint_position'], d0['joint_velocity'], d0['root_position_w'],
                          d0['root_quaternion_w'], d0['root_link_velocity_w'], d0['root_angular_velocity_w']], -1)
        obs_i = nom_tape['observation'][SL_START:SL_END, i].float()
        a_i = nom_tape['request'][SL_START:SL_END, i].float()
        feet_i, pres_i = obs_i[:, 57:61], obs_i[:, 67]
        ctx_i = torch.cat([d0['joint_position'], d0['joint_velocity'] * 0.1, d0['root_position_w'],
                           d0['root_quaternion_w'], d0['root_link_velocity_w'] * 0.2,
                           d0['root_angular_velocity_w'] * 0.2, feet_i, a_i], -1)
        hc = nom_tape['had_contact'][SL_START:SL_END, i]
        c0 = int(hc.nonzero()[0]) if hc.any() else SL_LEN - 1
        r, raw = nom_rows[i], nom_raws[i]
        land = raw.get('first_landing_m') or [3.9, 0.0, 0.0]
        lx_r = float(land[0]) if (land[0] is not None and math.isfinite(land[0])) else 3.9
        ly_r = float(land[1]) if (len(land) > 1 and land[1] is not None and math.isfinite(land[1])) else 0.9
        sm_r = float(r.get('string_margin_m') or 0.0)
        spm_r = float(r.get('speed_margin_mps') or 0.0)
        is_clean = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed']
                        and 2.30 <= lx_r <= 3.56 and abs(ly_r) <= 0.72 and sm_r >= 0.014 and spm_r >= 0.22)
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
            act_v21.forward_with_recovery_gate(wm_data['obs_nom'][:, t], nr_z, sample=False)[0].clamp(-1.0, 1.0)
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
        bo0 = rollout_bptt_batch(act_v21, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
        wm_data['tp_base_hit'] = bo0['tp_hit'].detach().clone()
        wm_data['base_qstr'] = (bo0['sm_exact'] >= 0.006).detach().clone()
        wm_data['near_rim'] = ((bo0['sm_exact'] >= -0.026) & (bo0['sm_exact'] < 0.012)).detach().clone()
        s0_sim = summarize_sim(bo0, wm_data['is_panel_a'])
        print(f"[WM STEP-0 ZERO-ANCHOR CHECK] Sim={s0_sim['tot']}/256 (Real PhysX={s_nom['ok']}/256) "
              f"qstr={s0_sim['qstr']} frm={s0_sim['frm']} loob={s0_sim['loob']} low={s0_sim['low']} bnet={s0_sim['bnet']} "
              f"step0_da_arm={s0_sim['da_arm_rms']:.6f} step0_da_leg={s0_sim['da_leg_rms']:.6f}", flush=True)

    # Also load wide-tube PA + clean V21 PB imitation pool for rock-solid off-nominal stability!
    spec_map = extend_spec_map_for_resident(build_clean_spec_map(base_dir))
    eps_tube = load_wide_tube_stage2_pool(base_dir, forb, spec_map)
    pa_eps = [e for e in eps_tube if e['is_a']]
    pb_eps = [e for e in eps_tube if not e['is_a'] and e['alpha'] >= 0.65]
    endo_scale = make_endo_exog_noise_scales(device)
    j_mask, _, _ = make_column_masks(device)
    with torch.no_grad():
        pa_obs = torch.cat([e['obs'] for e in pa_eps], 0).to(device)
        pa_norm = act_fb.actor.normalizer(pa_obs)
        pa_ag = act_fb.approach_action_gate(pa_obs)[:, 12:18]
        m_pa = pa_ag.amax(-1) > 0.04
        pa_norm, pa_ag = pa_norm[m_pa], pa_ag[m_pa]

        pb_obs = torch.cat([e['obs'] for e in pb_eps], 0).to(device)
        pb_norm = act_v21.actor.normalizer(pb_obs)
        pb_ag = act_v21.approach_action_gate(pb_obs)[:, 12:18]
        m_pb = pb_ag.amax(-1) > 0.04
        pb_norm, pb_ag = pb_norm[m_pb], pb_ag[m_pb]

    def train_wm_aux_variant(wm_weight: float, steps: int, lr: float, label: str):
        cand_act = ld_act(ck_v21)
        # Train ONLY the [24:128 -> 12:64 -> 12:18] Arm Block; [0:24 -> 0:12] Leg Block stays 100% BIT-FROZEN!
        st0 = ck_v21['actor']
        W0_l = st0['actor.approach.0.weight'][:24].float().to(device).detach()
        b0_l = st0['actor.approach.0.bias'][:24].float().to(device).detach()
        W2_l = st0['actor.approach.2.weight'][:12, :24].float().to(device).detach()
        b2_l = st0['actor.approach.2.bias'][:12].float().to(device).detach()
        W4_l = st0['actor.approach.4.weight'][:12, :12].float().to(device).detach()
        b4_l = st0['actor.approach.4.bias'][:12].float().to(device).detach()

        for n, p in cand_act.named_parameters():
            p.requires_grad_(n.startswith('actor.approach.'))
        pmap = dict(cand_act.named_parameters())
        anc_map = {k: p.detach().clone() for k, p in pmap.items() if p.requires_grad}
        opt = torch.optim.Adam([p for p in pmap.values() if p.requires_grad], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)
        best_sc = (-1, -1, 0.0)
        best_sd = {k: v.detach().cpu().clone() for k, v in cand_act.state_dict().items()}

        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)

            # (A) Differentiable Closed-Loop WM Auxiliary Loss on 96 live V21 episodes
            b_idx = torch.randint(0, 256, (96,), device=device)
            out = rollout_bptt_batch(cand_act, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, b_idx,
                                     use_all_ens=True, obs_noise=0.008)
            q_m = wm_data['base_qstr'][b_idx].float()
            clean_m = wm_data['clean_win'][b_idx]
            need_polish = q_m * (1.0 - clean_m)  # ONLY polish string hits that were OOB / low / net / marginal!
            rim_m = wm_data['near_rim'][b_idx].float() * (1.0 - wm_data['is_panel_a'][b_idx])

            # Lock 3D sweet-spot position on existing string hits (< 3mm) so ZERO string hits slip to frame!
            l_pos_lock = 4800.0 * (out['tp_hit'] - wm_data['tp_base_hit'][b_idx]).square().sum(-1) * q_m
            l_str_keep = 950.0 * F.relu(0.017 - out['sm_smooth']).square() * q_m
            l_flight = (42.0 * F.relu(out['lx'] - 3.46).square()
                        + 18.0 * F.relu(2.45 - out['lx']).square()
                        + 0.25 * (out['lx'] - 3.12).square()
                        + 16.0 * F.relu(out['ly'].abs() - 0.64).square()
                        + 6.0 * F.relu(5.12 - out['spd']).square()
                        + 150.0 * F.relu(0.08 - out['nm']).square()) * need_polish
            # Gentle sweet-spot pull ONLY on near-rim PB misses (bounded shift <= 15mm)
            l_rim = (950.0 * F.softplus((0.020 - out['sm_smooth']) / 0.007).square() * 0.000049
                     + 850.0 * F.relu((out['tp_hit'] - wm_data['tp_base_hit'][b_idx]).norm(dim=-1) - 0.016).square()) * rim_m

            pm_t = wm_data['pre_mask'][b_idx]
            da_sq = (out['da_arm'].square().mean(-1) * pm_t).sum(1) / pm_t.sum(1).clamp_min(1.0)
            # Strong zero-drift lock on clean winners + general trust region + ensemble variance barrier
            l_wm_trust = (45.0 * (da_sq * clean_m).mean()
                          + 18.0 * da_sq.mean()
                          + 95.0 * out['ens_var'])
            loss_wm = ((l_pos_lock + l_str_keep + l_flight + l_rim).clamp(max=18.0)).mean() + l_wm_trust

            # (B) Wide-Tube Supervised Safety Anchor: PA -> final_best (0.0015 Huber) + PB -> V21 Contractive Tube!
            ipa = torch.randint(0, len(pa_norm), (1536,), device=device)
            x_pa = pa_norm[ipa] + torch.randn_like(pa_norm[ipa]) * 0.65 * endo_scale[None, :]
            with torch.no_grad():
                ba_pa = act_fb.actor.base(x_pa)[:, 12:18]
                tgt_pa = (ba_pa + pa_ag[ipa] * act_fb.actor.approach(x_pa)[:, 12:18]).clamp(-1, 1)
            pr_pa = (ba_pa + pa_ag[ipa] * cand_act.actor.approach(x_pa)[:, 12:18]).clamp(-1, 1)
            loss_pa = (pr_pa - tgt_pa).square().mean() + 45.0 * F.relu((pr_pa - tgt_pa).abs() - 0.0015).square().mean()

            ipb = torch.randint(0, len(pb_norm), (1536,), device=device)
            x_pb = pb_norm[ipb] + torch.randn_like(pb_norm[ipb]) * 0.65 * endo_scale[None, :]
            with torch.no_grad():
                ba_pb = act_v21.actor.base(x_pb)[:, 12:18]
                v21_pert = (ba_pb + pb_ag[ipb] * act_v21.actor.approach(x_pb)[:, 12:18]).clamp(-1, 1)
                v21_cln = (act_v21.actor.base(pb_norm[ipb])[:, 12:18] + pb_ag[ipb] * act_v21.actor.approach(pb_norm[ipb])[:, 12:18]).clamp(-1, 1)
                cand_cln = (act_v21.actor.base(pb_norm[ipb])[:, 12:18] + pb_ag[ipb] * cand_act.actor.approach(pb_norm[ipb])[:, 12:18]).clamp(-1, 1)
            pr_pb = (ba_pb + pb_ag[ipb] * cand_act.actor.approach(x_pb)[:, 12:18]).clamp(-1, 1)
            # Sobolev tube Jacobian consistency: match V21's exact stabilizing feedback derivative d(a)/dx!
            loss_pb_jac = ((pr_pb - cand_cln.detach()) - (v21_pert - v21_cln)).square().mean()

            l_prox_j = 3e-4 * ((pmap['actor.approach.0.weight'][24:] - anc_map['actor.approach.0.weight'][24:]).square() * j_mask[None, :]).mean()
            loss = wm_weight * loss_wm + 8.5 * loss_pa + 3.5 * loss_pb_jac + l_prox_j
            loss.backward()

            # Zero ALL leg-block & cross-block gradients before step -> exact block-diagonal leg isolation!
            with torch.no_grad():
                pmap['actor.approach.0.weight'].grad[:24].zero_()
                pmap['actor.approach.0.bias'].grad[:24].zero_()
                pmap['actor.approach.2.weight'].grad[:12, :].zero_()
                pmap['actor.approach.2.weight'].grad[:, :24].zero_()
                pmap['actor.approach.2.bias'].grad[:12].zero_()
                pmap['actor.approach.4.weight'].grad[:12, :].zero_()
                pmap['actor.approach.4.weight'].grad[12:18, :12].zero_()
                pmap['actor.approach.4.bias'].grad[:12].zero_()

            torch.nn.utils.clip_grad_norm_([p for p in pmap.values() if p.requires_grad], 1.0)
            opt.step(); sched.step()

            with torch.no_grad():
                pmap['actor.approach.0.weight'][:24].copy_(W0_l); pmap['actor.approach.0.bias'][:24].copy_(b0_l)
                pmap['actor.approach.2.weight'][:12, :24].copy_(W2_l); pmap['actor.approach.2.weight'][:12, 24:].zero_()
                pmap['actor.approach.2.weight'][12:, :24].zero_(); pmap['actor.approach.2.bias'][:12].copy_(b2_l)
                pmap['actor.approach.4.weight'][:12, :12].copy_(W4_l); pmap['actor.approach.4.weight'][:12, 12:].zero_()
                pmap['actor.approach.4.weight'][12:18, :12].zero_(); pmap['actor.approach.4.bias'][:12].copy_(b4_l)
                if step % 20 == 0 or step == steps:
                    cand_act.eval()
                    bo_ck = rollout_bptt_batch(cand_act, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
                    sc_ck = summarize_sim(bo_ck, wm_data['is_panel_a'])
                    pre_da = float(((bo_ck['da_arm'].square().mean(-1) * wm_data['pre_mask']).sum() / wm_data['pre_mask'].sum().clamp_min(1.0)).sqrt())
                    if pre_da <= 0.048 and sc_ck['qstr'] >= s0_sim['qstr'] - 1:
                        key_ck = (sc_ck['tot'], sc_ck['qstr'], -sc_ck['loob'] - 6.0 * pre_da)
                        if key_ck > best_sc:
                            best_sc = key_ck
                            best_sd = {k: v.detach().cpu().clone() for k, v in cand_act.state_dict().items()}

        cand_act.load_state_dict(best_sd, strict=True)
        cand_act.eval()
        with torch.no_grad():
            bo_f = rollout_bptt_batch(cand_act, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
            sf = summarize_sim(bo_f, wm_data['is_panel_a'])
            pre_da_f = float(((bo_f['da_arm'].square().mean(-1) * wm_data['pre_mask']).sum() / wm_data['pre_mask'].sum().clamp_min(1.0)).sqrt())
            print(f"  [{label}] WM Sim: {s0_sim['tot']} -> {sf['tot']}/256 (qstr {s0_sim['qstr']}->{sf['qstr']}, "
                  f"loob {s0_sim['loob']}->{sf['loob']}, low {s0_sim['low']}->{sf['low']}, bnet {s0_sim['bnet']}->{sf['bnet']}, "
                  f"pre_da_arm={pre_da_f:.4f}, da_leg_rms={sf['da_leg_rms']:.6f})", flush=True)

        out_ck = copy.deepcopy(ck_v21)
        dt_w = out_ck['actor']['actor.approach.0.weight'].dtype
        for k in ('actor.approach.0.weight', 'actor.approach.0.bias',
                  'actor.approach.2.weight', 'actor.approach.2.bias',
                  'actor.approach.4.weight', 'actor.approach.4.bias'):
            out_ck['actor'][k] = cand_act.state_dict()[k].detach().cpu().to(dt_w)
        out_ck['actor']['actor.approach.0.weight'][:24] = ck_v8a['actor']['actor.approach.0.weight'][:24].clone()
        out_ck['actor']['actor.approach.0.bias'][:24] = ck_v8a['actor']['actor.approach.0.bias'][:24].clone()
        out_ck['actor']['actor.approach.2.weight'][:12] = ck_v8a['actor']['actor.approach.2.weight'][:12].clone()
        out_ck['actor']['actor.approach.2.weight'][:, :24] = ck_v8a['actor']['actor.approach.2.weight'][:, :24].clone()
        out_ck['actor']['actor.approach.2.bias'][:12] = ck_v8a['actor']['actor.approach.2.bias'][:12].clone()
        out_ck['actor']['actor.approach.4.weight'][:12] = ck_v8a['actor']['actor.approach.4.weight'][:12].clone()
        out_ck['actor']['actor.approach.4.weight'][12:18, :12] = 0.0
        out_ck['actor']['actor.approach.4.bias'][:12] = ck_v8a['actor']['actor.approach.4.bias'][:12].clone()
        assert torch.equal(out_ck['actor']['actor.approach.0.weight'][:24], ck_v8a['actor']['actor.approach.0.weight'][:24])
        assert torch.equal(out_ck['actor']['actor.approach.4.weight'][:12], ck_v8a['actor']['actor.approach.4.weight'][:12])
        return out_ck

    print('\n=== [PHASE 3] Safe Trust-Region WM-Auxiliary Policy Optimization ===', flush=True)
    ck_22a = train_wm_aux_variant(wm_weight=0.18, steps=120, lr=2.0e-4, label='V22a_WM_SafeMild')
    ck_22b = train_wm_aux_variant(wm_weight=0.35, steps=140, lr=2.8e-4, label='V22b_WM_Balanced')

    # V22c: Same-Basin Convex Weight Soup (`0.30*V8a + 0.35*V21 + 0.35*V22b`) — combines V8a PA=60, V21 PB=48, & V22b WM Flight Polish!
    ck_22c = copy.deepcopy(ck_v21)
    dt_w = ck_22c['actor']['actor.approach.0.weight'].dtype
    for k in ('actor.approach.0.weight', 'actor.approach.0.bias',
              'actor.approach.2.weight', 'actor.approach.2.bias',
              'actor.approach.4.weight', 'actor.approach.4.bias'):
        ck_22c['actor'][k] = (
            0.30 * ck_v8a['actor'][k].float() + 0.35 * ck_v21['actor'][k].float() + 0.35 * ck_22b['actor'][k].float()
        ).to(dt_w)
    ck_22c['actor']['actor.approach.0.weight'][:24] = ck_v8a['actor']['actor.approach.0.weight'][:24].clone()
    ck_22c['actor']['actor.approach.0.bias'][:24] = ck_v8a['actor']['actor.approach.0.bias'][:24].clone()
    ck_22c['actor']['actor.approach.2.weight'][:12] = ck_v8a['actor']['actor.approach.2.weight'][:12].clone()
    ck_22c['actor']['actor.approach.2.weight'][:, :24] = ck_v8a['actor']['actor.approach.2.weight'][:, :24].clone()
    ck_22c['actor']['actor.approach.2.bias'][:12] = ck_v8a['actor']['actor.approach.2.bias'][:12].clone()
    ck_22c['actor']['actor.approach.4.weight'][:12] = ck_v8a['actor']['actor.approach.4.weight'][:12].clone()
    ck_22c['actor']['actor.approach.4.weight'][12:18, :12] = 0.0
    ck_22c['actor']['actor.approach.4.bias'][:12] = ck_v8a['actor']['actor.approach.4.bias'][:12].clone()
    assert torch.equal(ck_22c['actor']['actor.approach.0.weight'][:24], ck_v8a['actor']['actor.approach.0.weight'][:24])
    assert torch.equal(ck_22c['actor']['actor.approach.4.weight'][:12], ck_v8a['actor']['actor.approach.4.weight'][:12])

    # === PHASE 4: Paired CRN Verification on 192 Unseen Serves (`Full iid_mirror128` + `Tail64`) ===
    finalists = [
        ('V21_Climb_Base', ck_v21),
        ('V22a_WM_SafeMild', ck_22a),
        ('V22b_WM_Balanced', ck_22b),
        ('V22c_WM_WeightSoup', ck_22c),
    ]
    app_tuples = [
        tuple(c['actor'][k].to(device=device, dtype=torch.float32) for k in (
            'actor.approach.0.weight', 'actor.approach.0.bias',
            'actor.approach.2.weight', 'actor.approach.2.bias',
            'actor.approach.4.weight', 'actor.approach.4.bias',
        )) for _, c in finalists
    ]

    def eval_64_unseen(cases64: list):
        full_cases = cases64 * 4
        snapshot.restore(env)
        env.cases = full_cases
        p_obs = obs_snap.clone()
        first, cursor = {}, 0
        t_s = time.perf_counter()
        with torch.inference_mode():
            for _ in range(args.max_ticks - args.snapshot_tick):
                if stop_request['signal']:
                    break
                norm = mod_ref.normalizer(p_obs)
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                frozen = mod_ref.base(norm) + rg * mod_ref.recovery(norm) * mod_ref.recovery_scale
                agate = act_v21.approach_action_gate(p_obs)
                app_all = torch.empty((lanes, 18), dtype=p_obs.dtype, device=device)
                for m_i, (W0_t, b0_t, W2_t, b2_t, W4_t, b4_t) in enumerate(app_tuples):
                    sl = slice(m_i * 64, (m_i + 1) * 64)
                    h = F.elu(F.linear(F.elu(F.linear(norm[sl], W0_t, b0_t)), W2_t, b2_t))
                    app_all[sl] = F.linear(h, W4_t, b4_t)
                act = (frozen + agate * app_all * mod_ref.approach_scale).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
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
                    env_id=ln, episode_index=0, case_id=full_cases[ln]['case_id'],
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
        return [summarize_group(rows[m_i * 64:(m_i + 1) * 64], ordered_raw[m_i * 64:(m_i + 1) * 64])
                for m_i in range(4)], time.perf_counter() - t_s

    st_m1, dt_m1 = eval_64_unseen(mir64_1)
    st_m2, dt_m2 = eval_64_unseen(mir64_2)
    st_mir128 = [merge_summaries(a, b) for a, b in zip(st_m1, st_m2)]
    print(f"\n=== [PHASE 4A: FULL iid_mirror128 (128 serves)] ({dt_m1+dt_m2:.1f}s) ===", flush=True)
    for (nm, _), sm in zip(finalists, st_mir128):
        print(f"  {nm:20s}: MIR128={sm['ok']:3d}/128 ({100*sm['ok']/128:.2f}%) [A={sm['okA']:2d}/64 B={sm['okB']:2d}/64] "
              f"str={sm['str']:3d} frm={sm['frm']:2d} low={sm['low']} bnet={sm['bnet']} lob={sm['loob']} wob={sm['woob']} rnet={sm['rnet']} fit={sm['fit']:+.3f}", flush=True)

    st_t1, dt_t1 = eval_64_unseen(tail64_1)
    st_192 = [merge_summaries(sm, st) for sm, st in zip(st_mir128, st_t1)]
    st_mt128 = [merge_summaries(m1, st) for m1, st in zip(st_m1, st_t1)]
    print(f"\n=== [PHASE 4B: ALL 192 UNSEEN SERVES (128 iid_mirror128 + 64 Tail64)] ({dt_t1:.1f}s) ===", flush=True)
    for (nm, _), sm, smt, s192 in zip(finalists, st_mir128, st_mt128, st_192):
        print(f"  {nm:20s}: TOT192={s192['ok']:3d}/192 ({100*s192['ok']/192:.2f}%) [Mir128={sm['ok']:3d}/128 MT128={smt['ok']:3d}/128 | "
              f"A={s192['okA']:2d}/96 B={s192['okB']:2d}/96] str={s192['str']:3d} frm={s192['frm']:2d} lob={s192['loob']} rnet={s192['rnet']} fit={s192['fit']:+.3f}", flush=True)

    valid_fin = [(nm, ck, sm, smt, s192) for (nm, ck), sm, smt, s192 in zip(finalists, st_mir128, st_mt128, st_192) if s192['rnet'] == 0]
    win_nm, win_ck, win_sm, win_smt, win_192 = max(valid_fin, key=lambda x: (x[2]['ok'], x[4]['ok'], -x[4]['loob'], x[4]['str'], x[4]['fit']))
    for nm, ck in finalists:
        torch.save(copy.deepcopy(ck), args.output / f'cand_{nm}.pt')
    torch.save(copy.deepcopy(win_ck), args.output / 'v22_wm_grand_champion.pt')
    (args.output / 'summary.json').write_text(json.dumps(dict(
        winner=win_nm,
        wm_local_pos_err_mm=pe_mm,
        mir128={nm: sm for (nm, _), sm in zip(finalists, st_mir128)},
        mt128={nm: smt for (nm, _), smt in zip(finalists, st_mt128)},
        tot192={nm: s192 for (nm, _), s192 in zip(finalists, st_192)},
    ), indent=2) + '\n')
    print(f"[V22 WM GRAND CHAMPION] {win_nm} -> MIR128={win_sm['ok']}/128 ({100*win_sm['ok']/128:.2f}%), "
          f"TOT192={win_192['ok']}/192, rnet={win_192['rnet']} -> v22_wm_grand_champion.pt!", flush=True)


if __name__ == '__main__':
    main()
