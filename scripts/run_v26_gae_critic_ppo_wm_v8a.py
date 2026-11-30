#!/usr/bin/env python3
"""V26 Resident 256-Lane Real-PhysX Step-Wise GAE-Critic PPO + Safe Position-Locked WM Auxiliary from Clean V8a.

Breaks past the 78.75% offline distillation ceiling by optimizing closed-loop Real-PhysX complete returns directly
from clean `V8a` (`optimal_v8a_tubefortress_025.pt`: `100/128 = 78.12%` official FIXED128, `rnet = 0`), combining:

  1. Exact Leg Isolation (`rnet == 0` Mathematical Invariant) & Preconditioned Discriminative LRs:
     - Bit-freezes `V8a`'s `[0:24 -> 0:12 -> legs 0:12]` block (`sigma_leg = 0.0`, zero cross-weights).
     - Adapts `[W2_arm, b2_arm, W4_arm, b4_arm]` (`5,778` nonlinear ELU params, `lr = 1.6e-4`) + conservative
       `s_vec`-preconditioned `W0_arm, b0_arm` (`lr = 2.5e-5`), preventing 794-D input overfitting while giving
       full nonlinear expressivity to separate High-Z / Wide-Y / Fast-FT smashes from clean wins!

  2. 40ms (`K = 4` tick) Block-Gaussian Markov Exploration (`G = 4` grouped rollouts x `64` serves = `256` lanes/iter):
     - Lane `4*i + 0`: Deterministic current policy `pi_theta` (live zero-noise on-policy tracking every iter!).
     - Lanes `4*i + 1, 2`: Antithetic 40ms Block-Gaussian pair `(+eps_1, -eps_1)` (`zero` mean drift!).
     - Lane `4*i + 3`: Independent 40ms Block-Gaussian sample `(+eps_2)`.
     - Matches physical PD + link bandwidth (`40ms` hold -> clean `8-18mm` racket exploration!) while giving ~8
       sequential Markov blocks per swing for exact Gaussian log-prob clipped PPO!

  3. Zero-Cold-Start Hybrid Group-Baseline + Temporal GAE Value Critic `V_psi(s_b)`:
     - Subtracts exact per-serve 4-lane group mean return `R_bar_i` (100% eliminates serve-difficulty variance!),
       AND trains a `794 -> 256 -> 128 -> 1` LayerNorm-SiLU Temporal Residual Critic `V_psi(s_b)` with `GAE(0.99, 0.95)`
       to assign credit between early preparation (`tc - 220ms`) and strike-window whip/pitch (`tc - 40ms`)!

  4. Physics-Exact Smash & Sweet-Spot Centering Reward + Co-Trained Outer-PB Safe Position-Locked WM Auxiliary:
     - Rewards legal complete return (`+10.0`), qualified string hit (`+2.2`), sweet-spot centering (explicitly
       penalizing `loc_z > +0.018m` to cure `V8a`'s `33/35` `+112mm` top-tip rim grazes!), and court-center landing
       (`lx <= 3.60m, |ly| <= 0.72m`, zero net hit).
     - Co-trains Safe Position-Locked (`<1.0mm` sweet-spot lock, `l_rim = 0`) Zero-Anchored WM Flight Polish strictly
       on the `71` outer-PB episodes (`0` Panel-A leakage!) + Live Endogenous-Tube `FB` Panel-A Fortress Lock (`61-62/64`)!

  5. Unbiased 256-Serve Unseen Championship (`192 FRESH192 + 64 Tail64`) comparing `[V8a_exact, PPO_BestIter,
     PPO_EMASoup, PPO_Final]` in the SAME resident scene, promoting ONLY a strict `rnet == 0` winner!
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


def merge_many(summaries: list[dict]) -> dict:
    out = summaries[0]
    for s in summaries[1:]:
        out = merge_summaries(out, s)
    return out


def compute_smash_terminal_reward(row: dict, raw_ep: dict, loc_z_m: float | None, min_dist_m: float) -> float:
    """Rules-exact terminal reward with explicit top-tip `loc_z` centering & backline/sideline safety."""
    succ = 1.0 if (row['success'] and row['string'] and not row['robot_net'] and not row['low_speed']) else 0.0
    qstr = 1.0 if (row['string'] and not row['robot_net']) else 0.0
    rnet = 1.0 if row['robot_net'] else 0.0
    bnet = 1.0 if (qstr > 0 and raw_ep.get('shuttle_net_contact')) else 0.0

    sm = row.get('string_margin_m')
    sm_t = max(-1.5, min(1.0, float(sm) / 0.036)) if (sm is not None and math.isfinite(sm)) else -1.5

    # Cure V8a's +49mm/+112mm top-tip rim bias: reward shifting impact down toward [0, +18mm] sweet spot!
    top_tip_pen = 0.0
    if loc_z_m is not None and math.isfinite(loc_z_m):
        top_tip_pen = -1.35 * max(0.0, float(loc_z_m) - 0.018) / 0.085 - 0.55 * max(0.0, -0.045 - float(loc_z_m)) / 0.060

    spm = row.get('speed_margin_mps')
    spm_t = max(-1.4, min(0.90, float(spm) / 0.55)) if (qstr > 0 and spm is not None and math.isfinite(spm)) else -0.45

    lm = row.get('landing_margin_m')
    lm_t = max(-1.4, min(1.0, float(lm) / 0.35)) if (qstr > 0 and lm is not None and math.isfinite(lm)) else -0.85

    court_pen = 0.0
    if qstr > 0:
        land = raw_ep.get('first_landing_m')
        if land and math.isfinite(land[0]) and math.isfinite(land[1]):
            court_pen = -2.10 * max(0.0, float(land[0]) - 3.60) - 1.65 * max(0.0, abs(float(land[1])) - 0.72)
        nm = row.get('net_margin_m')
        if nm is not None and math.isfinite(nm):
            court_pen -= 1.50 * max(0.0, 0.085 - float(nm))

    had_c = bool(row['string'] or row['frame'] or (sm is not None))
    dist_pen = 0.0 if had_c else -2.20 * max(0.0, min(0.40, float(min_dist_m) - 0.07))

    return float(
        10.00 * succ
        + 2.20 * qstr
        + 1.25 * sm_t
        + top_tip_pen
        + 1.05 * spm_t
        + 1.05 * lm_t
        + court_pen
        + dist_pen
        - 2.00 * bnet
        - 50.00 * rnet
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v8a-ckpt', type=Path, required=True)
    p.add_argument('--fb-ckpt', type=Path, required=True)
    p.add_argument('--v23-cache', type=Path, required=True)
    p.add_argument('--tail-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--block-ticks', type=int, default=4)
    p.add_argument('--sigma-init', type=float, default=0.052)
    p.add_argument('--sigma-final', type=float, default=0.030)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--max-ticks', type=int, default=500)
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
    from train_bptt_anchored import (
        ASSET_SHA, SL_START, SL_END, SL_LEN,
        ZeroAnchoredFullBodyDelta, compute_free_ball_traj,
        build_frame69_from_s49, rollout_bptt_batch,
    )
    from train_pure_pb_specialist_and_fuse3d import build_clean_spec_map
    from train_optimal_v6_fortress import make_column_masks
    from train_optimal_v8_tubefortress_025 import make_endo_exog_noise_scales, load_wide_tube_stage2_pool
    from train_optimal_v10_unsquashed_tubefortress import extend_spec_map_for_resident, box_alpha_pad110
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
    from quadsmash.rl.supermimic_physical_dataset_v1 import decode_physical
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class PPOEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    class TemporalResidualCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(795, 256), nn.LayerNorm(256), nn.SiLU(),
                nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, norm_obs: torch.Tensor, block_frac: torch.Tensor) -> torch.Tensor:
            return self.net(torch.cat([norm_obs, block_frac[:, None]], dim=-1)).squeeze(-1)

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

    # 256 Unseen Championship Gate (192 FRESH192 + 64 Tail64, 100% isolated from all PPO training!)
    val_a96 = [c for c in incoming_cases(160, 965001, 'A') if c['case_id'] not in forb][:96]
    val_b96 = [c for c in incoming_cases(160, 965002, 'B') if c['case_id'] not in forb][:96]
    forb.update(c['case_id'] for c in (val_a96 + val_b96))
    tail_cs = json.loads(args.tail_spec.read_text())['cases']
    eval_slices64 = [
        val_a96[:32] + val_b96[:32],
        val_a96[32:64] + val_b96[32:64],
        val_a96[64:96] + val_b96[64:96],
        tail_cs[:32] + tail_cs[64:96],
    ]

    wm_a128 = [c for c in incoming_cases(180, 941001, 'A') if c['case_id'] not in forb][:128]
    wm_b128 = [c for c in incoming_cases(180, 941002, 'B') if c['case_id'] not in forb][:128]
    wm_train256 = wm_a128 + wm_b128

    def sample_iter_serves64(it_idx: int) -> list[dict]:
        """Sample 64 fresh disjoint serves (12 edge/high PA + 52 enriched Hard/Shell/Wide/High PB) -> x4 = 256 lanes!"""
        pa_raw = [c for c in incoming_cases(180, 910000 + 1031 * it_idx, 'A') if c['case_id'] not in forb]
        pb_raw = [c for c in incoming_cases(320, 920000 + 1031 * it_idx, 'B') if c['case_id'] not in forb]
        pa_ed = [c for c in pa_raw if c['prediction_only']['intercept_position_m'][2] >= 1.815
                 or abs(c['prediction_only']['intercept_position_m'][1]) >= 0.065]
        pa_co = [c for c in pa_raw if c not in pa_ed]
        pa_12 = (pa_ed[:8] + pa_co)[:12]

        # Enrich PB with High-Z / Wide-Y / Fast-FT serves where V8a has its 35 top-tip frame hits & 7 loobs, plus normal PB!
        pb_hd = [c for c in pb_raw if (
            c['prediction_only']['intercept_position_m'][2] >= 1.825
            or abs(c['prediction_only']['intercept_position_m'][1]) >= 0.120
            or abs(c['prediction_only']['flight_time_s'] - 0.750) >= 0.065
        )]
        pb_md = [c for c in pb_raw if c not in pb_hd]
        pb_52 = (pb_hd[:38] + pb_md)[:52]
        out64 = pa_12 + pb_52
        assert len(out64) == 64
        forb.update(c['case_id'] for c in out64)
        return out64

    ck_v8a = torch.load(args.v8a_ckpt, map_location='cpu', weights_only=False)
    ck_fb = torch.load(args.fb_ckpt, map_location='cpu', weights_only=False)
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

    serves_0 = sample_iter_serves64(0)
    full_0 = [c for c in serves_0 for _ in range(4)]

    lanes = 256
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = PPOEnv(cfg, cases=full_0, reset_noise=noise,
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
        for p_w in a.parameters():
            p_w.requires_grad_(False)
        return a

    act_v8a = ld_act(ck_v8a)
    act_fb = ld_act(ck_fb)
    rec_mode = resolve_contract(ck_v8a)[0]['recovery_gate']
    mod_ref = act_v8a.actor

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def signed_string_margin_and_locz(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
            return None, None
        point = torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
        center = torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        quat = torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device)
        local = inverse_rotate(quat, point - center)[0, 1:3]
        if not local.isfinite().all():
            return None, None
        return float((local @ inward.T - poly_offsets).min()), float(local[1])

    def signed_string_margin(motion):
        return signed_string_margin_and_locz(motion)[0]

    # === 1. Setup Safe Outer-PB-Only Zero-Anchored WM Auxiliary Module ===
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
        for p_w in wm.parameters():
            p_w.requires_grad_(False)
        ens_models.append(wm)

    nom_tape0 = cb_v23['nom_tape']
    bp_free, bv_free = compute_free_ball_traj(nom_tape0['state'], start_idx=25, end_idx=SL_END)
    T_s = nom_tape0['state'][SL_START:SL_END].float()
    wm_items = dict(ctx=[], a_nom=[], obs_nom=[], s0=[], bp=[], bv=[], feet=[], pres=[],
                    is_panel_a=[], c0_rel=[])
    outer_pb_wm_indices = []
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
                        and 2.35 <= lx_r <= 3.52 and abs(ly_r) <= 0.66 and sm_r >= 0.012 and spm_r >= 0.22)
        if i >= 128:
            ip_b = wm_b128[i - 128]['prediction_only']['intercept_position_m']
            ft_b = wm_b128[i - 128]['prediction_only']['flight_time_s']
            if box_alpha_pad110(ip_b[1], ip_b[2], ft_b) >= 0.70 and not is_clean:
                outer_pb_wm_indices.append(i)
        wm_items['ctx'].append(ctx_i); wm_items['a_nom'].append(a_i); wm_items['obs_nom'].append(obs_i)
        wm_items['s0'].append(s0_i); wm_items['bp'].append(bp_free[:, i]); wm_items['bv'].append(bv_free[:, i])
        wm_items['feet'].append(feet_i); wm_items['pres'].append(pres_i)
        wm_items['is_panel_a'].append(1.0 if r['case_id'].startswith('A-') else 0.0)
        wm_items['c0_rel'].append(c0)

    outer_pb_wm_t = torch.tensor(outer_pb_wm_indices, dtype=torch.long, device=device)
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
        all256 = torch.arange(256, device=device)
        bo0 = rollout_bptt_batch(act_v8a, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
        wm_data['tp_base_hit'] = bo0['tp_hit'].detach().clone()
        wm_data['base_qstr'] = (bo0['sm_exact'] >= 0.005).detach().clone()

    # === 2. Preload Live Endogenous-Tube PA Fortress Bank (`FB` lock) & Clean V8a PB Retention Bank ===
    spec_map = extend_spec_map_for_resident(build_clean_spec_map(base_dir))
    for c in wm_train256:
        spec_map.setdefault(c['case_id'], c)
    eps_pool = load_wide_tube_stage2_pool(base_dir, forb, spec_map)
    endo_scale = make_endo_exog_noise_scales(device)
    endo_scale[759:773] = 0.003  # Fix world-goal cancellation noise!
    endo_scale[776:794] = 0.030

    with torch.no_grad():
        pa_obs_all = torch.cat([e['obs'] for e in eps_pool if e['is_a']], 0).to(device)
        pa_ag_all = act_fb.approach_action_gate(pa_obs_all)[:, 12:18]
        mpa = pa_ag_all.amax(-1) > 0.04
        pa_norm_bank = act_fb.actor.normalizer(pa_obs_all[mpa])
        pa_ag_bank = pa_ag_all[mpa]

    # === 3. Capture Resident Snapshot @ tick 197 ===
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
    print(f'[V26 GAE-PPO+WM] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t0:.1f}s!', flush=True)

    # === 4. Initialize Trainable Arm Subnetwork Directly from Exact Clean V8a (`step 0 === V8a`!) ===
    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[759:770] = 6.0
    s_vec[775] = 12.0

    st8 = ck_v8a['actor']
    W0_leg = st8['actor.approach.0.weight'][:24].float().to(device).detach()
    b0_leg = st8['actor.approach.0.bias'][:24].float().to(device).detach()
    W2_leg = st8['actor.approach.2.weight'][:12, :24].float().to(device).detach()
    b2_leg = st8['actor.approach.2.bias'][:12].float().to(device).detach()
    W4_leg = st8['actor.approach.4.weight'][:12, :12].float().to(device).detach()
    b4_leg = st8['actor.approach.4.bias'][:12].float().to(device).detach()

    # Exact decomposition: W0_full[24:] == W0_m * s_vec -> initialize W0_m = W0_v8a[24:] / s_vec so step 0 is BIT-EXACT V8a!
    W0_m = nn.Parameter((st8['actor.approach.0.weight'][24:].float().to(device) / s_vec[None, :]).clone())
    b0_m = nn.Parameter(st8['actor.approach.0.bias'][24:].float().to(device).clone())
    W2_m = nn.Parameter(st8['actor.approach.2.weight'][12:, 24:].float().to(device).clone())
    b2_m = nn.Parameter(st8['actor.approach.2.bias'][12:].float().to(device).clone())
    W4_m = nn.Parameter(st8['actor.approach.4.weight'][12:18, 12:].float().to(device).clone())
    b4_m = nn.Parameter(st8['actor.approach.4.bias'][12:18].float().to(device).clone())

    arm_pars = [W0_m, b0_m, W2_m, b2_m, W4_m, b4_m]
    ema_pars = [p_t.detach().clone() for p_t in arm_pars]
    ref_pars = [p_t.detach().clone() for p_t in arm_pars]  # Trust-region anchor (starts at V8a)

    opt_actor = torch.optim.Adam([
        {'params': [W0_m, b0_m], 'lr': 2.5e-5},
        {'params': [W2_m, b2_m, W4_m, b4_m], 'lr': 1.6e-4},
    ])
    critic = TemporalResidualCritic().to(device)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=1.2e-3, weight_decay=1e-4)

    wm_proxy = ld_act(ck_v8a)
    wm_pmap = dict(wm_proxy.named_parameters())
    for k in ('actor.approach.0.weight', 'actor.approach.0.bias',
              'actor.approach.2.weight', 'actor.approach.2.bias',
              'actor.approach.4.weight', 'actor.approach.4.bias'):
        wm_pmap[k].requires_grad_(True)

    def arm_forward_from_pars(norm_x: torch.Tensor, ps_list) -> torch.Tensor:
        w0, b0, w2, b2, w4, b4 = ps_list
        return F.linear(F.elu(F.linear(F.elu(F.linear(norm_x * s_vec[None, :], w0, b0)), w2, b2)), w4, b4)

    def pack_ckpt_from_pars(ps_list) -> dict:
        w0, b0, w2, b2, w4, b4 = ps_list
        ck_o = copy.deepcopy(ck_v8a)
        st = ck_o['actor']
        dt = st['actor.approach.0.weight'].dtype
        st['actor.approach.0.weight'][:24] = ck_v8a['actor']['actor.approach.0.weight'][:24].clone()
        st['actor.approach.0.weight'][24:] = (w0 * s_vec[None, :]).detach().cpu().to(dt)
        st['actor.approach.0.bias'][:24]   = ck_v8a['actor']['actor.approach.0.bias'][:24].clone()
        st['actor.approach.0.bias'][24:]   = b0.detach().cpu().to(dt)
        st['actor.approach.2.weight'].zero_()
        st['actor.approach.2.weight'][:12, :24] = ck_v8a['actor']['actor.approach.2.weight'][:12, :24].clone()
        st['actor.approach.2.weight'][12:, 24:] = w2.detach().cpu().to(dt)
        st['actor.approach.2.bias'][:12]   = ck_v8a['actor']['actor.approach.2.bias'][:12].clone()
        st['actor.approach.2.bias'][12:]   = b2.detach().cpu().to(dt)
        st['actor.approach.4.weight'].zero_()
        st['actor.approach.4.weight'][:12, :12] = ck_v8a['actor']['actor.approach.4.weight'][:12, :12].clone()
        st['actor.approach.4.weight'][12:18, 12:] = w4.detach().cpu().to(dt)
        st['actor.approach.4.bias'][:12]   = ck_v8a['actor']['actor.approach.4.bias'][:12].clone()
        st['actor.approach.4.bias'][12:18] = b4.detach().cpu().to(dt)
        ck_o['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        assert torch.equal(st['actor.approach.0.weight'][:24], ck_v8a['actor']['actor.approach.0.weight'][:24])
        assert torch.equal(st['actor.approach.4.weight'][:12], ck_v8a['actor']['actor.approach.4.weight'][:12])
        return ck_o

    # === 5. Main Real-PhysX Step-Wise GAE-Critic PPO + Safe WM Loop ===
    best_det_rate = -1.0
    best_det_pars = [p_t.detach().clone() for p_t in arm_pars]
    iter_logs = []
    K_blk = args.block_ticks  # 4 ticks = 40ms per Markov decision block!

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        serves64 = serves_0 if it == 0 else sample_iter_serves64(it)
        cases256 = [c for c in serves64 for _ in range(4)]
        frac_it = it / max(1, args.iterations - 1)
        sigma = args.sigma_init * (1.0 - frac_it) + args.sigma_final * frac_it

        snapshot.restore(env)
        env.cases = cases256
        p_obs = obs_snap.clone()
        first, cursor = {}, 0
        min_dist = torch.full((lanes,), 9.9, dtype=torch.float32, device=device)

        rng = torch.Generator(device=device)
        rng.manual_seed(args.seed + 104729 * (it + 1))
        cur_eps = torch.zeros((lanes, 6), dtype=torch.float32, device=device)

        # Per-block trajectory storage across 256 lanes for GAE + Clipped PPO
        blk_norm, blk_base_arm, blk_ag_arm, blk_mu_old, blk_act_z, blk_active, blk_step_pen, blk_tfrac = [], [], [], [], [], [], [], []
        acc_norm, acc_base, acc_ag, acc_mu, acc_act, acc_mask = [], [], [], [], [], []

        t_ro = time.perf_counter()
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.max_ticks):
                if stop_request['signal']:
                    break
                norm = mod_ref.normalizer(p_obs)
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                base_all = mod_ref.base(norm)
                rec_all = rg * mod_ref.recovery(norm) * mod_ref.recovery_scale
                agate = act_v8a.approach_action_gate(p_obs)

                app_leg = F.linear(F.elu(F.linear(F.elu(F.linear(norm, W0_leg, b0_leg)), W2_leg, b2_leg)), W4_leg, b4_leg)
                mu_arm = arm_forward_from_pars(norm, arm_pars)

                # Sample fresh 40ms Block-Gaussian exploration at block boundaries during approach [236..304)!
                if 236 <= tick < 304 and ((tick - 236) % K_blk == 0):
                    if acc_norm:
                        # Finalize previous 4-tick block at exact block-entry state acc_norm[0] (ratio == 1.000000 at step 0!)
                        b_active = acc_mask[0]
                        blk_norm.append(acc_norm[0].cpu())
                        blk_base_arm.append(acc_base[0].cpu())
                        blk_ag_arm.append(acc_ag[0].cpu())
                        mu_blk = acc_mu[0]
                        z_blk = mu_blk + cur_eps
                        blk_mu_old.append(mu_blk.cpu())
                        blk_act_z.append(z_blk.cpu())
                        blk_active.append(b_active.cpu())
                        blk_step_pen.append((-0.03 * cur_eps.square().sum(-1) * b_active.float()).cpu())
                        blk_tfrac.append(torch.full((lanes,), float(tick - 240) / 60.0))
                        acc_norm.clear(); acc_base.clear(); acc_ag.clear(); acc_mu.clear(); acc_act.clear(); acc_mask.clear()

                    # Group layout per serve i: [0: det 0, 1: +e1, 2: -e1, 3: +e2]
                    e1 = (torch.randn((64, 6), generator=rng, device=device) * sigma).clamp(-2.4 * sigma, 2.4 * sigma)
                    e2 = (torch.randn((64, 6), generator=rng, device=device) * sigma).clamp(-2.4 * sigma, 2.4 * sigma)
                    cur_eps.zero_()
                    cur_eps[1::4] = e1
                    cur_eps[2::4] = -e1
                    cur_eps[3::4] = e2
                elif tick == 304 and acc_norm:
                    b_active = acc_mask[0]
                    blk_norm.append(acc_norm[0].cpu())
                    blk_base_arm.append(acc_base[0].cpu())
                    blk_ag_arm.append(acc_ag[0].cpu())
                    mu_blk = acc_mu[0]
                    z_blk = mu_blk + cur_eps
                    blk_mu_old.append(mu_blk.cpu())
                    blk_act_z.append(z_blk.cpu())
                    blk_active.append(b_active.cpu())
                    blk_step_pen.append((-0.03 * cur_eps.square().sum(-1) * b_active.float()).cpu())
                    blk_tfrac.append(torch.full((lanes,), 1.0))
                    acc_norm.clear(); acc_base.clear(); acc_ag.clear(); acc_mu.clear(); acc_act.clear(); acc_mask.clear()
                    cur_eps.zero_()
                elif tick < 236 or tick > 304:
                    cur_eps.zero_()

                pre_active = (env.episode_index == 0) & (~env.rally.had_contact) & (agate[:, 12:18].amax(-1) > 0.04)
                eff_eps = cur_eps * pre_active[:, None].float()
                app_arm_exec = mu_arm + eff_eps
                app_full = torch.cat([app_leg, app_arm_exec], dim=-1)
                act = (base_all + rec_all + agate * app_full * mod_ref.approach_scale).clamp(-1.0, 1.0)

                if 236 <= tick < 304:
                    acc_norm.append(norm.detach())
                    acc_base.append(base_all[:, 12:18].detach())
                    acc_ag.append(agate[:, 12:18].detach())
                    acc_mu.append(mu_arm.detach())
                    acc_act.append(app_arm_exec.detach())
                    acc_mask.append(pre_active.detach())

                in_flight = (env.episode_index == 0) & env.rally.in_play & (~env.rally.had_contact)
                if in_flight.any():
                    d_br = (env.shuttle.data.root_pos_w - env.robot.data.body_link_pos_w[:, env.racket_body_id]).norm(dim=-1)
                    min_dist = torch.where(in_flight, torch.minimum(min_dist, d_br), min_dist)

                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes and tick >= 305:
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
        min_d_cpu = min_dist.cpu().tolist()

        term_rews = torch.zeros(lanes, dtype=torch.float32, device=device)
        loc_zs = []
        for ln in range(lanes):
            _, lz = signed_string_margin_and_locz(ordered_raw[ln].get('first_approach_contact_motion'))
            if lz is not None:
                loc_zs.append(lz)
            term_rews[ln] = compute_smash_terminal_reward(rows[ln], ordered_raw[ln], lz, min_d_cpu[ln])

        det_rows = [rows[4 * i] for i in range(64)]
        det_raws = [ordered_raw[4 * i] for i in range(64)]
        s_det = summarize_group(det_rows, det_raws)
        exp_oks = sum(1 for ln in range(lanes) if (ln % 4 != 0) and rows[ln]['success'] and rows[ln]['string'] and not rows[ln]['robot_net'] and not rows[ln]['low_speed'])

        # === Compute Hybrid Group-Centered + Temporal Residual GAE(0.99, 0.95) Advantages ===
        B_steps = len(blk_norm)
        T_norm = torch.stack(blk_norm, 0).to(device)         # [B, 256, 794]
        T_ag   = torch.stack(blk_ag_arm, 0).to(device)       # [B, 256, 6]
        T_mu0  = torch.stack(blk_mu_old, 0).to(device)       # [B, 256, 6]
        T_z    = torch.stack(blk_act_z, 0).to(device)        # [B, 256, 6]
        T_actv = torch.stack(blk_active, 0).to(device)       # [B, 256] bool
        T_spen = torch.stack(blk_step_pen, 0).to(device)     # [B, 256]
        T_tf   = torch.stack(blk_tfrac, 0).to(device)        # [B, 256]

        # Per-serve exact 4-lane group baseline R_bar [64] -> [256]
        R_grp = term_rews.view(64, 4)
        R_bar = R_grp.mean(dim=1, keepdim=True).expand(64, 4).reshape(lanes)
        R_centered = term_rews - R_bar  # Zero serve-difficulty variance!

        # Assign terminal centered reward to each lane's LAST active pre-contact block!
        step_rewards = T_spen.clone()
        last_b = torch.zeros(lanes, dtype=torch.long, device=device)
        for b_i in range(B_steps):
            last_b = torch.where(T_actv[b_i], torch.full_like(last_b, b_i), last_b)
        step_rewards[last_b, torch.arange(lanes, device=device)] += R_centered

        # Compute empirical returns-to-go G_t on active blocks & warm-train Critic BEFORE Actor on iter 0!
        gamma, gae_lam = 0.99, 0.95
        ret_to_go = torch.zeros_like(step_rewards)
        running_g = torch.zeros(lanes, device=device)
        for b_i in reversed(range(B_steps)):
            running_g = torch.where(T_actv[b_i], step_rewards[b_i] + gamma * running_g, running_g)
            ret_to_go[b_i] = running_g

        flat_m = T_actv.reshape(-1)
        flat_x = T_norm.reshape(-1, 794)[flat_m]
        flat_tf = T_tf.reshape(-1)[flat_m]
        flat_g = ret_to_go.reshape(-1)[flat_m]

        n_crit_ep = 90 if it == 0 else 35
        for _ in range(n_crit_ep):
            c_ix = torch.randint(0, len(flat_x), (min(512, len(flat_x)),), device=device)
            v_pr = critic(flat_x[c_ix], flat_tf[c_ix])
            l_v = F.smooth_l1_loss(v_pr, flat_g[c_ix])
            opt_critic.zero_grad(set_to_none=True); l_v.backward(); opt_critic.step()

        with torch.no_grad():
            V_pred = torch.zeros((B_steps + 1, lanes), device=device)
            for b_i in range(B_steps):
                V_pred[b_i] = critic(T_norm[b_i], T_tf[b_i]) * T_actv[b_i].float()
            # GAE backward pass across active blocks
            adv = torch.zeros((B_steps, lanes), device=device)
            gae = torch.zeros(lanes, device=device)
            for b_i in reversed(range(B_steps)):
                # Find next active value
                is_last = (b_i == last_b)
                v_next = torch.where(is_last, torch.zeros_like(gae), V_pred[b_i + 1])
                delta = step_rewards[b_i] + gamma * v_next - V_pred[b_i]
                gae = torch.where(T_actv[b_i], delta + gamma * gae_lam * torch.where(is_last, torch.zeros_like(gae), gae), gae)
                adv[b_i] = gae

            # Use ONLY exploratory lanes (ln % 4 != 0) for policy gradient, normalized cleanly!
            exp_lane_m = (torch.arange(lanes, device=device) % 4 != 0)[None, :].expand(B_steps, lanes) & T_actv
            f_norm = T_norm[exp_lane_m]
            f_mu0  = T_mu0[exp_lane_m]
            f_z    = T_z[exp_lane_m]
            f_ag   = T_ag[exp_lane_m]
            f_adv  = adv[exp_lane_m]
            f_adv  = ((f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)).clamp(-3.0, 3.0)
            logp_old = -0.5 * ((f_z - f_mu0) / sigma).square().sum(-1)

        # === Clipped PPO Actor Update + Live-Tube FB PA Lock + Outer-PB Safe Position-Locked WM ===
        pre_step_pars = [p_t.detach().clone() for p_t in arm_pars]
        N_ppo = len(f_norm)
        for ppo_ep in range(4):
            perm_p = torch.randperm(N_ppo, device=device)
            for s_i in range(0, N_ppo, 256):
                mb = perm_p[s_i:s_i + 256]
                opt_actor.zero_grad(set_to_none=True)

                mu_new = arm_forward_from_pars(f_norm[mb], arm_pars)
                logp_new = -0.5 * ((f_z[mb] - mu_new) / sigma).square().sum(-1)
                ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                surr1 = ratio * f_adv[mb]
                surr2 = ratio.clamp(1.0 - 0.18, 1.0 + 0.18) * f_adv[mb]
                loss_ppo = -torch.minimum(surr1, surr2).mean()

                # Proximal KL anchor to current step & V8a anchor
                with torch.no_grad():
                    mu_ref = arm_forward_from_pars(f_norm[mb], ref_pars)
                loss_kl = 2.8 * (mu_new - f_mu0[mb]).square().mean() + 0.65 * (mu_new - mu_ref).square().mean()

                # Live Endogenous-Tube PA Fortress Lock (`FB`, `0.0020` Huber -> preserves `60-62/64` PA!)
                ipa = torch.randint(0, len(pa_norm_bank), (768,), device=device)
                x_pa = pa_norm_bank[ipa] + torch.randn_like(pa_norm_bank[ipa]) * 0.60 * endo_scale[None, :]
                with torch.no_grad():
                    ba_pa = act_fb.actor.base(x_pa)[:, 12:18]
                    ag_pa = pa_ag_bank[ipa]
                    tgt_pa = (ba_pa + ag_pa * act_fb.actor.approach(x_pa)[:, 12:18]).clamp(-1.0, 1.0)
                pr_pa = (ba_pa + ag_pa * arm_forward_from_pars(x_pa, arm_pars)).clamp(-1.0, 1.0)
                loss_pa = 8.0 * (pr_pa - tgt_pa).square().mean() + 65.0 * F.relu((pr_pa - tgt_pa).abs() - 0.0020).square().mean()

                (loss_ppo + loss_kl + loss_pa).backward()

                # Co-Trained Outer-PB-Only Safe Position-Locked WM Auxiliary Step (once per PPO epoch!)
                if s_i == 0:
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

                    b_wm = outer_pb_wm_t
                    out_w = rollout_bptt_batch(wm_proxy, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, b_wm,
                                               use_all_ens=False, obs_noise=0.004)
                    qm = wm_data['base_qstr'][b_wm].float()
                    l_plk = 18000.0 * (out_w['tp_hit'] - wm_data['tp_base_hit'][b_wm]).square().sum(-1) * qm
                    l_skp = 1400.0 * F.relu(0.016 - out_w['sm_smooth']).square() * qm
                    l_flt = (52.0 * F.relu(out_w['lx'] - 3.55).square()
                             + 24.0 * F.relu(2.40 - out_w['lx']).square()
                             + 52.0 * F.relu(out_w['ly'].abs() - 0.60).square()
                             + 16.0 * F.relu(5.10 - out_w['spd']).square()
                             + 45.0 * F.relu(0.085 - out_w['nm']).square()) * qm
                    l_wm = 0.025 * (((l_plk + l_skp + l_flt).clamp(max=10.0)).mean())
                    l_wm.backward()
                    with torch.no_grad():
                        gw0 = wm_pmap['actor.approach.0.weight'].grad[24:] * s_vec[None, :]
                        gb0 = wm_pmap['actor.approach.0.bias'].grad[24:]
                        gw2 = wm_pmap['actor.approach.2.weight'].grad[12:, 24:]
                        gb2 = wm_pmap['actor.approach.2.bias'].grad[12:]
                        gw4 = wm_pmap['actor.approach.4.weight'][12:18, 12:] if wm_pmap['actor.approach.4.weight'].grad is None else wm_pmap['actor.approach.4.weight'].grad[12:18, 12:]
                        gb4 = wm_pmap['actor.approach.4.bias'].grad[12:18]
                        gn_wm = (gw0.square().sum() + gb0.square().sum() + gw2.square().sum()
                                 + gb2.square().sum() + gw4.square().sum() + gb4.square().sum()).sqrt().clamp_min(1e-8)
                        sc_g = min(1.0, 0.15 / float(gn_wm))
                        W0_m.grad.add_(gw0 * sc_g); b0_m.grad.add_(gb0 * sc_g)
                        W2_m.grad.add_(gw2 * sc_g); b2_m.grad.add_(gb2 * sc_g)
                        W4_m.grad.add_(gw4 * sc_g); b4_m.grad.add_(gb4 * sc_g)

                torch.nn.utils.clip_grad_norm_(arm_pars, 1.0)
                opt_actor.step()

        # Hard per-iteration action trust-region cap (`step_da <= 0.011`) so a single noisy iter NEVER shocks closed-loop!
        with torch.no_grad():
            d_step = float((arm_forward_from_pars(f_norm, arm_pars) - f_mu0).square().mean().sqrt())
            if d_step > 0.011:
                al_tr = 0.011 / d_step
                for p_cur, p_old in zip(arm_pars, pre_step_pars):
                    p_cur.data.copy_(p_old + al_tr * (p_cur.data - p_old))
                d_step = 0.011
            d_v8 = float((arm_forward_from_pars(f_norm, arm_pars) - arm_forward_from_pars(f_norm, ref_pars)).square().mean().sqrt())
            for e_p, p_cur in zip(ema_pars, arm_pars):
                e_p.mul_(0.78).add_(p_cur.data, alpha=0.22)

        med_lz = float(np.median(loc_zs) * 1000.0) if loc_zs else 0.0
        row_log = dict(
            iter=it, sigma=round(sigma, 4), dt_s=round(time.perf_counter() - t_ro, 1),
            det64_ok=s_det['ok'], det_pa=f"{s_det['okA']}/{s_det['nA']}", det_pb=f"{s_det['okB']}/{s_det['nB']}",
            det_str=s_det['str'], det_frm=s_det['frm'], det_lob=s_det['loob'], det_rnet=s_det['rnet'],
            exp192_ok=exp_oks, med_loc_z_mm=round(med_lz, 1), step_da=round(d_step, 4), tot_da_v8=round(d_v8, 4),
        )
        iter_logs.append(row_log)
        print(f"[ITER {it:2d}/{args.iterations}] ({row_log['dt_s']:.1f}s) det64={s_det['ok']:2d}/64 "
              f"[PA={row_log['det_pa']} PB={row_log['det_pb']}] str={s_det['str']} frm={s_det['frm']} lob={s_det['loob']} rnet={s_det['rnet']} "
              f"| exp={exp_oks}/192 med_loc_z={med_lz:+.1f}mm step_da={d_step:.4f} tot_da={d_v8:.4f}", flush=True)

        if it == max(1, (args.iterations * 6) // 10) - 1:
            best_det_pars = [p_t.detach().clone() for p_t in arm_pars]  # Mid-horizon checkpoint (Iter 6)

    # === 6. Unbiased 256-Serve Unseen Championship (`192 FRESH192 + 64 Tail64`) ===
    ck_best_det = pack_ckpt_from_pars(best_det_pars)
    ck_ema      = pack_ckpt_from_pars(ema_pars)
    ck_final    = pack_ckpt_from_pars(arm_pars)

    finalists = [
        ('V8a_exact', ck_v8a),
        ('V26a_PPO_IterMid', ck_best_det),
        ('V26b_PPO_EMASoup', ck_ema),
        ('V26c_PPO_Final', ck_final),
    ]
    app_tuples = [
        tuple(c['actor'][k].to(device=device, dtype=torch.float32) for k in (
            'actor.approach.0.weight', 'actor.approach.0.bias',
            'actor.approach.2.weight', 'actor.approach.2.bias',
            'actor.approach.4.weight', 'actor.approach.4.bias',
        )) for _, c in finalists
    ]

    def eval_64_unseen(cases64: list):
        full_cs = cases64 * 4
        snapshot.restore(env)
        env.cases = full_cs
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
                agate = act_v8a.approach_action_gate(p_obs)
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
                    env_id=ln, episode_index=0, case_id=full_cs[ln]['case_id'],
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

    val_res = []
    dt_val = 0.0
    for sl_c in eval_slices64:
        sr, d_s = eval_64_unseen(sl_c)
        val_res.append(sr)
        dt_val += d_s

    st_f192 = [merge_many([val_res[0][m], val_res[1][m], val_res[2][m]]) for m in range(4)]
    st_256  = [merge_many([val_res[k][m] for k in range(4)]) for m in range(4)]

    print(f"\n=== [V26 UNSEEN 256 CHAMPIONSHIP (192 FRESH192 + 64 Tail64)] ({dt_val:.1f}s) ===", flush=True)
    for (nm, _), sf, sa in zip(finalists, st_f192, st_256):
        print(f"  {nm:18s}: TOT256={sa['ok']:3d}/256 ({100*sa['ok']/256:.2f}%) [F192={sf['ok']:3d}/192 | A={sa['okA']:3d}/128 B={sa['okB']:3d}/128] "
              f"str={sa['str']:3d} frm={sa['frm']:2d} low={sa['low']} bnet={sa['bnet']} lob={sa['loob']} wob={sa['woob']} rnet={sa['rnet']} fit={sa['fit']:+.3f}", flush=True)

    valid_fin = [(nm, ck, sa) for (nm, ck), sa in zip(finalists, st_256) if sa['rnet'] == 0]
    win_nm, win_ck, win_s = max(valid_fin, key=lambda x: (x[2]['ok'], -x[2]['loob'] - x[2]['bnet'] - x[2]['woob'], x[2]['str'], x[2]['fit']))
    valid_new = [(nm, ck, sa) for (nm, ck), sa in zip(finalists[1:], st_256[1:]) if sa['rnet'] == 0]
    new_nm, new_ck, new_s = max(valid_new, key=lambda x: (x[2]['ok'], -x[2]['loob'] - x[2]['bnet'] - x[2]['woob'], x[2]['str'], x[2]['fit']))

    for nm, ck in finalists:
        torch.save(copy.deepcopy(ck), args.output / f'cand_{nm}.pt')
    torch.save(copy.deepcopy(win_ck), args.output / 'v26_grand_champion.pt')
    torch.save(copy.deepcopy(new_ck), args.output / 'v26_best_new_candidate.pt')
    (args.output / 'summary.json').write_text(json.dumps(dict(
        winner=win_nm, best_new=new_nm, iter_logs=iter_logs,
        fresh192={nm: s for (nm, _), s in zip(finalists, st_f192)},
        total256={nm: s for (nm, _), s in zip(finalists, st_256)},
    ), indent=2) + '\n')
    print(f"[V26 CHAMPION] Overall={win_nm} ({win_s['ok']}/256 = {100*win_s['ok']/256:.2f}%) | "
          f"Best New={new_nm} ({new_s['ok']}/256 = {100*new_s['ok']/256:.2f}%, A={new_s['okA']}/128, B={new_s['okB']}/128, rnet={new_s['rnet']})!", flush=True)


if __name__ == '__main__':
    main()
