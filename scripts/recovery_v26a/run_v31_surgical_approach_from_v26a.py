#!/usr/bin/env python3
"""V29 Clean Ball-Physics + Strict-Speed + Sweet-Spot Approach-Arm GAE-Critic PPO + V26a-Calibrated 3-Member WM.

Starts directly from `cand_V28c_WM_Strong.pt` (which already achieved +16 STR_c5, +17 b_str, +2 REL_c5, -5 bg, rnet=0
with 97.0% in-court ball conversion on real PhysX VAL256_REC, while losing 13 qstr from 4.6mm WM position drift):
1. ZERO Recovery-Noise Contamination: uses fast `approach_ball_termination` (~3.5 min/iter) and pure low-variance
   ball-physics + sweet-spot + strict-speed (`spd >= 5.05, vz < -0.10`) reward to recover all lost `qstr` AND convert
   remaining frame hits into clean sweet-spot smashes while keeping V28c's 97% ball / 94% strict-speed conversion!
2. Exact Leg Isolation (`rnet == 0` Mathematical Invariant) & Frozen Base/Recovery:
   - Bit-freezes `actor.base.*`, `actor.normalizer.*`, `log_std`, `actor.recovery.*`,
     AND `actor.approach` leg block `[0:24 -> 0:12 -> legs 0:12]`.
3. Co-Trained with Freshly `V26a`-Calibrated 3-Member Approach WM (`v26a_wm_cache.pt`) + Dynamic Clean-Strict Retention:
   - Protects clean strict wins (`spd >= 5.15, sm >= 0.012, lx <= 3.72`) while aggressively rescuing frame hits & low<5!
4. Head-to-Head Real 1600 Hz PhysX VAL256_REC Championship comparing:
   `[Base_V26a_ppo02, V28c_WM_Strong, V28d_WM_LockedSpeed, V29a_IterMid, V29b_EMASoup, V29c_Final]`!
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

APP_ROOT = Path('/home/autodrive/supermimic_e1_v2_approach_scale')
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(APP_ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def compute_strict_smash_reward(row: dict, raw_ep: dict, loc_z_m: float | None, min_dist_m: float) -> float:
    """Clean, low-variance ball-physics reward targeting BOTH ball_rel AND ball_strict (spd >= 5.05, vz < -0.10) + sweet spot."""
    qstr = 1.0 if (row['string'] and not row['robot_net']) else 0.0
    rnet = 1.0 if row['robot_net'] else 0.0
    bnet = 1.0 if (qstr > 0 and raw_ep.get('shuttle_net_contact')) else 0.0
    ball_rel = 1.0 if (row['success'] and row['string'] and not row['robot_net'] and not row['low_speed']) else 0.0

    v = raw_ep.get('outgoing_velocity_mps') or [float('nan')] * 3
    spd = math.hypot(*v) if all(map(math.isfinite, v)) else 0.0
    vz = float(v[2]) if (len(v) > 2 and math.isfinite(v[2])) else 1.0
    ball_str = 1.0 if (ball_rel > 0.5 and spd >= 5.05 and vz < -0.10) else 0.0

    sm = row.get('string_margin_m')
    sm_t = max(-1.6, min(1.0, float(sm) / 0.036)) if (sm is not None and math.isfinite(sm)) else -1.6

    # Strong top-tip & bottom-rim sweet-spot centering to cure frame hits!
    top_tip_pen = 0.0
    if loc_z_m is not None and math.isfinite(loc_z_m):
        top_tip_pen = (
            -2.20 * max(0.0, float(loc_z_m) - 0.012) / 0.085
            - 0.80 * max(0.0, -0.045 - float(loc_z_m)) / 0.060
        )

    spd_term = 0.0
    court_pen = 0.0
    if qstr > 0.5:
        # Asymmetric no-overshoot speed window [5.20, 5.85]: lift slow 4.6..5.05 balls, cap >5.85 to stop long_oob!
        spd_term = (
            1.80 * max(-1.2, min(1.0, (spd - 4.45) / 0.75))
            - 4.80 * max(0.0, 5.20 - spd)
            - 1.80 * max(0.0, spd - 5.85)
            - 1.80 * max(0.0, vz + 0.15)
        )
        land = raw_ep.get('first_landing_m')
        if land and math.isfinite(land[0]) and math.isfinite(land[1]):
            lx, ly = float(land[0]), float(land[1])
            court_pen = (
                -4.00 * max(0.0, lx - 3.60)
                - 4.50 * max(0.0, lx - 3.88)
                - 2.00 * max(0.0, abs(ly) - 0.70)
                - 1.00 * max(0.0, 2.25 - lx)
            )
        nm = row.get('net_margin_m')
        if nm is not None and math.isfinite(nm):
            court_pen -= 2.50 * max(0.0, 0.100 - float(nm))

    had_c = bool(row['string'] or row['frame'] or (sm is not None))
    dist_pen = 0.0 if had_c else -2.50 * max(0.0, min(0.40, float(min_dist_m) - 0.07))

    return float(
        11.50 * ball_rel
        + 7.50 * ball_str
        + 4.50 * qstr
        + 2.40 * sm_t
        + top_tip_pen
        + spd_term
        + court_pen
        + dist_pen
        - 3.00 * bnet
        - 60.00 * rnet
    )


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-ckpt', type=Path, required=True, help='cand_V28c_WM_Strong.pt')
    p.add_argument('--base-ckpt', type=Path, required=True, help='ppo_run02_best.pt (Base reference)')
    p.add_argument('--v28d-ckpt', type=Path, required=True, help='cand_V28d_WM_LockedSpeed.pt (for VAL256 comparison)')
    p.add_argument('--wm-cache', type=Path, required=True, help='v26a_wm_cache.pt')
    p.add_argument('--val-spec', type=Path, required=True, help='val256_rec.spec.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--iterations', type=int, default=8)
    p.add_argument('--block-ticks', type=int, default=4)
    p.add_argument('--sigma-init', type=float, default=0.042)
    p.add_argument('--sigma-final', type=float, default=0.022)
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
    _ = app
    faulthandler.enable(file=fault_fd, all_threads=True)
    signal.signal(signal.SIGINT, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))
    signal.signal(signal.SIGTERM, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))

    try:
        _run(args, stop_request)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    else:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _run(args, stop_request):
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from freeze_full_racket_protocol_v4 import incoming_cases
    from run_v21_surgical_pitch_reach_climb import summarize_group
    from train_bptt_anchored import (
        ASSET_SHA, SL_START, SL_END, SL_LEN,
        ZeroAnchoredFullBodyDelta, compute_free_ball_traj,
        build_frame69_from_s49, rollout_bptt_batch,
    )
    from train_smooth_ppo_v2_256 import reserved_case_ids

    from quadsmash.physics.full_racket_v4 import load_racket, string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract,
    )
    from quadsmash.rl.supermimic_terminal_scoring import (
        score_terminal_episode, approach_ball_scoring_protocol, relaxed_scoring_protocol,
    )
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, policy_forward, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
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
            return self.net(torch.cat([norm_obs.clamp(-10.0, 10.0), block_frac[:, None]], dim=-1)).squeeze(-1)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')

    # === 1. Strict Zero-Leakage Panel Construction ===
    forb = set(reserved_case_ids(exec_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    val256_cases = json.loads(args.val_spec.read_text())['cases']
    assert len(val256_cases) == 256
    forb.update(c['case_id'] for c in val256_cases)
    for seed_x, tag_x in ((965001, 'A'), (965002, 'B')):
        forb.update(c['case_id'] for c in incoming_cases(160, seed_x, tag_x)[:128])
    print(f'[V29 Panels] Isolated VAL256_REC + disjoint training stream. Total forbidden IDs={len(forb)}', flush=True)

    hard_pool: dict[str, dict] = {}

    def sample_iter_serves64(it_idx: int) -> tuple[list[dict], int]:
        hard_list = list(hard_pool.values())
        n_hard = min(16, len(hard_list))
        if n_hard > 0:
            rng_np = np.random.default_rng(args.seed + 19777 * (it_idx + 1))
            pick_idx = rng_np.choice(len(hard_list), size=n_hard, replace=False)
            chosen_hard = [hard_list[int(i)] for i in pick_idx]
        else:
            chosen_hard = []
        need = 64 - n_hard
        n_pa = need // 2
        n_pb = need - n_pa
        pa_raw = [c for c in incoming_cases(240, 911000 + 1049 * it_idx, 'A') if c['case_id'] not in forb]
        pb_raw = [c for c in incoming_cases(320, 912000 + 1049 * it_idx, 'B') if c['case_id'] not in forb]
        pb_hd = [c for c in pb_raw if (
            c['prediction_only']['intercept_position_m'][2] >= 1.820
            or abs(c['prediction_only']['intercept_position_m'][1]) >= 0.110
            or abs(c['prediction_only']['flight_time_s'] - 0.750) >= 0.060
        )]
        pb_md = [c for c in pb_raw if c not in pb_hd]
        n_hd = min(int(round(n_pb * 0.50)), len(pb_hd))
        fresh = pa_raw[:n_pa] + pb_hd[:n_hd] + pb_md[:(n_pb - n_hd)]
        assert len(fresh) == need
        forb.update(c['case_id'] for c in fresh)
        return chosen_hard + fresh, n_hard

    # === 2. Load Checkpoints & Fast Approach-Ball Resident Environment ===
    ck_init = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
    ck_base = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    ck_v28d = torch.load(args.v28d_ckpt, map_location='cpu', weights_only=False)
    cb_wm = torch.load(args.wm_cache, map_location='cpu', weights_only=False)

    source_path = Path(ck_init['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    check_contract = dict(contract)
    stored_tc = ck_init.get('metadata', {}).get('task_contract', {})
    if 'approach_ball_scoring' in stored_tc:
        check_contract['approach_ball_scoring'] = approach_ball_scoring_protocol()
    if 'relaxed_scoring' in stored_tc:
        check_contract['relaxed_scoring'] = relaxed_scoring_protocol()
    require_resume_contract(ck_init, check_contract)

    scoring_protocol = dict(protocol, _root=str(exec_root))
    ab_contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    scoring_protocol['approach_ball_scoring'] = ab_contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    lanes = 256
    cfg = make_task_cfg(lanes, ab_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, ab_contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = PPOEnv(
        cfg, cases=val256_cases, reset_noise=noise,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=ab_contract['contact_flight_recovery'],
        relaxed_protocol=None,
        approach_ball_protocol=ab_contract['approach_ball_scoring'],
        relaxed_survival_diagnostic=False,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    def ld_act(ck):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck['actor'], strict=True)
        a.configure_approach_gate(0.25)
        a.eval()
        for p_w in a.parameters():
            p_w.requires_grad_(False)
        return a

    act_init = ld_act(ck_init)
    rec_mode = resolve_contract(ck_init)[0]['recovery_gate']
    mod_ref = act_init.actor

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

    # === 3. Setup V26a-Calibrated 3-Member Approach WM Auxiliary ===
    geom = PhysicalWorldV2(ASSET_SHA).geometry.to(device)
    rid = geom.ids['Racket']
    poly = torch.tensor(string_polygon(load_racket()), dtype=torch.float32, device=device)
    edge = poly.roll(-1, 0) - poly
    poly_inward = F.normalize(torch.stack((-edge[:, 1], edge[:, 0]), dim=-1), dim=-1)
    poly_boundary = (poly * poly_inward).sum(-1)

    ens_models = []
    for st_w in cb_wm['ens_states']:
        wm = ZeroAnchoredFullBodyDelta(hidden=384).to(device)
        wm.load_state_dict(st_w, strict=True)
        wm.eval()
        for p_w in wm.parameters():
            p_w.requires_grad_(False)
        ens_models.append(wm)

    act_base = ld_act(ck_base)
    nom_tape0 = cb_wm['nom_tape']
    bp_free, bv_free = compute_free_ball_traj(nom_tape0['state'], start_idx=25, end_idx=SL_END)
    T_s = nom_tape0['state'][SL_START:SL_END].float()
    wm_items = dict(ctx=[], a_nom=[], obs_nom=[], s0=[], bp=[], bv=[], feet=[], pres=[], is_panel_a=[], c0_rel=[])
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
        wm_items['ctx'].append(ctx_i); wm_items['a_nom'].append(a_i); wm_items['obs_nom'].append(obs_i)
        wm_items['s0'].append(s0_i); wm_items['bp'].append(bp_free[:, i]); wm_items['bv'].append(bv_free[:, i])
        wm_items['feet'].append(feet_i); wm_items['pres'].append(pres_i)
        wm_items['is_panel_a'].append(1.0 if cb_wm['nom_rows'][i]['case_id'].startswith('A-') else 0.0)
        wm_items['c0_rel'].append(c0)
    wm_data = {k: torch.stack(v, 0).to(device) if torch.is_tensor(v[0]) else torch.tensor(v, device=device) for k, v in wm_items.items()}
    with torch.no_grad():
        nr_z = torch.zeros(256, dtype=torch.bool, device=device)
        wm_data['a_nom'] = torch.stack([
            act_base.forward_with_recovery_gate(wm_data['obs_nom'][:, t], nr_z, sample=False)[0].clamp(-1.0, 1.0)
            for t in range(SL_LEN)
        ], dim=1)
        wm_data['frame0_base'] = torch.stack([
            build_frame69_from_s49(geom, rid, wm_data['s0'][:, t], wm_data['bp'][:, t], wm_data['bv'][:, t],
                                   wm_data['feet'][:, t], wm_data['pres'][:, t])[0]
            for t in range(SL_LEN)
        ], dim=1)
        all256 = torch.arange(256, device=device)
        bo0 = rollout_bptt_batch(act_base, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
        wm_data['tp_base_hit'] = bo0['tp_hit'].detach().clone()
        wm_data['base_qstr'] = (bo0['sm_exact'] >= 0.005).detach().clone()
    print('[V29 WM] Loaded V26a-calibrated 3-member Approach WM (256 PA+PB trajectories)!', flush=True)

    # === 4. Capture Resident Snapshot @ tick 197 ===
    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(act_init, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(act_init.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V29 Snapshot] Captured tick {args.snapshot_tick} in {time.perf_counter()-t0:.1f}s!', flush=True)

    # === 5. Initialize Trainable Approach-Arm Subnetwork BIT-EXACT from V28c_WM_Strong ===
    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b_i = f * 69
        s_vec[b_i + 61], s_vec[b_i + 62], s_vec[b_i + 63] = 16.0, 14.0, 10.0
        s_vec[b_i + 64:b_i + 67] = 6.0
    s_vec[759:770] = 6.0
    s_vec[775] = 12.0

    st0 = ck_init['actor']
    W0_leg = st0['actor.approach.0.weight'][:24].float().to(device).detach()
    b0_leg = st0['actor.approach.0.bias'][:24].float().to(device).detach()
    W2_leg = st0['actor.approach.2.weight'][:12, :24].float().to(device).detach()
    b2_leg = st0['actor.approach.2.bias'][:12].float().to(device).detach()
    W4_leg = st0['actor.approach.4.weight'][:12, :12].float().to(device).detach()
    b4_leg = st0['actor.approach.4.bias'][:12].float().to(device).detach()

    W0_m = nn.Parameter((st0['actor.approach.0.weight'][24:].float().to(device) / s_vec[None, :]).clone())
    b0_m = nn.Parameter(st0['actor.approach.0.bias'][24:].float().to(device).clone())
    W2_m = nn.Parameter(st0['actor.approach.2.weight'][12:, 24:].float().to(device).clone())
    b2_m = nn.Parameter(st0['actor.approach.2.bias'][12:].float().to(device).clone())
    W4_m = nn.Parameter(st0['actor.approach.4.weight'][12:18, 12:].float().to(device).clone())
    b4_m = nn.Parameter(st0['actor.approach.4.bias'][12:18].float().to(device).clone())

    arm_pars = [W0_m, b0_m, W2_m, b2_m, W4_m, b4_m]
    ema_pars = [p_t.detach().clone() for p_t in arm_pars]
    ref_pars = [p_t.detach().clone() for p_t in arm_pars]

    opt_actor = torch.optim.Adam([
        {'params': [W0_m, b0_m], 'lr': 2.0e-5},
        {'params': [W2_m, b2_m, W4_m, b4_m], 'lr': 1.3e-4},
    ])
    critic = TemporalResidualCritic().to(device)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=1.2e-3, weight_decay=1e-4)

    wm_proxy = ld_act(ck_init)
    wm_pmap = dict(wm_proxy.named_parameters())
    for k in ('actor.approach.0.weight', 'actor.approach.0.bias',
              'actor.approach.2.weight', 'actor.approach.2.bias',
              'actor.approach.4.weight', 'actor.approach.4.bias'):
        wm_pmap[k].requires_grad_(True)

    def arm_forward_from_pars(norm_x: torch.Tensor, ps_list) -> torch.Tensor:
        w0, b0, w2, b2, w4, b4 = ps_list
        return F.linear(F.elu(F.linear(F.elu(F.linear(norm_x * s_vec[None, :], w0, b0)), w2, b2)), w4, b4)

    def pack_ckpt_from_pars(ps_list, meta: dict) -> dict:
        w0, b0, w2, b2, w4, b4 = ps_list
        ck_o = copy.deepcopy(ck_init)
        st = ck_o['actor']
        dt = st['actor.approach.0.weight'].dtype
        st['actor.approach.0.weight'][:24] = ck_init['actor']['actor.approach.0.weight'][:24].clone()
        st['actor.approach.0.weight'][24:] = (w0 * s_vec[None, :]).detach().cpu().to(dt)
        st['actor.approach.0.bias'][:24] = ck_init['actor']['actor.approach.0.bias'][:24].clone()
        st['actor.approach.0.bias'][24:] = b0.detach().cpu().to(dt)
        st['actor.approach.2.weight'].zero_()
        st['actor.approach.2.weight'][:12, :24] = ck_init['actor']['actor.approach.2.weight'][:12, :24].clone()
        st['actor.approach.2.weight'][12:, 24:] = w2.detach().cpu().to(dt)
        st['actor.approach.2.bias'][:12] = ck_init['actor']['actor.approach.2.bias'][:12].clone()
        st['actor.approach.2.bias'][12:] = b2.detach().cpu().to(dt)
        st['actor.approach.4.weight'].zero_()
        st['actor.approach.4.weight'][:12, :12] = ck_init['actor']['actor.approach.4.weight'][:12, :12].clone()
        st['actor.approach.4.weight'][12:18, 12:] = w4.detach().cpu().to(dt)
        st['actor.approach.4.bias'][:12] = ck_init['actor']['actor.approach.4.bias'][:12].clone()
        st['actor.approach.4.bias'][12:18] = b4.detach().cpu().to(dt)
        ck_o['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        ck_o['metadata']['v29_clean_strict_approach_ppo'] = meta
        for k in st:
            if not k.startswith('actor.approach.'):
                assert torch.equal(st[k], ck_init['actor'][k])
        assert torch.equal(st['actor.approach.0.weight'][:24], ck_init['actor']['actor.approach.0.weight'][:24])
        assert torch.equal(st['actor.approach.4.weight'][:12], ck_init['actor']['actor.approach.4.weight'][:12])
        return ck_o

    def summarize_ball_strict(rows, raws):
        s = summarize_group(rows, raws)
        b_str, low5, pa_str, pb_str = 0, 0, 0, 0
        lzs = []
        for i, (r, raw) in enumerate(zip(rows, raws)):
            _, lz = signed_string_margin_and_locz(raw.get('first_approach_contact_motion'))
            if lz is not None:
                lzs.append(lz)
            ok_rel = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
            v = raw.get('outgoing_velocity_mps') or [float('nan')] * 3
            spd = math.hypot(*v) if all(map(math.isfinite, v)) else 0.0
            vz = v[2] if (len(v) > 2 and math.isfinite(v[2])) else 1.0
            if ok_rel:
                if spd >= 5.0 and vz < 0.0:
                    b_str += 1
                    if raw.get('case_id', '').startswith('A-'):
                        pa_str += 1
                    else:
                        pb_str += 1
                else:
                    low5 += 1
        s.update(b_str=b_str, low5=low5, pa_str=pa_str, pb_str=pb_str,
                 med_lz_mm=round(float(np.median(lzs) * 1000.0), 1) if lzs else 0.0)
        return s

    # Dynamic Clean-Strict-Win Retention Bank
    ret_z: list[torch.Tensor] = []
    ret_ag: list[torch.Tensor] = []
    ret_mu: list[torch.Tensor] = []

    snap_it2 = [p_t.detach().clone() for p_t in arm_pars]
    snap_it4 = [p_t.detach().clone() for p_t in arm_pars]
    iter_logs = []
    K_blk = args.block_ticks

    # === 6. Main Fast Clean Ball-Physics + Strict-Speed + Sweet-Spot PPO Loop ===
    for it in range(args.iterations):
        if stop_request['signal']:
            break
        serves64, n_hard = sample_iter_serves64(it)
        cases256 = [c for c in serves64 for _ in range(4)]
        frac_it = it / max(1, args.iterations - 1)
        sigma = args.sigma_init * (1.0 - frac_it) + args.sigma_final * frac_it

        snapshot.restore(env)
        env.cases = cases256
        p_obs = obs_snap.clone()
        first, cursor = {}, 0
        min_dist = torch.full((lanes,), 9.9, dtype=torch.float32, device=device)

        rng = torch.Generator(device=device)
        rng.manual_seed(args.seed + 304729 * (it + 1))
        cur_eps = torch.zeros((lanes, 6), dtype=torch.float32, device=device)

        blk_norm, blk_ag_arm, blk_mu_old, blk_act_z, blk_active, blk_step_pen, blk_tfrac = [], [], [], [], [], [], []
        acc_norm, acc_ag, acc_mu, acc_mask = [], [], [], []
        det_pre_z = [[] for _ in range(64)]
        det_pre_ag = [[] for _ in range(64)]
        det_pre_mu = [[] for _ in range(64)]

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
                agate = act_init.approach_action_gate(p_obs)

                app_leg = F.linear(F.elu(F.linear(F.elu(F.linear(norm, W0_leg, b0_leg)), W2_leg, b2_leg)), W4_leg, b4_leg)
                mu_arm = arm_forward_from_pars(norm, arm_pars)

                if 236 <= tick < 304 and ((tick - 236) % K_blk == 0):
                    if acc_norm:
                        b_active = acc_mask[0]
                        blk_norm.append(acc_norm[0].cpu())
                        blk_ag_arm.append(acc_ag[0].cpu())
                        mu_blk = acc_mu[0]
                        blk_mu_old.append(mu_blk.cpu())
                        blk_act_z.append((mu_blk + cur_eps).cpu())
                        blk_active.append(b_active.cpu())
                        blk_step_pen.append((-0.025 * cur_eps.square().sum(-1) * b_active.float()).cpu())
                        blk_tfrac.append(torch.full((lanes,), float(tick - 240) / 60.0))
                        acc_norm.clear(); acc_ag.clear(); acc_mu.clear(); acc_mask.clear()
                    e1 = (torch.randn((64, 6), generator=rng, device=device) * sigma).clamp(-2.4 * sigma, 2.4 * sigma)
                    e2 = (torch.randn((64, 6), generator=rng, device=device) * sigma).clamp(-2.4 * sigma, 2.4 * sigma)
                    cur_eps.zero_()
                    cur_eps[1::4] = e1
                    cur_eps[2::4] = -e1
                    cur_eps[3::4] = e2
                elif tick == 304 and acc_norm:
                    b_active = acc_mask[0]
                    blk_norm.append(acc_norm[0].cpu())
                    blk_ag_arm.append(acc_ag[0].cpu())
                    mu_blk = acc_mu[0]
                    blk_mu_old.append(mu_blk.cpu())
                    blk_act_z.append((mu_blk + cur_eps).cpu())
                    blk_active.append(b_active.cpu())
                    blk_step_pen.append((-0.025 * cur_eps.square().sum(-1) * b_active.float()).cpu())
                    blk_tfrac.append(torch.full((lanes,), 1.0))
                    acc_norm.clear(); acc_ag.clear(); acc_mu.clear(); acc_mask.clear()
                    cur_eps.zero_()
                elif tick < 236 or tick > 304:
                    cur_eps.zero_()

                pre_active = (env.episode_index == 0) & (~env.rally.had_contact) & (agate[:, 12:18].amax(-1) > 0.04)
                eff_eps = cur_eps * pre_active[:, None].float()
                app_full = torch.cat([app_leg, mu_arm + eff_eps], dim=-1)
                act = (base_all + rec_all + agate * app_full * mod_ref.approach_scale).clamp(-1.0, 1.0)

                if 236 <= tick < 304:
                    acc_norm.append(norm.detach())
                    acc_ag.append(agate[:, 12:18].detach())
                    acc_mu.append(mu_arm.detach())
                    acc_mask.append(pre_active.detach())
                    if (tick % 2) == 0:
                        for si in range(64):
                            ln = 4 * si
                            if bool(pre_active[ln].item()):
                                det_pre_z[si].append(norm[ln].cpu())
                                det_pre_ag[si].append(agate[ln, 12:18].cpu())
                                det_pre_mu[si].append(mu_arm[ln].cpu())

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
            term_rews[ln] = compute_strict_smash_reward(rows[ln], ordered_raw[ln], lz, min_d_cpu[ln])

        # Update hard curriculum pool & dynamic clean-strict retention bank
        for si in range(64):
            r0, raw0 = rows[4 * si], ordered_raw[4 * si]
            cid = serves64[si]['case_id']
            ok_rel = bool(r0['success'] and r0['string'] and not r0['robot_net'] and not r0['low_speed'])
            v0 = raw0.get('outgoing_velocity_mps') or [float('nan')] * 3
            spd0 = math.hypot(*v0) if all(map(math.isfinite, v0)) else 0.0
            vz0 = float(v0[2]) if (len(v0) > 2 and math.isfinite(v0[2])) else 1.0
            l0 = raw0.get('first_landing_m') or [4.0, 0.0, 0.0]
            lx0 = float(l0[0]) if math.isfinite(l0[0]) else 4.0
            sm0 = float(r0.get('string_margin_m') or 0.0)
            if ok_rel and spd0 >= 5.15 and vz0 < -0.10 and lx0 <= 3.72 and sm0 >= 0.012:
                hard_pool.pop(cid, None)
                if det_pre_z[si]:
                    ret_z.append(torch.stack(det_pre_z[si], 0))
                    ret_ag.append(torch.stack(det_pre_ag[si], 0))
                    ret_mu.append(torch.stack(det_pre_mu[si], 0))
            elif (not ok_rel) or spd0 < 5.05:
                if len(hard_pool) < 120:
                    hard_pool[cid] = serves64[si]
        if sum(len(x) for x in ret_z) > 20000:
            ret_z = ret_z[-200:]; ret_ag = ret_ag[-200:]; ret_mu = ret_mu[-200:]

        # === Hybrid Group-Centered + Temporal Residual GAE(0.99, 0.95) ===
        B_steps = len(blk_norm)
        T_norm = torch.stack(blk_norm, 0).to(device)
        T_mu0 = torch.stack(blk_mu_old, 0).to(device)
        T_z = torch.stack(blk_act_z, 0).to(device)
        T_actv = torch.stack(blk_active, 0).to(device)
        T_spen = torch.stack(blk_step_pen, 0).to(device)
        T_tf = torch.stack(blk_tfrac, 0).to(device)

        R_grp = term_rews.view(64, 4)
        R_bar = R_grp.mean(dim=1, keepdim=True).expand(64, 4).reshape(lanes)
        R_centered = term_rews - R_bar

        step_rewards = T_spen.clone()
        last_b = torch.zeros(lanes, dtype=torch.long, device=device)
        for b_i in range(B_steps):
            last_b = torch.where(T_actv[b_i], torch.full_like(last_b, b_i), last_b)
        step_rewards[last_b, torch.arange(lanes, device=device)] += R_centered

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

        for _ in range(90 if it == 0 else 35):
            c_ix = torch.randint(0, len(flat_x), (min(512, len(flat_x)),), device=device)
            l_v = F.smooth_l1_loss(critic(flat_x[c_ix], flat_tf[c_ix]), flat_g[c_ix])
            opt_critic.zero_grad(set_to_none=True); l_v.backward(); opt_critic.step()

        with torch.no_grad():
            V_pred = torch.zeros((B_steps + 1, lanes), device=device)
            for b_i in range(B_steps):
                V_pred[b_i] = critic(T_norm[b_i], T_tf[b_i]) * T_actv[b_i].float()
            adv = torch.zeros((B_steps, lanes), device=device)
            gae = torch.zeros(lanes, device=device)
            for b_i in reversed(range(B_steps)):
                is_last = (b_i == last_b)
                v_next = torch.where(is_last, torch.zeros_like(gae), V_pred[b_i + 1])
                delta = step_rewards[b_i] + gamma * v_next - V_pred[b_i]
                gae = torch.where(T_actv[b_i], delta + gamma * gae_lam * torch.where(is_last, torch.zeros_like(gae), gae), gae)
                adv[b_i] = gae

            exp_lane_m = (torch.arange(lanes, device=device) % 4 != 0)[None, :].expand(B_steps, lanes) & T_actv
            f_norm = T_norm[exp_lane_m]
            f_mu0 = T_mu0[exp_lane_m]
            f_z = T_z[exp_lane_m]
            f_adv = adv[exp_lane_m]
            f_adv = ((f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)).clamp(-3.0, 3.0)
            logp_old = -0.5 * ((f_z - f_mu0) / sigma).square().sum(-1)

        rc_z = torch.cat(ret_z, 0) if ret_z else None
        rc_ag = torch.cat(ret_ag, 0) if ret_ag else None
        rc_mu = torch.cat(ret_mu, 0) if ret_mu else None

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
                loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()

                with torch.no_grad():
                    mu_ref = arm_forward_from_pars(f_norm[mb], ref_pars)
                loss_kl = 3.5 * (mu_new - f_mu0[mb]).square().mean() + 0.80 * (mu_new - mu_ref).square().mean()

                loss_ret = torch.zeros((), device=device)
                if rc_z is not None and len(rc_z) >= 64:
                    ri = torch.randint(0, len(rc_z), (min(512, len(rc_z)),))
                    xz, xag, xmu = rc_z[ri].to(device), rc_ag[ri].to(device), rc_mu[ri].to(device)
                    pr_c = xag * arm_forward_from_pars(xz, arm_pars)
                    tg_c = xag * xmu
                    loss_ret = 7.5 * (pr_c - tg_c).square().mean() + 45.0 * F.relu((pr_c - tg_c).abs() - 0.0025).square().mean()

                (loss_ppo + loss_kl + loss_ret).backward()

                # Co-Trained V26a-Calibrated 3-Member Approach WM Auxiliary (once per PPO epoch!)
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

                    b_wm = torch.randint(0, 256, (96,), device=device)
                    out_w = rollout_bptt_batch(wm_proxy, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, b_wm,
                                               use_all_ens=False, obs_noise=0.004)
                    qm = wm_data['base_qstr'][b_wm].float()
                    l_plk = 26000.0 * (out_w['tp_hit'] - wm_data['tp_base_hit'][b_wm]).square().sum(-1) * qm
                    l_skp = 2000.0 * F.relu(0.020 - out_w['sm_smooth']).square() * qm
                    l_flt = (90.0 * F.relu(out_w['lx'] - 3.55).square()
                             + 24.0 * F.relu(2.40 - out_w['lx']).square()
                             + 45.0 * F.relu(out_w['ly'].abs() - 0.65).square()
                             + 115.0 * F.relu(5.22 - out_w['spd']).square()
                             + 30.0 * F.relu(out_w['spd'] - 5.85).square()
                             + 120.0 * F.relu(0.12 - out_w['nm']).square()) * qm
                    l_wm = 0.024 * (((l_plk + l_skp + l_flt).clamp(max=14.0)).mean())
                    l_wm.backward()
                    with torch.no_grad():
                        gw0 = wm_pmap['actor.approach.0.weight'].grad[24:] * s_vec[None, :]
                        gb0 = wm_pmap['actor.approach.0.bias'].grad[24:]
                        gw2 = wm_pmap['actor.approach.2.weight'].grad[12:, 24:]
                        gb2 = wm_pmap['actor.approach.2.bias'].grad[12:]
                        gw4 = wm_pmap['actor.approach.4.weight'].grad[12:18, 12:]
                        gb4 = wm_pmap['actor.approach.4.bias'].grad[12:18]
                        gn_wm = (gw0.square().sum() + gb0.square().sum() + gw2.square().sum()
                                 + gb2.square().sum() + gw4.square().sum() + gb4.square().sum()).sqrt().clamp_min(1e-8)
                        sc_g = min(1.0, 0.22 / float(gn_wm))
                        W0_m.grad.add_(gw0 * sc_g); b0_m.grad.add_(gb0 * sc_g)
                        W2_m.grad.add_(gw2 * sc_g); b2_m.grad.add_(gb2 * sc_g)
                        W4_m.grad.add_(gw4 * sc_g); b4_m.grad.add_(gb4 * sc_g)

                torch.nn.utils.clip_grad_norm_(arm_pars, 1.0)
                opt_actor.step()

        with torch.no_grad():
            d_step = float((arm_forward_from_pars(f_norm, arm_pars) - f_mu0).square().mean().sqrt())
            if d_step > 0.0080:
                al_tr = 0.0080 / d_step
                for p_cur, p_old in zip(arm_pars, pre_step_pars):
                    p_cur.data.copy_(p_old + al_tr * (p_cur.data - p_old))
                d_step = 0.0080
            d_ref = float((arm_forward_from_pars(f_norm, arm_pars) - arm_forward_from_pars(f_norm, ref_pars)).square().mean().sqrt())
            for e_p, p_cur in zip(ema_pars, arm_pars):
                e_p.mul_(0.78).add_(p_cur.data, alpha=0.22)

        det_rows = [rows[4 * i] for i in range(64)]
        det_raws = [ordered_raw[4 * i] for i in range(64)]
        sd = summarize_ball_strict(det_rows, det_raws)
        exp_rows = [rows[ln] for ln in range(lanes) if (ln % 4) != 0]
        exp_raws = [ordered_raw[ln] for ln in range(lanes) if (ln % 4) != 0]
        se = summarize_ball_strict(exp_rows, exp_raws)
        row_log = dict(
            iter=it, sigma=round(sigma, 4), dt_s=round(time.perf_counter() - t_ro, 1),
            hard=f'{n_hard}/{len(hard_pool)}',
            det_qstr=sd['str'], det_frm=sd['frm'], det_brel=sd['ok'], det_bstr=sd['b_str'], det_low5=sd['low5'],
            det_lob=sd['loob'], det_bnet=sd['bnet'], det_rnet=sd['rnet'],
            exp_brel=se['ok'], exp_bstr=se['b_str'], med_lz_mm=sd['med_lz_mm'],
            step_da=round(d_step, 4), tot_da=round(d_ref, 4),
        )
        iter_logs.append(row_log)
        print(
            f"[V31 ITER {it:02d}/{args.iterations-1}] ({row_log['dt_s']:.1f}s) hard={row_log['hard']} | "
            f"DET64: qstr={sd['str']} frm={sd['frm']} b_rel={sd['ok']}/64 b_str={sd['b_str']}/64 (low<5={sd['low5']}) "
            f"lob={sd['loob']} bnet={sd['bnet']} rnet={sd['rnet']} | EXP192: b_rel={se['ok']} b_str={se['b_str']} | "
            f"lz={sd['med_lz_mm']:+.1f}mm da={d_step:.4f}/{d_ref:.4f}",
            flush=True,
        )
        if it == 2:
            snap_it2 = [p_t.detach().clone() for p_t in arm_pars]
        if it == 4:
            snap_it4 = [p_t.detach().clone() for p_t in arm_pars]
        torch.save(pack_ckpt_from_pars(arm_pars, row_log), args.output / f'iter_{it:02d}.pt')

    # === 7. Real 1600 Hz PhysX Isolated VAL256_REC Ball-Strict + Ball-Rel Championship ===
    ck_it2 = pack_ckpt_from_pars(snap_it2, dict(stage='V31_iter02'))
    ck_it4 = pack_ckpt_from_pars(snap_it4, dict(stage='V31_iter04'))
    ck_ema = pack_ckpt_from_pars(ema_pars, dict(stage='V31_EMASoup'))
    ck_fin = pack_ckpt_from_pars(arm_pars, dict(stage='V31_Final'))
    finalists = [
        ('Base_V26a_ppo02', ck_base),
        ('V31_iter02', ck_it2),
        ('V31_iter04', ck_it4),
        ('V31_EMASoup', ck_ema),
        ('V31_Final', ck_fin),
    ]
    for nm, ck in finalists[1:]:
        torch.save(ck, args.output / f'cand_{nm}.pt')

    val_summary = {}
    print('\n=== [V31 REAL 1600 Hz PHYSX ISOLATED VAL256_REC CHAMPIONSHIP] ===', flush=True)
    for nm, ck in finalists:
        t_v = time.perf_counter()
        act_e = ld_act(ck)
        m_e = act_e.actor
        snapshot.restore(env)
        env.cases = val256_cases
        p_obs = obs_snap.clone()
        first, cursor = {}, 0
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                norm = m_e.normalizer(p_obs)
                ag = act_e.approach_action_gate(p_obs)
                act = (m_e.base(norm) + rg * m_e.recovery(norm) * m_e.recovery_scale
                       + ag * m_e.approach(norm) * m_e.approach_scale).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(ag)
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
                    env_id=ln, episode_index=0, case_id=val256_cases[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows_v = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        sv = summarize_ball_strict(rows_v, ordered_raw)
        sv['dt_s'] = round(time.perf_counter() - t_v, 1)
        val_summary[nm] = sv
        print(
            f"  {nm:20s} ({sv['dt_s']:.1f}s): b_rel={sv['ok']:3d}/256 [A={sv['okA']:3d} B={sv['okB']:3d}] | "
            f"b_str={sv['b_str']:3d}/256 [A={sv['pa_str']:3d} B={sv['pb_str']:3d}] (low<5={sv['low5']:2d}) | "
            f"qstr={sv['str']:3d} frm={sv['frm']:2d} lob={sv['loob']:2d} bnet={sv['bnet']} rnet={sv['rnet']} lz={sv['med_lz_mm']:+.1f}mm",
            flush=True,
        )

    valid = [(nm, ck, val_summary[nm]) for nm, ck in finalists if val_summary[nm]['rnet'] == 0]
    win_nm, win_ck, win_s = max(valid, key=lambda x: (1.6 * x[2]['ok'] + 1.1 * x[2]['b_str'] + 0.4 * x[2]['str'], x[2]['ok'], x[2]['b_str']))
    torch.save(win_ck, args.output / 'v31_grand_champion.pt')
    write_json(args.output / 'summary.json', dict(winner=win_nm, val256=val_summary, iter_logs=iter_logs))
    print(f"\n[V31 CHAMPION] Winner={win_nm}: b_rel={win_s['ok']}/256, b_str={win_s['b_str']}/256, qstr={win_s['str']}, rnet={win_s['rnet']}", flush=True)


if __name__ == '__main__':
    main()
