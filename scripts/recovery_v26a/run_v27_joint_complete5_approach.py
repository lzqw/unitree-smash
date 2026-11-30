#!/usr/bin/env python3
"""V27 End-to-End Complete5 (Relaxed + Strict) Approach-Arm GAE-Critic PPO + Safe WM with Coupled Recovery.

Built directly on top of `ppo_run02_best.pt` (`V26a` Approach + `ppo_run02_best` Recovery):
1. Exact Leg Isolation (`rnet == 0` Mathematical Invariant) & Frozen Base/Recovery:
   - Bit-freezes `actor.base.*`, `actor.normalizer.*`, `log_std`, `actor.recovery.*`,
     AND `actor.approach` leg block `[0:24 -> 0:12 -> legs 0:12]` (zero cross-weights).
   - Initializes `[W0_m, b0_m, W2_m, b2_m, W4_m, b4_m]` BIT-EXACT from `V26a` (`step 0 === ppo_run02_best.pt`).
2. True End-to-End `complete5` Rollouts (`tick 197..460`, ~1.55 s post-landing):
   - Runs full contact-flight recovery with `ppo_run02_best` Recovery active (no early ball termination!),
     so Approach directly observes `ball_rel`, `ball_strict (spd >= 5.05 & vz < -0.10)`, `loc_z`, `lx/ly`,
     `body_ground`, `relaxed_ok`, `strict_ok`, and `FL/RL` landing clearances!
3. Targets ALL Top-3 Forensic `complete5` Failure Modes from INDEP384 + FIXED128:
   - (a) 14.1% `speed < 5.0 m/s` strict misses (9/13 PA on FIXED128): unlocks rigid `FB` PA lock and replaces it
         with a dynamic Speed-Aware Clean-Win Retention Bank (locking ONLY wins with `spd >= 5.15 & lx <= 3.72 & ~body`),
         plus explicit `strict_ball_clean (+8.0)` and `-3.5 * relu(5.12 - spd)` hinge!
   - (b) 8.3–10.2% `frame_hit` & 3% `long_oob`: strong top-tip `loc_z > +14 mm` centering & `lx > 3.60/3.92 m` wall +
         downward `vz < -0.15 m/s` push + co-trained Outer-PB Safe Position-Locked WM (`spd >= 5.25, lx <= 3.55`).
   - (c) 4.4–5.5% `body_ground` coupling: heavy `-10.0 * body_ground` + `+1.5 * min_fl_rl_clearance` prevents arm swing
         from destabilizing landing!
4. Unbiased 256-Serve End-to-End `complete5` Championship on isolated `VAL256_REC` (`128 PA + 128 PB`, `t <= 5.40 s`)
   comparing `[Base_V26a_ppo02, V27a_IterMid, V27b_EMASoup, V27c_Final]` head-to-head on `REL_c5`, `STR_c5`, `ball_strict`, `body`, `rnet == 0`.
"""
from __future__ import annotations

import argparse
import copy
import faulthandler
import hashlib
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


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-ckpt', type=Path, required=True, help='ppo_run02_best.pt (V26a Approach + ppo02 Recovery)')
    p.add_argument('--v23-cache', type=Path, required=True, help='v8a_wm_cache.pt for Safe Outer-PB WM auxiliary')
    p.add_argument('--val-spec', type=Path, required=True, help='Isolated VAL256_REC spec json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--block-ticks', type=int, default=4)
    p.add_argument('--sigma-init', type=float, default=0.044)
    p.add_argument('--sigma-final', type=float, default=0.024)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--train-max-ticks', type=int, default=460)
    p.add_argument('--val-max-ticks', type=int, default=540)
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
    from train_bptt_anchored import (
        ASSET_SHA, SL_START, SL_END, SL_LEN,
        ZeroAnchoredFullBodyDelta, compute_free_ball_traj,
        build_frame69_from_s49, rollout_bptt_batch,
    )
    from train_optimal_v10_unsquashed_tubefortress import box_alpha_pad110
    from train_smooth_ppo_v2_256 import reserved_case_ids

    from quadsmash.physics.full_racket_v4 import load_racket, string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, policy_forward, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_physical_dataset_v1 import decode_physical
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    SHAPES = Path('/home/autodrive/supermimic_e1_v2_recovery_scale/configs/go2_piper_authored_ground_geometry_v1.json')

    def rotation(wxyz):
        wxyz = F.normalize(wxyz, dim=-1)
        x, y, z = wxyz[..., 1:].unbind(-1)
        o = torch.zeros_like(x)
        c = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))
        return torch.eye(3, device=c.device, dtype=c.dtype) + 2.0 * (wxyz[..., :1, None] * c + c @ c)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.physics_device)
    exec_root = args.g07_execution_root.resolve()

    class NativeGo2Clearances(nn.Module):
        def __init__(self, env, asset_sha256: str):
            super().__init__()
            payload = SHAPES.read_bytes()
            record = json.loads(payload)
            if asset_sha256 not in record['asset_sha256'].values():
                raise ValueError('Authored ground geometry asset mismatch')
            names = {'base', *(f'{leg}_{part}' for leg in ('FL', 'FR', 'RL', 'RR') for part in ('hip', 'thigh', 'calf'))}
            shapes = [s for s in record['shapes'] if s['body'] in names]
            self.names = tuple(s['body'] for s in shapes)
            self.fl_thigh = self.names.index('FL_thigh')
            self.rl_thigh = self.names.index('RL_thigh')
            body_idx = [env.robot.body_names.index(s['body']) for s in shapes]
            self.register_buffer('links', torch.tensor(body_idx, dtype=torch.long, device=device))
            transforms = torch.tensor([s['transform'] for s in shapes], dtype=torch.float32, device=device)
            self.register_buffer('linear', transforms[:, :3, :3])
            self.register_buffer('offset', transforms[:, 3, :3])
            self.register_buffer('half_box', torch.tensor([s.get('size', 0.0) / 2.0 for s in shapes], dtype=torch.float32, device=device))
            self.register_buffer('radius', torch.tensor([s.get('radius', 0.0) for s in shapes], dtype=torch.float32, device=device))
            self.register_buffer('half_height', torch.tensor([s.get('height', 0.0) / 2.0 for s in shapes], dtype=torch.float32, device=device))
            axes = torch.tensor([s.get('axis', 0) for s in shapes], dtype=torch.long, device=device)
            self.register_buffer('axis', F.one_hot(axes, 3).float())

        @torch.no_grad()
        def forward(self, env):
            d = env.robot.data
            pos = d.body_link_pos_w[:, self.links] - env.scene.env_origins[:, None, :]
            rot = rotation(d.body_link_quat_w[:, self.links])
            vertical = rot[:, :, 2, :]
            direction = (self.linear * vertical.unsqueeze(-2)).sum(-1)
            z = pos[:, :, 2] + (vertical * self.offset).sum(-1)
            box = self.half_box * direction.abs().sum(-1)
            axial = self.half_height * (direction * self.axis).sum(-1).abs()
            radial = self.radius * (direction * (1.0 - self.axis)).norm(dim=-1)
            return z - box - axial - radial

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

    # === 1. Build 100% Disjoint Serve Panels (Zero Leakage into FIXED128, INDEPENDENT512, VAL256_REC) ===
    forb = set(reserved_case_ids(exec_root))
    p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    val256_cases = json.loads(args.val_spec.read_text())['cases']
    assert len(val256_cases) == 256
    forb.update(c['case_id'] for c in val256_cases)
    # Also exclude FRESH192 from V26 so there is zero overlap anywhere
    for seed_x, tag_x in ((965001, 'A'), (965002, 'B')):
        forb.update(c['case_id'] for c in incoming_cases(160, seed_x, tag_x)[:128])
    print(f'[V27 Panels] Loaded isolated VAL256_REC (256 cases). Total forbidden IDs={len(forb)}', flush=True)

    hard_pool: dict[str, dict] = {}  # Training-only hard serves (frame-hit, long OOB, or spd < 5.05)

    def sample_iter_serves64(it_idx: int) -> tuple[list[dict], int]:
        hard_list = list(hard_pool.values())
        n_hard = min(16, len(hard_list))
        if n_hard > 0:
            rng_np = np.random.default_rng(args.seed + 13337 * (it_idx + 1))
            pick_idx = rng_np.choice(len(hard_list), size=n_hard, replace=False)
            chosen_hard = [hard_list[int(i)] for i in pick_idx]
        else:
            chosen_hard = []
        need = 64 - n_hard
        n_pa = need // 2  # Balanced 50/50 PA/PB so BOTH PA (<5.0 m/s!) & PB (frame hits/OOB!) improve!
        n_pb = need - n_pa
        pa_raw = [c for c in incoming_cases(240, 951000 + 1033 * it_idx, 'A') if c['case_id'] not in forb]
        pb_raw = [c for c in incoming_cases(320, 952000 + 1033 * it_idx, 'B') if c['case_id'] not in forb]
        # Enrich PB with High-Z / Wide-Y / Fast-FT serves + normal PB
        pb_hd = [c for c in pb_raw if (
            c['prediction_only']['intercept_position_m'][2] >= 1.825
            or abs(c['prediction_only']['intercept_position_m'][1]) >= 0.120
            or abs(c['prediction_only']['flight_time_s'] - 0.750) >= 0.065
        )]
        pb_md = [c for c in pb_raw if c not in pb_hd]
        n_pb_hd = min(int(round(n_pb * 0.65)), len(pb_hd))
        pb_pick = pb_hd[:n_pb_hd] + pb_md[:(n_pb - n_pb_hd)]
        pa_pick = pa_raw[:n_pa]
        fresh = pa_pick + pb_pick
        assert len(fresh) == need, f'Insufficient disjoint serves: {len(fresh)} != {need}'
        forb.update(c['case_id'] for c in fresh)
        return chosen_hard + fresh, n_hard

    # === 2. Load Initial Checkpoint (`ppo_run02_best.pt`) & Verify Contracts ===
    ck_init = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
    cb_v23 = torch.load(args.v23_cache, map_location='cpu', weights_only=False)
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

    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    run_contract.pop('approach_ball_scoring', None)
    asset_sha = run_contract['asset']['sha256']

    # === 3. Create Resident 256-Lane End-to-End Environment (Full Contact-Flight Recovery!) ===
    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)

    class EndToEndComplete5Env(SuperMimicEnvV1, FrozenPanelEnv):
        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            if not hasattr(self, 'go2_clearances'):
                self.go2_clearances = NativeGo2Clearances(self, asset_sha)
            d = self.robot.data
            gaps = self.go2_clearances(self)
            fl_g = gaps[:, self.go2_clearances.fl_thigh]
            rl_g = gaps[:, self.go2_clearances.rl_thigh]
            root_z = d.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            r = self.contact_recovery
            rl = self.rally
            fault = (rl.robot_net_fault | rl.body_ball_fault | rl.wrong_side_fault
                     | rl.double_hit_fault | rl.racket_invasion_fault
                     | rl.body_over_net_fault | rl.under_net_obstruction_fault
                     | rl.engineering_body_crossing | rl.bad_return_fault | rl.net_blocked_fault)
            self.e2e_boundary = dict(
                qstr=(rl.legal_initial_contact & rl.string_hit & rl.airborne_string_hit).detach().clone(),
                had_contact=rl.had_contact.detach().clone(),
                frame_hit=rl.frame_hit.detach().clone(),
                released=rl.released.detach().clone(),
                crossed_net=rl.crossed_net.detach().clone(),
                landed_target=rl.landed_target.detach().clone(),
                bnet=rl.shuttle_net_contact.detach().clone(),
                rnet=rl.robot_net_fault.detach().clone(),
                fault=fault.detach().clone(),
                vout=rl.outgoing_velocity.detach().clone(),
                land_pt=rl.landing_point.detach().clone(),
                net_margin=rl.net_margin.detach().clone(),
                body=self.body_ground_seen.detach().clone(),
                landed=self.landed_once.detach().clone(),
                qual_land=r.qualified_landing.detach().clone(),
                relaxed_ok=(r.relaxed_success & (~self.body_ground_seen)).detach().clone(),
                strict_ok=(r.success(self) & (root_z >= 0.12)).detach().clone(),
                fl_gap=fl_g.detach().clone(),
                rl_gap=rl_g.detach().clone(),
                done=(terminated | timed_out).detach().clone(),
            )
            return terminated, timed_out

    env = EndToEndComplete5Env(
        cfg, cases=val256_cases, reset_noise=noise,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    if not hasattr(env, 'first_approach_contact_motion'):
        env.first_approach_contact_motion = {}
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)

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

    # Court limits for exact ball_rel & ball_strict evaluation
    court = env.court_config
    tx_lo, tx_hi = float(court['target_x_limits_m'][0]), float(court['target_x_limits_m'][1])
    ox_lo, ox_hi = float(court['opponent_x_limits_m'][0]), float(court['opponent_x_limits_m'][1])
    x_lo, x_hi = max(tx_lo, ox_lo), min(tx_hi, ox_hi)
    y_half = min(float(court['target_y_half_width_m']), float(court['singles_width_m']) / 2.0)

    # === 4. Setup Safe Outer-PB Position-Locked WM Auxiliary (Upgraded for Strict >= 5.25 m/s + lx <= 3.55 m!) ===
    geom = PhysicalWorldV2(ASSET_SHA).geometry.to(device)
    rid = geom.ids['Racket']
    poly = torch.tensor(string_polygon(load_racket()), dtype=torch.float32, device=device)
    edge = poly.roll(-1, 0) - poly
    poly_inward = F.normalize(torch.stack((-edge[:, 1], edge[:, 0]), dim=-1), dim=-1)
    poly_boundary = (poly * poly_inward).sum(-1)

    ens_models = []
    for st_w in cb_v23['ens_states']:
        wm = ZeroAnchoredFullBodyDelta(hidden=384).to(device)
        wm.load_state_dict(st_w, strict=True)
        wm.eval()
        for p_w in wm.parameters():
            p_w.requires_grad_(False)
        ens_models.append(wm)

    # Build WM data anchored to current V26a Approach!
    wm_a128 = [c for c in incoming_cases(180, 941001, 'A') if c['case_id'] not in set(reserved_case_ids(exec_root))][:128]
    wm_b128 = [c for c in incoming_cases(180, 941002, 'B') if c['case_id'] not in set(reserved_case_ids(exec_root))][:128]
    nom_tape0 = cb_v23['nom_tape']
    bp_free, bv_free = compute_free_ball_traj(nom_tape0['state'], start_idx=25, end_idx=SL_END)
    T_s = nom_tape0['state'][SL_START:SL_END].float()
    wm_items = dict(ctx=[], a_nom=[], obs_nom=[], s0=[], bp=[], bv=[], feet=[], pres=[], is_panel_a=[], c0_rel=[])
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
                        and 2.35 <= lx_r <= 3.52 and abs(ly_r) <= 0.66 and sm_r >= 0.012 and spm_r >= 0.65)
        if i >= 128:
            ip_b = wm_b128[i - 128]['prediction_only']['intercept_position_m']
            ft_b = wm_b128[i - 128]['prediction_only']['flight_time_s']
            if box_alpha_pad110(ip_b[1], ip_b[2], ft_b) >= 0.65 and not is_clean:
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
            act_init.forward_with_recovery_gate(wm_data['obs_nom'][:, t], nr_z, sample=False)[0].clamp(-1.0, 1.0)
            for t in range(SL_LEN)
        ], dim=1)
        wm_data['frame0_base'] = torch.stack([
            build_frame69_from_s49(geom, rid, wm_data['s0'][:, t], wm_data['bp'][:, t], wm_data['bv'][:, t],
                                   wm_data['feet'][:, t], wm_data['pres'][:, t])[0]
            for t in range(SL_LEN)
        ], dim=1)
        all256 = torch.arange(256, device=device)
        bo0 = rollout_bptt_batch(act_init, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
        wm_data['tp_base_hit'] = bo0['tp_hit'].detach().clone()
        wm_data['base_qstr'] = (bo0['sm_exact'] >= 0.005).detach().clone()
    print(f'[V27 WM] Ready with {len(outer_pb_wm_indices)} outer-PB WM trajectories anchored to V26a!', flush=True)

    # === 5. Capture Resident Snapshot @ tick 197 ===
    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(act_init, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V27 Snapshot] Captured tick {args.snapshot_tick} in {time.perf_counter()-t0:.1f}s!', flush=True)

    # === 6. Initialize Trainable Approach-Arm Subnetwork BIT-EXACT from V26a (Legs & Recovery FROZEN!) ===
    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b_i = f * 69
        s_vec[b_i + 61], s_vec[b_i + 62], s_vec[b_i + 63] = 16.0, 14.0, 10.0
        s_vec[b_i + 64:b_i + 67] = 6.0
    s_vec[759:770] = 6.0
    s_vec[775] = 12.0

    st0 = ck_init['actor']
    # Assert block-diagonal leg/arm isolation holds bit-exact in init checkpoint
    assert st0['actor.approach.2.weight'][:12, 24:].abs().max().item() == 0.0
    assert st0['actor.approach.2.weight'][12:, :24].abs().max().item() == 0.0
    assert st0['actor.approach.4.weight'][:12, 12:].abs().max().item() == 0.0
    assert st0['actor.approach.4.weight'][12:, :12].abs().max().item() == 0.0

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
    ref_pars = [p_t.detach().clone() for p_t in arm_pars]  # V26a trust-region anchor

    opt_actor = torch.optim.Adam([
        {'params': [W0_m, b0_m], 'lr': 2.2e-5},
        {'params': [W2_m, b2_m, W4_m, b4_m], 'lr': 1.4e-4},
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

    def pack_ckpt_from_pars(ps_list, extra_meta: dict) -> dict:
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
        ck_o['metadata']['v27_joint_complete5_approach'] = extra_meta
        # Assert bit-level invariants on legs, base, normalizer, and recovery!
        assert torch.equal(st['actor.approach.0.weight'][:24], ck_init['actor']['actor.approach.0.weight'][:24])
        assert torch.equal(st['actor.approach.4.weight'][:12], ck_init['actor']['actor.approach.4.weight'][:12])
        for k in st:
            if not k.startswith('actor.approach.'):
                assert torch.equal(st[k], ck_init['actor'][k]), f'Unexpected change on {k}'
        return ck_o

    def compute_e2e_outcomes_and_reward(lat, vout_l, land_l, nm_l, min_fl_rl_mm, min_d_l, contact_by_lane):
        """Compute exact end-to-end ball_rel, ball_strict, rel_c5, str_c5_early, and smooth dense+terminal reward."""
        rews = torch.zeros(lanes, dtype=torch.float32, device=device)
        stats = []
        loc_zs = []
        for ln in range(lanes):
            qstr = bool(lat['qstr'][ln].item())
            had_c = bool(lat['had_contact'][ln].item())
            frm = bool(lat['frame_hit'][ln].item())
            rnet = bool(lat['rnet'][ln].item())
            bnet = bool(lat['bnet'][ln].item())
            fault = bool(lat['fault'][ln].item())
            body = bool(lat['body'][ln].item())
            rel_ok = bool(lat['relaxed_ok'][ln].item()) and (not body) and (not rnet)
            str_ok = bool(lat['strict_ok'][ln].item()) and (not body) and (not rnet)

            vx, vy, vz = [float(x) for x in vout_l[ln].tolist()]
            spd = math.hypot(vx, vy, vz) if all(math.isfinite(x) for x in (vx, vy, vz)) else 0.0
            lx, ly, _ = [float(x) for x in land_l[ln].tolist()]
            land_fin = math.isfinite(lx) and math.isfinite(ly)
            in_court = (land_fin and (x_lo <= lx <= x_hi) and (abs(ly) <= y_half)
                        and bool(lat['crossed_net'][ln].item()) and bool(lat['landed_target'][ln].item()))
            nm = float(nm_l[ln].item())

            ball_rel = bool(qstr and (not fault) and bool(lat['released'][ln].item()) and vx > 0.0 and in_court and spd >= 4.5)
            ball_str = bool(ball_rel and spd >= 5.0 and vz < 0.0)
            rel_c5 = bool(ball_rel and rel_ok)
            str_c5 = bool(ball_str and str_ok)

            sm, lz = signed_string_margin_and_locz(contact_by_lane.get(ln))
            if lz is not None:
                loc_zs.append(lz)

            sm_t = max(-1.5, min(1.0, float(sm) / 0.036)) if (sm is not None and math.isfinite(sm)) else -1.5
            top_tip_pen = 0.0
            if lz is not None and math.isfinite(lz):
                top_tip_pen = -1.80 * max(0.0, float(lz) - 0.014) / 0.085 - 0.60 * max(0.0, -0.045 - float(lz)) / 0.060

            spd_term = 0.0
            court_pen = 0.0
            if qstr:
                spd_term = (
                    2.20 * max(-1.2, min(1.0, (spd - 4.45) / 0.80))
                    - 3.50 * max(0.0, 5.12 - spd)
                    - 2.00 * max(0.0, vz + 0.15)
                )
                if land_fin:
                    court_pen = (
                        -3.00 * max(0.0, lx - 3.60)
                        - 2.00 * max(0.0, lx - 3.92)
                        - 1.80 * max(0.0, abs(ly) - 0.72)
                        - 1.20 * max(0.0, 2.25 - lx)
                    )
                if math.isfinite(nm):
                    court_pen -= 2.20 * max(0.0, 0.095 - nm)

            dist_pen = 0.0 if (qstr or frm or had_c) else -2.50 * max(0.0, min(0.40, float(min_d_l[ln]) - 0.07))
            clr_bonus = 1.50 * max(0.0, min(1.0, float(min_fl_rl_mm[ln]) / 80.0)) if (not body and float(min_fl_rl_mm[ln]) < 500.0) else 0.0

            str_ball_clean = bool(ball_rel and spd >= 5.05 and vz < -0.10 and (not body) and (not rnet))
            r_tot = (
                12.00 * float(rel_c5)
                + 8.00 * float(str_ball_clean)
                + 3.00 * float(str_c5)
                + 3.50 * float(ball_rel)
                + 2.50 * float(qstr and not rnet)
                + 1.50 * sm_t
                + top_tip_pen
                + spd_term
                + court_pen
                + dist_pen
                + clr_bonus
                - 2.50 * float(bnet and qstr)
                - 10.00 * float(body)
                - 60.00 * float(rnet)
            )
            rews[ln] = r_tot
            stats.append(dict(
                qstr=qstr, frm=frm, ball_rel=ball_rel, ball_str=ball_str,
                rel_c5=rel_c5, str_c5=str_c5, body=body, rnet=rnet, bnet=bnet,
                spd=spd, lx=lx if land_fin else float('nan'), loob=bool(qstr and land_fin and lx > x_hi),
                low_str=bool(ball_rel and (spd < 5.0 or vz >= 0.0)),
                clean_fast=bool(rel_c5 and spd >= 5.15 and land_fin and lx <= 3.72 and not body),
            ))
        return rews, stats, loc_zs

    # Dynamic Speed-Aware Clean-Win Retention Bank (protects ONLY fast clean wins with spd >= 5.15 & lx <= 3.72!)
    ret_clean_z: list[torch.Tensor] = []
    ret_clean_ag: list[torch.Tensor] = []
    ret_clean_mu: list[torch.Tensor] = []

    # === 7. Main End-to-End Complete5 Approach-Arm GAE-Critic PPO + Safe WM Loop ===
    best_mid_pars = [p_t.detach().clone() for p_t in arm_pars]
    iter_logs = []
    K_blk = args.block_ticks

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        serves64, n_hard = sample_iter_serves64(it)
        cases256 = [c for c in serves64 for _ in range(4)]
        frac_it = it / max(1, args.iterations - 1)
        sigma = args.sigma_init * (1.0 - frac_it) + args.sigma_final * frac_it

        snapshot.restore(env)
        env.cases = cases256
        env.contact_records.clear()
        p_obs = obs_snap.clone()

        rng = torch.Generator(device=device)
        rng.manual_seed(args.seed + 204917 * (it + 1))
        cur_eps = torch.zeros((lanes, 6), dtype=torch.float32, device=device)

        blk_norm, blk_ag_arm, blk_mu_old, blk_act_z, blk_active, blk_step_pen, blk_tfrac = [], [], [], [], [], [], []
        acc_norm, acc_ag, acc_mu, acc_mask = [], [], [], []

        closed = torch.zeros(lanes, dtype=torch.bool, device=device)
        lat = {k: torch.zeros(lanes, dtype=torch.bool, device=device)
               for k in ('qstr', 'had_contact', 'frame_hit', 'released', 'crossed_net', 'landed_target',
                         'bnet', 'rnet', 'fault', 'body', 'relaxed_ok', 'strict_ok')}
        vout_lat = torch.full((lanes, 3), float('nan'), device=device)
        land_lat = torch.full((lanes, 3), float('nan'), device=device)
        nm_lat = torch.full((lanes,), float('nan'), device=device)
        min_fl_rl_mm = torch.full((lanes,), 999.0, device=device)
        min_dist = torch.full((lanes,), 9.9, device=device)

        det_pre_z = [[] for _ in range(64)]
        det_pre_ag = [[] for _ in range(64)]
        det_pre_mu = [[] for _ in range(64)]

        t_ro = time.perf_counter()
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.train_max_ticks):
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

                # 40 ms synchronized 4-way antithetic Block-Gaussian exploration during approach [236..304)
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

                pre_active = (env.episode_index == 0) & (~closed) & (~env.rally.had_contact) & (agate[:, 12:18].amax(-1) > 0.04)
                eff_eps = cur_eps * pre_active[:, None].float()
                app_full = torch.cat([app_leg, mu_arm + eff_eps], dim=-1)
                act = (base_all + rec_all + agate * app_full * mod_ref.approach_scale).clamp(-1.0, 1.0)

                if 236 <= tick < 304:
                    acc_norm.append(norm.detach())
                    acc_ag.append(agate[:, 12:18].detach())
                    acc_mu.append(mu_arm.detach())
                    # Record deterministic pre-contact states for speed-aware clean-win retention
                    if (tick % 2) == 0:
                        for si in range(64):
                            ln = 4 * si
                            if bool(pre_active[ln].item()):
                                det_pre_z[si].append(norm[ln].cpu())
                                det_pre_ag[si].append(agate[ln, 12:18].cpu())
                                det_pre_mu[si].append(mu_arm[ln].cpu())
                    acc_mask.append(pre_active.detach())

                in_flight = (env.episode_index == 0) & (~closed) & env.rally.in_play & (~env.rally.had_contact)
                if in_flight.any():
                    d_br = (env.shuttle.data.root_pos_w - env.robot.data.body_link_pos_w[:, env.racket_body_id]).norm(dim=-1)
                    min_dist = torch.where(in_flight, torch.minimum(min_dist, d_br), min_dist)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                b = env.e2e_boundary
                live = ~closed
                for k in lat:
                    lat[k] |= b[k] & live
                # Latch ball velocity/landing/net_margin whenever finite while live
                v_fin = live & torch.isfinite(b['vout']).all(dim=-1)
                vout_lat = torch.where(v_fin[:, None], b['vout'], vout_lat)
                l_fin = live & torch.isfinite(b['land_pt']).all(dim=-1)
                land_lat = torch.where(l_fin[:, None], b['land_pt'], land_lat)
                nm_fin = live & torch.isfinite(b['net_margin'])
                nm_lat = torch.where(nm_fin, b['net_margin'], nm_lat)
                post_l = live & b['qual_land'] & (~b['body'])
                min_fl_rl_mm = torch.where(post_l, torch.minimum(min_fl_rl_mm, torch.minimum(b['fl_gap'], b['rl_gap']) * 1000.0), min_fl_rl_mm)
                closed |= b['done']

        env._flush_contact_log()
        contact_by_lane = {}
        for rec in env.contact_records:
            if rec.get('episode_index', 0) == 0 and rec.get('first_racket_contact', False):
                contact_by_lane.setdefault(int(rec['env_id']), rec)

        term_rews, stats, loc_zs = compute_e2e_outcomes_and_reward(
            lat, vout_lat, land_lat, nm_lat, min_fl_rl_mm.cpu().tolist(), min_dist.cpu().tolist(), contact_by_lane
        )

        # Update hard curriculum pool & speed-aware clean-win retention bank
        for si in range(64):
            s0 = stats[4 * si]
            cid = serves64[si]['case_id']
            if s0['clean_fast']:
                hard_pool.pop(cid, None)
                if det_pre_z[si]:
                    ret_clean_z.append(torch.stack(det_pre_z[si], 0))
                    ret_clean_ag.append(torch.stack(det_pre_ag[si], 0))
                    ret_clean_mu.append(torch.stack(det_pre_mu[si], 0))
            elif (not s0['rel_c5']) or s0['low_str']:
                if len(hard_pool) < 120:
                    hard_pool[cid] = serves64[si]
        if sum(len(x) for x in ret_clean_z) > 20000:
            ret_clean_z = ret_clean_z[-200:]
            ret_clean_ag = ret_clean_ag[-200:]
            ret_clean_mu = ret_clean_mu[-200:]

        # === Hybrid Group-Centered + Temporal Residual GAE(0.99, 0.95) Advantages ===
        B_steps = len(blk_norm)
        T_norm = torch.stack(blk_norm, 0).to(device)
        T_ag = torch.stack(blk_ag_arm, 0).to(device)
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

        n_crit_ep = 90 if it == 0 else 35
        for _ in range(n_crit_ep):
            c_ix = torch.randint(0, len(flat_x), (min(512, len(flat_x)),), device=device)
            l_v = F.smooth_l1_loss(critic(flat_x[c_ix], flat_tf[c_ix]), flat_g[c_ix])
            opt_critic.zero_grad(set_to_none=True)
            l_v.backward()
            opt_critic.step()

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

        rc_z = torch.cat(ret_clean_z, 0) if ret_clean_z else None
        rc_ag = torch.cat(ret_clean_ag, 0) if ret_clean_ag else None
        rc_mu = torch.cat(ret_clean_mu, 0) if ret_clean_mu else None

        # === Clipped PPO Actor Update + Speed-Aware Clean-Win Retention + Outer-PB Safe WM ===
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
                loss_kl = 2.8 * (mu_new - f_mu0[mb]).square().mean() + 0.55 * (mu_new - mu_ref).square().mean()

                # Speed-Aware Clean-Win Retention (protects ONLY fast clean wins with spd >= 5.15 & lx <= 3.72 & ~body!)
                loss_ret = torch.zeros((), device=device)
                if rc_z is not None and len(rc_z) >= 64:
                    ri = torch.randint(0, len(rc_z), (min(512, len(rc_z)),))
                    xz, xag, xmu = rc_z[ri].to(device), rc_ag[ri].to(device), rc_mu[ri].to(device)
                    pr_c = xag * arm_forward_from_pars(xz, arm_pars)
                    tg_c = xag * xmu
                    loss_ret = 6.0 * (pr_c - tg_c).square().mean() + 40.0 * F.relu((pr_c - tg_c).abs() - 0.0025).square().mean()

                (loss_ppo + loss_kl + loss_ret).backward()

                # Co-Trained Outer-PB Safe Position-Locked WM Auxiliary (once per PPO epoch, strict speed >= 5.25!)
                if s_i == 0 and len(outer_pb_wm_t) > 0:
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
                    l_flt = (58.0 * F.relu(out_w['lx'] - 3.55).square()
                             + 24.0 * F.relu(2.40 - out_w['lx']).square()
                             + 52.0 * F.relu(out_w['ly'].abs() - 0.60).square()
                             + 24.0 * F.relu(5.25 - out_w['spd']).square()
                             + 50.0 * F.relu(0.095 - out_w['nm']).square()) * qm
                    l_wm = 0.025 * (((l_plk + l_skp + l_flt).clamp(max=10.0)).mean())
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
                        sc_g = min(1.0, 0.15 / float(gn_wm))
                        W0_m.grad.add_(gw0 * sc_g); b0_m.grad.add_(gb0 * sc_g)
                        W2_m.grad.add_(gw2 * sc_g); b2_m.grad.add_(gb2 * sc_g)
                        W4_m.grad.add_(gw4 * sc_g); b4_m.grad.add_(gb4 * sc_g)

                torch.nn.utils.clip_grad_norm_(arm_pars, 1.0)
                opt_actor.step()

        # Per-iteration hard action trust-region cap (`step_da <= 0.011`)
        with torch.no_grad():
            d_step = float((arm_forward_from_pars(f_norm, arm_pars) - f_mu0).square().mean().sqrt())
            if d_step > 0.011:
                al_tr = 0.011 / d_step
                for p_cur, p_old in zip(arm_pars, pre_step_pars):
                    p_cur.data.copy_(p_old + al_tr * (p_cur.data - p_old))
                d_step = 0.011
            d_ref = float((arm_forward_from_pars(f_norm, arm_pars) - arm_forward_from_pars(f_norm, ref_pars)).square().mean().sqrt())
            for e_p, p_cur in zip(ema_pars, arm_pars):
                e_p.mul_(0.78).add_(p_cur.data, alpha=0.22)

        det_s = [stats[4 * i] for i in range(64)]
        exp_s = [stats[ln] for ln in range(lanes) if (ln % 4) != 0]
        med_lz = float(np.median(loc_zs) * 1000.0) if loc_zs else 0.0
        row_log = dict(
            iter=it, sigma=round(sigma, 4), dt_s=round(time.perf_counter() - t_ro, 1),
            hard=f'{n_hard}/{len(hard_pool)}',
            det_qstr=sum(x['qstr'] for x in det_s),
            det_frm=sum(x['frm'] for x in det_s),
            det_ball_rel=sum(x['ball_rel'] for x in det_s),
            det_ball_str=sum(x['ball_str'] for x in det_s),
            det_low_str=sum(x['low_str'] for x in det_s),
            det_rel_c5=sum(x['rel_c5'] for x in det_s),
            det_str_c5=sum(x['str_c5'] for x in det_s),
            det_body=sum(x['body'] for x in det_s),
            det_rnet=sum(x['rnet'] for x in det_s),
            exp_ball_str=sum(x['ball_str'] for x in exp_s),
            exp_rel_c5=sum(x['rel_c5'] for x in exp_s),
            med_loc_z_mm=round(med_lz, 1),
            step_da=round(d_step, 4), tot_da=round(d_ref, 4),
            ret_clean_n=sum(len(x) for x in ret_clean_z),
        )
        iter_logs.append(row_log)
        print(
            f"[V27 ITER {it:02d}/{args.iterations-1}] ({row_log['dt_s']:.1f}s) hard={row_log['hard']} | "
            f"DET64: qstr={row_log['det_qstr']} frm={row_log['det_frm']} b_rel={row_log['det_ball_rel']} b_str={row_log['det_ball_str']} (low<5={row_log['det_low_str']}) "
            f"REL_c5={row_log['det_rel_c5']} STR_c5={row_log['det_str_c5']} bg={row_log['det_body']} rnet={row_log['det_rnet']} | "
            f"EXP192: b_str={row_log['exp_ball_str']} rel_c5={row_log['exp_rel_c5']} | lz={med_lz:+.1f}mm da={d_step:.4f}/{d_ref:.4f}",
            flush=True,
        )
        if it == max(1, (args.iterations * 6) // 10) - 1:
            best_mid_pars = [p_t.detach().clone() for p_t in arm_pars]
        # Save periodic checkpoint
        torch.save(pack_ckpt_from_pars(arm_pars, row_log), args.output / f'iter_{it:02d}.pt')

    # === 8. Isolated 256-Serve End-to-End Complete5 Championship on VAL256_REC (`t <= 5.40 s`) ===
    ck_mid = pack_ckpt_from_pars(best_mid_pars, dict(stage='V27a_IterMid'))
    ck_ema = pack_ckpt_from_pars(ema_pars, dict(stage='V27b_EMASoup'))
    ck_fin = pack_ckpt_from_pars(arm_pars, dict(stage='V27c_Final'))
    finalists = [
        ('Base_V26a_ppo02', ck_init),
        ('V27a_IterMid', ck_mid),
        ('V27b_EMASoup', ck_ema),
        ('V27c_Final', ck_fin),
    ]
    for nm, ck in finalists:
        torch.save(ck, args.output / f'cand_{nm}.pt')

    # Evaluate all 4 finalists in identical resident GPU-PhysX on isolated VAL256_REC (128 PA + 128 PB)
    val_summary = {}
    for nm, ck in finalists:
        t_v = time.perf_counter()
        app_t = tuple(ck['actor'][k].to(device=device, dtype=torch.float32) for k in (
            'actor.approach.0.weight', 'actor.approach.0.bias',
            'actor.approach.2.weight', 'actor.approach.2.bias',
            'actor.approach.4.weight', 'actor.approach.4.bias',
        ))
        snapshot.restore(env)
        env.cases = val256_cases
        env.contact_records.clear()
        p_obs = obs_snap.clone()
        closed = torch.zeros(lanes, dtype=torch.bool, device=device)
        lat = {k: torch.zeros(lanes, dtype=torch.bool, device=device)
               for k in ('qstr', 'had_contact', 'frame_hit', 'released', 'crossed_net', 'landed_target',
                         'bnet', 'rnet', 'fault', 'body', 'relaxed_ok', 'strict_ok')}
        vout_lat = torch.full((lanes, 3), float('nan'), device=device)
        land_lat = torch.full((lanes, 3), float('nan'), device=device)
        nm_lat = torch.full((lanes,), float('nan'), device=device)
        min_fl_rl_mm = torch.full((lanes,), 999.0, device=device)
        min_dist = torch.full((lanes,), 9.9, device=device)
        W0_t, b0_t, W2_t, b2_t, W4_t, b4_t = app_t
        with torch.inference_mode():
            for _ in range(args.snapshot_tick, args.val_max_ticks):
                if stop_request['signal']:
                    break
                norm = mod_ref.normalizer(p_obs)
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                frozen = mod_ref.base(norm) + rg * mod_ref.recovery(norm) * mod_ref.recovery_scale
                agate = act_init.approach_action_gate(p_obs)
                app_out = F.linear(F.elu(F.linear(F.elu(F.linear(norm, W0_t, b0_t)), W2_t, b2_t)), W4_t, b4_t)
                act = (frozen + agate * app_out * mod_ref.approach_scale).clamp(-1.0, 1.0)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                b = env.e2e_boundary
                live = ~closed
                for k in lat:
                    lat[k] |= b[k] & live
                v_fin = live & torch.isfinite(b['vout']).all(dim=-1)
                vout_lat = torch.where(v_fin[:, None], b['vout'], vout_lat)
                l_fin = live & torch.isfinite(b['land_pt']).all(dim=-1)
                land_lat = torch.where(l_fin[:, None], b['land_pt'], land_lat)
                nm_fin = live & torch.isfinite(b['net_margin'])
                nm_lat = torch.where(nm_fin, b['net_margin'], nm_lat)
                post_l = live & b['qual_land'] & (~b['body'])
                min_fl_rl_mm = torch.where(post_l, torch.minimum(min_fl_rl_mm, torch.minimum(b['fl_gap'], b['rl_gap']) * 1000.0), min_fl_rl_mm)
                closed |= b['done']
        env._flush_contact_log()
        c_by_l = {int(rec['env_id']): rec for rec in env.contact_records if rec.get('episode_index', 0) == 0 and rec.get('first_racket_contact', False)}
        _, vst, vlz = compute_e2e_outcomes_and_reward(lat, vout_lat, land_lat, nm_lat, min_fl_rl_mm.cpu().tolist(), min_dist.cpu().tolist(), c_by_l)
        pa_s, pb_s = vst[:128], vst[128:]
        sv = dict(
            elapsed_s=round(time.perf_counter() - t_v, 1),
            qstr=sum(x['qstr'] for x in vst),
            frm=sum(x['frm'] for x in vst),
            ball_rel=sum(x['ball_rel'] for x in vst),
            ball_str=sum(x['ball_str'] for x in vst),
            low_str=sum(x['low_str'] for x in vst),
            loob=sum(x['loob'] for x in vst),
            rel_c5=sum(x['rel_c5'] for x in vst),
            str_c5=sum(x['str_c5'] for x in vst),
            pa_rel_c5=sum(x['rel_c5'] for x in pa_s),
            pb_rel_c5=sum(x['rel_c5'] for x in pb_s),
            pa_str_c5=sum(x['str_c5'] for x in pa_s),
            pb_str_c5=sum(x['str_c5'] for x in pb_s),
            body=sum(x['body'] for x in vst),
            rnet=sum(x['rnet'] for x in vst),
            med_loc_z_mm=round(float(np.median(vlz) * 1000.0), 1) if vlz else 0.0,
        )
        val_summary[nm] = sv
        print(
            f"[VAL256 {nm:16s}] ({sv['elapsed_s']:.1f}s) qstr={sv['qstr']}/256 frm={sv['frm']} "
            f"b_rel={sv['ball_rel']} b_str={sv['ball_str']} (low<5={sv['low_str']} loob={sv['loob']}) | "
            f"REL_c5={sv['rel_c5']}/256 (PA={sv['pa_rel_c5']} PB={sv['pb_rel_c5']}) "
            f"STR_c5={sv['str_c5']}/256 (PA={sv['pa_str_c5']} PB={sv['pb_str_c5']}) | "
            f"bg={sv['body']} rnet={sv['rnet']} lz={sv['med_loc_z_mm']:+.1f}mm",
            flush=True,
        )

    # Promote best zero-rnet candidate on combined (REL_c5 + STR_c5)
    valid_fin = [(nm, ck, val_summary[nm]) for nm, ck in finalists if val_summary[nm]['rnet'] == 0]
    win_nm, win_ck, win_s = max(valid_fin, key=lambda x: (x[2]['rel_c5'] + x[2]['str_c5'], x[2]['rel_c5'], x[2]['str_c5'], x[2]['ball_str'], -x[2]['body']))
    torch.save(win_ck, args.output / 'v27_grand_champion.pt')
    write_json(args.output / 'summary.json', dict(
        init_ckpt=str(args.init_ckpt),
        winner=win_nm,
        val256=val_summary,
        iter_logs=iter_logs,
    ))
    print(f"\n[V27 CHAMPION] Winner={win_nm}: REL_c5={win_s['rel_c5']}/256, STR_c5={win_s['str_c5']}/256, b_rel={win_s['ball_rel']}, b_str={win_s['ball_str']}, bg={win_s['body']}, rnet={win_s['rnet']}", flush=True)


if __name__ == '__main__':
    main()
