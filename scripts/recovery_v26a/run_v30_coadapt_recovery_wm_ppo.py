#!/usr/bin/env python3
"""V30 SuperMimic Dual-Phase 3-Member WM + 4-Way Antithetic GAE-Critic Recovery Co-Adaptation.

Co-adapts ONLY `actor.recovery.{0,2,4}.{weight,bias}` (111,186 params) on top of the winning Approach
champion (`--base-ckpt <APP_CHAMP>`, bit-freezing all Approach, Base, Normalizer, and `log_std` tensors)
to maximize BOTH Relaxed `complete5` AND Strict `complete5` on unseen serves:

1. Disjoint Dual-Phase 3-Member `wm_03` Differentiable Gradient (40 ms, K=4 ticks):
   - Buffer A (`wm_safe`): live tipover / low-clearance states (`roll < -10 deg`, `pitch > 7.5 deg`,
     `FL_thigh < 65 mm`, `RL_thigh < 75 mm`, `root_z < 155 mm`) -> anti-fall clearance & rollover arrest.
   - Buffer B (`wm_settle`): live upright post-landing settling states (`land_age >= 15`, `tilt < 16 deg`,
     `min_gap >= 30 mm`, `all_jvel > 0.78 | lin_xy > 0.24 | ang_vel > 0.75`) -> differentiable 40 ms
     damping directly on `leg_vel <= 0.68`, `arm_vel <= 0.68`, `lin_xy <= 0.20`, `ang_vel <= 0.65`,
     `tilt <= 10 deg`, eliminating the leg-sawtooth / anti-fall tradeoff seen in `ppo_run03`.
2. Exact Official `score_terminal_episode` Evaluation on Isolated `VAL256_REC` (128 PA + 128 PB):
   - Logs exact official `REL_c5`, `STR_c5`, `REL_rec`, `STR_rec`, `b_rel`, `b_str`, `bg_q`, `rnet`
     and saves `best_val256_pareto.pt`, `best_val256_strict.pt`, and `best_val256_relaxed.pt`.
3. Clean Self-Anchored Retention Fortress + `0..65 ms` Early-Arm Ball-Flight Lock:
   - Anchors early post-release arm (`t_since < 0.065s`) strictly to `APP_CHAMP`'s own `init_rec_anchor`
     so Approach's ball speed and sweet-spot landing are 100% preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path('/home/autodrive/supermimic_e1_v2_recovery_scale')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-ckpt', type=Path, required=True, help='Frozen winning Approach+Recovery checkpoint (APP_CHAMP)')
    p.add_argument('--init-rec-ckpt', type=Path, default=None, help='Optional separate warm-start Recovery checkpoint (defaults to --base-ckpt)')
    p.add_argument('--wm', type=Path, required=True, help='Calibrated 3-member wm_03 ensemble.pt')
    p.add_argument('--bundle', type=Path, required=True, help='Bundle containing WM contract')
    p.add_argument('--asset', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash/assets/quadsmash_full_racket_v4_r3.usd'))
    p.add_argument('--val-spec', type=Path, required=True, help='Isolated VAL256_REC spec json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--iterations', type=int, default=7)
    p.add_argument('--block-ticks', type=int, default=4)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--train-max-ticks', type=int, default=540)
    p.add_argument('--val-every', type=int, default=2)
    p.add_argument('--sigma-leg-init', type=float, default=0.020)
    p.add_argument('--sigma-leg-final', type=float, default=0.010)
    p.add_argument('--sigma-arm-init', type=float, default=0.008)
    p.add_argument('--sigma-arm-final', type=float, default=0.004)
    p.add_argument('--lr', type=float, default=1.6e-5)
    p.add_argument('--kl-target', type=float, default=0.0040)
    p.add_argument('--kl-hard', type=float, default=0.0075)
    p.add_argument('--wm-safe-weight', type=float, default=0.12)
    p.add_argument('--wm-settle-weight', type=float, default=0.12)
    p.add_argument('--wm-steps', type=int, default=4)
    p.add_argument('--wm-batch', type=int, default=40)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    if args.init_rec_ckpt is None:
        args.init_rec_ckpt = args.base_ckpt
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    # Pre-load pinocchio-backed WM & geometry on CPU BEFORE AppLauncher initializes Kit's boost.python!
    import torch
    from quadsmash.rl.dynamimic_ground_clearance import Go2GroundClearance
    from quadsmash.rl.dynamimic_recovery_wm_v1 import DynaMimicRecoveryWorldModel
    from quadsmash.rl.supermimic_full_body_geometry_v1 import FullBodyGeometryV1

    wm_bundle = torch.load(args.bundle, map_location='cpu', weights_only=False)
    wm_contract = wm_bundle['contract']
    del wm_bundle
    wm_cpu = DynaMimicRecoveryWorldModel(args.asset, wm_contract)
    wm_cpu.load_state_dict(torch.load(args.wm, map_location='cpu', weights_only=True))
    wm_cpu.requires_grad_(False).eval()
    wm_geom_cpu = FullBodyGeometryV1(wm_cpu.body.asset_sha256)
    wm_geom_cpu.enable_depth_batches()
    wm_gs_cpu = Go2GroundClearance(wm_geom_cpu)
    wm_fl_idx = wm_gs_cpu.names.index('FL_thigh')
    wm_rl_idx = wm_gs_cpu.names.index('RL_thigh')
    wm_limits_cpu = torch.tensor(wm_contract['profiles'][0]['position_limits'], dtype=torch.float32)
    print(f'[V30 WM] Pre-loaded 3-member world model from {args.wm.name} (FL={wm_fl_idx}, RL={wm_rl_idx})', flush=True)

    app_launcher = AppLauncher(args)
    _ = app_launcher.app

    stop_request = {'signal': None}

    def _on_sig(signum, _frame):
        stop_request['signal'] = signum
        print(f'\n[SIGNAL] Caught {signum}, finishing current step cleanly...', flush=True)

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    try:
        import numpy as np
        import torch
        from torch import nn
        import torch.nn.functional as F
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        from quadsmash.rl.dynamimic_ground_clearance import SHAPES
        from quadsmash.rl.dynamimic_lagrangian_v1 import mv, rotation
        from quadsmash.rl.dynamimic_recovery_wm_v1 import local_robot_state
        from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
        from quadsmash.rl.supermimic_physical_loop_loading_v1 import RECOVERY_NAMES
        from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
        from quadsmash.rl.supermimic_task_contract import (
            resolve_task_contract, make_task_cfg, require_resume_contract,
            zero_panel_reset_noise, validate_sweep_contract,
        )
        from quadsmash.rl.supermimic_terminal_scoring import (
            score_terminal_episode, relaxed_scoring_protocol, approach_ball_scoring_protocol,
        )
        from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
        from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
        from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
        from scripts.distill_native_recovery import focus_columns
        from scripts.freeze_full_racket_protocol_v4 import incoming_cases
        from scripts.train_dynamimic_recovery_bptt import InwardRequestClamp
        from scripts.train_grpo_physx import reserved_case_ids

        device = torch.device(args.physics_device)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        class NativeGo2Clearances(nn.Module):
            def __init__(self, env, asset_sha256: str):
                super().__init__()
                payload = SHAPES.read_bytes()
                if hashlib.sha256(payload).hexdigest() != 'e39c41e9b69e481aeac8907c2dfacb9f593cf54e00c8fb822696638ef083167b':
                    raise ValueError('Unexpected authored Go2 ground geometry')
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

        class TemporalRecoveryCritic(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(798, 256), nn.LayerNorm(256), nn.SiLU(),
                    nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
                    nn.Linear(128, 1),
                )
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

            def forward(self, norm_obs: torch.Tensor, meta4: torch.Tensor) -> torch.Tensor:
                return self.net(torch.cat([norm_obs.clamp(-10.0, 10.0), meta4], dim=-1)).squeeze(-1)

        # === 1. Load Frozen APP_CHAMP & Calibrated 3-Member WM ===
        base_ckpt = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
        init_rec_ckpt = torch.load(args.init_rec_ckpt, map_location='cpu', weights_only=False)
        exec_root = args.g07_execution_root.resolve()
        source_path = Path(base_ckpt['metadata']['init_policy_checkpoint']['path'])
        source = torch.load(source_path, map_location='cpu', weights_only=False)
        policy_execution, _ = resolve_contract(base_ckpt)
        rec_mode = policy_execution['recovery_gate']

        contract, protocol, _, receipt = resolve_task_contract(
            source, source_path, execution_root=exec_root, root=exec_root
        )
        check_contract = dict(contract)
        stored_tc = base_ckpt.get('metadata', {}).get('task_contract', {})
        if 'approach_ball_scoring' in stored_tc:
            check_contract['approach_ball_scoring'] = approach_ball_scoring_protocol()
        if 'relaxed_scoring' in stored_tc:
            check_contract['relaxed_scoring'] = relaxed_scoring_protocol()
        require_resume_contract(base_ckpt, check_contract)

        relaxed_proto = relaxed_scoring_protocol()
        run_contract = dict(contract, relaxed_scoring=relaxed_proto)
        run_contract.pop('approach_ball_scoring', None)
        scoring_protocol_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
        scoring_protocol_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

        wm = wm_cpu.to(device)
        wm_geom = wm_geom_cpu.to(device)
        wm_gs = wm_gs_cpu.to(device)
        wm_limits = wm_limits_cpu.to(device)
        print(f'[V30 WM] Moved 3-member world model to {device}', flush=True)

        # === 2. Strict Zero-Leakage Panels (VAL256_REC + Fresh Disjoint Training Stream) ===
        forb = set(reserved_case_ids(exec_root))
        p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
        for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
                   'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json'):
            pf = p27 / fn
            if pf.exists():
                forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])
        val256_cases = json.loads(args.val_spec.read_text())['cases']
        assert len(val256_cases) == 256 and len({c['case_id'] for c in val256_cases}) == 256
        forb.update(c['case_id'] for c in val256_cases)
        print(f'[V30 Panels] Loaded isolated VAL256_REC. Total forbidden IDs={len(forb)}', flush=True)

        hard_pool: dict[str, dict] = {}

        def sample_train_serves64(it_idx: int) -> tuple[list[dict], int]:
            hard_list = list(hard_pool.values())
            n_hard = min(22, len(hard_list))
            if n_hard > 0:
                rng_np = np.random.default_rng(args.seed + 13109 * (it_idx + 1))
                pick_idx = rng_np.choice(len(hard_list), size=n_hard, replace=False)
                chosen_hard = [hard_list[int(i)] for i in pick_idx]
            else:
                chosen_hard = []
            need = 64 - n_hard
            n_pa = need // 2
            n_pb = need - n_pa
            pa_raw = [c for c in incoming_cases(240, 951000 + 1013 * it_idx, 'A') if c['case_id'] not in forb]
            pb_raw = [c for c in incoming_cases(240, 952000 + 1013 * it_idx, 'B') if c['case_id'] not in forb]
            fresh = pa_raw[:n_pa] + pb_raw[:n_pb]
            assert len(fresh) == need
            forb.update(c['case_id'] for c in fresh)
            return chosen_hard + fresh, n_hard

        # === 3. Create Resident 256-Env GPU PhysX Environment ===
        lanes = 256
        cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
        cfg.seed, cfg.sim.device = args.seed, args.physics_device
        validate_sweep_contract(cfg, run_contract, None)
        val_max_ticks = int(round(cfg.episode_length_s / 0.01)) + 5
        noise = zero_panel_reset_noise(lanes, args.seed)
        asset_sha = run_contract['asset']['sha256']

        class ResidentRecoveryEnv(SuperMimicEnvV1, FrozenPanelEnv):
            def _get_dones(self):
                terminated, timed_out = super()._get_dones()
                if not hasattr(self, 'go2_clearances'):
                    self.go2_clearances = NativeGo2Clearances(self, asset_sha)
                d = self.robot.data
                g = d.projected_gravity_b
                roll = torch.atan2(g[:, 1], -g[:, 2])
                pitch = torch.asin(g[:, 0].clamp(-1.0, 1.0))
                tilt = torch.maximum(roll.abs(), pitch.abs())
                lin_xy = d.root_link_lin_vel_w[:, :2].norm(dim=-1)
                ang_vel = d.root_ang_vel_w.norm(dim=-1)
                ang_vel_b = d.root_ang_vel_b
                leg_vel = d.joint_vel[:, self.joint_ids[:12]].abs().amax(-1)
                arm_vel = d.joint_vel[:, self.joint_ids[12:]].abs().amax(-1)
                all_jvel = torch.maximum(leg_vel, arm_vel)
                root_z = d.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
                gaps = self.go2_clearances(self)
                fl_thigh_gap = gaps[:, self.go2_clearances.fl_thigh]
                rl_thigh_gap = gaps[:, self.go2_clearances.rl_thigh]
                min_gap = gaps.amin(-1)
                support_frac = self.observed_foot_contact.float().mean(-1)
                support_cnt = self.observed_foot_contact.sum(-1)
                net_dist = self.cfg.net_x_m - (d.body_link_pos_w[:, self.racket_body_id, 0] - self.scene.env_origins[:, 0])
                r = self.contact_recovery
                low_root = (terminated & (~timed_out) & (~self.terminated_success)
                            & (~self.body_ground_seen) & (~self.rally.robot_net_fault) & (root_z < 0.12))
                last_base_act = self._sm_residual_controller.last_base_action
                self.rec_boundary = dict(
                    roll=roll.detach().clone(),
                    pitch=pitch.detach().clone(),
                    tilt=tilt.detach().clone(),
                    wx_body=ang_vel_b[:, 0].detach().clone(),
                    wy_body=ang_vel_b[:, 1].detach().clone(),
                    lin_xy=lin_xy.detach().clone(),
                    ang_vel=ang_vel.detach().clone(),
                    leg_vel=leg_vel.detach().clone(),
                    arm_vel=arm_vel.detach().clone(),
                    all_jvel=all_jvel.detach().clone(),
                    root_z=root_z.detach().clone(),
                    fl_thigh_gap=fl_thigh_gap.detach().clone(),
                    rl_thigh_gap=rl_thigh_gap.detach().clone(),
                    min_gap=min_gap.detach().clone(),
                    support_frac=support_frac.detach().clone(),
                    support_cnt=support_cnt.detach().clone(),
                    net_dist=net_dist.detach().clone(),
                    landed=self.landed_once.detach().clone(),
                    body=self.body_ground_seen.detach().clone(),
                    net=self.rally.robot_net_fault.detach().clone(),
                    low_root=low_root.detach().clone(),
                    qstr=(self.rally.legal_initial_contact & self.rally.string_hit & self.rally.airborne_string_hit).detach().clone(),
                    qual_land=r.qualified_landing.detach().clone(),
                    strict_run=r.stable_run.detach().clone(),
                    longest_strict=r.longest_stable.detach().clone(),
                    strict_ok=(r.success(self) & (root_z >= 0.12)).detach().clone(),
                    relaxed_run=r.relaxed_run.detach().clone(),
                    longest_relaxed=r.relaxed_longest.detach().clone(),
                    relaxed_ok=(r.relaxed_success & (~self.body_ground_seen)).detach().clone(),
                    done=(terminated | timed_out).detach().clone(),
                    targets_after=self._sm_joint_targets.detach().clone(),
                    last_base_act=last_base_act.detach().clone() if last_base_act is not None else None,
                )
                return terminated, timed_out

        env = ResidentRecoveryEnv(
            cfg, cases=val256_cases, reset_noise=noise,
            residual_policy_checkpoint=source, g07_execution_root=exec_root,
            contact_flight_recovery=run_contract['contact_flight_recovery'],
            relaxed_protocol=run_contract['relaxed_scoring'],
            relaxed_survival_diagnostic=True,
        )
        wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
        mixer_scale = env._sm_residual_controller.mixer.scale.to(device).detach().clone()  # [18]
        lim_lo = wm_limits[:, 0].to(device)
        lim_hi = wm_limits[:, 1].to(device)
        lim_span = lim_hi - lim_lo

        # === 4. Load Actor with Frozen APP_CHAMP Base+Approach+Normalizer & Trainable Recovery ===
        actor, _ = load_ppo_initialized_actor(source_path, device)
        init_sd = {k: v.clone() for k, v in base_ckpt['actor'].items()}
        for k in RECOVERY_NAMES:
            init_sd[k] = init_rec_ckpt['actor'][k].clone()
        actor.load_state_dict(init_sd, strict=True)
        if policy_execution.get('arm_preparation_seconds') is not None:
            actor.configure_approach_gate(policy_execution['arm_preparation_seconds'])
        actor.eval()

        for name, param in actor.named_parameters():
            param.requires_grad_(name in RECOVERY_NAMES)
        assert set(n for n, p_ in actor.named_parameters() if p_.requires_grad) == set(RECOVERY_NAMES)
        rec_head = actor.actor.recovery
        rec_scale = actor.actor.recovery_scale

        init_rec_anchor = {k: p_.detach().clone() for k, p_ in rec_head.named_parameters()}
        frozen_nonrec = {k: v.clone() for k, v in base_ckpt['actor'].items() if k not in RECOVERY_NAMES}

        @torch.no_grad()
        def eval_rec_dict(z: torch.Tensor, pdict: dict[str, torch.Tensor]) -> torch.Tensor:
            h = F.elu(F.linear(z, pdict['0.weight'], pdict['0.bias']))
            h = F.elu(F.linear(h, pdict['2.weight'], pdict['2.bias']))
            return F.linear(h, pdict['4.weight'], pdict['4.bias'])

        def save_verified_checkpoint(out_path: Path, extra_meta: dict):
            sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            for k, ref_v in frozen_nonrec.items():
                if not torch.equal(sd[k], ref_v):
                    raise RuntimeError(f'FROZEN CONTRACT VIOLATION on tensor: {k}')
            changed = sorted(k for k in base_ckpt['actor'] if not torch.equal(sd[k], base_ckpt['actor'][k]))
            if not set(changed).issubset(set(RECOVERY_NAMES)):
                raise RuntimeError(f'Non-recovery tensors modified: {set(changed) - set(RECOVERY_NAMES)}')
            payload = dict(base_ckpt)
            payload['actor'] = sd
            payload['metadata'] = dict(base_ckpt['metadata'], v30_coadapt_recovery_wm_ppo=extra_meta)
            tmp = out_path.with_suffix('.tmp')
            torch.save(payload, tmp)
            os.replace(tmp, out_path)
            return changed

        # === 5. Capture Single Resident Snapshot @ tick 197 ===
        t0 = time.perf_counter()
        obs, _ = wrapper.reset()
        with torch.inference_mode():
            for tick in range(args.snapshot_tick):
                p_obs = obs['policy']
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                if rg.any():
                    raise RuntimeError(f'Unexpected pre-snapshot release at tick {tick}')
                act = actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                obs, _, done, _ = wrapper.step(act)
                if done.any():
                    raise RuntimeError(f'Unexpected pre-snapshot termination at tick {tick}')
        snapshot = NativeApproachRestart.capture(env)
        obs_snap = obs['policy'].detach().clone()
        print(f'[V30 Snapshot] Captured tick {args.snapshot_tick} snapshot in {time.perf_counter()-t0:.1f}s (val_max_ticks={val_max_ticks})', flush=True)

        # === 6. Balanced Anti-Tipover + Strict-Settling + Anti-Sawtooth Step Reward ===
        leg_saw_w = torch.tensor([1.0] * 8 + [1.6] * 4, dtype=torch.float32, device=device)

        def step_reward(b, prev_strict, prev_relaxed, prev_body, prev_net, prev_tgt1, prev_tgt2, land_age, alive):
            roll_neg_ex = (-b['roll'] - math.radians(10.0)).relu()
            pitch_pos_ex = (b['pitch'] - math.radians(8.0)).relu()
            r_air = (
                0.025 * torch.exp(-(b['tilt'] / math.radians(18.0)).square())
                + 0.030 * torch.exp(-(roll_neg_ex / math.radians(10.0)).square())
                + 0.025 * torch.exp(-(pitch_pos_ex / math.radians(10.0)).square())
                + 0.015 * torch.exp(-b['ang_vel'].square())
                + 0.010 * (b['net_dist'] / 0.30).clamp(0.0, 1.0)
            )
            left_roll_ex = (-b['roll'] - math.radians(12.0)).relu() / math.radians(12.0)
            pitch_dn_ex = (b['pitch'] - math.radians(9.0)).relu() / math.radians(10.0)
            right_roll_ex = (b['roll'] - math.radians(14.0)).relu() / math.radians(12.0)
            tip_left_vel = ((-b['roll'] - math.radians(8.0)).relu() / math.radians(12.0)) * b['wx_body'].relu()
            tip_fwd_vel = ((b['pitch'] - math.radians(6.0)).relu() / math.radians(10.0)) * b['wy_body'].relu()
            upright = (
                0.05 * torch.exp(-(b['tilt'] / math.radians(22.0)).square())
                + 0.12 * torch.exp(-(b['tilt'] / math.radians(10.0)).square())
                - 0.26 * left_roll_ex.clamp(max=2.5).square()
                - 0.18 * pitch_dn_ex.clamp(max=2.5).square()
                - 0.14 * right_roll_ex.clamp(max=2.5).square()
                - 0.24 * tip_left_vel.clamp(max=2.0)
                - 0.18 * tip_fwd_vel.clamp(max=2.0)
            )
            fl_rl_min = torch.minimum(b['fl_thigh_gap'], b['rl_thigh_gap'])
            clearance = (
                0.08 * ((b['root_z'] - 0.130) / 0.120).clamp(0.0, 1.0)
                - 0.45 * ((0.142 - b['root_z']).relu() / 0.015).clamp(max=2.0)
                + 0.05 * (b['fl_thigh_gap'] / 0.095).clamp(0.0, 1.0)
                + 0.05 * (b['rl_thigh_gap'] / 0.115).clamp(0.0, 1.0)
                - 0.45 * ((0.045 - fl_rl_min).relu() / 0.030).clamp(max=2.0)
                - 0.38 * ((0.018 - b['min_gap']).relu() / 0.018).clamp(max=2.0)
            )
            bounce_win = (land_age >= 1) & (land_age <= 35)
            micro_bounce_pen = torch.where(bounce_win & (b['support_cnt'] == 0), torch.full_like(b['root_z'], 1.50), torch.zeros_like(b['root_z']))
            calm_body = (
                0.05 * b['support_frac']
                + 0.05 * torch.exp(-(b['lin_xy'] / 0.24).square())
                + 0.05 * torch.exp(-(b['ang_vel'] / 0.65).square())
                - micro_bounce_pen
            )
            jvel = b['all_jvel']
            cur_tgt = b['targets_after'][:, :12]
            saw_pen = torch.zeros_like(jvel)
            if prev_tgt1 is not None and prev_tgt2 is not None:
                dt1 = cur_tgt - prev_tgt1
                dt2 = cur_tgt - 2.0 * prev_tgt1 + prev_tgt2
                settling = (land_age >= 15).float()
                saw_pen = settling * (26.0 * (dt2.square() * leg_saw_w).mean(-1) + 7.0 * (dt1.square() * leg_saw_w).mean(-1))
            calm_joints = (
                0.11 * torch.exp(-(jvel / 0.60).square())
                + 0.09 * (jvel <= 0.92).float()
                - 0.22 * (b['leg_vel'] - 0.80).relu().clamp(max=3.0)
                - 0.10 * (b['arm_vel'] - 0.80).relu().clamp(max=3.0)
                - saw_pen
            )
            r_land = 0.02 + upright + clearance + calm_body + calm_joints
            dense = torch.where(b['landed'], r_land, r_air)

            d_strict = (b['longest_strict'] - prev_strict).clamp_min(0.0)
            d_relaxed = (b['longest_relaxed'] - prev_relaxed).clamp_min(0.0)
            clean = (~b['body']) & (~b['net'])
            progress_rew = (
                0.08 * (b['strict_run'] > 0.0).float()
                + 6.5 * (d_strict / 0.80)
                + 2.5 * (d_relaxed / 0.40)
            )
            rew = clean.float() * (dense + progress_rew)
            rew = rew - 28.0 * (b['body'] & (~prev_body)).float()
            rew = rew - 35.0 * (b['net'] & (~prev_net)).float()
            rew = torch.where(b['low_root'] & (~prev_body) & (~prev_net), torch.full_like(rew, -18.0), rew)
            return rew * alive.float()

        # === 7. EXACT Official `score_terminal_episode` Evaluation on Isolated VAL256_REC ===
        @torch.inference_mode()
        def eval_val256(tag: str) -> dict:
            t_ev = time.perf_counter()
            snapshot.restore(env)
            env.cases = val256_cases
            cursor = len(env.rally_records)
            first_rec: dict[int, dict] = {}
            p_obs = obs_snap.clone()
            for tick in range(args.snapshot_tick, val_max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                act = actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                for rec in env.rally_records[cursor:]:
                    ln = int(rec['env_id'])
                    if rec.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec
                cursor = len(env.rally_records)
                if len(first_rec) == lanes:
                    break
            if len(first_rec) != lanes:
                raise RuntimeError(f'eval_val256({tag}): only {len(first_rec)}/{lanes} terminal records')

            res = dict(
                tag=tag, elapsed_s=round(time.perf_counter() - t_ev, 1), n=256,
                qstr=0, rnet=0, bg=0, bg_q=0, b_rel=0, b_str=0,
                rel_rec=0, str_rec=0, rel_c5=0, str_c5=0,
                pa_rc5=0, pb_rc5=0, pa_sc5=0, pb_sc5=0,
                pa_str_rec=0, pb_str_rec=0, surv1s=0,
            )
            for i in range(lanes):
                rec = first_rec[i]
                sc_r = score_terminal_episode(rec, scoring_protocol_rel)
                sc_s = score_terminal_episode(rec, scoring_protocol_str)
                is_a = (i < 128)
                qstr = bool(sc_r['qualified_airborne_string_contact'])
                rnet = bool(rec.get('robot_net_fault'))
                bg = bool(rec.get('body_ground_seen'))
                b_rel = bool(sc_r['ball_side_complete_except_recovery'])
                b_str = bool(sc_s['ball_side_complete_except_recovery'])
                rel_rec = bool(sc_r['recovery_success']) and qstr
                str_rec = bool(sc_s['recovery_success']) and qstr
                rel_c5 = bool(sc_r['complete5'])
                str_c5 = bool(sc_s['complete5'])
                surv1s = bool((sc_r.get('relaxed_survival_one_second') or {}).get('success'))
                res['qstr'] += int(qstr)
                res['rnet'] += int(rnet)
                res['bg'] += int(bg)
                res['bg_q'] += int(bg and qstr)
                res['b_rel'] += int(b_rel)
                res['b_str'] += int(b_str)
                res['rel_rec'] += int(rel_rec)
                res['str_rec'] += int(str_rec)
                res['rel_c5'] += int(rel_c5)
                res['str_c5'] += int(str_c5)
                res['surv1s'] += int(surv1s)
                if is_a:
                    res['pa_rc5'] += int(rel_c5); res['pa_sc5'] += int(str_c5); res['pa_str_rec'] += int(str_rec)
                else:
                    res['pb_rc5'] += int(rel_c5); res['pb_sc5'] += int(str_c5); res['pb_str_rec'] += int(str_rec)

            nq = max(1, res['qstr'])
            print(
                f"[V30 VAL256 {tag:10s}] ({res['elapsed_s']:.1f}s) qstr={res['qstr']} b_rel={res['b_rel']} b_str={res['b_str']} rnet={res['rnet']} "
                f"| bg={res['bg']}(q={res['bg_q']}) REL_rec={res['rel_rec']}/{res['qstr']} ({100*res['rel_rec']/nq:.1f}%) "
                f"STR_rec={res['str_rec']}/{res['qstr']} ({100*res['str_rec']/nq:.1f}%) "
                f"| REL_c5={res['rel_c5']}/256 [A={res['pa_rc5']} B={res['pb_rc5']}] "
                f"| STR_c5={res['str_c5']}/256 [A={res['pa_sc5']} B={res['pb_sc5']}]",
                flush=True,
            )
            return res

        def rank_pareto(r: dict):
            return (-r['rnet'], 1.2 * r['rel_c5'] + 1.0 * r['str_c5'] - 0.5 * r['bg_q'], r['str_c5'], r['rel_c5'], -r['bg_q'])

        def rank_strict(r: dict):
            return (-r['rnet'], r['str_c5'], r['rel_c5'], r['str_rec'], -r['bg_q'])

        def rank_relaxed(r: dict):
            return (-r['rnet'], r['rel_c5'], r['str_c5'], -r['bg_q'])

        val_history = []
        base_val = eval_val256('iter00_base')
        val_history.append(base_val)
        best_p_val, best_p_rk = base_val, rank_pareto(base_val)
        best_s_val, best_s_rk = base_val, rank_strict(base_val)
        best_r_val, best_r_rk = base_val, rank_relaxed(base_val)
        save_verified_checkpoint(args.output / 'best_val256_pareto.pt', dict(stage='iter00_base', val256=base_val))
        save_verified_checkpoint(args.output / 'best_val256_strict.pt', dict(stage='iter00_base', val256=base_val))
        save_verified_checkpoint(args.output / 'best_val256_relaxed.pt', dict(stage='iter00_base', val256=base_val))

        # === 8. Critic, Optimizers, Clean Retention & Disjoint Dual-Phase WM Buffers ===
        RET_SCALE = 25.0
        critic = TemporalRecoveryCritic().to(device)
        opt_critic = torch.optim.AdamW(critic.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
        opt_actor = torch.optim.Adam(rec_head.parameters(), lr=args.lr)

        ret_strict_z: list[torch.Tensor] = []
        ret_strict_tgt: list[torch.Tensor] = []
        ret_relaxed_z: list[torch.Tensor] = []
        ret_relaxed_tgt: list[torch.Tensor] = []
        ret_early_arm_z: list[torch.Tensor] = []
        ret_early_arm_tgt: list[torch.Tensor] = []

        # Buffer A: High-risk tipover/clearance states (anti-fall)
        wm_safe = {k: [] for k in ('z', 'p55', 'bres', 'btgt', 'cold')}
        # Buffer B: Upright post-landing settling states (anti-sawtooth / strict velocity damping)
        wm_settle = {k: [] for k in ('z', 'p55', 'bres', 'btgt', 'cold')}
        mixer_audited = False

        # === 9. Main Resident Dual-Phase WM + 4-Way Antithetic GAE-Critic PPO Loop ===
        K_blk = args.block_ticks
        iter_logs = []

        for it in range(args.iterations):
            if stop_request['signal']:
                break
            t_it = time.perf_counter()
            serves64, n_hard = sample_train_serves64(it)
            cases256 = [c for c in serves64 for _ in range(4)]

            frac = it / max(1, args.iterations - 1)
            sig_l = args.sigma_leg_init * (1.0 - frac) + args.sigma_leg_final * frac
            sig_a = args.sigma_arm_init * (1.0 - frac) + args.sigma_arm_final * frac
            sigma = torch.tensor([sig_l] * 12 + [sig_a] * 6, dtype=torch.float32, device=device)

            cur_lr = args.lr * (0.5 + 0.5 * math.cos(math.pi * frac))
            for pg in opt_actor.param_groups:
                pg['lr'] = max(cur_lr, 5.0e-6)

            snapshot.restore(env)
            env.cases = cases256
            p_obs = obs_snap.clone()

            rng = torch.Generator(device=device)
            rng.manual_seed(args.seed + 104729 * (it + 1))

            max_blks = (args.train_max_ticks - args.snapshot_tick) // K_blk + 4
            e1_tbl = (torch.randn((64, max_blks, 18), generator=rng, device=device) * sigma[None, None, :]).clamp(
                -2.5 * sigma[None, None, :], 2.5 * sigma[None, None, :]
            )
            e2_tbl = (torch.randn((64, max_blks, 18), generator=rng, device=device) * sigma[None, None, :]).clamp(
                -2.5 * sigma[None, None, :], 2.5 * sigma[None, None, :]
            )
            serve_idx = torch.arange(lanes, device=device) // 4
            lane_mod = torch.arange(lanes, device=device) % 4

            closed = torch.zeros(lanes, dtype=torch.bool, device=device)
            prev_body = torch.zeros(lanes, dtype=torch.bool, device=device)
            prev_net = torch.zeros(lanes, dtype=torch.bool, device=device)
            prev_rel_ok = torch.zeros(lanes, dtype=torch.bool, device=device)
            prev_str_ok = torch.zeros(lanes, dtype=torch.bool, device=device)
            prev_strict_s = torch.zeros(lanes, device=device)
            prev_relaxed_s = torch.zeros(lanes, device=device)
            prev_tgt1 = None
            prev_tgt2 = None
            land_age = torch.zeros(lanes, dtype=torch.long, device=device)

            age_ticks = torch.zeros(lanes, dtype=torch.long, device=device)
            cur_eps = torch.zeros((lanes, 18), device=device)
            blk_open = torch.zeros(lanes, dtype=torch.bool, device=device)
            blk_rew_acc = torch.zeros(lanes, device=device)
            blk_z_buf = torch.zeros((lanes, 794), device=device)
            blk_meta_buf = torch.zeros((lanes, 4), device=device)
            blk_old_head_buf = torch.zeros((lanes, 18), device=device)
            blk_raw_mean_buf = torch.zeros((lanes, 18), device=device)
            blk_eps_buf = torch.zeros((lanes, 18), device=device)

            lane_blks_z = [[] for _ in range(lanes)]
            lane_blks_meta = [[] for _ in range(lanes)]
            lane_blks_old = [[] for _ in range(lanes)]
            lane_blks_mean = [[] for _ in range(lanes)]
            lane_blks_eps = [[] for _ in range(lanes)]
            lane_blks_rew = [[] for _ in range(lanes)]
            lane_blks_done = [[] for _ in range(lanes)]

            det_z_per_lane = [[] for _ in range(64)]
            det_tgt_per_lane = [[] for _ in range(64)]
            det_early_z = []
            det_early_tgt = []

            it_safe = {k: [] for k in wm_safe}
            it_settle = {k: [] for k in wm_settle}

            latched = {k: torch.zeros(lanes, dtype=torch.bool, device=device)
                       for k in ('qstr', 'body', 'net', 'low_root', 'relaxed_ok', 'strict_ok')}
            tot_ep_rew = torch.zeros(lanes, device=device)

            with torch.inference_mode():
                for tick in range(args.snapshot_tick, args.train_max_ticks):
                    if stop_request['signal']:
                        break
                    rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                    rel_t = env.rally.release_time.reshape(-1)
                    t_since = (p_obs[:, 775] - rel_t).clamp_min(0.0)
                    alive_post = (env.episode_index == 0) & (~closed) & rg.reshape(-1).bool() & (~prev_body) & (~prev_net)

                    norm = actor.actor.normalizer(p_obs)
                    old_head = rec_head(norm)
                    mean_act = actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc

                    det_post_mask = alive_post & (lane_mod == 0) & (t_since >= 0.04)
                    if det_post_mask.any():
                        d_pre = env.robot.data
                        s_pre = env.shuttle.data
                        p55_pre = torch.cat((
                            d_pre.root_pos_w - env.scene.env_origins,
                            d_pre.root_quat_w,
                            d_pre.root_link_lin_vel_w,
                            d_pre.root_ang_vel_w,
                            d_pre.joint_pos[:, env.joint_ids],
                            d_pre.joint_vel[:, env.joint_ids],
                            s_pre.root_pos_w - env.scene.env_origins,
                            s_pre.root_lin_vel_w,
                        ), dim=-1)
                        base_res_pre = mean_act - old_head * rec_scale
                    else:
                        p55_pre = None
                        base_res_pre = None

                    # Lock 0..65 ms post-release arm strictly to APP_CHAMP's own init_rec_anchor -> zero ball drift!
                    early_det = alive_post & (lane_mod == 0) & (t_since < 0.065)
                    if early_det.any():
                        ez = norm[early_det]
                        det_early_z.append(ez.cpu())
                        det_early_tgt.append(eval_rec_dict(ez, init_rec_anchor)[:, 12:].cpu())

                    eligible = alive_post & (t_since >= 0.04)
                    is_start = eligible & ((age_ticks % K_blk) == 0)

                    need_flush = blk_open & (is_start | (~eligible))
                    if need_flush.any():
                        for ln in need_flush.nonzero(as_tuple=False).flatten().tolist():
                            lane_blks_z[ln].append(blk_z_buf[ln].cpu())
                            lane_blks_meta[ln].append(blk_meta_buf[ln].cpu())
                            lane_blks_old[ln].append(blk_old_head_buf[ln].cpu())
                            lane_blks_mean[ln].append(blk_raw_mean_buf[ln].cpu())
                            lane_blks_eps[ln].append(blk_eps_buf[ln].cpu())
                            lane_blks_rew[ln].append(float(blk_rew_acc[ln].item()))
                            lane_blks_done[ln].append(bool(not eligible[ln].item()))
                        blk_open[need_flush] = False
                        blk_rew_acc[need_flush] = 0.0

                    if is_start.any():
                        b_idx = (age_ticks // K_blk).clamp(max=max_blks - 1)
                        s_i = serve_idx[is_start]
                        b_i = b_idx[is_start]
                        lm = lane_mod[is_start]
                        e_pick = torch.zeros((len(s_i), 18), device=device)
                        e_pick[lm == 1] = e1_tbl[s_i[lm == 1], b_i[lm == 1]]
                        e_pick[lm == 2] = -e1_tbl[s_i[lm == 2], b_i[lm == 2]]
                        e_pick[lm == 3] = e2_tbl[s_i[lm == 3], b_i[lm == 3]]
                        cur_eps[is_start] = e_pick

                        blk_open[is_start] = True
                        blk_rew_acc[is_start] = 0.0
                        blk_z_buf[is_start] = norm[is_start]
                        meta4 = torch.stack((
                            (t_since / 2.5).clamp(0.0, 1.5),
                            env.landed_once.float(),
                            (env.contact_recovery.stable_run / 0.8).clamp(0.0, 1.5),
                            (env.contact_recovery.relaxed_run / 0.4).clamp(0.0, 1.5),
                        ), dim=-1)
                        blk_meta_buf[is_start] = meta4[is_start]
                        blk_old_head_buf[is_start] = old_head[is_start]
                        blk_raw_mean_buf[is_start] = mean_act[is_start]
                        blk_eps_buf[is_start] = cur_eps[is_start]

                    rec_det = eligible & (lane_mod == 0) & ((age_ticks % 4) == 0)
                    if rec_det.any():
                        rd_ids = rec_det.nonzero(as_tuple=False).flatten()
                        for ln in rd_ids.tolist():
                            si = ln // 4
                            det_z_per_lane[si].append(norm[ln].cpu())
                            det_tgt_per_lane[si].append(old_head[ln].cpu())

                    eff_eps = torch.where(eligible[:, None], cur_eps, torch.zeros_like(cur_eps))
                    exec_act = (mean_act + eff_eps).clamp(-1.0, 1.0)

                    obs_n, _, _, _ = wrapper.step(exec_act)
                    p_obs = obs_n['policy']
                    b = env.rec_boundary

                    live_ep = ~closed
                    land_age = torch.where(live_ep & b['landed'] & (~b['body']), land_age + 1, torch.zeros_like(land_age))

                    # Audit exact 18-joint ResidualActionMixerV4 mapping ONCE + harvest DISJOINT Buffer A (safe) & Buffer B (settle)
                    if p55_pre is not None and b['last_base_act'] is not None:
                        base_tgt_all = lim_lo + 0.5 * (b['last_base_act'] + 1.0) * lim_span
                        if not mixer_audited:
                            aud_m = det_post_mask & (~b['done'])
                            if aud_m.any():
                                pred_leg = (base_tgt_all[aud_m, :12] + exec_act[aud_m, :12] * mixer_scale[:12]).clamp(lim_lo[:12], lim_hi[:12])
                                max_err = (pred_leg - b['targets_after'][aud_m, :12]).abs().max().item()
                                print(f'[V30 WM-Mixer Audit] Max leg target err = {max_err:.3e} rad (assert < 1e-3)', flush=True)
                                assert max_err < 1e-3, f'Mixer target mismatch: {max_err}'
                                mixer_audited = True

                        if (tick % 2) == 0:
                            base_ok = det_post_mask & b['landed'] & (~b['body']) & (~b['done'])
                            # Buffer A: Genuine tipover / low-clearance danger (anti-fall)
                            m_safe = base_ok & (
                                (b['roll'] < -math.radians(11.5))
                                | (b['pitch'] > math.radians(8.5))
                                | (b['fl_thigh_gap'] < 0.052)
                                | (b['rl_thigh_gap'] < 0.060)
                                | (b['root_z'] < 0.148)
                            )
                            if m_safe.any():
                                it_safe['z'].append(norm[m_safe].cpu())
                                it_safe['p55'].append(p55_pre[m_safe].cpu())
                                it_safe['bres'].append(base_res_pre[m_safe].cpu())
                                it_safe['btgt'].append(base_tgt_all[m_safe, :12].cpu())
                                it_safe['cold'].append(b['targets_after'][m_safe].cpu())

                            # Buffer B: Upright post-landing settling (strict velocity/sway damping, disjoint from Buffer A!)
                            m_settle = base_ok & (~m_safe) & (land_age >= 15) & (b['tilt'] < math.radians(16.0)) & (b['root_z'] >= 0.148) & (
                                (b['all_jvel'] > 0.78) | (b['lin_xy'] > 0.24) | (b['ang_vel'] > 0.75)
                            )
                            if m_settle.any():
                                it_settle['z'].append(norm[m_settle].cpu())
                                it_settle['p55'].append(p55_pre[m_settle].cpu())
                                it_settle['bres'].append(base_res_pre[m_settle].cpu())
                                it_settle['btgt'].append(base_tgt_all[m_settle, :12].cpu())
                                it_settle['cold'].append(b['targets_after'][m_settle].cpu())

                    for k in latched:
                        latched[k] |= b[k] & live_ep

                    r_step = step_reward(b, prev_strict_s, prev_relaxed_s, prev_body, prev_net, prev_tgt1, prev_tgt2, land_age, alive_post)
                    prev_tgt2 = prev_tgt1
                    prev_tgt1 = b['targets_after'][:, :12]
                    new_rel = b['relaxed_ok'] & (~prev_rel_ok) & (~b['body']) & (~b['net']) & live_ep
                    new_str = b['strict_ok'] & (~prev_str_ok) & (~b['body']) & (~b['net']) & live_ep
                    r_step = r_step + 6.0 * new_rel.float() + 16.0 * new_str.float()

                    tot_ep_rew += r_step
                    blk_rew_acc = torch.where(blk_open, blk_rew_acc + r_step, blk_rew_acc)

                    term_now = blk_open & (b['body'] | b['net'] | b['done'])
                    if term_now.any():
                        for ln in term_now.nonzero(as_tuple=False).flatten().tolist():
                            lane_blks_z[ln].append(blk_z_buf[ln].cpu())
                            lane_blks_meta[ln].append(blk_meta_buf[ln].cpu())
                            lane_blks_old[ln].append(blk_old_head_buf[ln].cpu())
                            lane_blks_mean[ln].append(blk_raw_mean_buf[ln].cpu())
                            lane_blks_eps[ln].append(blk_eps_buf[ln].cpu())
                            lane_blks_rew[ln].append(float(blk_rew_acc[ln].item()))
                            lane_blks_done[ln].append(True)
                        blk_open[term_now] = False
                        blk_rew_acc[term_now] = 0.0

                    age_ticks = torch.where(eligible, age_ticks + 1, age_ticks)
                    prev_strict_s = torch.where(live_ep, b['longest_strict'], prev_strict_s)
                    prev_relaxed_s = torch.where(live_ep, b['longest_relaxed'], prev_relaxed_s)
                    prev_body |= b['body'] & live_ep
                    prev_net |= b['net'] & live_ep
                    prev_rel_ok |= b['relaxed_ok'] & live_ep
                    prev_str_ok |= b['strict_ok'] & live_ep
                    closed |= b['done']

                if blk_open.any():
                    for ln in blk_open.nonzero(as_tuple=False).flatten().tolist():
                        lane_blks_z[ln].append(blk_z_buf[ln].cpu())
                        lane_blks_meta[ln].append(blk_meta_buf[ln].cpu())
                        lane_blks_old[ln].append(blk_old_head_buf[ln].cpu())
                        lane_blks_mean[ln].append(blk_raw_mean_buf[ln].cpu())
                        lane_blks_eps[ln].append(blk_eps_buf[ln].cpu())
                        lane_blks_rew[ln].append(float(blk_rew_acc[ln].item()))
                        lane_blks_done[ln].append(False)

            if stop_request['signal']:
                break

            # Maintain rolling dual WM buffers (~10,000 states each)
            for buf, src in ((wm_safe, it_safe), (wm_settle, it_settle)):
                if src['z']:
                    for k in buf:
                        buf[k].append(torch.cat(src[k], 0))
                    while sum(len(x) for x in buf['z']) > 10000 and len(buf['z']) > 2:
                        for k in buf:
                            buf[k].pop(0)

            # Update hard-failure replay & self-anchored dual retention fortress
            det_ids = torch.arange(0, lanes, 4, device=device)
            det_q = latched['qstr'][det_ids]
            det_clean = (~latched['body'][det_ids]) & (~latched['net'][det_ids])
            det_rel = det_q & latched['relaxed_ok'][det_ids] & det_clean
            det_str = det_q & latched['strict_ok'][det_ids] & det_clean
            det_bg = det_q & latched['body'][det_ids]
            det_rnet = int(latched['net'][det_ids].sum().item())

            for si in range(64):
                cid = serves64[si]['case_id']
                if bool(det_q[si].item()):
                    if bool(det_str[si].item()):
                        hard_pool.pop(cid, None)
                        if det_z_per_lane[si]:
                            ret_strict_z.append(torch.stack(det_z_per_lane[si], 0))
                            ret_strict_tgt.append(torch.stack(det_tgt_per_lane[si], 0))
                    else:
                        if len(hard_pool) < 140:
                            hard_pool[cid] = serves64[si]
                        if bool(det_rel[si].item()) and det_z_per_lane[si]:
                            ret_relaxed_z.append(torch.stack(det_z_per_lane[si], 0))
                            ret_relaxed_tgt.append(torch.stack(det_tgt_per_lane[si], 0))

            if det_early_z:
                ret_early_arm_z.append(torch.cat(det_early_z, 0))
                ret_early_arm_tgt.append(torch.cat(det_early_tgt, 0))
                if sum(len(x) for x in ret_early_arm_z) > 20000:
                    ret_early_arm_z = ret_early_arm_z[-8:]
                    ret_early_arm_tgt = ret_early_arm_tgt[-8:]
            if sum(len(x) for x in ret_strict_z) > 40000:
                ret_strict_z = ret_strict_z[-200:]
                ret_strict_tgt = ret_strict_tgt[-200:]
            if sum(len(x) for x in ret_relaxed_z) > 20000:
                ret_relaxed_z = ret_relaxed_z[-120:]
                ret_relaxed_tgt = ret_relaxed_tgt[-120:]

            # === Critic Fit & Hybrid GAE + Group-Centered Advantages ===
            gamma_blk, gae_lam = 0.985, 0.95
            R_grp = tot_ep_rew.view(64, 4)
            R_bar = R_grp.mean(dim=1, keepdim=True).expand(64, 4).reshape(lanes)
            R_grp_centered = (tot_ep_rew - R_bar).cpu()

            all_z_pre = [torch.stack(lane_blks_z[ln], 0) for ln in range(lanes) if len(lane_blks_rew[ln]) > 0]
            all_meta_pre = [torch.stack(lane_blks_meta[ln], 0) for ln in range(lanes) if len(lane_blks_rew[ln]) > 0]
            flat_z_all = torch.cat(all_z_pre, 0)
            flat_meta_all = torch.cat(all_meta_pre, 0)
            with torch.no_grad():
                v_before = torch.cat([
                    critic(cz.to(device), cm.to(device)).cpu() * RET_SCALE
                    for cz, cm in zip(flat_z_all.split(2048), flat_meta_all.split(2048))
                ])

            all_ret = []
            cur_v0 = 0
            for ln in range(lanes):
                rews = lane_blks_rew[ln]
                dones = lane_blks_done[ln]
                T_ln = len(rews)
                if T_ln == 0:
                    continue
                v_ln0 = v_before[cur_v0:cur_v0 + T_ln].tolist()
                cur_v0 += T_ln
                rets = [0.0] * T_ln
                g_acc = (v_ln0[-1] if (it > 0 and not dones[-1]) else 0.0)
                for t_i in reversed(range(T_ln)):
                    if dones[t_i]:
                        g_acc = 0.0
                    g_acc = rews[t_i] + gamma_blk * g_acc
                    rets[t_i] = g_acc
                all_ret.append(torch.tensor(rets, dtype=torch.float32))
            flat_ret_all = torch.cat(all_ret, 0)
            var_r = flat_ret_all.var(unbiased=False).clamp_min(1e-8)
            ev_before = float(1.0 - (flat_ret_all - v_before).var(unbiased=False) / var_r)

            flat_ret_scaled = flat_ret_all / RET_SCALE
            n_crit_ep = 25 if it == 0 else 10
            N_all = len(flat_z_all)
            for _ in range(n_crit_ep):
                perm = torch.randperm(N_all)
                for ix in perm.split(512):
                    pred = critic(flat_z_all[ix].to(device), flat_meta_all[ix].to(device))
                    tgt = flat_ret_scaled[ix].to(device)
                    l_v = F.smooth_l1_loss(pred, tgt, beta=1.5) + 0.25 * F.mse_loss(pred, tgt)
                    opt_critic.zero_grad(set_to_none=True)
                    l_v.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_critic.step()

            with torch.no_grad():
                v_after = torch.cat([
                    critic(cz.to(device), cm.to(device)).cpu() * RET_SCALE
                    for cz, cm in zip(flat_z_all.split(2048), flat_meta_all.split(2048))
                ])
                ev_after = float(1.0 - (flat_ret_all - v_after).var(unbiased=False) / var_r)

            cursor_v = 0
            exp_z_l, exp_old_l, exp_mean_l, exp_eps_l, exp_gae_l, exp_grp_l = [], [], [], [], [], []
            for ln in range(lanes):
                T_ln = len(lane_blks_rew[ln])
                if T_ln == 0:
                    continue
                v_ln = v_after[cursor_v:cursor_v + T_ln].tolist()
                cursor_v += T_ln
                rews = lane_blks_rew[ln]
                dones = lane_blks_done[ln]
                adv_ln = [0.0] * T_ln
                gae_acc = 0.0
                for t_i in reversed(range(T_ln)):
                    is_term = dones[t_i]
                    is_last = (t_i == T_ln - 1)
                    v_next = 0.0 if is_term else (v_ln[t_i] if is_last else v_ln[t_i + 1])
                    delta = rews[t_i] + gamma_blk * v_next - v_ln[t_i]
                    gae_acc = delta + (0.0 if (is_term or is_last) else gamma_blk * gae_lam * gae_acc)
                    adv_ln[t_i] = gae_acc
                if (ln % 4) != 0:
                    exp_z_l.append(torch.stack(lane_blks_z[ln], 0))
                    exp_old_l.append(torch.stack(lane_blks_old[ln], 0))
                    exp_mean_l.append(torch.stack(lane_blks_mean[ln], 0))
                    exp_eps_l.append(torch.stack(lane_blks_eps[ln], 0))
                    exp_gae_l.append(torch.tensor(adv_ln, dtype=torch.float32))
                    exp_grp_l.append(torch.full((T_ln,), float(R_grp_centered[ln].item()), dtype=torch.float32))

            fz = torch.cat(exp_z_l, 0)
            fold = torch.cat(exp_old_l, 0)
            fmean = torch.cat(exp_mean_l, 0)
            feps = torch.cat(exp_eps_l, 0)
            fgae = torch.cat(exp_gae_l, 0)
            fgrp = torch.cat(exp_grp_l, 0)

            fgae_n = (fgae - fgae.mean()) / fgae.std().clamp_min(1e-6)
            fgrp_n = (fgrp - fgrp.mean()) / fgrp.std().clamp_min(1e-6)
            fadv = (0.65 * fgae_n + 0.35 * fgrp_n).clamp(-3.5, 3.5)

            col_w = focus_columns(fz).to(device)
            col_w = torch.where(col_w >= 8.0, col_w, 0.0)
            ret_s_z = torch.cat(ret_strict_z, 0) if ret_strict_z else None
            ret_s_t = torch.cat(ret_strict_tgt, 0) if ret_strict_tgt else None
            ret_r_z = torch.cat(ret_relaxed_z, 0) if ret_relaxed_z else None
            ret_r_t = torch.cat(ret_relaxed_tgt, 0) if ret_relaxed_tgt else None
            ear_z_cat = torch.cat(ret_early_arm_z, 0) if ret_early_arm_z else None
            ear_t_cat = torch.cat(ret_early_arm_tgt, 0) if ret_early_arm_tgt else None

            safe_cat = {k: torch.cat(v, 0) for k, v in wm_safe.items()} if wm_safe['z'] else None
            settle_cat = {k: torch.cat(v, 0) for k, v in wm_settle.items()} if wm_settle['z'] else None

            def rollout_wm_3member(cat_dict, batch_n: int):
                wi = torch.randint(0, len(cat_dict['z']), (batch_n,))
                wz = cat_dict['z'][wi].to(device)
                wp55 = cat_dict['p55'][wi].to(device)
                wbres = cat_dict['bres'][wi].to(device)
                wbtgt = cat_dict['btgt'][wi].to(device)
                wcold = cat_dict['cold'][wi].to(device)

                res_new = InwardRequestClamp.apply(wbres + rec_head(wz) * rec_scale)
                cmd_leg = (wbtgt + res_new[:, :12] * mixer_scale[:12]).clamp(lim_lo[:12], lim_hi[:12])
                cmd_new = torch.cat((cmd_leg, wcold[:, 12:]), dim=-1)

                q0, v0 = local_robot_state(wp55)
                B_w = len(q0)
                q3, v3 = q0.repeat(3, 1), v0.repeat(3, 1)
                cmd3 = cmd_new.repeat(3, 1)
                prof3 = torch.zeros(3 * B_w, dtype=torch.long, device=device)
                dis_acc = torch.zeros((), device=device)
                for _ws in range(args.wm_steps):
                    q3, v3, _aux = wm(q3, v3, cmd3, (0, 1, 2), prof3)
                    ens = torch.cat((q3, v3), dim=-1).unflatten(0, (3, B_w))
                    dis_acc = dis_acc + ens.var(dim=0, unbiased=False).mean() / args.wm_steps

                rot = rotation(q3[:, 3:7])
                lin, ang = mv(rot, v3[:, :3]), mv(rot, v3[:, 3:6])
                fk = wm_geom(q3[:, 7:], v3[:, 6:], q3[:, :3], q3[:, 3:7], lin, ang)
                gaps = wm_gs(fk['position'], fk['rotation'])
                g_b = -rot[:, 2, :]
                roll_w = torch.atan2(g_b[:, 1], -g_b[:, 2])
                pitch_w = torch.asin(g_b[:, 0].clamp(-1.0, 1.0))
                return q3, v3, lin, ang, gaps, roll_w, pitch_w, dis_acc

            def compute_kl():
                with torch.no_grad():
                    tot = 0.0
                    for cz, co in zip(fz.split(2048), fold.split(2048)):
                        shift = (rec_head(cz.to(device)) - co.to(device)) * rec_scale
                        tot += (shift / sigma).square().sum().item()
                    return tot / (2.0 * len(fz))

            iter_start_sd = {k: p_.detach().clone() for k, p_ in rec_head.named_parameters()}
            steps_done = 0
            ep_done = 0
            wm_safe_sum, wm_settle_sum, wm_cnt = 0.0, 0.0, 0

            if it > 0:
                for ppo_ep in range(4):
                    ep_done = ppo_ep + 1
                    perm_p = torch.randperm(len(fz))
                    for ix in perm_p.split(512):
                        bz = fz[ix].to(device)
                        bo = fold[ix].to(device)
                        bm = fmean[ix].to(device)
                        be = feps[ix].to(device)
                        ba = fadv[ix].to(device)

                        shift = (rec_head(bz) - bo) * rec_scale
                        log_ratio = ((be * shift - 0.5 * shift.square()) / sigma.square()).sum(-1)
                        ratio = log_ratio.clamp(-10.0, 10.0).exp()
                        loss_ppo = -torch.minimum(ratio * ba, ratio.clamp(0.85, 1.15) * ba).mean()

                        w0 = dict(rec_head.named_parameters())['0.weight']
                        loss_prox = 0.06 * ((w0 - init_rec_anchor['0.weight']).square() * col_w).mean()

                        preclip = bm + shift
                        loss_sat = 0.06 * (preclip.abs() - 0.90).relu().square().mean()

                        loss_ret_s = torch.zeros((), device=device)
                        if ret_s_z is not None and len(ret_s_z) >= 64:
                            ri = torch.randint(0, len(ret_s_z), (256,))
                            rz, rt = ret_s_z[ri].to(device), ret_s_t[ri].to(device)
                            loss_ret_s = 0.030 * (((rec_head(rz) - rt) * rec_scale) / sigma).square().mean()

                        loss_ret_r = torch.zeros((), device=device)
                        if ret_r_z is not None and len(ret_r_z) >= 32:
                            rri = torch.randint(0, len(ret_r_z), (min(128, len(ret_r_z)),))
                            rrz, rrt = ret_r_z[rri].to(device), ret_r_t[rri].to(device)
                            loss_ret_r = 0.015 * (((rec_head(rrz) - rrt) * rec_scale) / sigma).square().mean()

                        loss_earm = torch.zeros((), device=device)
                        if ear_z_cat is not None and len(ear_z_cat) >= 32:
                            ei = torch.randint(0, len(ear_z_cat), (128,))
                            ez, et = ear_z_cat[ei].to(device), ear_t_cat[ei].to(device)
                            loss_earm = 2.00 * (rec_head(ez)[:, 12:] - et).square().mean()

                        # Phase A: Anti-Tipover & Ground-Clearance 40 ms 3-Member WM Gradient
                        loss_wm_safe = torch.zeros((), device=device)
                        if args.wm_safe_weight > 0.0 and safe_cat is not None and len(safe_cat['z']) >= args.wm_batch:
                            q3, v3, _lin, _ang, gaps, roll_w, pitch_w, dis_acc = rollout_wm_3member(safe_cat, args.wm_batch)
                            fl_g, rl_g, min_g, rz_w = gaps[:, wm_fl_idx], gaps[:, wm_rl_idx], gaps.amin(-1), q3[:, 2]
                            lvel_w = v3[:, 6:18].abs()
                            loss_wm_safe = args.wm_safe_weight * (
                                22.0 * (0.060 - fl_g).relu().square().mean()
                                + 22.0 * (0.070 - rl_g).relu().square().mean()
                                + 30.0 * (0.025 - min_g).relu().square().mean()
                                + 25.0 * (0.145 - rz_w).relu().square().mean()
                                + 8.0 * (-roll_w - math.radians(10.0)).relu().square().mean()
                                + 6.0 * (pitch_w - math.radians(8.0)).relu().square().mean()
                                + 4.0 * (roll_w - math.radians(14.0)).relu().square().mean()
                                + 1.00 * (lvel_w - 0.85).relu().square().mean()
                                + 0.80 * dis_acc
                            )
                            wm_safe_sum += float(loss_wm_safe.item())

                        # Phase B: Upright Post-Landing Strict-Settling 40 ms 3-Member WM Gradient
                        loss_wm_settle = torch.zeros((), device=device)
                        if args.wm_settle_weight > 0.0 and settle_cat is not None and len(settle_cat['z']) >= args.wm_batch:
                            q3, v3, lin, ang, gaps, roll_w, pitch_w, dis_acc = rollout_wm_3member(settle_cat, args.wm_batch)
                            min_g = gaps.amin(-1)
                            tilt_w = torch.maximum(roll_w.abs(), pitch_w.abs())
                            lvel_w = v3[:, 6:18].abs()
                            lin_xy_w = lin[:, :2].norm(dim=-1)
                            ang_w = ang.norm(dim=-1)
                            loss_wm_settle = args.wm_settle_weight * (
                                5.5 * (lvel_w - 0.68).relu().square().mean()
                                + 4.0 * (lin_xy_w - 0.20).relu().square().mean()
                                + 3.0 * (ang_w - 0.65).relu().square().mean()
                                + 5.0 * (tilt_w - math.radians(10.0)).relu().square().mean()
                                + 12.0 * (0.028 - min_g).relu().square().mean()
                                + 0.80 * dis_acc
                            )
                            wm_settle_sum += float(loss_wm_settle.item())
                        wm_cnt += 1

                        loss = loss_ppo + loss_prox + loss_sat + loss_ret_s + loss_ret_r + loss_earm + loss_wm_safe + loss_wm_settle
                        opt_actor.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(rec_head.parameters(), 0.5)
                        opt_actor.step()
                        steps_done += 1
                    if compute_kl() >= args.kl_target:
                        break

            acc_kl = compute_kl()
            halvings = 0
            while acc_kl > args.kl_hard and halvings < 12:
                with torch.no_grad():
                    for name, param in rec_head.named_parameters():
                        param.lerp_(iter_start_sd[name], 0.5)
                halvings += 1
                acc_kl = compute_kl()

            exp_ids = torch.arange(lanes, device=device)[lane_mod != 0]
            exp_q = latched['qstr'][exp_ids]
            exp_clean = (~latched['body'][exp_ids]) & (~latched['net'][exp_ids])
            exp_rel = exp_q & latched['relaxed_ok'][exp_ids] & exp_clean
            exp_str = exp_q & latched['strict_ok'][exp_ids] & exp_clean
            nq_d = int(det_q.sum().item())
            nq_e = int(exp_q.sum().item())

            log_row = dict(
                iter=it,
                phase='critic_warmup' if it == 0 else 'dual_wm_ppo',
                elapsed_s=round(time.perf_counter() - t_it, 1),
                n_hard_replay=n_hard,
                hard_pool_size=len(hard_pool),
                det_qstr=nq_d,
                det_body=int(det_bg.sum().item()),
                det_rnet=det_rnet,
                det_rel=int(det_rel.sum().item()),
                det_str=int(det_str.sum().item()),
                det_mean_rew=round(float(tot_ep_rew[det_ids].mean().item()), 2),
                exp_qstr=nq_e,
                exp_rel=int(exp_rel.sum().item()),
                exp_str=int(exp_str.sum().item()),
                ev_before=round(ev_before, 3),
                ev_after=round(ev_after, 3),
                kl=round(acc_kl, 5),
                halvings=halvings,
                ppo_steps=steps_done,
                wm_safe_loss=round(wm_safe_sum / max(1, wm_cnt), 5),
                wm_settle_loss=round(wm_settle_sum / max(1, wm_cnt), 5),
                wm_safe_n=sum(len(x) for x in wm_safe['z']),
                wm_settle_n=sum(len(x) for x in wm_settle['z']),
            )
            iter_logs.append(log_row)
            save_verified_checkpoint(args.output / f'iter_{it:02d}.pt', log_row)
            print(
                f"[V30 Iter {it:02d}/{args.iterations-1} {log_row['phase']:13s}] ({log_row['elapsed_s']:.1f}s) hard={n_hard}/{len(hard_pool)} | "
                f"DET: body={log_row['det_body']}/{nq_d} rel={log_row['det_rel']}/{nq_d} str={log_row['det_str']}/{nq_d} rnet={det_rnet} rew={log_row['det_mean_rew']:+.2f} | "
                f"EXP: rel={log_row['exp_rel']}/{nq_e} str={log_row['exp_str']}/{nq_e} | "
                f"EV {ev_before:.2f}->{ev_after:.2f} kl={acc_kl:.5f}(h={halvings}) wm_safe={log_row['wm_safe_loss']:.4f}({log_row['wm_safe_n']}) wm_set={log_row['wm_settle_loss']:.4f}({log_row['wm_settle_n']})",
                flush=True,
            )

            if it > 0 and ((it % args.val_every == 0) or (it == args.iterations - 1)):
                vres = eval_val256(f'iter{it:02d}')
                val_history.append(vres)
                if rank_pareto(vres) > best_p_rk:
                    best_p_rk, best_p_val = rank_pareto(vres), vres
                    save_verified_checkpoint(args.output / 'best_val256_pareto.pt', dict(stage=f'iter{it:02d}', val256=vres))
                    print(f"  >>> NEW BEST PARETO VAL256 @ iter {it:02d}! REL_c5={vres['rel_c5']} STR_c5={vres['str_c5']} bg={vres['bg_q']} rnet={vres['rnet']}", flush=True)
                if rank_strict(vres) > best_s_rk:
                    best_s_rk, best_s_val = rank_strict(vres), vres
                    save_verified_checkpoint(args.output / 'best_val256_strict.pt', dict(stage=f'iter{it:02d}', val256=vres))
                    print(f"  >>> NEW BEST STRICT VAL256 @ iter {it:02d}! STR_c5={vres['str_c5']} REL_c5={vres['rel_c5']} bg={vres['bg_q']} rnet={vres['rnet']}", flush=True)
                if rank_relaxed(vres) > best_r_rk:
                    best_r_rk, best_r_val = rank_relaxed(vres), vres
                    save_verified_checkpoint(args.output / 'best_val256_relaxed.pt', dict(stage=f'iter{it:02d}', val256=vres))
                    print(f"  >>> NEW BEST RELAXED VAL256 @ iter {it:02d}! REL_c5={vres['rel_c5']} STR_c5={vres['str_c5']} bg={vres['bg_q']} rnet={vres['rnet']}", flush=True)

            write_json(args.output / 'training_summary.json', dict(
                base_ckpt=str(args.base_ckpt),
                init_rec_ckpt=str(args.init_rec_ckpt),
                wm=str(args.wm),
                best_val256_pareto=best_p_val,
                best_val256_strict=best_s_val,
                best_val256_relaxed=best_r_val,
                val_history=val_history,
                iter_logs=iter_logs,
            ))

        print(f"\n[V30 DONE] Best Pareto:  {json.dumps(best_p_val)}", flush=True)
        print(f"[V30 DONE] Best Strict:  {json.dumps(best_s_val)}", flush=True)
        print(f"[V30 DONE] Best Relaxed: {json.dumps(best_r_val)}", flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == '__main__':
    main()
