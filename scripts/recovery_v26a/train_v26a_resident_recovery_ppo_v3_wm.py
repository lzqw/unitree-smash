#!/usr/bin/env python3
"""Resident Real GPU-PhysX 4-Way Antithetic GAE-Critic PPO + Online 4-Step 3-Member WM-03 Safety Gradient (v3).

Key Upgrades over ppo_run02 (which reached 100/113=88.50% strict rec, 83/128 strict c5, 98/128 rel c5 on official FIXED128):
1. Online 4-Step (40 ms) 3-Member Differentiable `wm_03` Safety Gradient on Live Real `V26a` High-Risk States:
   - Harvests live post-landing high-risk states (left-roll < -11 deg, nose-down pitch > 8 deg,
     FL_thigh < 65 mm, RL_thigh < 75 mm, leg_vel > 1.0 rad/s, and pre-fall states from body_ground lanes).
   - Uses the exact audited `ResidualActionMixerV4` leg-target formula so `cmd_tgt_new[:, :12]` is exact & differentiable.
   - Steps all 3 members of frozen `wm_03` for 40 ms (`K=4` ticks) inside each PPO minibatch step,
     backpropagating exact rigid-body clearance/rollover/leg-velocity/disagreement gradients jointly with PPO!
2. Dual Retention Fortress + Stronger `v5` Early-Arm Lock:
   - `ret_strict`: protects strict-passing trajectories of `ppo_run02_best` & new strict passes.
   - `ret_relaxed`: protects clean non-body relaxed-only trajectories anchored to `0.5*v5 + 0.5*cur`,
     preventing PA relaxed regressions (`A-031, A-048` analogs).
   - `ret_early_arm`: 0..60 ms post-release arm anchor locked to `v5_on_v26a_best` (zero ball_diff on FIXED128).
3. Physics-Targeted Anti-Tipover & Anti-Micro-Bounce Reward:
   - Exact verified body-frame rollover arrest: `droll/dt ~ -wx_body` (penalizes `(-roll - 8 deg) * (+wx_body)+`)
     and `dpitch/dt ~ +wy_body` (penalizes `(pitch - 6 deg) * (+wy_body)+`), plus FL/RL thigh floor barrier.
   - Post-landing micro-bounce killer (`support_cnt == 0` during `land_age` 1..35 ticks) to stop 1 ms bounces
     from invalidating `jump.qualified_jump_landed`.
   - Balanced 50/50 PA/PB fresh disjoint serves + up to 24/64 hard training replays.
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


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-ckpt', type=Path, required=True, help='Frozen V26a Approach checkpoint')
    p.add_argument('--init-rec-ckpt', type=Path, required=True, help='Warm-start Recovery checkpoint (ppo_run02_best)')
    p.add_argument('--v5-anchor-ckpt', type=Path, required=True, help='v5 Recovery checkpoint for early-arm & PA relaxed anchor')
    p.add_argument('--wm', type=Path, required=True, help='Calibrated wm_03 ensemble.pt')
    p.add_argument('--bundle', type=Path, required=True, help='Bundle containing WM contract')
    p.add_argument('--asset', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash/assets/quadsmash_full_racket_v4_r3.usd'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--use-release-arm-ref', action='store_true')
    p.add_argument('--iterations', type=int, default=9)
    p.add_argument('--block-ticks', type=int, default=4)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--train-max-ticks', type=int, default=540)
    p.add_argument('--val-max-ticks', type=int, default=540)
    p.add_argument('--val-every', type=int, default=2)
    p.add_argument('--sigma-leg-init', type=float, default=0.022)
    p.add_argument('--sigma-leg-final', type=float, default=0.011)
    p.add_argument('--sigma-arm-init', type=float, default=0.008)
    p.add_argument('--sigma-arm-final', type=float, default=0.004)
    p.add_argument('--lr', type=float, default=1.8e-5)
    p.add_argument('--kl-target', type=float, default=0.0045)
    p.add_argument('--kl-hard', type=float, default=0.0080)
    p.add_argument('--wm-weight', type=float, default=0.15)
    p.add_argument('--wm-steps', type=int, default=4)
    p.add_argument('--wm-batch', type=int, default=48)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    # Construct pinocchio-backed WM & geometry on CPU BEFORE AppLauncher initializes Kit's boost.python!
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
    print(f'[WM-03] Pre-loaded 3-member calibrated world model from {args.wm.name} (FL={wm_fl_idx}, RL={wm_rl_idx})', flush=True)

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

        from quadsmash.rl.dynamimic_ground_clearance import SHAPES, Go2GroundClearance
        from quadsmash.rl.dynamimic_lagrangian_v1 import mv, rotation
        from quadsmash.rl.dynamimic_recovery_wm_v1 import DynaMimicRecoveryWorldModel, local_robot_state
        from quadsmash.rl.supermimic_full_body_geometry_v1 import FullBodyGeometryV1
        from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
        from quadsmash.rl.supermimic_physical_loop_loading_v1 import RECOVERY_NAMES
        from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
        from quadsmash.rl.supermimic_task_contract import (
            resolve_task_contract, make_task_cfg, require_resume_contract,
            zero_panel_reset_noise, validate_sweep_contract,
        )
        from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, approach_ball_scoring_protocol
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
            """Exact authored ground surface clearances for all 13 Go2 base/leg colliders directly from PhysX link poses."""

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
                self.fr_thigh = self.names.index('FR_thigh')
                self.rr_thigh = self.names.index('RR_thigh')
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
            """State-conditioned value baseline taking normalized obs + [t_since_rel, landed, strict_run, relaxed_run]."""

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

        # === 1. Load Frozen V26a Base, Warm-Start Recovery, v5 Anchor & Calibrated wm_03 ===
        base_ckpt = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
        init_rec_ckpt = torch.load(args.init_rec_ckpt, map_location='cpu', weights_only=False)
        v5_anchor_ckpt = torch.load(args.v5_anchor_ckpt, map_location='cpu', weights_only=False)
        exec_root = args.g07_execution_root.resolve()
        init_meta = base_ckpt['metadata']['init_policy_checkpoint']
        source_path = Path(init_meta['path'])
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

        # Move pre-loaded 3-member wm_03 + differentiable Go2 ground geometry to GPU
        wm = wm_cpu.to(device)
        wm_geom = wm_geom_cpu.to(device)
        wm_gs = wm_gs_cpu.to(device)
        wm_limits = wm_limits_cpu.to(device)
        print(f'[WM-03] Moved 3-member calibrated world model to {device} (FL={wm_fl_idx}, RL={wm_rl_idx})', flush=True)

        # === 2. Build 100% Disjoint Panels (VAL256_REC + Fresh Disjoint Training Stream) ===
        forb = set(reserved_case_ids(exec_root))
        p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
        for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
                   'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json'):
            pf = p27 / fn
            if pf.exists():
                forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

        val_a128 = [c for c in incoming_cases(240, 985001, 'A') if c['case_id'] not in forb][:128]
        val_b128 = [c for c in incoming_cases(240, 985002, 'B') if c['case_id'] not in forb][:128]
        val256_cases = val_a128 + val_b128
        assert len(val256_cases) == 256 and len({c['case_id'] for c in val256_cases}) == 256
        forb.update(c['case_id'] for c in val256_cases)
        write_json(args.output / 'val256_rec.spec.json', {
            'description': 'Isolated 256-serve Recovery validation panel (128 PA + 128 PB), disjoint from FIXED128, INDEPENDENT512, and all training',
            'count': 256,
            'cases': val256_cases,
        })
        print(f'[Panels] Reserved isolated VAL256_REC (128 PA + 128 PB). Total forbidden IDs={len(forb)}', flush=True)

        hard_pool: dict[str, dict] = {}

        def sample_train_serves64(it_idx: int) -> tuple[list[dict], int]:
            hard_list = list(hard_pool.values())
            n_hard = min(24, len(hard_list))
            if n_hard > 0:
                rng_np = np.random.default_rng(args.seed + 9973 * (it_idx + 1))
                pick_idx = rng_np.choice(len(hard_list), size=n_hard, replace=False)
                chosen_hard = [hard_list[int(i)] for i in pick_idx]
            else:
                chosen_hard = []
            need = 64 - n_hard
            # Balanced 50/50 PA/PB so PA sawtooth AND PB tip-over both get full coverage!
            n_pa = need // 2
            n_pb = need - n_pa
            pa_raw = [c for c in incoming_cases(240, 973000 + 1009 * it_idx, 'A') if c['case_id'] not in forb]
            pb_raw = [c for c in incoming_cases(240, 974000 + 1009 * it_idx, 'B') if c['case_id'] not in forb]
            fresh = pa_raw[:n_pa] + pb_raw[:n_pb]
            assert len(fresh) == need, f'Insufficient disjoint serves: {len(fresh)} != {need}'
            forb.update(c['case_id'] for c in fresh)
            return chosen_hard + fresh, n_hard

        # === 3. Create Resident 256-Env GPU PhysX Environment ===
        lanes = 256
        cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
        cfg.seed, cfg.sim.device = args.seed, args.physics_device
        validate_sweep_contract(cfg, run_contract, None)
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
                s = self.shuttle.data
                phys55_after = torch.cat((
                    d.root_pos_w - self.scene.env_origins,
                    d.root_quat_w,
                    d.root_link_lin_vel_w,
                    d.root_ang_vel_w,
                    d.joint_pos[:, self.joint_ids],
                    d.joint_vel[:, self.joint_ids],
                    s.root_pos_w - self.scene.env_origins,
                    s.root_lin_vel_w,
                ), dim=-1)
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
                    ball_cross=self.rally.crossed_net.detach().clone(),
                    ball_targ=self.rally.landed_target.detach().clone(),
                    rally_fault=(self.rally.robot_net_fault | self.rally.body_ball_fault | self.rally.wrong_side_fault
                                 | self.rally.double_hit_fault | self.rally.racket_invasion_fault
                                 | self.rally.body_over_net_fault | self.rally.under_net_obstruction_fault
                                 | self.rally.engineering_body_crossing
                                 | self.rally.bad_return_fault | self.rally.net_blocked_fault).detach().clone(),
                    done=(terminated | timed_out).detach().clone(),
                    phys55_after=phys55_after.detach().clone(),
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

        # === 4. Load Actor with Frozen V26a Base+Approach+Normalizer & Warm-Start Recovery ===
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

        # Pure-tensor anchor dictionaries (zero copy.deepcopy hang!)
        init_rec_anchor = {k: p_.detach().clone() for k, p_ in rec_head.named_parameters()}
        v5_rec_anchor = {
            k.replace('actor.recovery.', ''): v5_anchor_ckpt['actor'][k].to(device).detach().clone()
            for k in RECOVERY_NAMES
        }

        @torch.no_grad()
        def eval_rec_dict(z: torch.Tensor, pdict: dict[str, torch.Tensor]) -> torch.Tensor:
            h = F.elu(F.linear(z, pdict['0.weight'], pdict['0.bias']))
            h = F.elu(F.linear(h, pdict['2.weight'], pdict['2.bias']))
            return F.linear(h, pdict['4.weight'], pdict['4.bias'])

        frozen_nonrec = {k: v.clone() for k, v in base_ckpt['actor'].items() if k not in RECOVERY_NAMES}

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
            payload['metadata'] = dict(base_ckpt['metadata'], v26a_dyna_wm_recovery_ppo_v3=extra_meta)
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
        print(f'[Snapshot] Captured resident tick {args.snapshot_tick} snapshot in {time.perf_counter()-t0:.1f}s!', flush=True)

        # === 6. Physics-Targeted Anti-Tipover + Anti-Micro-Bounce + Anti-Sawtooth Step Reward ===
        leg_saw_w = torch.tensor([1.0] * 8 + [1.6] * 4, dtype=torch.float32, device=device)

        def step_reward(b, prev_strict, prev_relaxed, prev_body, prev_net, prev_tgt1, prev_tgt2, land_age, alive):
            # Airborne post-release phase: arrest both left-roll AND nose-down forward-pitch before touchdown
            roll_neg_ex = (-b['roll'] - math.radians(10.0)).relu()
            pitch_pos_ex = (b['pitch'] - math.radians(8.0)).relu()
            r_air = (
                0.025 * torch.exp(-(b['tilt'] / math.radians(18.0)).square())
                + 0.030 * torch.exp(-(roll_neg_ex / math.radians(10.0)).square())
                + 0.025 * torch.exp(-(pitch_pos_ex / math.radians(10.0)).square())
                + 0.015 * torch.exp(-b['ang_vel'].square())
                + 0.010 * (b['net_dist'] / 0.30).clamp(0.0, 1.0)
            )
            # Post-landing phase: verified body-frame rollover arrest (`droll/dt ~ -wx_body`, `dpitch/dt ~ +wy_body`)
            left_roll_ex = (-b['roll'] - math.radians(12.0)).relu() / math.radians(12.0)
            pitch_dn_ex = (b['pitch'] - math.radians(9.0)).relu() / math.radians(10.0)
            right_roll_ex = (b['roll'] - math.radians(14.0)).relu() / math.radians(12.0)
            # Tipping-further energy arrest (active whenever tilting & still accelerating into the fall!)
            tip_left_vel = ((-b['roll'] - math.radians(8.0)).relu() / math.radians(12.0)) * b['wx_body'].relu()
            tip_fwd_vel = ((b['pitch'] - math.radians(6.0)).relu() / math.radians(10.0)) * b['wy_body'].relu()
            upright = (
                0.05 * torch.exp(-(b['tilt'] / math.radians(22.0)).square())
                + 0.11 * torch.exp(-(b['tilt'] / math.radians(10.0)).square())
                - 0.28 * left_roll_ex.clamp(max=2.5).square()
                - 0.18 * pitch_dn_ex.clamp(max=2.5).square()
                - 0.14 * right_roll_ex.clamp(max=2.5).square()
                - 0.25 * tip_left_vel.clamp(max=2.0)
                - 0.18 * tip_fwd_vel.clamp(max=2.0)
            )
            fl_rl_min = torch.minimum(b['fl_thigh_gap'], b['rl_thigh_gap'])
            clearance = (
                0.08 * ((b['root_z'] - 0.130) / 0.120).clamp(0.0, 1.0)
                - 0.45 * ((0.142 - b['root_z']).relu() / 0.015).clamp(max=2.0)
                + 0.05 * (b['fl_thigh_gap'] / 0.095).clamp(0.0, 1.0)
                + 0.05 * (b['rl_thigh_gap'] / 0.115).clamp(0.0, 1.0)
                - 0.50 * ((0.045 - fl_rl_min).relu() / 0.030).clamp(max=2.0)
                - 0.40 * ((0.018 - b['min_gap']).relu() / 0.018).clamp(max=2.0)
            )
            # Post-landing micro-bounce killer (ticks 1..35 after touchdown: keep feet planted!)
            bounce_win = (land_age >= 1) & (land_age <= 35)
            micro_bounce_pen = torch.where(bounce_win & (b['support_cnt'] == 0), torch.full_like(b['root_z'], 1.50), torch.zeros_like(b['root_z']))
            calm_body = (
                0.05 * b['support_frac']
                + 0.04 * torch.exp(-(b['lin_xy'] / 0.25).square())
                + 0.04 * torch.exp(-(b['ang_vel'] / 0.70).square())
                - micro_bounce_pen
            )
            jvel = b['all_jvel']
            cur_tgt = b['targets_after'][:, :12]
            saw_pen = torch.zeros_like(jvel)
            if prev_tgt1 is not None and prev_tgt2 is not None:
                dt1 = cur_tgt - prev_tgt1
                dt2 = cur_tgt - 2.0 * prev_tgt1 + prev_tgt2
                settling = (land_age >= 16).float()
                saw_pen = settling * (24.0 * (dt2.square() * leg_saw_w).mean(-1) + 6.0 * (dt1.square() * leg_saw_w).mean(-1))
            calm_joints = (
                0.09 * torch.exp(-(jvel / 0.65).square())
                + 0.07 * (jvel <= 0.95).float()
                - 0.16 * (b['leg_vel'] - 0.85).relu().clamp(max=3.0)
                - 0.08 * (b['arm_vel'] - 0.85).relu().clamp(max=3.0)
                - saw_pen
            )
            r_land = 0.02 + upright + clearance + calm_body + calm_joints
            dense = torch.where(b['landed'], r_land, r_air)

            d_strict = (b['longest_strict'] - prev_strict).clamp_min(0.0)
            d_relaxed = (b['longest_relaxed'] - prev_relaxed).clamp_min(0.0)
            clean = (~b['body']) & (~b['net'])
            progress_rew = (
                0.07 * (b['strict_run'] > 0.0).float()
                + 5.5 * (d_strict / 0.80)
                + 2.5 * (d_relaxed / 0.40)
            )
            rew = clean.float() * (dense + progress_rew)
            rew = rew - 28.0 * (b['body'] & (~prev_body)).float()
            rew = rew - 35.0 * (b['net'] & (~prev_net)).float()
            rew = torch.where(b['low_root'] & (~prev_body) & (~prev_net), torch.full_like(rew, -18.0), rew)
            return rew * alive.float()

        # === 7. Deterministic Evaluation on Isolated VAL256_REC ===
        @torch.inference_mode()
        def eval_val256(tag: str):
            t_ev = time.perf_counter()
            snapshot.restore(env)
            env.cases = val256_cases
            p_obs = obs_snap.clone()
            closed = torch.zeros(lanes, dtype=torch.bool, device=device)
            latched = {k: torch.zeros(lanes, dtype=torch.bool, device=device)
                       for k in ('qstr', 'body', 'net', 'low_root', 'relaxed_ok', 'strict_ok',
                                 'ball_cross', 'ball_targ', 'rally_fault', 'qual_land')}
            max_strict_s = torch.zeros(lanes, device=device)
            jvel_over1_ticks = torch.zeros(lanes, device=device)
            land_ticks = torch.zeros(lanes, device=device)
            dt2_sum = torch.zeros(lanes, device=device)
            dt2_cnt = torch.zeros(lanes, device=device)
            prev_t1_ev, prev_t2_ev = None, None
            min_fl_mm = torch.full((lanes,), 999.0, device=device)
            min_rl_mm = torch.full((lanes,), 999.0, device=device)

            for tick in range(args.snapshot_tick, args.val_max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                act = actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                b = env.rec_boundary
                live = ~closed
                for k in latched:
                    latched[k] |= b[k] & live
                max_strict_s = torch.where(live, torch.maximum(max_strict_s, b['longest_strict']), max_strict_s)
                post_l = live & b['qual_land'] & (~b['body'])
                jvel_over1_ticks += (post_l & (b['all_jvel'] > 1.0)).float()
                land_ticks += post_l.float()
                cur_t_ev = b['targets_after'][:, :12]
                if prev_t1_ev is not None and prev_t2_ev is not None:
                    dt2_v = (cur_t_ev - 2.0 * prev_t1_ev + prev_t2_ev).abs().mean(-1) * 1000.0
                    dt2_sum += torch.where(post_l, dt2_v, torch.zeros_like(dt2_v))
                    dt2_cnt += post_l.float()
                prev_t2_ev = prev_t1_ev
                prev_t1_ev = cur_t_ev
                min_fl_mm = torch.where(post_l, torch.minimum(min_fl_mm, b['fl_thigh_gap'] * 1000.0), min_fl_mm)
                min_rl_mm = torch.where(post_l, torch.minimum(min_rl_mm, b['rl_thigh_gap'] * 1000.0), min_rl_mm)
                closed |= b['done']

            q = latched['qstr']
            nq = int(q.sum())
            clean = (~latched['body']) & (~latched['net'])
            rel_phys = q & latched['relaxed_ok'] & clean
            rel_scored = rel_phys & (~latched['rally_fault'])
            str_phys = q & latched['strict_ok'] & clean
            str_scored = str_phys & (~latched['rally_fault'])
            ball_proxy = q & latched['ball_cross'] & latched['ball_targ'] & (~latched['rally_fault'])
            c5_rel_proxy = ball_proxy & rel_phys
            c5_str_proxy = ball_proxy & str_phys
            bg_q = q & latched['body']
            rnet = int(latched['net'].sum())
            pa_m = torch.arange(lanes, device=device) < 128
            pb_m = ~pa_m
            res = dict(
                tag=tag,
                elapsed_s=round(time.perf_counter() - t_ev, 1),
                n=lanes,
                qstr=nq,
                ball_proxy=int(ball_proxy.sum()),
                rnet=rnet,
                body_all=int(latched['body'].sum()),
                body_qstr=int(bg_q.sum()),
                low_root=int(latched['low_root'].sum()),
                rel_phys=int(rel_phys.sum()),
                rel_scored=int(rel_scored.sum()),
                str_phys=int(str_phys.sum()),
                str_scored=int(str_scored.sum()),
                c5_rel_proxy=int(c5_rel_proxy.sum()),
                c5_str_proxy=int(c5_str_proxy.sum()),
                pa_str=int((str_phys & pa_m).sum()),
                pa_qstr=int((q & pa_m).sum()),
                pb_str=int((str_phys & pb_m).sum()),
                pb_qstr=int((q & pb_m).sum()),
                pa_rel=int((rel_phys & pa_m).sum()),
                pb_rel=int((rel_phys & pb_m).sum()),
                mean_strict_s=round(float(max_strict_s[q].mean().item()) if nq else 0.0, 3),
                jvel_gt1_frac=round(float((jvel_over1_ticks[q].sum() / land_ticks[q].sum().clamp_min(1.0)).item()), 4),
                mean_dt2_mrad=round(float((dt2_sum[q].sum() / dt2_cnt[q].sum().clamp_min(1.0)).item()), 1),
                med_min_fl_mm=round(float(min_fl_mm[q & (min_fl_mm < 500)].median().item()) if (q & (min_fl_mm < 500)).any() else 0.0, 1),
                med_min_rl_mm=round(float(min_rl_mm[q & (min_rl_mm < 500)].median().item()) if (q & (min_rl_mm < 500)).any() else 0.0, 1),
            )
            print(
                f"[VAL256 {tag}] ({res['elapsed_s']:.1f}s) qstr={nq}/256 ball~={res['ball_proxy']} rnet={rnet} | "
                f"body={res['body_qstr']}/{nq} (all={res['body_all']}) | "
                f"REL={res['rel_phys']}/{nq} ({100*res['rel_phys']/max(1,nq):.1f}%, PA={res['pa_rel']}/{res['pa_qstr']}, PB={res['pb_rel']}/{res['pb_qstr']}) | "
                f"STR={res['str_phys']}/{nq} ({100*res['str_phys']/max(1,nq):.1f}%, PA={res['pa_str']}/{res['pa_qstr']}, PB={res['pb_str']}/{res['pb_qstr']}) | "
                f"c5_rel~={res['c5_rel_proxy']} c5_str~={res['c5_str_proxy']} | "
                f"jv>1={100*res['jvel_gt1_frac']:.1f}% dt2={res['mean_dt2_mrad']}mrad fl={res['med_min_fl_mm']}mm rl={res['med_min_rl_mm']}mm",
                flush=True,
            )
            return res

        def val_rank_composite(r: dict):
            # Pareto composite prioritizing BOTH strict & relaxed & low body_ground at zero rnet
            comp = 1.0 * r['str_phys'] + 1.5 * r['rel_phys'] - 2.0 * r['body_qstr']
            return (-r['rnet'], comp, r['str_phys'], r['rel_phys'], -r['body_qstr'])

        def val_rank_strict(r: dict):
            return (-r['rnet'], r['str_phys'], r['rel_phys'] - r['body_qstr'], -r['body_qstr'])

        # Baseline VAL256 evaluation before PPO updates
        val_history = []
        base_val = eval_val256('iter00_base')
        val_history.append(base_val)
        best_comp_val = base_val
        best_comp_rank = val_rank_composite(base_val)
        best_str_val = base_val
        best_str_rank = val_rank_strict(base_val)
        save_verified_checkpoint(args.output / 'best_val256.pt', dict(stage='iter00_base', val256=base_val))
        save_verified_checkpoint(args.output / 'best_val256_strict.pt', dict(stage='iter00_base', val256=base_val))

        # === 8. Normalized Critic, Optimizers, Dual Retention Fortress & Live WM High-Risk Buffer ===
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

        # Live Real-V26a High-Risk State Buffer for 4-Step 3-Member WM-03 Safety Gradient
        wm_buf_z: list[torch.Tensor] = []
        wm_buf_p55: list[torch.Tensor] = []
        wm_buf_bres: list[torch.Tensor] = []
        wm_buf_btgt: list[torch.Tensor] = []
        wm_buf_cold: list[torch.Tensor] = []
        mixer_audited = False

        # === 9. Main Resident Dyna-WM + 4-Way Antithetic GAE-Critic PPO Loop ===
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
                pg['lr'] = max(cur_lr, 6.0e-6)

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
            det_v5_per_lane = [[] for _ in range(64)]
            det_early_z = []
            det_early_tgt = []

            # Per-iteration WM high-risk harvest (from deterministic lanes -> zero exploration distortion!)
            it_wm_z, it_wm_p55, it_wm_bres, it_wm_btgt, it_wm_cold = [], [], [], [], []

            latched = {k: torch.zeros(lanes, dtype=torch.bool, device=device)
                       for k in ('qstr', 'body', 'net', 'low_root', 'relaxed_ok', 'strict_ok', 'rally_fault')}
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

                    # Capture pre-step phys55 on deterministic post-release lanes for WM high-risk harvesting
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

                    # 0..60 ms early post-release arm anchor -> locked directly to v5_on_v26a_best (zero ball_diff!)
                    early_det = alive_post & (lane_mod == 0) & (t_since < 0.065)
                    if early_det.any():
                        ez = norm[early_det]
                        det_early_z.append(ez.cpu())
                        det_early_tgt.append(eval_rec_dict(ez, v5_rec_anchor)[:, 12:].cpu())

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
                        v5_preds = eval_rec_dict(norm[rd_ids], v5_rec_anchor)
                        for k_i, ln in enumerate(rd_ids.tolist()):
                            si = ln // 4
                            det_z_per_lane[si].append(norm[ln].cpu())
                            det_tgt_per_lane[si].append(old_head[ln].cpu())
                            det_v5_per_lane[si].append(v5_preds[k_i].cpu())

                    eff_eps = torch.where(eligible[:, None], cur_eps, torch.zeros_like(cur_eps))
                    exec_act = (mean_act + eff_eps).clamp(-1.0, 1.0)

                    obs_n, _, _, _ = wrapper.step(exec_act)
                    p_obs = obs_n['policy']
                    b = env.rec_boundary

                    # Audit ResidualActionMixerV4 exact leg-target mapping ONCE + harvest live high-risk states for WM-03
                    if p55_pre is not None and b['last_base_act'] is not None:
                        base_tgt_leg_all = lim_lo[:12] + 0.5 * (b['last_base_act'][:, :12] + 1.0) * lim_span[:12]
                        if not mixer_audited:
                            aud_m = det_post_mask & (~b['done'])
                            if aud_m.any():
                                pred_leg = (base_tgt_leg_all[aud_m] + exec_act[aud_m, :12] * mixer_scale[:12]).clamp(lim_lo[:12], lim_hi[:12])
                                max_err = (pred_leg - b['targets_after'][aud_m, :12]).abs().max().item()
                                print(f'[WM-Mixer Audit] Max leg target reconstruction err = {max_err:.3e} rad (assert < 1e-3)', flush=True)
                                assert max_err < 1e-3, f'Mixer target mismatch: {max_err}'
                                mixer_audited = True

                        # Harvest live high-risk post-landing states (every 2 ticks) for 4-step WM-03 safety gradient!
                        if (tick % 2) == 0:
                            risky = (
                                det_post_mask & b['landed'] & (~b['body']) & (~b['done'])
                                & ((b['roll'] < -math.radians(11.0))
                                   | (b['pitch'] > math.radians(8.0))
                                   | (b['fl_thigh_gap'] < 0.065)
                                   | (b['rl_thigh_gap'] < 0.075)
                                   | (b['leg_vel'] > 1.0))
                            )
                            if risky.any():
                                it_wm_z.append(norm[risky].cpu())
                                it_wm_p55.append(p55_pre[risky].cpu())
                                it_wm_bres.append(base_res_pre[risky].cpu())
                                it_wm_btgt.append(base_tgt_leg_all[risky].cpu())
                                it_wm_cold.append(b['targets_after'][risky].cpu())

                    live_ep = ~closed
                    for k in latched:
                        latched[k] |= b[k] & live_ep

                    land_age = torch.where(live_ep & b['landed'] & (~b['body']), land_age + 1, torch.zeros_like(land_age))
                    r_step = step_reward(b, prev_strict_s, prev_relaxed_s, prev_body, prev_net, prev_tgt1, prev_tgt2, land_age, alive_post)
                    prev_tgt2 = prev_tgt1
                    prev_tgt1 = b['targets_after'][:, :12]
                    new_rel = b['relaxed_ok'] & (~prev_rel_ok) & (~b['body']) & (~b['net']) & live_ep
                    new_str = b['strict_ok'] & (~prev_str_ok) & (~b['body']) & (~b['net']) & live_ep
                    r_step = r_step + 6.0 * new_rel.float() + 15.0 * new_str.float()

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

                # Flush horizon-truncated blocks with done=False (proper critic bootstrap!)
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

            # Update WM high-risk rolling buffer (keep latest ~12,000 high-risk real V26a states)
            if it_wm_z:
                wm_buf_z.append(torch.cat(it_wm_z, 0))
                wm_buf_p55.append(torch.cat(it_wm_p55, 0))
                wm_buf_bres.append(torch.cat(it_wm_bres, 0))
                wm_buf_btgt.append(torch.cat(it_wm_btgt, 0))
                wm_buf_cold.append(torch.cat(it_wm_cold, 0))
                while sum(len(x) for x in wm_buf_z) > 12000 and len(wm_buf_z) > 2:
                    wm_buf_z.pop(0); wm_buf_p55.pop(0); wm_buf_bres.pop(0); wm_buf_btgt.pop(0); wm_buf_cold.pop(0)

            # === Update Hard-Failure Training Curriculum & Dual Retention Fortress ===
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
                        # Protect clean non-body relaxed passes anchored smoothly to 0.5*v5 + 0.5*cur!
                        if bool(det_rel[si].item()) and det_z_per_lane[si]:
                            ret_relaxed_z.append(torch.stack(det_z_per_lane[si], 0))
                            blend_t = 0.5 * torch.stack(det_v5_per_lane[si], 0) + 0.5 * torch.stack(det_tgt_per_lane[si], 0)
                            ret_relaxed_tgt.append(blend_t)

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

            # === Compute Block Returns, Normalized Critic Fit & Hybrid GAE + Group-Centered Advantages ===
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
                    if is_term:
                        v_next = 0.0
                    elif is_last:
                        v_next = v_ln[t_i]
                    else:
                        v_next = v_ln[t_i + 1]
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

            wm_z_cat = torch.cat(wm_buf_z, 0) if wm_buf_z else None
            wm_p55_cat = torch.cat(wm_buf_p55, 0) if wm_buf_p55 else None
            wm_bres_cat = torch.cat(wm_buf_bres, 0) if wm_buf_bres else None
            wm_btgt_cat = torch.cat(wm_buf_btgt, 0) if wm_buf_btgt else None
            wm_cold_cat = torch.cat(wm_buf_cold, 0) if wm_buf_cold else None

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
            wm_loss_sum = 0.0
            wm_loss_cnt = 0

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

                        # Strict-pass retention fortress
                        loss_ret_s = torch.zeros((), device=device)
                        if ret_s_z is not None and len(ret_s_z) >= 64:
                            ri = torch.randint(0, len(ret_s_z), (256,))
                            rz, rt = ret_s_z[ri].to(device), ret_s_t[ri].to(device)
                            loss_ret_s = 0.025 * (((rec_head(rz) - rt) * rec_scale) / sigma).square().mean()

                        # Relaxed-pass retention fortress (anchored to 0.5*v5 + 0.5*cur)
                        loss_ret_r = torch.zeros((), device=device)
                        if ret_r_z is not None and len(ret_r_z) >= 32:
                            rri = torch.randint(0, len(ret_r_z), (min(128, len(ret_r_z)),))
                            rrz, rrt = ret_r_z[rri].to(device), ret_r_t[rri].to(device)
                            loss_ret_r = 0.015 * (((rec_head(rrz) - rrt) * rec_scale) / sigma).square().mean()

                        # 60 ms post-release arm follow-through lock -> anchored to v5_on_v26a_best!
                        loss_earm = torch.zeros((), device=device)
                        if (not args.use_release_arm_ref) and ear_z_cat is not None and len(ear_z_cat) >= 32:
                            ei = torch.randint(0, len(ear_z_cat), (128,))
                            ez, et = ear_z_cat[ei].to(device), ear_t_cat[ei].to(device)
                            loss_earm = 1.50 * (rec_head(ez)[:, 12:] - et).square().mean()

                        # === Online 4-Step (40 ms) 3-Member Differentiable wm_03 Safety Gradient on Live High-Risk V26a States ===
                        loss_wm = torch.zeros((), device=device)
                        if args.wm_weight > 0.0 and wm_z_cat is not None and len(wm_z_cat) >= args.wm_batch:
                            wi = torch.randint(0, len(wm_z_cat), (args.wm_batch,))
                            wz = wm_z_cat[wi].to(device)
                            wp55 = wm_p55_cat[wi].to(device)
                            wbres = wm_bres_cat[wi].to(device)
                            wbtgt = wm_btgt_cat[wi].to(device)
                            wcold = wm_cold_cat[wi].to(device)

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
                            fl_g = gaps[:, wm_fl_idx]
                            rl_g = gaps[:, wm_rl_idx]
                            min_g = gaps.amin(-1)
                            rz_w = q3[:, 2]
                            lvel_w = v3[:, 6:18].abs()

                            loss_wm = args.wm_weight * (
                                22.0 * (0.060 - fl_g).relu().square().mean()
                                + 22.0 * (0.070 - rl_g).relu().square().mean()
                                + 30.0 * (0.025 - min_g).relu().square().mean()
                                + 25.0 * (0.145 - rz_w).relu().square().mean()
                                + 8.0 * (-roll_w - math.radians(10.0)).relu().square().mean()
                                + 6.0 * (pitch_w - math.radians(8.0)).relu().square().mean()
                                + 4.0 * (roll_w - math.radians(14.0)).relu().square().mean()
                                + 0.40 * (lvel_w - 0.85).relu().square().mean()
                                + 0.80 * dis_acc
                            )
                            wm_loss_sum += float(loss_wm.item())
                            wm_loss_cnt += 1

                        loss = loss_ppo + loss_prox + loss_sat + loss_ret_s + loss_ret_r + loss_earm + loss_wm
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
                phase='critic_warmup' if it == 0 else 'dyna_wm_ppo',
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
                exp_rnet=int(latched['net'][exp_ids].sum().item()),
                blocks_all=N_all,
                blocks_exp=len(fz),
                ev_before=round(ev_before, 3),
                ev_after=round(ev_after, 3),
                kl=round(acc_kl, 5),
                halvings=halvings,
                ppo_steps=steps_done,
                ppo_epochs=ep_done,
                wm_loss=round(wm_loss_sum / max(1, wm_loss_cnt), 5),
                wm_risky_states=sum(len(x) for x in wm_buf_z),
                ret_strict_states=sum(len(x) for x in ret_strict_z),
                ret_relaxed_states=sum(len(x) for x in ret_relaxed_z),
            )
            iter_logs.append(log_row)
            save_verified_checkpoint(args.output / f'iter_{it:02d}.pt', log_row)
            print(
                f"[Iter {it:02d}/{args.iterations-1} {log_row['phase']:13s}] ({log_row['elapsed_s']:.1f}s) hard={n_hard}/{len(hard_pool)} | "
                f"DET: body={log_row['det_body']}/{nq_d} rel={log_row['det_rel']}/{nq_d} str={log_row['det_str']}/{nq_d} rnet={det_rnet} rew={log_row['det_mean_rew']:+.2f} | "
                f"EXP: rel={log_row['exp_rel']}/{nq_e} str={log_row['exp_str']}/{nq_e} | "
                f"EV {ev_before:.2f}->{ev_after:.2f} kl={acc_kl:.5f} (h={halvings}) wm_l={log_row['wm_loss']:.4f} wm_n={log_row['wm_risky_states']}",
                flush=True,
            )

            if it > 0 and ((it % args.val_every == 0) or (it == args.iterations - 1)):
                vres = eval_val256(f'iter{it:02d}')
                val_history.append(vres)
                vc = val_rank_composite(vres)
                vs = val_rank_strict(vres)
                if vc > best_comp_rank:
                    best_comp_rank = vc
                    best_comp_val = vres
                    save_verified_checkpoint(args.output / 'best_val256.pt', dict(stage=f'iter{it:02d}', val256=vres))
                    print(f"  >>> NEW BEST COMPOSITE VAL256 @ iter {it:02d}! str={vres['str_phys']}/{vres['qstr']}, rel={vres['rel_phys']}/{vres['qstr']}, body={vres['body_qstr']}, rnet={vres['rnet']}", flush=True)
                if vs > best_str_rank:
                    best_str_rank = vs
                    best_str_val = vres
                    save_verified_checkpoint(args.output / 'best_val256_strict.pt', dict(stage=f'iter{it:02d}', val256=vres))
                    print(f"  >>> NEW BEST STRICT VAL256 @ iter {it:02d}! str={vres['str_phys']}/{vres['qstr']}, rel={vres['rel_phys']}/{vres['qstr']}, body={vres['body_qstr']}, rnet={vres['rnet']}", flush=True)

            write_json(args.output / 'training_summary.json', dict(
                base_ckpt=str(args.base_ckpt),
                init_rec_ckpt=str(args.init_rec_ckpt),
                v5_anchor_ckpt=str(args.v5_anchor_ckpt),
                wm=str(args.wm),
                best_val256=best_comp_val,
                best_val256_strict=best_str_val,
                val_history=val_history,
                iter_logs=iter_logs,
            ))

        print(f"\n[DONE] Best Composite VAL256: {json.dumps(best_comp_val)}", flush=True)
        print(f"[DONE] Best Strict VAL256:    {json.dumps(best_str_val)}", flush=True)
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
