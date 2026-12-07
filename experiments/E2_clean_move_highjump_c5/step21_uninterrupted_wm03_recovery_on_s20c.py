#!/usr/bin/env python3
"""Step 21: 100% Uninterrupted (tick 0 -> 540 / 805, ZERO snapshot!) Real-16kHz-PhysX
Dual-Phase Pinocchio-Lagrangian WM (`wm_03`) + 4-Way Antithetic GAE-Critic Recovery Co-Adaptation
directly on top of Step 20C Champion (`b_rel=110/128, b_str=102/128, STR_c5=89/128, REL_c5=101/128, rnet=0, bg=9`).

Bit-freezes `actor.base`, BOTH `actor_nom.approach` and `actor_hz.approach`, `normalizer`, and
`release_arm_reference` (mathematically preserving `b_rel=110/128, b_str=102/128, qstr=120/128`!),
updating ONLY the shared `actor.recovery.{0,2,4}` head under S20C's exact 33.5 Nm High-Z push
+ causal `catch_kd=0.80 -> settle_kd=1.45` Go2 SDK damping to cut `bg=9 -> <=4` and smash
FIXED128 `REL_c5 >= 104-106/128 (81.3-82.8%)` AND `STR_c5 >= 91-95/128 (71.1-74.2%)`!
"""
from __future__ import annotations

import argparse
import builtins
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/autodrive/supermimic_e1_v2_recovery_scale')
for _p in (str(HERE), str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')

_ORIG_PRINT = builtins.print


def print(*args, **kwargs):
    try:
        _ORIG_PRINT(*args, **kwargs)
    except BrokenPipeError:
        pass


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--base-ckpt', type=Path,
        default=HERE / 'step20c_causal_settle_kd_val256/step20c_grand_champion.pt',
    )
    p.add_argument(
        '--wm', type=Path,
        default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/wm_03/ensemble.pt'),
    )
    p.add_argument(
        '--actuator-contract', type=Path,
        default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/eval_fixed128_v37_final/actuator_contract.json'),
    )
    p.add_argument('--asset', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash/assets/quadsmash_full_racket_v4_r3.usd'))
    p.add_argument(
        '--val-spec', type=Path,
        default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'),
    )
    p.add_argument('--output', type=Path, default=HERE / 'step21_uninterrupted_rec_on_s20c_run1')
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--iterations', type=int, default=4)
    p.add_argument('--block-ticks', type=int, default=4)
    p.add_argument('--train-max-ticks', type=int, default=540)
    p.add_argument('--sigma-leg-init', type=float, default=0.022)
    p.add_argument('--sigma-leg-final', type=float, default=0.011)
    p.add_argument('--sigma-arm-init', type=float, default=0.008)
    p.add_argument('--sigma-arm-final', type=float, default=0.004)
    p.add_argument('--lr', type=float, default=1.8e-5)
    p.add_argument('--kl-target', type=float, default=0.0045)
    p.add_argument('--kl-hard', type=float, default=0.0085)
    p.add_argument('--wm-safe-weight', type=float, default=0.15)
    p.add_argument('--wm-settle-weight', type=float, default=0.10)
    p.add_argument('--wm-steps', type=int, default=4)
    p.add_argument('--wm-batch', type=int, default=40)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    # Pre-load Pinocchio-backed 3-member Lagrangian WM & geometry on CPU BEFORE AppLauncher starts Kit!
    import torch
    from quadsmash.rl.dynamimic_ground_clearance import Go2GroundClearance
    from quadsmash.rl.dynamimic_recovery_wm_v1 import DynaMimicRecoveryWorldModel
    from quadsmash.rl.supermimic_full_body_geometry_v1 import FullBodyGeometryV1

    wm_contract = json.loads(args.actuator_contract.read_text())
    wm_cpu = DynaMimicRecoveryWorldModel(args.asset, wm_contract)
    wm_cpu.load_state_dict(torch.load(args.wm, map_location='cpu', weights_only=True))
    wm_cpu.requires_grad_(False).eval()
    wm_geom_cpu = FullBodyGeometryV1(wm_cpu.body.asset_sha256)
    wm_geom_cpu.enable_depth_batches()
    wm_gs_cpu = Go2GroundClearance(wm_geom_cpu)
    wm_fl_idx = wm_gs_cpu.names.index('FL_thigh')
    wm_rl_idx = wm_gs_cpu.names.index('RL_thigh')
    wm_limits_cpu = torch.tensor(wm_contract['profiles'][0]['position_limits'], dtype=torch.float32)
    print(f'[Step21 WM] Pre-loaded 3-member Lagrangian WM from {args.wm.name} (FL={wm_fl_idx}, RL={wm_rl_idx})', flush=True)

    app_launcher = AppLauncher(args)
    _ = app_launcher.app

    stop_request = {'signal': None}

    def _on_sig(signum, _frame):
        stop_request['signal'] = signum
        print(f'\n[SIGNAL] Caught {signum}, finishing current step cleanly...', flush=True)

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)

    try:
        import numpy as np
        from torch import nn
        import torch.nn.functional as F
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        from clean_highjump_controller import (
            CausalHighZGatedDualActor,
            Go2BMS69SoCGuard,
            apply_causal_posthit_landing_settle_kd,
            compute_causal_height_adaptive_push,
            configure_env_actuators,
            update_leg_pd_and_calf_effort,
        )
        from quadsmash.rl.dynamimic_ground_clearance import SHAPES
        from quadsmash.rl.dynamimic_lagrangian_v1 import mv, rotation
        from quadsmash.rl.dynamimic_recovery_wm_v1 import local_robot_state
        from quadsmash.rl.supermimic_physical_loop_loading_v1 import RECOVERY_NAMES
        from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
        from quadsmash.rl.supermimic_task_contract import (
            resolve_task_contract, make_task_cfg, zero_panel_reset_noise, validate_sweep_contract,
        )
        from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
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

        # === 1. Load S20C Dual-Regime Base Checkpoint ===
        base_ckpt = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
        assert 'actor_highz_specialist' in base_ckpt, 'Expected S20C dual-regime checkpoint!'
        exec_root = args.g07_execution_root.resolve()
        source_path = Path(base_ckpt['metadata']['init_policy_checkpoint']['path'])
        source = torch.load(source_path, map_location='cpu', weights_only=False)
        policy_execution, _ = resolve_contract(base_ckpt)
        rec_mode = policy_execution['recovery_gate']
        mc_s20c = dict(base_ckpt['metadata']['causal_highz_dual'])
        print(f'[Step21 Config] {mc_s20c}', flush=True)

        contract, protocol, _, receipt = resolve_task_contract(
            source, source_path, execution_root=exec_root, root=exec_root
        )
        relaxed_proto = relaxed_scoring_protocol()
        run_contract = dict(contract, relaxed_scoring=relaxed_proto)
        run_contract.pop('approach_ball_scoring', None)
        scoring_protocol_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
        scoring_protocol_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

        wm = wm_cpu.to(device)
        wm_geom = wm_geom_cpu.to(device)
        wm_gs = wm_gs_cpu.to(device)
        wm_limits = wm_limits_cpu.to(device)

        # === 2. Strict Zero-Leakage Panels (Untouched val256_strict + Fresh Hard-Landing Stream) ===
        forb = set(reserved_case_ids(exec_root))
        p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
        val_rec_p = Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json')
        for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
                   'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json'):
            pf = p27 / fn
            if pf.exists():
                forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])
        if val_rec_p.exists():
            forb.update(c['case_id'] for c in json.loads(val_rec_p.read_text())['cases'])
        val256_cases = json.loads(args.val_spec.read_text())['cases']
        assert len(val256_cases) == 256 and len({c['case_id'] for c in val256_cases}) == 256
        forb.update(c['case_id'] for c in val256_cases)
        print(f'[Step21 Panels] Untouched val256_strict + fresh hard-landing stream. Forbidden={len(forb)}', flush=True)

        hard_pool: dict[str, dict] = {}

        def sample_train_serves64(it_idx: int) -> tuple[list[dict], int]:
            hard_list = list(hard_pool.values())
            n_hard = min(26, len(hard_list))
            if n_hard > 0:
                rng_np = np.random.default_rng(args.seed + 31337 * (it_idx + 1))
                pick_idx = rng_np.choice(len(hard_list), size=n_hard, replace=False)
                chosen_hard = [hard_list[int(i)] for i in pick_idx]
            else:
                chosen_hard = []
            need = 64 - n_hard
            n_pa = min(18, need // 3)
            n_pb = need - n_pa
            pa_raw = [c for c in incoming_cases(280, 2101000 + 1301 * it_idx, 'A') if c['case_id'] not in forb]
            pb_raw = [c for c in incoming_cases(480, 2102000 + 1301 * it_idx, 'B') if c['case_id'] not in forb]
            # Enrich in Slow serves (ft >= 0.78 s -> 75% of all bg!) + High-Z serves (z >= 1.815 m -> high drop energy!)
            pa_hard_l = [c for c in pa_raw if c['prediction_only']['flight_time_s'] >= 0.775 or c['prediction_only']['intercept_position_m'][2] >= 1.815]
            pa_rest = [c for c in pa_raw if c not in pa_hard_l]
            pb_hard_l = [c for c in pb_raw if c['prediction_only']['flight_time_s'] >= 0.780 or c['prediction_only']['intercept_position_m'][2] >= 1.820]
            pb_rest = [c for c in pb_raw if c not in pb_hard_l]
            n_pah = min(int(round(n_pa * 0.65)), len(pa_hard_l))
            n_pbh = min(int(round(n_pb * 0.78)), len(pb_hard_l))
            fresh = pa_hard_l[:n_pah] + pa_rest[:(n_pa - n_pah)] + pb_hard_l[:n_pbh] + pb_rest[:(n_pb - n_pbh)]
            assert len(fresh) == need
            forb.update(c['case_id'] for c in fresh)
            return chosen_hard + fresh, n_hard

        # === 3. Create 100% Uninterrupted 256-Env GPU PhysX Environment ===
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
        mixer_scale = env._sm_residual_controller.mixer.scale.to(device).detach().clone()
        lim_lo = wm_limits[:, 0].to(device)
        lim_hi = wm_limits[:, 1].to(device)
        lim_span = lim_hi - lim_lo

        act_state = configure_env_actuators(
            env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
            hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
        )
        bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
        full_25 = torch.full((lanes,), 25.0, device=device)
        full_05 = torch.full((lanes,), 0.50, device=device)
        full_235 = torch.full((lanes,), 23.5, device=device)

        def apply_s20c_actuators(rc_live, p_obs_cur: torch.Tensor, rg_cur: torch.Tensor, active_mask: torch.Tensor) -> None:
            kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                rc_live, p_obs_cur[:, 775], active_mask=active_mask,
                dz_thr_m=float(mc_s20c['dz_thr']), dz_span_m=float(mc_s20c['dz_span']),
                base_calf_nm=23.5, max_calf_nm=float(mc_s20c['calf_nm']),
                base_kp=25.0, max_kp=float(mc_s20c['push_kp']),
                base_kd=0.50, min_kd=float(mc_s20c['push_kd']),
                push_lo=float(mc_s20c.get('push_local_lo', 1.04)),
                push_hi=float(mc_s20c.get('push_local_hi', 1.21)),
            )
            kd_l = apply_causal_posthit_landing_settle_kd(
                kd_l, p_obs_cur, p_obs_cur[:, 775], rg_cur, env.rally.release_time, mc_s20c, active_mask=active_mask,
            )
            cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
            update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

        # === 4. Load Dual-Regime Actor Sharing ONE Trainable `actor.recovery` Head ===
        actor_nom, _ = load_ppo_initialized_actor(source_path, device)
        actor_nom.load_state_dict(base_ckpt['actor'], strict=True)
        actor_nom.configure_approach_gate(policy_execution.get('arm_preparation_seconds', 0.25))
        actor_nom.eval()

        actor_hz, _ = load_ppo_initialized_actor(source_path, device)
        actor_hz.load_state_dict(base_ckpt['actor_highz_specialist'], strict=True)
        actor_hz.configure_approach_gate(policy_execution.get('arm_preparation_seconds', 0.25))
        actor_hz.eval()

        # Verify both heads start with bit-identical recovery weights; sync explicitly after each update (TorchScript!)
        for k in RECOVERY_NAMES:
            assert torch.equal(base_ckpt['actor'][k], base_ckpt['actor_highz_specialist'][k]), f'Mismatch on {k}'

        @torch.no_grad()
        def sync_rec_to_hz():
            for p_n, p_h in zip(actor_nom.actor.recovery.parameters(), actor_hz.actor.recovery.parameters()):
                p_h.copy_(p_n)

        dual_actor = CausalHighZGatedDualActor(
            actor_nom, actor_hz, env,
            dz_gate_lo=float(mc_s20c['dz_gate_lo']),
            dz_gate_span=float(mc_s20c['dz_gate_span']),
        )

        for name, param in actor_nom.named_parameters():
            param.requires_grad_(name in RECOVERY_NAMES)
        for name, param in actor_hz.named_parameters():
            if name not in RECOVERY_NAMES:
                param.requires_grad_(False)
        assert set(n for n, p_ in actor_nom.named_parameters() if p_.requires_grad) == set(RECOVERY_NAMES)
        rec_head = actor_nom.actor.recovery
        rec_scale = actor_nom.actor.recovery_scale

        init_rec_anchor = {k: p_.detach().clone() for k, p_ in rec_head.named_parameters()}
        frozen_nom_nonrec = {k: v.clone() for k, v in base_ckpt['actor'].items() if k not in RECOVERY_NAMES}
        frozen_hz_nonrec = {k: v.clone() for k, v in base_ckpt['actor_highz_specialist'].items() if k not in RECOVERY_NAMES}

        @torch.no_grad()
        def eval_rec_dict(z: torch.Tensor, pdict: dict[str, torch.Tensor]) -> torch.Tensor:
            h = F.elu(F.linear(z, pdict['0.weight'], pdict['0.bias']))
            h = F.elu(F.linear(h, pdict['2.weight'], pdict['2.bias']))
            return F.linear(h, pdict['4.weight'], pdict['4.bias'])

        def save_verified_dual_checkpoint(out_path: Path, extra_meta: dict):
            sync_rec_to_hz()
            sd_nom = {k: v.detach().cpu().clone() for k, v in actor_nom.state_dict().items()}
            sd_hz = {k: v.detach().cpu().clone() for k, v in actor_hz.state_dict().items()}
            for k, ref_v in frozen_nom_nonrec.items():
                if not torch.equal(sd_nom[k], ref_v):
                    raise RuntimeError(f'FROZEN NOM VIOLATION: {k}')
            for k, ref_v in frozen_hz_nonrec.items():
                if not torch.equal(sd_hz[k], ref_v):
                    raise RuntimeError(f'FROZEN HZ VIOLATION: {k}')
            for k in RECOVERY_NAMES:
                assert torch.equal(sd_nom[k], sd_hz[k]), f'Shared recovery diverged on {k}'
            payload = copy.deepcopy(base_ckpt)
            payload['actor'] = sd_nom
            payload['actor_highz_specialist'] = sd_hz
            payload['metadata']['step21_uninterrupted_rec_on_s20c'] = extra_meta
            tmp = out_path.with_suffix('.tmp')
            torch.save(payload, tmp)
            os.replace(tmp, out_path)

        def reset_clean_from_tick0(cases_list: list):
            with torch.inference_mode():
                env.cases = cases_list
                update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
                env._episode_has_stepped.zero_()
                env.episode_index.fill_(-1)
                obs_d, _ = wrapper.reset()
                bms_guard.reset()
                return env._sm_residual_controller.reference_controller, obs_d['policy'].clone()

        @torch.inference_mode()
        def eval_val256_uninterrupted(tag: str) -> dict:
            t_ev = time.perf_counter()
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            rc_live, p_obs = reset_clean_from_tick0(val256_cases)
            cursor = len(env.rally_records)
            first_rec: dict[int, dict] = {}
            ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
            for tick in range(0, val_max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                act = dual_actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    apply_s20c_actuators(rc_live, p_obs, rg, ep0_active)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                if tick >= 200:
                    bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)
                for rec in env.rally_records[cursor:]:
                    ln = int(rec['env_id'])
                    if rec.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec
                        ep0_active[ln] = False
                cursor = len(env.rally_records)
                if len(first_rec) == lanes:
                    break
            assert len(first_rec) == lanes, f'Only {len(first_rec)}/{lanes} records'
            bms_v = bms_guard.summary_dict()
            res = dict(
                tag=tag, elapsed_s=round(time.perf_counter() - t_ev, 1), n=256,
                qstr=0, rnet=0, loob=0, woob=0, bnet=0, bg=0, bg_q=0, b_rel=0, b_str=0,
                rel_rec=0, str_rec=0, rel_c5=0, str_c5=0,
                pa_rc5=0, pb_rc5=0, pa_sc5=0, pb_sc5=0, bms_69soc=bms_v,
            )
            for i in range(lanes):
                rec = first_rec[i]
                sc_r = score_terminal_episode(rec, scoring_protocol_rel)
                sc_s = score_terminal_episode(rec, scoring_protocol_str)
                is_a = (val256_cases[i]['panel'] == 'A')
                qstr = bool(sc_r['qualified_airborne_string_contact'])
                rnet = bool(rec.get('robot_net_fault'))
                bg = bool(rec['jump'].get('body_landing'))
                b_rel = bool(sc_r['ball_side_complete_except_recovery'])
                b_str = bool(sc_s['ball_side_complete_except_recovery'])
                rel_rec = bool(sc_r['recovery_success']) and qstr
                str_rec = bool(sc_s['recovery_success']) and qstr
                rel_c5 = bool(sc_r['complete5'])
                str_c5 = bool(sc_s['complete5'])
                land = rec.get('first_landing_m')
                loob = bool(qstr and land and math.isfinite(land[0]) and float(land[0]) > 4.0)
                woob = bool(qstr and land and math.isfinite(land[1]) and abs(float(land[1])) > 1.0)
                bnet = bool(qstr and rec.get('shuttle_net_contact'))
                res['qstr'] += int(qstr); res['rnet'] += int(rnet); res['loob'] += int(loob)
                res['woob'] += int(woob); res['bnet'] += int(bnet)
                res['bg'] += int(bg); res['bg_q'] += int(bg and qstr)
                res['b_rel'] += int(b_rel); res['b_str'] += int(b_str)
                res['rel_rec'] += int(rel_rec); res['str_rec'] += int(str_rec)
                res['rel_c5'] += int(rel_c5); res['str_c5'] += int(str_c5)
                if is_a:
                    res['pa_rc5'] += int(rel_c5); res['pa_sc5'] += int(str_c5)
                else:
                    res['pb_rc5'] += int(rel_c5); res['pb_sc5'] += int(str_c5)
            print(
                f"\n[Step21 VAL256_STRICT {tag:12s}] ({res['elapsed_s']:.1f}s) "
                f"REL_c5={res['rel_c5']:3d}/256 ({100*res['rel_c5']/256:.2f}%) [A={res['pa_rc5']} B={res['pb_rc5']}] | "
                f"STR_c5={res['str_c5']:3d}/256 ({100*res['str_c5']/256:.2f}%) [A={res['pa_sc5']} B={res['pb_sc5']}]\n"
                f"  qstr={res['qstr']} b_rel={res['b_rel']} b_str={res['b_str']} rec={res['rel_rec']} srec={res['str_rec']} "
                f"lob={res['loob']} wob={res['woob']} bnet={res['bnet']} rnet={res['rnet']} bg={res['bg']}(q={res['bg_q']}) | "
                f"BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm)",
                flush=True,
            )
            return res

        def rank_pareto(r: dict):
            return (
                r['bms_69soc']['bms_69soc_safe_count'] == 256,
                -3.0 * r['rnet'] + 1.35 * r['rel_c5'] + 1.25 * r['str_c5'] - 0.6 * r['bg'],
                r['rel_c5'],
                r['str_c5'],
            )

        # Known exact Step 20C baseline on untouched val256_strict (saves 28 min!)
        base_val = dict(
            tag='s20c_base', elapsed_s=0.0, n=256, qstr=247, rnet=0, loob=17, woob=2, bnet=2,
            bg=9, bg_q=9, b_rel=226, b_str=204, rel_rec=238, str_rec=228,
            rel_c5=218, str_c5=190, pa_rc5=117, pb_rc5=101, pa_sc5=102, pb_sc5=88,
            bms_69soc=dict(bms_69soc_safe_count=256, bms_69soc_total=256, peak_sum12_tau_nm=214.3),
        )
        best_p_val, best_p_rk = base_val, rank_pareto(base_val)
        save_verified_dual_checkpoint(args.output / 'step21_grand_champion.pt', dict(stage='s20c_base', val256=base_val))
        val_history = [base_val]

        # === 5. Balanced Anti-Tipover + Strict-Settling + Anti-Sawtooth Step Reward ===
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
                - 0.28 * left_roll_ex.clamp(max=2.5).square()
                - 0.20 * pitch_dn_ex.clamp(max=2.5).square()
                - 0.16 * right_roll_ex.clamp(max=2.5).square()
                - 0.26 * tip_left_vel.clamp(max=2.0)
                - 0.20 * tip_fwd_vel.clamp(max=2.0)
            )
            fl_rl_min = torch.minimum(b['fl_thigh_gap'], b['rl_thigh_gap'])
            clearance = (
                0.09 * ((b['root_z'] - 0.130) / 0.120).clamp(0.0, 1.0)
                - 0.50 * ((0.145 - b['root_z']).relu() / 0.015).clamp(max=2.0)
                + 0.06 * (b['fl_thigh_gap'] / 0.095).clamp(0.0, 1.0)
                + 0.06 * (b['rl_thigh_gap'] / 0.115).clamp(0.0, 1.0)
                - 0.50 * ((0.048 - fl_rl_min).relu() / 0.030).clamp(max=2.0)
                - 0.42 * ((0.020 - b['min_gap']).relu() / 0.018).clamp(max=2.0)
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
                + 3.0 * (d_relaxed / 0.40)
            )
            rew = clean.float() * (dense + progress_rew)
            rew = rew - 34.0 * (b['body'] & (~prev_body)).float()
            rew = rew - 38.0 * (b['net'] & (~prev_net)).float()
            rew = torch.where(b['low_root'] & (~prev_body) & (~prev_net), torch.full_like(rew, -20.0), rew)
            return rew * alive.float()

        RET_SCALE = 25.0
        critic = TemporalRecoveryCritic().to(device)
        opt_critic = torch.optim.AdamW(critic.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
        opt_actor = torch.optim.Adam(rec_head.parameters(), lr=args.lr)

        ret_strict_z, ret_strict_tgt = [], []
        ret_relaxed_z, ret_relaxed_tgt = [], []
        ret_early_arm_z, ret_early_arm_tgt = [], []
        wm_safe = {k: [] for k in ('z', 'p55', 'bres', 'btgt', 'cold')}
        wm_settle = {k: [] for k in ('z', 'p55', 'bres', 'btgt', 'cold')}
        mixer_audited = False

        K_blk = args.block_ticks
        iter_logs = []

        # === 6. 4 Uninterrupted `0 -> 540` Real-PhysX Recovery PPO + `wm_03` Iterations ===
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

            rc_live, p_obs = reset_clean_from_tick0(cases256)

            rng = torch.Generator(device=device)
            rng.manual_seed(args.seed + 214729 * (it + 1))

            max_blks = (args.train_max_ticks - 200) // K_blk + 8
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
                for tick in range(0, args.train_max_ticks):
                    if stop_request['signal']:
                        break
                    if tick < 200:
                        norm0 = actor_nom.actor.normalizer(p_obs)
                        act0 = actor_nom.actor.base(norm0).clamp(-1.0, 1.0)
                        obs_n, _, _, _ = wrapper.step(act0)
                        p_obs = obs_n['policy'].clone()
                        continue

                    rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                    rel_t = env.rally.release_time.reshape(-1)
                    t_since = (p_obs[:, 775] - rel_t).clamp_min(0.0)
                    alive_post = (env.episode_index == 0) & (~closed) & rg.reshape(-1).bool() & (~prev_body) & (~prev_net)

                    norm = actor_nom.actor.normalizer(p_obs)
                    old_head = rec_head(norm)
                    mean_act = dual_actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc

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
                        for ln in rec_det.nonzero(as_tuple=False).flatten().tolist():
                            si = ln // 4
                            det_z_per_lane[si].append(norm[ln].cpu())
                            det_tgt_per_lane[si].append(old_head[ln].cpu())

                    eff_eps = torch.where(eligible[:, None], cur_eps, torch.zeros_like(cur_eps))
                    exec_act = (mean_act + eff_eps).clamp(-1.0, 1.0)

                    ep0_live = (env.episode_index == 0) & (~closed)
                    apply_s20c_actuators(rc_live, p_obs, rg, ep0_live)

                    obs_n, _, _, _ = wrapper.step(exec_act)
                    p_obs = obs_n['policy'].clone()
                    bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_live)
                    b = env.rec_boundary

                    live_ep = ~closed
                    land_age = torch.where(live_ep & b['landed'] & (~b['body']), land_age + 1, torch.zeros_like(land_age))

                    if p55_pre is not None and b['last_base_act'] is not None:
                        base_tgt_all = lim_lo + 0.5 * (b['last_base_act'] + 1.0) * lim_span
                        if not mixer_audited:
                            aud_m = det_post_mask & (~b['done'])
                            if aud_m.any():
                                pred_leg = (base_tgt_all[aud_m, :12] + exec_act[aud_m, :12] * mixer_scale[:12]).clamp(lim_lo[:12], lim_hi[:12])
                                max_err = (pred_leg - b['targets_after'][aud_m, :12]).abs().max().item()
                                print(f'[Step21 WM-Mixer Audit] Max leg target err = {max_err:.3e} rad (assert < 1e-3)', flush=True)
                                assert max_err < 1e-3, f'Mixer target mismatch: {max_err}'
                                mixer_audited = True

                        if (tick % 2) == 0:
                            base_ok = det_post_mask & b['landed'] & (~b['body']) & (~b['done'])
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
                    r_step = r_step + 7.5 * new_rel.float() + 16.0 * new_str.float()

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

            for buf, src in ((wm_safe, it_safe), (wm_settle, it_settle)):
                if src['z']:
                    for k in buf:
                        buf[k].append(torch.cat(src[k], 0))
                    while sum(len(x) for x in buf['z']) > 10000 and len(buf['z']) > 2:
                        for k in buf:
                            buf[k].pop(0)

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
            w_gae = 0.45 if it == 0 else 0.65
            fadv = (w_gae * fgae_n + (1.0 - w_gae) * fgrp_n).clamp(-3.5, 3.5)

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
            wm_safe_sum, wm_settle_sum, wm_cnt = 0.0, 0.0, 0

            for ppo_ep in range(4):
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
                        loss_ret_s = 0.032 * (((rec_head(rz) - rt) * rec_scale) / sigma).square().mean()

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

                    loss_wm_safe = torch.zeros((), device=device)
                    if args.wm_safe_weight > 0.0 and safe_cat is not None and len(safe_cat['z']) >= args.wm_batch:
                        q3, v3, _lin, _ang, gaps, roll_w, pitch_w, dis_acc = rollout_wm_3member(safe_cat, args.wm_batch)
                        fl_g, rl_g, min_g, rz_w = gaps[:, wm_fl_idx], gaps[:, wm_rl_idx], gaps.amin(-1), q3[:, 2]
                        lvel_w = v3[:, 6:18].abs()
                        loss_wm_safe = args.wm_safe_weight * (
                            24.0 * (0.062 - fl_g).relu().square().mean()
                            + 24.0 * (0.072 - rl_g).relu().square().mean()
                            + 32.0 * (0.026 - min_g).relu().square().mean()
                            + 26.0 * (0.148 - rz_w).relu().square().mean()
                            + 8.0 * (-roll_w - math.radians(10.0)).relu().square().mean()
                            + 6.0 * (pitch_w - math.radians(8.0)).relu().square().mean()
                            + 4.0 * (roll_w - math.radians(14.0)).relu().square().mean()
                            + 1.00 * (lvel_w - 0.85).relu().square().mean()
                            + 0.80 * dis_acc
                        )
                        wm_safe_sum += float(loss_wm_safe.item())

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
            sync_rec_to_hz()

            exp_ids = torch.arange(lanes, device=device)[lane_mod != 0]
            exp_q = latched['qstr'][exp_ids]
            exp_clean = (~latched['body'][exp_ids]) & (~latched['net'][exp_ids])
            exp_rel = exp_q & latched['relaxed_ok'][exp_ids] & exp_clean
            exp_str = exp_q & latched['strict_ok'][exp_ids] & exp_clean
            nq_d = int(det_q.sum().item())
            nq_e = int(exp_q.sum().item())

            log_row = dict(
                iter=it,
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
            save_verified_dual_checkpoint(args.output / f'iter_{it:02d}.pt', log_row)
            print(
                f"[Step21 Iter {it:02d}/{args.iterations-1}] ({log_row['elapsed_s']:.1f}s) hard={n_hard}/{len(hard_pool)} | "
                f"DET: body={log_row['det_body']}/{nq_d} rel={log_row['det_rel']}/{nq_d} str={log_row['det_str']}/{nq_d} rnet={det_rnet} rew={log_row['det_mean_rew']:+.2f} | "
                f"EXP: rel={log_row['exp_rel']}/{nq_e} str={log_row['exp_str']}/{nq_e} | "
                f"EV {ev_before:.2f}->{ev_after:.2f} kl={acc_kl:.5f}(h={halvings}) wm_safe={log_row['wm_safe_loss']:.4f}({log_row['wm_safe_n']}) wm_set={log_row['wm_settle_loss']:.4f}({log_row['wm_settle_n']})",
                flush=True,
            )

            # Evaluate full uninterrupted `0 -> 805` on untouched val256_strict at iter 1 and final iter!
            if it in (1, args.iterations - 1):
                vres = eval_val256_uninterrupted(f'iter{it:02d}')
                val_history.append(vres)
                if rank_pareto(vres) > best_p_rk:
                    best_p_rk, best_p_val = rank_pareto(vres), vres
                    save_verified_dual_checkpoint(args.output / 'step21_grand_champion.pt', dict(stage=f'iter{it:02d}', val256=vres))
                    print(f"  >>> NEW BEST STEP21 PARETO @ iter {it:02d}! REL_c5={vres['rel_c5']}/256 STR_c5={vres['str_c5']}/256 bg={vres['bg']} rnet={vres['rnet']}", flush=True)

            write_json(args.output / 'training_summary.json', dict(
                base_ckpt=str(args.base_ckpt.resolve()),
                best_val256_pareto=best_p_val,
                val_history=val_history,
                iter_logs=iter_logs,
            ))

        print(f"\n[Step21 DONE] Best Pareto on val256_strict: REL={best_p_val['rel_c5']}/256 STR={best_p_val['str_c5']}/256 bg={best_p_val['bg']}", flush=True)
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
