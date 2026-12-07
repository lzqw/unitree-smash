#!/usr/bin/env python3
"""Step 27B: Move-Handoff-Robust PURE-RECOVERY 2 kHz PPO on calibrated 21.4696 kg robot.

Diagnosis (Step 27A, 2 kHz val256, non-FIXED128): Move + RunInBridge handoff triples landing falls
(native bg=7 -> move_v4 bg=21 -> move_v5 bg=23) while qstr / ball side are unchanged. So the
move-induced gap is a LANDING/RECOVERY robustness problem, not an approach problem.

Design (extends proven Step 26J pure-recovery recipe):
  - Starts from step26j_stitched_rec.pt (official FIXED128 103/128 REL, 96/128 STR).
  - `base` and `approach` 100% FROZEN across all 4 regime actors; only `*.actor.recovery` trains.
  - Mixed per-lane starts in the SAME env: even serve-groups start natively (no move, protects the
    no-move FIXED128 score), odd serve-groups run loco_ppo_v3_sim2real -> RunInBridge v4 (command-based
    arm slew fix) -> handoff at j_clock = 2.00 s, with randomized small-range start poses.
  - Antithetic 4-lane groups share serve AND start pose (fair GRPO-style baseline).
  - Eval: val256 native (lanes 0..255) + val256 move zero-noise (lanes 256..511) at 2 kHz.
Zero FIXED128 / INDEPENDENT512 exposure; zero snapshot.restore.
"""
from __future__ import annotations

import argparse
import builtins
import copy
import faulthandler
import hashlib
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
MOVE_ROOT = Path('/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike')
APP_SCRIPTS = Path('/home/autodrive/supermimic_e1_v2_approach_scale/scripts')
for _p in (str(APP_SCRIPTS), str(REC_ROOT / 'scripts'), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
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


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-ckpt', type=Path, default=HERE / 'step26j_2147kg_4regime_pure_rec_2khz/step26j_stitched_rec.pt')
    p.add_argument('--run-in-bridge-ckpt', type=Path, default=HERE / 'step26k_bridge_v4_2147kg_polish/run_in_bridge_best.pt')
    p.add_argument('--locomotion-ckpt', type=Path, default=HERE / 'step12a_loco_v3_sim2real/basic_locomotion_best.pt')
    p.add_argument('--bridge-anchor-x', type=float, default=-0.030)
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--robot-usd', type=str, default='measured_calibrated')
    p.add_argument('--output', type=Path, default=HERE / 'step27b_2147kg_move_handoff_pure_rec_2khz')
    p.add_argument('--lanes', type=int, default=512)
    p.add_argument('--iterations', type=int, default=12)
    p.add_argument('--max-ticks', type=int, default=1150)
    p.add_argument('--rec-train-span-s', type=float, default=3.40, help='Recovery exploration window length after j_clock=2.60 s')
    p.add_argument('--eval-every', type=int, default=3)
    p.add_argument('--skip-init-eval', action='store_true')
    p.add_argument('--kl-target', type=float, default=0.018)
    p.add_argument('--kl-hard', type=float, default=0.036)
    p.add_argument('--lr-rec', type=float, default=1.4e-4)
    p.add_argument('--seed', type=int, default=884172)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    faulthandler.enable()
    stop_request = {'signal': None}
    for _sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(_sig, lambda s, _f: stop_request.__setitem__('signal', int(s)))

    _ = AppLauncher(args).app

    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1)

    from champion_registry import DEFAULT_G07_EXECUTION_ROOT, FrozenJumpSpikeGuard
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from move_and_jumpspike_env import (
        PHASE_JUMP_SPIKE, PHASE_MOVE, TwoStageMoveAndJumpSpikeController,
        build_move_and_jumpspike_env_class, make_clock_aligned_jump_obs,
    )
    from takeoff_planner import OptimalTakeoffPlanner, TakeoffPlan
    from eval_move_and_jumpspike import make_small_range_reset_noise
    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        apply_causal_posthit_landing_settle_kd,
        apply_robot_usd_override,
        compute_causal_height_adaptive_push,
        configure_env_actuators,
        resolve_robot_usd_override,
        update_leg_pd_and_calf_effort,
    )
    from freeze_full_racket_protocol_v4 import incoming_cases
    from train_grpo_physx import reserved_case_ids

    class RecCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(797, 256), nn.LayerNorm(256), nn.SiLU(),
                nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, norm_obs, meta3):
            return self.net(torch.cat([norm_obs, meta3], dim=-1)).squeeze(-1)

    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
    val_rec_p = Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json')

    assert sha256_file(args.v33d_ckpt) == 'a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b'
    assert sha256_file(args.v37_ckpt) == 'db542764bf76cfb9038386f20d21ebf6512efe035a2aade986b322263239944d'
    usd_ov = resolve_robot_usd_override(args.robot_usd)
    assert usd_ov is not None

    # === 1. Strictly disjoint serve pools (reserved FIXED128/INDEPENDENT512 ids + all val specs forbidden) ===
    forb = set(reserved_case_ids(exec_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])
    if val_rec_p.exists():
        forb.update(c['case_id'] for c in json.loads(val_rec_p.read_text())['cases'])
    val256_cases = json.loads(args.val_spec.read_text())['cases']
    assert len(val256_cases) == 256
    forb.update(c['case_id'] for c in val256_cases)

    def draw_bucket(pred, need, seed_base, panels=('B', 'A')):
        out, salt = [], 0
        while len(out) < need:
            for pnl in panels:
                s_off = 2 if pnl == 'B' else 1
                for c in incoming_cases(1000, seed_base + 10007 * salt + s_off, pnl):
                    if c['case_id'] in forb:
                        continue
                    if pred(c):
                        out.append(c); forb.add(c['case_id'])
                        if len(out) >= need:
                            return out
            salt += 1
        return out

    zf = lambda c: float(c['prediction_only']['intercept_position_m'][2])
    yf = lambda c: float(c['prediction_only']['intercept_position_m'][1])
    ff = lambda c: float(c['prediction_only']['flight_time_s'])

    def draw_nom(need, sb):
        n_sl = int(round(need * 0.40)); n_lo = int(round(need * 0.30)); n_pa = int(round(need * 0.15)); n_rt = need - n_sl - n_lo - n_pa
        return (draw_bucket(lambda c: zf(c) <= 1.820 and yf(c) < 0.080 and ff(c) >= 0.775, n_sl, sb + 5)
                + draw_bucket(lambda c: zf(c) <= 1.795 and yf(c) < 0.080 and ff(c) > 0.720, n_lo, sb + 37)
                + draw_bucket(lambda c: zf(c) <= 1.820 and yf(c) < 0.080 and ff(c) > 0.720, n_pa, sb + 11, panels=('A',))
                + draw_bucket(lambda c: zf(c) <= 1.820 and yf(c) <= -0.095 and ff(c) > 0.720, n_rt, sb + 23, panels=('B',)))

    def draw_lf(need, sb):
        n_lt = int(round(need * 0.60)); n_fa = need - n_lt
        return (draw_bucket(lambda c: zf(c) <= 1.820 and yf(c) >= 0.095, n_lt, sb + 41, panels=('B',))
                + draw_bucket(lambda c: zf(c) <= 1.820 and ff(c) <= 0.706, n_fa, sb + 53))

    def draw_hz(need, sb):
        return draw_bucket(lambda c: 1.834 <= zf(c) <= 1.848, need, sb + 67)

    def draw_ext(need, sb):
        return draw_bucket(lambda c: zf(c) >= 1.856, need, sb + 79, panels=('B',))

    # === 2. Env: MoveAndJumpSpike with per-lane native / move starts at 2 kHz ===
    ck_base = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    mc_cfg = copy.deepcopy(ck_base['metadata'].get('causal_highz_dual') or {})
    mc_cfg['schema'] = 'calibrated-2147kg-move-handoff-pure-rec-step27b-v1'
    source_path = Path(ck_base['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

    lanes = int(args.lanes)
    assert lanes % 128 == 0 or lanes == 512
    SLICE_MAP = {'nom': (0, lanes * 160 // 512), 'lf': (lanes * 160 // 512, lanes * 288 // 512),
                 'hz': (lanes * 288 // 512, lanes * 400 // 512), 'ext': (lanes * 400 // 512, lanes)}
    for k, (s0, s1) in SLICE_MAP.items():
        assert (s1 - s0) % 4 == 0, (k, s0, s1)

    planner = OptimalTakeoffPlanner(t_handoff_init_s=2.00, align_yaw_to_zero=True,
                                    physics_config_path=exec_root / 'configs/shuttle_physics_v2.json')

    def make_plan(native: bool) -> TakeoffPlan:
        t_hi = 0.0 if native else 2.00
        p0 = planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=t_hi)
        return TakeoffPlan(
            delta_x_m=p0.delta_x_m, delta_y_m=p0.delta_y_m, virtual_goal_xyz_m=p0.virtual_goal_xyz_m,
            optimal_takeoff_xy_m=p0.optimal_takeoff_xy_m,
            move_target_xy_m=(p0.move_target_xy_m[0] + args.bridge_anchor_x, p0.move_target_xy_m[1]),
            move_target_yaw_rad=p0.move_target_yaw_rad, t_handoff_init_s=t_hi,
            predicted_intercept_xyz_m=p0.predicted_intercept_xyz_m, predicted_flight_time_s=p0.predicted_flight_time_s,
        )

    PLAN_NAT, PLAN_MOVE = make_plan(True), make_plan(False)

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.episode_length_s = 15.0
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    MoveEnvBase = build_move_and_jumpspike_env_class()

    class MixedStartEnv(MoveEnvBase):
        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            d = self.robot.data
            g_b = d.projected_gravity_b
            roll = torch.atan2(g_b[:, 1], -g_b[:, 2])
            pitch = torch.asin(g_b[:, 0].clamp(-1.0, 1.0))
            root_z = d.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            r = self.contact_recovery
            low_root = (terminated & (~timed_out) & (~self.terminated_success)
                        & (~self.body_ground_seen) & (~self.rally.robot_net_fault) & (root_z < 0.12))
            self.step_snap = dict(
                roll=roll.clone(), pitch=pitch.clone(), root_z=root_z.clone(),
                lin_v=d.root_link_lin_vel_w.clone(), ang_v=d.root_ang_vel_w.norm(dim=-1).clone(),
                jvel_leg=d.joint_vel[:, self.joint_ids[:12]].abs().amax(dim=-1).clone(),
                jvel_all=d.joint_vel[:, self.joint_ids].abs().amax(dim=-1).clone(),
                n_feet=self.observed_foot_contact.sum(dim=-1).clone(),
                strict_s=r.longest_stable.clone(), relaxed_s=r.relaxed_longest.clone(),
                body=self.body_ground_seen.clone(), net=self.rally.robot_net_fault.clone(),
                low_root=low_root.clone(), applied_torque=d.applied_torque.clone(),
            )
            return terminated, timed_out

        def _reset_idx(self, ids):
            super()._reset_idx(ids)
            if not getattr(self, '_fsm_ready', False) or ids.numel() == 0 or not hasattr(self, 'native_lane'):
                return
            nat = ids[self.native_lane[ids]]
            if nat.numel():
                root_local = self.robot.data.root_link_pos_w[nat] - self.scene.env_origins[nat]
                self.phase_mode[nat] = PHASE_JUMP_SPIKE
                self.handoff_step[nat] = 0
                self.move_arrived[nat] = True
                self.move_timed_out[nat] = False
                self.move_fall[nat] = False
                self.move_duration_s[nat] = 0.0
                self.handoff_pos_err_m[nat] = 0.0
                self.handoff_yaw_err_deg[nat] = 0.0
                self.handoff_vel_mps[nat] = 0.0
                self.handoff_root_xy[nat] = root_local[:, :2]
                self.handoff_root_z[nat] = root_local[:, 2]

    init_cases = (val256_cases * ((lanes + 255) // 256))[:lanes]
    env = MixedStartEnv(
        cfg, cases=init_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        takeoff_plans=[PLAN_NAT] * lanes, skip_move_phase=False,
        jump_episode_length_s=8.0, goal_anchor_on_handoff=False, reset_history_on_handoff=False,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'], relaxed_survival_diagnostic=True,
    )
    env.native_lane = torch.ones(lanes, dtype=torch.bool, device=device)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[Step27B move-handoff PURE-REC 2kHz] usd={active_usd} | mass={phys_mass_kg:.4f} kg | lanes={lanes} | Forbidden={len(forb)}", flush=True)
    assert abs(phys_mass_kg - 21.47) < 0.05

    act_state = configure_env_actuators(env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
                                        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50)
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)

    loco_cfg = BasicLocomotionConfig(
        kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52, kp_y=2.40, kd_y=0.25, vy_max=0.46,
        kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85, deadband_pos_m=0.015, deadband_yaw_rad=0.020,
        ramp_delay_s=0.04, ramp_duration_s=0.18, walk_actor_gain=1.0, thigh_offset_rad=0.0,
        front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0, arm_prepose_mode='neutral',
        tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.12, settle_ticks=12, settle_leg_blend_alpha=0.0,
        move_timeout_s=7.5, use_crouch_run_in=False, run_in_stage_tol_pos_m=0.038,
        run_in_stage_tol_yaw_rad=0.060, run_in_stage_tol_vel_mps=0.12, run_in_stage_ticks=6,
    )
    loco = BasicLocomotionPolicy(lanes, device, cfg=loco_cfg, locomotion_checkpoint=args.locomotion_ckpt,
                                 run_in_bridge_checkpoint=args.run_in_bridge_ckpt,
                                 manifest_path=exec_root / 'configs/g07_go2_walk_transfer.json', execution_root=exec_root)
    env._on_reset_callback = loco.reset

    # === 3. 4-regime actors: ONLY *.actor.recovery trainable ===
    rec_mode = resolve_contract(ck_base)[0]['recovery_gate']

    def load_pure_rec(key_name, lr_r):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck_base.get(key_name, ck_base['actor']), strict=True)
        a.configure_approach_gate(0.25)
        for prm in a.parameters():
            prm.requires_grad_(False)
        rp = list(a.actor.recovery.parameters())
        for prm in rp:
            prm.requires_grad_(True)
        return dict(actor=a, rec=a.actor.recovery, rp=rp, rec_scale=float(a.actor.recovery_scale),
                    has_rel_ref=(getattr(a, 'release_arm_reference', None) is not None),
                    opt_r=torch.optim.Adam(rp, lr=lr_r, eps=1e-5), lr_r0=lr_r, critic=RecCritic().to(device))

    regs = {
        'nom': load_pure_rec('actor', args.lr_rec * 1.00),
        'lf': load_pure_rec('actor_lf_specialist', args.lr_rec * 1.15),
        'hz': load_pure_rec('actor_highz_specialist', args.lr_rec * 1.00),
        'ext': load_pure_rec('actor_ext_highz_specialist', args.lr_rec * 1.10),
    }
    for r in regs.values():
        r['opt_c'] = torch.optim.AdamW(r['critic'].parameters(), lr=1.2e-3, weight_decay=1e-4)
    actor_nom, actor_lf, actor_hz, actor_ext = (regs[k]['actor'] for k in ('nom', 'lf', 'hz', 'ext'))
    norm_mod = actor_nom.actor.normalizer
    for _r in regs.values():
        assert all(prm.requires_grad for prm in _r['rp'])
    frozen_ref = {k: {n: v.detach().clone() for n, v in regs[k]['actor'].state_dict().items() if '.recovery.' not in n}
                  for k in regs}

    eval_actor = CausalHighZGatedDualActor(
        actor_nom, actor_hz, env,
        dz_gate_lo=float(mc_cfg.get('dz_gate_lo', 0.028)), dz_gate_span=float(mc_cfg.get('dz_gate_span', 0.012)),
        actor_ext_hz=actor_ext, dz_ext_lo=float(mc_cfg.get('dz_ext_lo', 0.050)), dz_ext_span=float(mc_cfg.get('dz_ext_span', 0.010)),
        actor_lf=actor_lf, dy_lf_lo=float(mc_cfg.get('dy_lf_lo', 0.085)), dy_lf_span=float(mc_cfg.get('dy_lf_span', 0.030)),
        fast_lf_hi=float(mc_cfg.get('fast_lf_hi', 2.715)), fast_lf_span=float(mc_cfg.get('fast_lf_span', 0.035)),
    )
    ctrl = TwoStageMoveAndJumpSpikeController(locomotion_policy=loco, frozen_actor=eval_actor,
                                              frozen_guard=None,  # NOTE: FrozenJumpSpikeGuard would set requires_grad=False on recovery
                                              recovery_gate_mode=rec_mode, shadow_warmup_walk=True)

    def configure_lanes(cases, native_mask_np, noise_dict):
        env.cases = list(cases)
        env.native_lane.copy_(torch.as_tensor(native_mask_np, dtype=torch.bool, device=device))
        env.update_takeoff_plans([PLAN_NAT if bool(m) else PLAN_MOVE for m in native_mask_np])
        env.reset_noise = noise_dict

    def reset_clean():
        with torch.inference_mode():
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            ctrl.reset()
            obs0, _ = wrapper.reset()
            bms_guard.reset()
            return obs0['policy'].clone()

    def control_step(p_obs, explore_fn=None):
        """One 100 Hz control tick replicating step18b/step27a DirectedJumpMoveController exactly.
        explore_fn(jobs, rg, jc, lrt, mu) -> residual (optional exploration on recovery lanes)."""
        default_q = env._sm_residual_default
        limits = env._sm_residual_limits
        in_move = env.phase_mode == PHASE_MOVE
        move_action = torch.zeros((lanes, 18), device=device, dtype=p_obs.dtype)
        if bool(in_move.any()):
            ctrl._update_shadow_walk_observer(env, p_obs, in_move)
            root_local = env.robot.data.root_link_pos_w - env.scene.env_origins
            prev_arm_cmd = torch.where(loco.arm_cmd_init[:, None], loco.last_arm_cmd,
                                       default_q[12:][None, :].expand(lanes, -1)).clone()
            move_action, info = loco.act(public_obs=p_obs, root_xy=root_local[:, :2],
                                         root_yaw=yaw_from_quat_wxyz(env.robot.data.root_link_quat_w),
                                         target_xy=env._plan_move_target_xy, target_yaw=env._plan_move_target_yaw,
                                         default_joint_pos=default_q, joint_limits=limits, active_mask=in_move)
            in_br = in_move & (loco.subphase == 1)
            if bool(in_br.any()):
                b_idx_used = (loco.bridge_idx - 1).clamp(0, 200)
                idx_cmd = ((b_idx_used // 2) * 2 + 2).clamp(max=200)
                des_arm = loco.bridge_ref_arm_q[idx_cmd]
                mstep = loco.cfg.arm_rate_limit_rad_s * loco.dt_s
                b_arm = (prev_arm_cmd + (des_arm - prev_arm_cmd).clamp(-mstep, mstep)).clamp(limits[12:, 0], limits[12:, 1])
                loco.last_arm_cmd = torch.where(in_br[:, None], b_arm, loco.last_arm_cmd)
                b_n = (2.0 * (b_arm - limits[12:, 0]) / (limits[12:, 1] - limits[12:, 0]) - 1.0).clamp(-1.0, 1.0)
                move_action = move_action.clone()
                move_action[:, 12:] = torch.where(in_br[:, None], b_n, move_action[:, 12:])
            walk_tick = env._sm_residual_controller.reference_controller.teacher.walk.tick
            ho = in_move & ((info['settled_ready'] & ((walk_tick % 2) == 0)) | info['timed_out'])
            if bool(ho.any()):
                hid = torch.where(ho)[0]
                env.trigger_handoff(hid, arrived=info['settled_ready'][hid],
                                    timed_out=info['timed_out'][hid] & ~info['settled_ready'][hid],
                                    pos_err_m=info['pos_err_m'][hid], yaw_err_rad=info['yaw_err_rad'][hid],
                                    horiz_speed_mps=info['horiz_speed_mps'][hid])
                env._sm_residual_controller.reference_controller.teacher.walk.last_raw[hid] = ctrl._shadow_walk_raw[hid]

        in_jump = env.phase_mode == PHASE_JUMP_SPIKE
        jc = env.current_jump_clock_s()
        jobs = make_clock_aligned_jump_obs(p_obs, jc, env.phase_mode, goal_time_s=env.goal_time_s)
        pre = in_jump & (~env.launch_done) & (~env.observed_airborne)
        if bool(pre.any()):
            jobs[pre, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device, dtype=jobs.dtype)
        rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
        rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
        clock_offset = torch.where(in_jump, env.handoff_step.float() * env.step_dt - env._plan_t_handoff_init,
                                   torch.zeros_like(env._plan_t_handoff_init))
        lrt = env.rally.release_time - clock_offset
        mu = eval_actor._gated_distribution(jobs, rg, release_time=lrt).loc
        residual = explore_fn(jobs, rg, jc, lrt, mu, in_jump) if explore_fn is not None else mu
        residual = torch.where(in_jump[:, None], residual.clamp(-1.0, 1.0), torch.zeros_like(residual))
        rc = env._sm_residual_controller.reference_controller
        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
            rc, jc, active_mask=in_jump,
            dz_thr_m=float(mc_cfg.get('dz_thr', 0.024)), dz_span_m=float(mc_cfg.get('dz_span', 0.085)),
            base_calf_nm=float(mc_cfg.get('base_calf_nm', 23.5)), max_calf_nm=float(mc_cfg.get('calf_nm', 40.5)),
            base_kp=25.0, max_kp=float(mc_cfg.get('push_kp', 31.8)), base_kd=0.50, min_kd=float(mc_cfg.get('push_kd', 0.44)),
            push_lo=float(mc_cfg.get('push_local_lo', 1.04)), push_hi=float(mc_cfg.get('push_local_hi', 1.21)),
        )
        kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, mc_cfg, active_mask=in_jump, rc=rc)
        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
        jump_action = env._sm_residual_controller.apply_residual({'policy': jobs}, residual, default_q, limits).detach()
        act = torch.where(in_jump[:, None], jump_action, move_action)
        return act, jobs, rg, jc, lrt, in_jump

    def flush_ep0(first_rec, cursor_rec):
        with torch.inference_mode():
            rem = torch.tensor([i for i in range(lanes) if i not in first_rec], dtype=torch.long, device=device)
            if rem.numel() > 0:
                env._inside_step = True
                try:
                    env.reset_time_outs[rem] = True
                    env._reset_idx(rem)
                finally:
                    env._inside_step = False
            else:
                env._flush_contact_log()
        for rec in env.rally_records[cursor_rec:]:
            ln = int(rec['env_id'])
            if rec.get('episode_index', 0) == 0 and ln not in first_rec:
                first_rec[ln] = rec
        assert len(first_rec) == lanes
        return [first_rec[i] for i in range(lanes)]

    def save_ckpt(path, stage_meta):
        ck_o = copy.deepcopy(ck_base)
        ck_o['actor'] = {k: v.detach().cpu().clone() for k, v in actor_nom.state_dict().items()}
        ck_o['actor_lf_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_lf.state_dict().items()}
        ck_o['actor_highz_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_hz.state_dict().items()}
        ck_o['actor_ext_highz_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_ext.state_dict().items()}
        mc_save = copy.deepcopy(mc_cfg)
        mc_save['stage_meta'] = stage_meta
        mc_save['move_handoff'] = dict(bridge=str(args.run_in_bridge_ckpt), anchor_x=args.bridge_anchor_x,
                                       locomotion=str(args.locomotion_ckpt), arm_slew='command_based')
        ck_o['metadata'].pop('directed_oblique_jump', None)
        ck_o['metadata']['robot_usd_path'] = active_usd
        ck_o['metadata']['robot_mass_kg'] = round(phys_mass_kg, 4)
        ck_o['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        ck_o['metadata']['causal_highz_dual'] = mc_save
        ck_o['metadata']['t2_30nm_complete5'] = mc_save
        ck_o['metadata']['bridge_45nm_coadapt'] = mc_save
        torch.save(ck_o, path)

    def assert_frozen():
        for k in regs:
            sd = regs[k]['actor'].state_dict()
            for n, v0 in frozen_ref[k].items():
                assert torch.equal(sd[n], v0), f'Frozen tensor changed: {k}.{n}'

    # === 4. Eval: val256 native (first half) + val256 move zero-noise (second half) ===
    def eval_mixed(tag):
        t_ev = time.perf_counter()
        for r in regs.values():
            r['actor'].eval()
        if lanes >= 512:
            cases_e = (val256_cases + val256_cases)[:lanes]
            nat_e = np.array([i < 256 for i in range(lanes)])
            idx_n, idx_m = list(range(0, 256)), list(range(256, 512))
        else:
            half = lanes // 2
            cases_e = val256_cases[:half] + val256_cases[:half]
            nat_e = np.array([i < half for i in range(lanes)])
            idx_n, idx_m = list(range(0, half)), list(range(half, lanes))
        configure_lanes(cases_e, nat_e, zero_panel_reset_noise(lanes, args.seed))
        p_obs = reset_clean()
        cursor = len(env.rally_records)
        first = {}
        with torch.inference_mode():
            for tick in range(args.max_ticks):
                act, *_ = control_step(p_obs)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                bms_guard.update(env.step_snap['applied_torque'], active_mask=(env.phase_mode == PHASE_JUMP_SPIKE))
                for raw in env.rally_records[cursor:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first:
                        first[ln] = raw
                cursor = len(env.rally_records)
                if len(first) == lanes:
                    break
        ordered = flush_ep0(first, cursor)
        sr = [score_terminal_episode(ordered[i], scoring_rel) for i in range(lanes)]
        ss = [score_terminal_episode(ordered[i], scoring_str) for i in range(lanes)]

        def agg(ids):
            return dict(
                rel=sum(1 for i in ids if sr[i]['complete5']), str=sum(1 for i in ids if ss[i]['complete5']),
                qstr=sum(1 for i in ids if sr[i]['qualified_airborne_string_contact']),
                rec=sum(1 for i in ids if sr[i]['recovery_success']), srec=sum(1 for i in ids if ss[i]['recovery_success']),
                bg=sum(1 for i in ids if ordered[i]['jump'].get('body_landing')),
                rnet=sum(1 for i in ids if ordered[i].get('robot_net_fault')),
            )
        an, am = agg(idx_n), agg(idx_m)
        score = (am['rec'] + am['srec'] - 2.5 * am['bg']) + 0.8 * (an['rec'] + an['srec'] - 2.5 * an['bg']) - 5.0 * (an['rnet'] + am['rnet'])
        res = dict(tag=tag, dt_s=round(time.perf_counter() - t_ev, 1), native=an, move=am, score=round(score, 2),
                   bms=bms_guard.summary_dict())
        print(f"\n[Step27B EVAL {tag}] ({res['dt_s']}s) NATIVE: {an} | MOVE: {am} | score={res['score']} | "
              f"BMS={res['bms']['bms_69soc_safe_count']}/{lanes}({res['bms']['peak_sum12_tau_nm']}Nm,{res['bms']['max_cont_gt230nm_ms']}ms)", flush=True)
        return res

    K_blk = 10
    iter_logs, val_history = [], []
    if args.skip_init_eval:
        best_val, best_score = None, -1e9
    else:
        best_val = eval_mixed('init00')
        best_score = best_val['score']
        val_history.append(best_val)
    save_ckpt(args.output / 'step27b_best.pt', dict(stage='init00', val=best_val))

    n_srv = lanes // 4
    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_it = time.perf_counter()
        sb = 9500000 + 41117 * it
        s_nom = draw_nom((SLICE_MAP['nom'][1] - SLICE_MAP['nom'][0]) // 4, sb + 100000)
        s_lf = draw_lf((SLICE_MAP['lf'][1] - SLICE_MAP['lf'][0]) // 4, sb + 200000)
        s_hz = draw_hz((SLICE_MAP['hz'][1] - SLICE_MAP['hz'][0]) // 4, sb + 300000)
        s_ext = draw_ext((SLICE_MAP['ext'][1] - SLICE_MAP['ext'][0]) // 4, sb + 400000)
        serves = s_nom + s_lf + s_hz + s_ext
        assert len(serves) == n_srv
        cases_t = [c for c in serves for _ in range(4)]
        # Even serve groups native, odd serve groups move (balanced within every regime slice)
        native_srv = np.array([(g % 2) == 0 for g in range(n_srv)])
        native_t = np.repeat(native_srv, 4)
        # Start pose: shared per serve group; 1/3 of move groups zero-noise (official-like), rest randomized small range
        nz = make_small_range_reset_noise(n_srv, seed=args.seed + 7001 * (it + 1),
                                          dx_range=(-0.30, 0.20), dy_range=(-0.30, 0.30), dyaw_deg_range=(-20.0, 20.0),
                                          center_xy=np.zeros((n_srv, 2), dtype=np.float32))
        rr = np.random.default_rng(args.seed + 13 * (it + 1))
        zero_grp = native_srv | (rr.random(n_srv) < 0.34)
        noise_t = {}
        for k, v in nz.items():
            v = np.array(v, copy=True)
            v[zero_grp] = 0.0
            noise_t[k] = np.repeat(v, 4, axis=0)
        configure_lanes(cases_t, native_t, noise_t)

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for r in regs.values():
            r['opt_r'].param_groups[0]['lr'] = r['lr_r0'] * lr_mult
        sig_vec = torch.tensor([0.088] * 12 + [0.042] * 6, device=device) * (1.0 - 0.50 * frac)

        p_obs = reset_clean()
        cursor = len(env.rally_records)
        first = {}
        ep0 = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rn = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_ss = torch.zeros(lanes, device=device)
        prev_rs = torch.zeros(lanes, device=device)
        rng = torch.Generator(device=device).manual_seed(args.seed + 918273 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)
        blk = {k: [] for k in ('obs', 'meta', 'u0', 'z', 'gm', 'rew', 'mask')}
        rew_acc = torch.zeros(lanes, device=device)
        state = dict(open=False, snap=None)
        is_rec_holder = {}

        def explore_fn(jobs, rg, jc, lrt, mu, in_jump):
            is_rec = (rg.reshape(-1) > 0.5) & in_jump
            is_rec_holder['is_rec'] = is_rec
            win = is_rec & (jc >= 2.60) & (jc < 2.60 + args.rec_train_span_s)
            is_rec_holder['win'] = win
            if not bool(win.any()):
                return mu
            w_hz, w_ext, w_lf = eval_actor.compute_weights(device, lanes)
            w_reg = torch.zeros(lanes, device=device, dtype=jobs.dtype)
            a, b = SLICE_MAP['nom']; w_reg[a:b] = (1.0 - w_hz[a:b]) * (1.0 - w_lf[a:b])
            a, b = SLICE_MAP['lf']; w_reg[a:b] = (1.0 - w_hz[a:b]) * w_lf[a:b]
            a, b = SLICE_MAP['hz']; w_reg[a:b] = w_hz[a:b] * (1.0 - w_ext[a:b])
            a, b = SLICE_MAP['ext']; w_reg[a:b] = w_hz[a:b] * w_ext[a:b]
            rel_ok = torch.isfinite(lrt)
            dt_rel = torch.where(rel_ok, (jobs[:, 775] - lrt).clamp(0.0, 2.5), torch.zeros_like(lrt))
            arm_ready = rel_ok & ((jobs[:, 775] - lrt) >= 0.04)
            rec_ok = win & (w_reg > 0.15)
            g_active = torch.zeros((lanes, 18), dtype=torch.bool, device=device)
            g_active[:, :12] = rec_ok[:, None]
            norm_x = norm_mod(jobs)
            u_rec0 = torch.empty((lanes, 18), device=device, dtype=jobs.dtype)
            rec_sc = torch.empty((lanes, 18), device=device, dtype=jobs.dtype)
            for rn, (s0, s1) in SLICE_MAP.items():
                if regs[rn]['has_rel_ref']:
                    g_active[s0:s1, 12:] = (rec_ok[s0:s1] & arm_ready[s0:s1])[:, None]
                else:
                    g_active[s0:s1, 12:] = rec_ok[s0:s1, None]
                u_rec0[s0:s1] = regs[rn]['rec'](norm_x[s0:s1])
                rec_sc[s0:s1] = regs[rn]['rec_scale']
            if state['new_block']:
                z1 = torch.randn((n_srv, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                z2 = torch.randn((n_srv, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                cur_eps.zero_()
                cur_eps[1::4] = z1 * sig_vec[None, :]
                cur_eps[2::4] = -z1 * sig_vec[None, :]
                cur_eps[3::4] = z2 * sig_vec[None, :]
                alive_now = ep0 & (~prev_bg) & (~prev_rn) & g_active.any(dim=-1)
                t_frac = ((jc - 2.60) / args.rec_train_span_s).clamp(0.0, 1.0)
                state['snap'] = dict(obs=jobs.clone(),
                                     meta=torch.stack([t_frac, dt_rel, env.native_lane.float()], dim=-1),
                                     u0=u_rec0.clone(), z=(u_rec0 + cur_eps).clone(), gm=g_active.clone(),
                                     mask=alive_now.clone())
                state['open'] = True
            alive_step = ep0 & (~prev_bg) & (~prev_rn)
            eps_applied = cur_eps * g_active.float() * w_reg[:, None] * rec_sc * alive_step[:, None].float()
            return mu + eps_applied

        def close_block():
            if state['open'] and state['snap'] is not None:
                s = state['snap']
                for k in ('obs', 'meta', 'u0', 'z', 'gm', 'mask'):
                    blk[k].append(s[k].cpu())
                blk['rew'].append(rew_acc.cpu())
                rew_acc.zero_()
                state['open'] = False

        for r in regs.values():
            r['actor'].eval()
        with torch.inference_mode():
            for tick in range(args.max_ticks):
                if stop_request['signal']:
                    break
                state['new_block'] = (tick % K_blk == 0)
                if state['new_block']:
                    close_block()
                act, jobs, rg, jc, lrt, in_jump = control_step(p_obs, explore_fn)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                sn = env.step_snap
                bms_guard.update(sn['applied_torque'], active_mask=in_jump & ep0)
                alive_step = ep0 & (~prev_bg) & (~prev_rn)
                cur_bg = (sn['body'] | sn['low_root']) & ep0 & in_jump
                cur_rn = sn['net'] & ep0
                new_bg = cur_bg & (~prev_bg); new_rn = cur_rn & (~prev_rn)
                prev_bg |= cur_bg; prev_rn |= cur_rn
                if state['open']:
                    rec_m = alive_step & is_rec_holder.get('win', torch.zeros_like(ep0))
                    roll, pitch, root_z = sn['roll'], sn['pitch'], sn['root_z']
                    tilt = torch.maximum(roll.abs(), pitch.abs())
                    lin_xy = sn['lin_v'][:, :2].norm(dim=-1)
                    d_ss = (sn['strict_s'] - prev_ss).clamp_min(0.0)
                    d_rs = (sn['relaxed_s'] - prev_rs).clamp_min(0.0)
                    prev_ss = torch.maximum(prev_ss, sn['strict_s']); prev_rs = torch.maximum(prev_rs, sn['relaxed_s'])
                    gnd_f = (sn['n_feet'] > 0).float()
                    r_rec = (
                        0.08 * torch.exp(-(tilt / math.radians(16.0)).square())
                        + 0.14 * torch.exp(-(tilt / math.radians(8.5)).square())
                        - 0.35 * (roll.abs() - math.radians(14.0)).relu() / math.radians(15.0)
                        - 0.30 * gnd_f * (pitch - math.radians(22.0)).relu() / math.radians(15.0)
                        + 0.10 * ((root_z - 0.135) / 0.130).clamp(0.0, 1.0)
                        - 0.55 * ((0.148 - root_z).relu() / 0.020).clamp(max=2.0)
                        + 0.06 * (sn['n_feet'].float() / 4.0)
                        + 0.06 * torch.exp(-(lin_xy / 0.24).square())
                        + 0.06 * torch.exp(-(sn['ang_v'] / 0.65).square())
                        + 0.10 * torch.exp(-(sn['jvel_all'] / 0.65).square())
                        + 0.10 * (sn['jvel_leg'] <= 0.95).float()
                        - 0.22 * (sn['jvel_leg'] - 0.85).relu().clamp(max=3.0)
                        + 8.0 * (d_ss / 0.80) + 4.5 * (d_rs / 0.40)
                    )
                    rew_acc += torch.where(rec_m, r_rec, torch.zeros_like(r_rec)) - 42.0 * new_bg.float() - 45.0 * new_rn.float()
                for raw in env.rally_records[cursor:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first:
                        first[ln] = raw; ep0[ln] = False
                cursor = len(env.rally_records)
                if len(first) == lanes:
                    break
            close_block()

        ordered = flush_ep0(first, cursor)
        term = torch.zeros(lanes, device=device)
        sc_r, sc_s = [], []
        for ln in range(lanes):
            raw = ordered[ln]
            sr = score_terminal_episode(raw, scoring_rel); ss = score_terminal_episode(raw, scoring_str)
            sc_r.append(sr); sc_s.append(ss)
            term[ln] = (24.0 * float(sr['recovery_success']) + 22.0 * float(ss['recovery_success'])
                        - 25.0 * float(bool(raw['jump'].get('body_landing'))) - 40.0 * float(bool(raw.get('robot_net_fault'))))

        B = len(blk['obs'])
        T = {k: torch.stack(v, 0).to(device) for k, v in blk.items()}
        kls = {}
        for rn, (s0, s1) in SLICE_MAP.items():
            n_l = s1 - s0; n_g = n_l // 4; r = regs[rn]
            t_obs = T['obs'][:, s0:s1]; t_meta = torch.nan_to_num(T['meta'][:, s0:s1], nan=0.0, posinf=2.5, neginf=0.0)
            t_u0 = T['u0'][:, s0:s1]; t_z = T['z'][:, s0:s1]; t_gm = T['gm'][:, s0:s1]
            t_rew = torch.nan_to_num(T['rew'][:, s0:s1].clone(), nan=0.0, posinf=0.0, neginf=0.0)
            t_mask = T['mask'][:, s0:s1]
            tr = term[s0:s1]
            last_idx = torch.zeros(n_l, dtype=torch.long, device=device)
            has_any = t_mask.any(dim=0)
            for t in range(B):
                last_idx = torch.where(t_mask[t], torch.full_like(last_idx, t), last_idx)
            t_rew[last_idx, torch.arange(n_l, device=device)] += torch.where(has_any, tr, torch.zeros_like(tr))
            gamma, lam = 0.99, 0.95
            rets = torch.zeros((B, n_l), device=device); run = torch.zeros(n_l, device=device)
            for t in range(B - 1, -1, -1):
                run = torch.where(t_mask[t], t_rew[t] + gamma * run, run); rets[t] = run
            g_base = rets.view(B, n_g, 4).mean(dim=2, keepdim=True).expand(B, n_g, 4).reshape(B, n_l)
            res_tgt = rets - g_base
            with torch.no_grad():
                t_norm = norm_mod(t_obs.reshape(-1, 794)).view(B, n_l, 794)
                vals = r['critic'](t_norm.reshape(-1, 794), t_meta.reshape(-1, 3)).view(B, n_l) * t_mask.float()
            adv = torch.zeros((B, n_l), device=device); gae = torch.zeros(n_l, device=device)
            for t in range(B - 1, -1, -1):
                v_next = vals[t + 1] if t + 1 < B else torch.zeros(n_l, device=device)
                r_c = t_rew[t] - t_rew[t].view(n_g, 4).mean(dim=1, keepdim=True).expand(n_g, 4).reshape(n_l)
                delta = r_c + gamma * v_next * (t_mask[t + 1].float() if t + 1 < B else 0.0) - vals[t]
                gae = torch.where(t_mask[t], delta + gamma * lam * gae, torch.zeros_like(gae)); adv[t] = gae
            c_idx = t_mask.reshape(-1)
            if int(c_idx.sum()) >= 64:
                cn, cm, ct = t_norm.reshape(-1, 794)[c_idx], t_meta.reshape(-1, 3)[c_idx], res_tgt.reshape(-1)[c_idx]
                for _ in range(4):
                    pc = torch.randperm(len(cn), device=device)
                    for si in range(0, len(cn), 512):
                        mb = pc[si:si + 512]
                        r['opt_c'].zero_grad(set_to_none=True)
                        F.smooth_l1_loss(r['critic'](cn[mb], cm[mb]), ct[mb]).backward()
                        torch.nn.utils.clip_grad_norm_(r['critic'].parameters(), 2.0)
                        r['opt_c'].step()
            exp_mask = t_mask.clone(); exp_mask[:, 0::4] = False
            f_idx = exp_mask.reshape(-1); n_f = int(f_idx.sum())
            if n_f < 64:
                kls[rn] = 0.0
                continue
            f_norm = t_norm.reshape(-1, 794)[f_idx]; f_u0 = t_u0.reshape(-1, 18)[f_idx]; f_z = t_z.reshape(-1, 18)[f_idx]
            f_gm = t_gm.reshape(-1, 18)[f_idx].float()
            f_sig = sig_vec[None, :].expand(n_f, 18)
            f_adv = torch.nan_to_num(adv.reshape(-1)[f_idx], nan=0.0)
            f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)
            with torch.no_grad():
                logp_old = -0.5 * (((f_z - f_u0) / f_sig).square() * f_gm).sum(-1)
                tot_dims = float(f_gm.sum().clamp_min(1.0).item())
            r['actor'].train()
            rec_m = r['rec']
            sd0 = [prm.detach().clone() for prm in r['rp']]

            def kl_r():
                with torch.no_grad():
                    u_c = rec_m(f_norm)
                    return float((((u_c - f_u0) / f_sig).square() * f_gm).sum().item()) / (2.0 * tot_dims)

            k0 = kl_r()
            assert k0 < 1e-4, f'Nonzero initial KL on {rn}: {k0:.6f}'
            stop = False
            for _ep in range(6):
                perm = torch.randperm(n_f, device=device)
                for mbi, si in enumerate(range(0, n_f, 512)):
                    mb = perm[si:si + 512]
                    r['opt_r'].zero_grad(set_to_none=True)
                    u_new = rec_m(f_norm[mb])
                    logp_new = -0.5 * (((f_z[mb] - u_new) / f_sig[mb]).square() * f_gm[mb]).sum(-1)
                    ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                    loss = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()
                    loss = loss + 0.02 * ((u_new.abs() - 1.10).relu().square() * f_gm[mb]).mean()
                    if not torch.isfinite(loss):
                        stop = True; break
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(r['rp'], 0.5)
                    r['opt_r'].step()
                    if ((mbi + 1) % 2 == 0) and kl_r() >= args.kl_target:
                        stop = True; break
                if stop or kl_r() >= args.kl_target:
                    break
            ckl = kl_r()
            if not math.isfinite(ckl):
                with torch.no_grad():
                    for prm, p0 in zip(r['rp'], sd0):
                        prm.copy_(p0)
                ckl = 0.0
            h = 0
            while ckl > args.kl_hard and h < 10:
                with torch.no_grad():
                    for prm, p0 in zip(r['rp'], sd0):
                        prm.lerp_(p0, 0.5)
                h += 1; ckl = kl_r()
            kls[rn] = round(ckl, 4)
            r['actor'].eval()
        assert_frozen()
        for _r in regs.values():
            assert all(prm.requires_grad for prm in _r['rp'])

        def ds(native: bool):
            ids = [i for i in range(0, lanes, 4) if bool(native_t[i]) == native]
            rc = sum(1 for i in ids if sc_r[i]['recovery_success'])
            sc = sum(1 for i in ids if sc_s[i]['recovery_success'])
            bg = sum(1 for i in ids if ordered[i]['jump'].get('body_landing'))
            q = sum(1 for i in ids if sc_r[i]['qualified_airborne_string_contact'])
            arr = sum(1 for i in ids if (ordered[i].get('move_stage') or {}).get('move_arrived', True))
            return f'{rc}/{len(ids)}(srec={sc},bg={bg},q={q},arr={arr})'

        row = dict(iter=it, dt_s=round(time.perf_counter() - t_it, 1), blocks=B, kl=kls,
                   det_native=ds(True), det_move=ds(False))
        iter_logs.append(row)
        print(f"[Step27B it={it:02d}/{args.iterations-1}] ({row['dt_s']}s, blocks={B}) kl={kls} | "
              f"DET native={row['det_native']} move={row['det_move']}", flush=True)
        save_ckpt(args.output / f'iter_{it:02d}.pt', row)

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_mixed(f'iter{it:02d}')
            val_history.append(vres)
            if vres['score'] > best_score:
                best_score, best_val = vres['score'], vres
                save_ckpt(args.output / 'step27b_best.pt', dict(stage=f'iter{it:02d}', val=vres))
                print(f"  >>> NEW BEST Step27B @ iter {it:02d}: score={vres['score']}", flush=True)
        write_json(args.output / 'progress_summary.json', dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4), best=best_val,
            val_history=val_history, iter_logs=iter_logs))

    print(f"\n=== [STEP 27B DONE] best={best_val} ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
