#!/usr/bin/env python3
"""Step 31Q: Oblique Running-Jump (斜跳) + Early Quiet-Stance 4-Regime 512-Lane Exact 16 kHz PPO.

Co-adapts ALL 4 specialists (`nom`, `lf`, `hz`, `ext`) on top of `step31p_best_combined.pt`
(4-regime Step 31O approach + 4-regime Step 31P recovery) with:
  1. Stage 0 live 16 kHz `loco_v4_sprint` snapshots using causal `early_quiet` (r=10mm, v=0.05m/s)
     + `micro_hold_r=45mm` (skips awkward half-step trotting inside 4.5cm, handing straight to
     RunningJumpBridge v5 + Oblique Leap!) + `settle_ticks=999999` + `deadband=2mm`.
  2. In-the-loop Causal Shortfall-Driven Oblique Running-Jump (`apply_causal_shortfall_oblique_jump`,
     gain=0.90, deadzone=35mm, capped 0.90) during BOTH training rollouts AND full val256 eval!
  3. Regime-specific rewards:
       * `nom / lf / hz`: net-protective bullseye (center 3.38m, penalty only >3.72m, -38 bnet)
       * `ext (z>=1.855)`: sharp lob-killer bullseye (center 3.22m, penalty >3.55m, -85 >3.86m)
  4. Full 512-rollout `val256_strict` eval every 2 iters:
       * Lanes   0..255: ALL 256 serves in Zone A [0.005, 0.12) m
       * Lanes 256..511: ALL 256 serves in Zone B [0.12, 0.36) m (128) + Zone C1 [0.36, 0.54] m (128)
     with zero-loss per-regime peak stitching into `step31q_stitched_4regime.pt`!
  5. STRICT ZERO LEAKAGE onto held-out FIXED128/HighClear128; 100% BMS 69% SoC compliance.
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

REAL_ROOT = Path('/home/autodrive/LZQW/REAL_SHUTTLE')
HERE = Path('/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5')
EXP1_DIR = Path('/home/autodrive/LZQW/EXP.1')
REC_ROOT = Path('/home/autodrive/supermimic_e1_v2_recovery_scale')
MOVE_ROOT = Path('/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike')
APP_SCRIPTS = Path('/home/autodrive/supermimic_e1_v2_approach_scale/scripts')
for _p in (str(REAL_ROOT / 'exp1_correct_v2'), str(REAL_ROOT / 'gait_pareto'), str(REAL_ROOT), str(APP_SCRIPTS), str(REC_ROOT / 'scripts'), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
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
    p.add_argument('--base-ckpt', type=Path, default=REAL_ROOT / 'champions/step32b_real_shuttle_L41_champion.pt')
    p.add_argument('--aero-length-m', type=float, default=4.1)
    p.add_argument('--rc-event-residual-s', type=float, default=0.024)
    p.add_argument('--bridge-ckpt', type=Path, default=HERE / 'final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt')
    p.add_argument('--loco-ckpt', type=Path, default=HERE / 'final_2147kg_calibrated_champion/loco_v4_sprint_champion.pt')
    p.add_argument('--action-corrector-ckpt', type=Path, default=REAL_ROOT / 'champions/step33_pareto_breakthrough/checkpoints/unitree_action_corrector_v2_best.pt')
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--output', type=Path, default=REAL_ROOT / 'exp1_correct_v2/step32c_real_hw_caps_16khz')
    p.add_argument('--dt-clear', type=float, default=1.05)
    p.add_argument('--anchor-dx', type=float, default=0.144)
    p.add_argument('--anchor-dy', type=float, default=0.00)
    p.add_argument('--t-ho', type=float, default=0.788)
    p.add_argument('--slice-rem-s', type=float, default=0.788)
    p.add_argument('--za-max-r', type=float, default=0.06)
    p.add_argument('--zb-max-r', type=float, default=0.42)
    p.add_argument('--zc1-max-r', type=float, default=0.62)
    p.add_argument('--early-quiet-r', type=float, default=0.005)
    p.add_argument('--early-quiet-v', type=float, default=0.06)
    p.add_argument('--early-unlock-r', type=float, default=0.014)
    p.add_argument('--micro-hold-r', type=float, default=0.0)
    p.add_argument('--oblique-gain', type=float, default=0.90)
    p.add_argument('--oblique-deadzone-m', type=float, default=0.035)
    p.add_argument('--oblique-neg-y-scale', type=float, default=0.25)
    p.add_argument('--oblique-vel-lead-y', type=float, default=0.34)
    p.add_argument('--kp-xy', type=float, default=4.20)
    p.add_argument('--kd-xy', type=float, default=0.50)
    p.add_argument('--ki-xy', type=float, default=1.00)
    p.add_argument('--i-radius-m', type=float, default=0.10)
    p.add_argument('--deadband-pos-m', type=float, default=0.005)
    p.add_argument('--loco-sag-x', type=float, default=0.000)
    p.add_argument('--near-sag-x', type=float, default=-0.003)
    p.add_argument('--near-gain-radius-m', type=float, default=0.065)
    p.add_argument('--contact-normal-pitch-rad', type=float, default=-0.045)
    p.add_argument('--pre-plant-ticks', type=int, default=14)
    p.add_argument('--pre-plant-r', type=float, default=0.055)
    p.add_argument('--bridge-calf-nm', type=float, default=32.0)
    p.add_argument('--clamp-pos-err-m', type=float, default=0.35)
    p.add_argument('--physics-dt', type=float, default=6.25e-5)
    p.add_argument('--lanes', type=int, default=512)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--train-max-ticks', type=int, default=160)
    p.add_argument('--eval-max-ticks', type=int, default=355)
    p.add_argument('--eval-every', type=int, default=3)
    p.add_argument('--kl-target', type=float, default=0.0085)
    p.add_argument('--kl-hard', type=float, default=0.017)
    p.add_argument('--lr-app', type=float, default=6.5e-5)
    p.add_argument('--sig-arm', type=float, default=0.072)
    p.add_argument('--sig-leg', type=float, default=0.024)
    p.add_argument('--seed', type=int, default=20261801)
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
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, validate_sweep_contract, zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.physics.full_racket_v4 import string_polygon
    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1)

    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_causal_shortfall_oblique_jump,
        apply_robot_usd_override, compute_causal_height_adaptive_push,
        configure_env_actuators, resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner
    from simultaneous_jump_controller import build_zero_wait_env_class
    from freeze_full_racket_protocol_v4 import incoming_cases
    from train_grpo_physx import reserved_case_ids
    from real_shuttle_trajectories import (
        analytical_outgoing_net_z_real, convert_cases_to_real_highclear_batch,
    )

    class AppCritic(nn.Module):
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
    usd_ov = resolve_robot_usd_override('measured_calibrated')

    # === 1. Strict Zero-Leakage Forbidden Pool & FULL val256 ===
    forb = set(reserved_case_ids(exec_root))
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json',
               'resident_dagger_v9_r1to4/iid_mirror128.spec.json'):
        pf = p27 / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])
    if val_rec_p.exists():
        forb.update(c['case_id'] for c in json.loads(val_rec_p.read_text())['cases'])
    val256_raw = json.loads(args.val_spec.read_text())['cases']
    assert len(val256_raw) == 256
    forb.update(c['case_id'] for c in val256_raw)

    drag_k = 1.0 / float(args.aero_length_m)
    t_ho_nom = float(args.slice_rem_s)
    val256_hc = convert_cases_to_real_highclear_batch(val256_raw, dt_clear_s=args.dt_clear, handoff_slice_rem_s=t_ho_nom, drag_k=drag_k)

    yf = lambda c: float(c['prediction_only']['intercept_position_m'][1])
    zf = lambda c: float(c['prediction_only']['intercept_position_m'][2])
    case_wide_y = lambda c: abs(yf(c)) >= 0.085

    def draw_bucket(pred, need, seed_base, panels=('B', 'A')):
        out, salt = [], 0
        while len(out) < need:
            for pnl in panels:
                s_off = 2 if pnl == 'B' else 1
                for c in incoming_cases(1000, seed_base + 10007 * salt + s_off, pnl):
                    if c['case_id'] in forb: continue
                    if pred(c):
                        out.append(c); forb.add(c['case_id'])
                        if len(out) >= need: return out
            salt += 1
        return out

    def _to_hc(raw, sb):
        rng_t = np.random.default_rng(sb)
        rems = rng_t.uniform(t_ho_nom - 0.005, t_ho_nom + 0.005, size=len(raw))
        dts = args.dt_clear + rng_t.uniform(-0.04, 0.04, size=len(raw))
        return convert_cases_to_real_highclear_batch(raw, dt_clear_s=dts, handoff_slice_rem_s=rems, drag_k=drag_k)

    def draw_nom(need, sb):
        # Covers FULL real-shuttle height range [1.70, 1.90]m (since height_intercept keeps dz near 0 -> nom is active across ALL z!)
        n_pa = int(round(need * 0.40)); n_pb = int(round(need * 0.32)); n_hz = int(round(need * 0.18)); n_rt = need - n_pa - n_pb - n_hz
        raw = (draw_bucket(lambda c: yf(c) < 0.072, n_pa, sb + 11, panels=('A',))
               + draw_bucket(lambda c: yf(c) < 0.072, n_pb, sb + 37, panels=('B',))
               + draw_bucket(lambda c: yf(c) < 0.072 and zf(c) >= 1.835, n_hz, sb + 71, panels=('B', 'A'))
               + draw_bucket(lambda c: yf(c) <= -0.080, n_rt, sb + 23, panels=('B', 'A')))
        return _to_hc(raw, sb + 101)

    def draw_lf(need, sb):
        n_pb = int(round(need * 0.70)); n_pa = need - n_pb
        raw = (draw_bucket(lambda c: yf(c) >= 0.078, n_pb, sb + 41, panels=('B',))
               + draw_bucket(lambda c: yf(c) >= 0.078, n_pa, sb + 53, panels=('A',)))
        return _to_hc(raw, sb + 202)

    def draw_hz(need, sb):
        return _to_hc(draw_bucket(lambda c: 1.837 <= zf(c) <= 1.853, need, sb + 71, panels=('B',)), sb + 303)

    def draw_ext(need, sb):
        return _to_hc(draw_bucket(lambda c: zf(c) >= 1.848, need, sb + 89, panels=('B',)), sb + 404)

    hard_pools: dict[str, dict[str, dict]] = {'nom': {}, 'lf': {}, 'hz': {}, 'ext': {}}

    def sample_reg(rname: str, n_need: int, draw_fn, it: int, sb0: int):
        hp = hard_pools[rname]
        n_h = min(len(hp), int(round(n_need * 0.35))) if it >= 1 else 0
        rng_s = np.random.default_rng(args.seed + 131 * it + sum(ord(ch) for ch in rname))
        h_keys = list(hp.keys())
        chosen_h = [hp[h_keys[i]] for i in rng_s.choice(len(h_keys), size=n_h, replace=False)] if n_h > 0 else []
        fresh = draw_fn(n_need - n_h, sb0 + 40009 * it)
        return chosen_h + fresh, n_h

    # === 2. Contracts & 512-Env Live-Loco Snapshot Env ===
    ck_base = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    mc_cfg = copy.deepcopy(ck_base['metadata'].get('causal_highz_dual') or {})
    mc_cfg['schema'] = 'calibrated-2147kg-real-feathered-shuttle-L41-step32c-realhw-v1'
    mc_cfg['aero_length_m'] = float(args.aero_length_m)
    mc_cfg['drag_k_per_m'] = float(drag_k)
    mc_cfg['rc_event_residual_s'] = float(args.rc_event_residual_s)
    mc_cfg['oblique_gain'] = float(args.oblique_gain)
    mc_cfg['oblique_deadzone_m'] = float(args.oblique_deadzone_m)
    mc_cfg['oblique_neg_y_scale'] = float(args.oblique_neg_y_scale)
    mc_cfg['oblique_vel_lead_y'] = float(args.oblique_vel_lead_y)
    mc_cfg['early_quiet_r'] = float(args.early_quiet_r)
    mc_cfg['micro_hold_r'] = float(args.micro_hold_r)
    mc_cfg['contact_normal_pitch_rad'] = float(args.contact_normal_pitch_rad)
    mc_cfg['hip_thigh_vel'] = 30.1
    mc_cfg['calf_vel'] = 15.7
    mc_cfg['piper_real_caps'] = True

    source_path = Path(ck_base['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    lanes = int(args.lanes)
    assert lanes == 512
    # Heavy ext (144 lanes = 36 srv) + hz (112) + lf (96) + nom (160)
    SLICE_MAP = {'nom': (0, 384), 'lf': (384, 512)}
    bridge = FastCrouchBridgeRunner(args.bridge_ckpt, lanes, device)
    ax = bridge.anchor_xy[0] + float(args.anchor_dx)
    ay = bridge.anchor_xy[1] + float(args.anchor_dy)
    anchor_t = torch.tensor([[ax, ay]], device=device).expand(lanes, 2).clone()
    off_xy_t = torch.tensor([[float(args.anchor_dx), float(args.anchor_dy)]], device=device).expand(lanes, 2).clone()

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 3.80
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    if abs(cfg.sim.dt - 6.25e-5) < 1e-9:
        validate_sweep_contract(cfg, run_contract, None)
    cfg.drag_k_per_m = float(drag_k)
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    ZeroWaitBase = build_zero_wait_env_class()

    class LiveLocoSnapshotEnv(ZeroWaitBase):
        def __init__(self, *a, **kw):
            self.snap_override = None
            self.suppress_launch = False
            super().__init__(*a, **kw)

        def _pre_physics_step(self, final_actions: torch.Tensor):
            if self.suppress_launch:
                self.launch_done[:] = True
            super()._pre_physics_step(final_actions)

        def _reset_idx(self, env_ids: torch.Tensor):
            super()._reset_idx(env_ids)
            if self.snap_override is not None and env_ids.numel() > 0:
                pos_w = self.scene.env_origins[env_ids] + self.snap_override['pos_rel'][env_ids]
                root_st = torch.cat((pos_w, self.snap_override['quat'][env_ids], self.snap_override['vel6'][env_ids]), dim=-1)
                self.robot.write_root_state_to_sim(root_st, env_ids=env_ids)
                self.robot.write_joint_state_to_sim(self.snap_override['q'][env_ids], self.snap_override['qd'][env_ids], env_ids=env_ids)
                self.sim.forward()
                self.policy_history.reset(env_ids)
                self.reset_com_height[env_ids] = (self.mass_weights[env_ids] * self.robot.data.body_com_pos_w[env_ids, :, 2]).sum(1)

        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            d = self.robot.data
            in_flight = self.rally.in_play & (~self.rally.had_contact)
            d_br = (self.shuttle.data.root_pos_w - d.body_link_pos_w[:, self.racket_body_id]).norm(dim=-1)
            self.step_snap['in_flight'] = in_flight.detach().clone()
            self.step_snap['d_br'] = d_br.detach().clone()
            aid = self.joint_ids[12:]
            self.step_snap['arm_pow_w'] = (d.applied_torque[:, aid].abs() * d.joint_vel[:, aid].abs()).sum(dim=-1).detach().clone()
            return terminated, timed_out

    env = LiveLocoSnapshotEnv(
        cfg, cases=(val256_hc + val256_hc)[:lanes], reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'], relaxed_survival_diagnostic=True,
    )
    env._sm_residual_controller.reference_controller.physics['quadratic_drag_k_per_m'] = float(drag_k)
    print(f'[Step32C REAL-HW-CAPS 16kHz] L={args.aero_length_m:.2f}m k={drag_k:.6f}/m pitch={args.contact_normal_pitch_rad:+.4f} rc_res={args.rc_event_residual_s:+.4f}s dx={args.anchor_dx:.4f} t_ho={args.t_ho:.3f} | Go2 calf_vel=15.7 ht_vel=30.1 | PiPER REAL CAPS ON', flush=True)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    assert abs(phys_mass_kg - 21.47) < 0.05

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=35.0,
        hip_thigh_vel=30.1, calf_vel=15.7, leg_kp=25.0, leg_kd=0.50,
        piper_real_caps=True,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    default_q = env._sm_residual_default; limits = env._sm_residual_limits
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_35 = torch.full((lanes,), 35.0, device=device)
    full_br_cf = torch.full((lanes,), float(args.bridge_calf_nm), device=device)
    arm_ids_t = torch.tensor(env.joint_ids[12:], dtype=torch.long, device=device)
    piper_lim_t = torch.tensor([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], device=device)

    # === STAGE 0: Collect 512 REAL 16 kHz Snapshots (Zone A/B/C1 + Zone C2 running handoff) under REAL HW CAPS + Action Corrector V2 + 2D Urgency Yield! ===
    print(f"[Step32C Stage 0] Collecting 512 real 16 kHz snapshots (ZA<{args.za_max_r}m, ZB<{args.zb_max_r}m, ZC1<={args.zc1_max_r}m + ZC2 running | ob={args.oblique_gain} neg_y={args.oblique_neg_y_scale})...", flush=True)
    t_s0 = time.perf_counter()
    from unitree_action_corrector_v2_clean import UnitreeActionCorrectorPolicyClean
    lcfg = BasicLocomotionConfig(
        kp_x=float(args.kp_xy), kd_x=float(args.kd_xy), vx_max_fwd=1.65, vx_max_bwd=1.20,
        kp_y=float(args.kp_xy), kd_y=float(args.kd_xy), vy_max=1.15,
        ki_xy=float(args.ki_xy), i_max_mps=0.16, i_radius_m=float(args.i_radius_m),
        kp_yaw=2.80, kd_yaw=0.22, wz_max=1.85,
        deadband_pos_m=float(args.deadband_pos_m), deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, calf_offset_rad=0.0, arm_prepose_mode='neutral',
        tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060, settle_ticks=999999,
        settle_leg_blend_alpha=0.0,
    )
    loco = UnitreeActionCorrectorPolicyClean(
        lanes, device, corrector_checkpoint=args.action_corrector_ckpt,
        cfg=lcfg, corrector_alpha=1.0, stand_mode='curr',
        slat_lo=0.46, slat_hi=0.86, slat_yield=0.82,
        v_urg_lo=0.56, v_urg_hi=0.82, surg_yield=1.00,
    )
    lcfg_near = BasicLocomotionConfig(
        kp_x=3.20, kd_x=0.22, vx_max_fwd=1.45, vx_max_bwd=1.05,
        kp_y=3.20, kd_y=0.22, vy_max=0.90,
        ki_xy=1.80, i_max_mps=0.16, i_radius_m=0.18,
        kp_yaw=2.80, kd_yaw=0.22, wz_max=0.95,
        deadband_pos_m=float(args.deadband_pos_m), deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, calf_offset_rad=0.0, arm_prepose_mode='neutral',
        tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060, settle_ticks=999999,
        settle_leg_blend_alpha=0.0,
    )
    loco_near = BasicLocomotionPolicy(lanes, device, cfg=lcfg_near, locomotion_checkpoint=args.loco_ckpt)
    rng_s0 = np.random.default_rng(args.seed + 77)
    max_dx_net = 1.155 - ax
    nz0 = zero_panel_reset_noise(lanes, args.seed)
    dirs8 = [270.0, 90.0, 180.0, 0.0, 225.0, 315.0, 135.0, 45.0]
    for i in range(lanes):
        if i < 64:
            r_i = 0.0
        elif i < 256:
            r_i = float(rng_s0.uniform(0.005, float(args.za_max_r)))
        elif i < 384:
            r_i = float(rng_s0.uniform(float(args.za_max_r), float(args.zb_max_r)))
        elif i < 448:
            r_i = float(rng_s0.uniform(float(args.zb_max_r), float(args.zc1_max_r)))
        else:
            # Zone C2 reachable running-handoff states (0.62..0.84m) across all directions
            r_i = float(rng_s0.uniform(float(args.zc1_max_r), 0.84))
        phi = dirs8[i % 8] if (i % 2 == 0) else float(rng_s0.uniform(0.0, 360.0))
        rad = math.radians(phi)
        dx_i = r_i * math.sin(rad); dy_i = -r_i * math.cos(rad)
        if dx_i > max_dx_net:
            dx_i = max_dx_net
            dy_i = (1.0 if (i % 2 == 0) else -1.0) * math.sqrt(max(0.0, r_i * r_i - dx_i * dx_i))
        nz0['root_xy_m'][i, 0] = ax + dx_i
        nz0['root_xy_m'][i, 1] = ay + dy_i

    n_walk_ticks = 100
    tgt_xy_0 = torch.tensor([[ax + float(args.loco_sag_x), ay]], device=device).expand(lanes, 2).clone()
    tgt_yaw_0 = torch.zeros(lanes, device=device)
    pre_pl_0 = torch.zeros(lanes, dtype=torch.bool, device=device)
    eq_0 = torch.zeros(lanes, dtype=torch.bool, device=device)
    with torch.inference_mode():
        env.suppress_launch = True; env.snap_override = None; env.reset_noise = nz0
        update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_35, force=True)
        bms_guard.reset(); loco.reset(); loco_near.reset()
        env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
        obs_w, _ = wrapper.reset(); p_w = obs_w['policy']
        init_rl0 = env.robot.data.root_link_pos_w - env.scene.env_origins
        is_near_0 = (init_rl0[:, :2] - anchor_t).norm(dim=-1) < float(args.near_gain_radius_m)
        tgt_xy_0[:, 0] = torch.where(is_near_0, torch.full_like(tgt_xy_0[:, 0], ax + float(args.near_sag_x)), torch.full_like(tgt_xy_0[:, 0], ax + float(args.loco_sag_x)))
        for tk in range(n_walk_ticks):
            rl = env.robot.data.root_link_pos_w - env.scene.env_origins
            rv = env.robot.data.root_com_lin_vel_w[:, :2]
            yn = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
            pe_0 = (rl[:, :2] - tgt_xy_0).norm(dim=-1)
            sp_0 = rv.norm(dim=-1)
            if tk >= 4:
                enter_q = (pe_0 <= float(args.early_quiet_r)) & (sp_0 <= float(args.early_quiet_v)) & (yn.abs() <= 0.06)
                if tk <= 8 and args.micro_hold_r > 0.0:
                    enter_q |= (pe_0 <= float(args.micro_hold_r)) & (sp_0 <= 0.04)
                eq_0 |= enter_q
                unlock_r = max(float(args.early_unlock_r), float(args.micro_hold_r) + 0.015) if args.micro_hold_r > 0.0 else float(args.early_unlock_r)
                eq_0 &= (pe_0 <= unlock_r)
                if bool(eq_0.any()):
                    loco.int_err_xy[eq_0] = 0.0
                    loco_near.int_err_xy[eq_0] = 0.0
            if tk >= n_walk_ticks - int(args.pre_plant_ticks):
                pre_pl_0 |= (~is_near_0) & (pe_0 <= float(args.pre_plant_r))
            hold_0 = (torch.full((lanes,), tk < 4, device=device)) | pre_pl_0 | eq_0
            eff_t = torch.where(hold_0[:, None], rl[:, :2], tgt_xy_0)
            rem_mv = torch.full((lanes,), max(0.08, (n_walk_ticks - tk) * 0.01), device=device)
            m_act_f, _ = loco.act(public_obs=p_w, root_xy=rl[:, :2], root_yaw=yn,
                                  target_xy=eff_t, target_yaw=tgt_yaw_0, default_joint_pos=default_q, joint_limits=limits, active_mask=~is_near_0, rem_move_s=rem_mv)
            m_act_n, _ = loco_near.act(public_obs=p_w, root_xy=rl[:, :2], root_yaw=yn,
                                       target_xy=eff_t, target_yaw=tgt_yaw_0, default_joint_pos=default_q, joint_limits=limits, active_mask=is_near_0)
            m_act = torch.where(is_near_0[:, None], m_act_n, m_act_f)
            cf_w = bms_guard.clamp_calf_for_bms(full_35, base_calf_nm=23.5)
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, cf_w)
            obs_w, _, _, _ = wrapper.step(m_act); p_w = obs_w['policy']
            bms_guard.update(env.robot.data.applied_torque)

        d_rob = env.robot.data
        bank = dict(
            pos_rel=(d_rob.root_link_pos_w - env.scene.env_origins).detach().clone(),
            quat=d_rob.root_link_quat_w.detach().clone(),
            vel6=torch.cat((d_rob.root_com_lin_vel_w, d_rob.root_com_ang_vel_w), dim=-1).detach().clone(),
            q=d_rob.joint_pos.detach().clone(),
            qd=d_rob.joint_vel.detach().clone(),
        )
        env.suppress_launch = False
    for nm, s0, s1 in [('ZoneA', 0, 256), ('ZoneB', 256, 384), ('ZoneC1', 384, 448), ('ZoneC2', 448, 512)]:
        pe_b = (bank['pos_rel'][s0:s1, :2] - tgt_xy_0[s0:s1]).norm(dim=-1)
        sp_b = bank['vel6'][s0:s1, :2].norm(dim=-1)
        zb = bank['pos_rel'][s0:s1, 2]
        print(f"  Snap[{nm:6s}]: err_xy mean={pe_b.mean()*100:.2f}cm max={pe_b.max()*100:.2f}cm | spd mean={sp_b.mean():.3f} max={sp_b.max():.2f} m/s | z={zb.mean():.4f}m", flush=True)
    print(f"[Step32C Stage 0 DONE] ({time.perf_counter()-t_s0:.1f}s) | mass={phys_mass_kg:.4f}kg | Forb={len(forb)}", flush=True)
    del loco, loco_near

    # === 3. Load 4 Specialists (base/normalizer/recovery 100% FROZEN!) ===
    rec_mode = resolve_contract(ck_base)[0]['recovery_gate']

    def load_pure_app(key_name: str, lr_a: float, kl_t: float, kl_h: float):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck_base.get(key_name, ck_base['actor']), strict=True)
        a.configure_approach_gate(0.25)
        for prm in a.parameters(): prm.requires_grad_(False)
        ap = list(a.actor.approach.parameters())
        for prm in ap: prm.requires_grad_(True)
        return dict(actor=a, app=a.actor.approach, ap=ap, app_scale=float(a.actor.approach_scale),
                    opt_a=torch.optim.Adam(ap, lr=lr_a, eps=1e-5), lr_a0=lr_a, kl_target=kl_t, kl_hard=kl_h,
                    critic=AppCritic().to(device))

    regs = {
        'nom': load_pure_app('actor',                    args.lr_app * 0.80, args.kl_target * 0.80, args.kl_hard * 0.80),
        'lf':  load_pure_app('actor_lf_specialist',      args.lr_app * 1.10, args.kl_target * 1.15, args.kl_hard * 1.10),
        'hz':  load_pure_app('actor_highz_specialist',   args.lr_app * 1.00, args.kl_target * 1.00, args.kl_hard * 1.00),
        'ext': load_pure_app('actor_ext_highz_specialist', args.lr_app * 1.30, args.kl_target * 1.30, args.kl_hard * 1.25),
    }
    for r in regs.values():
        r['opt_c'] = torch.optim.AdamW(r['critic'].parameters(), lr=1.2e-3, weight_decay=1e-4)

    actor_nom, actor_lf, actor_hz, actor_ext = (regs[k]['actor'] for k in ('nom', 'lf', 'hz', 'ext'))
    norm_mod = actor_nom.actor.normalizer
    frozen_ref = {k: {n: v.detach().clone() for n, v in regs[k]['actor'].state_dict().items() if '.approach.' not in n} for k in regs}

    def assert_frozen():
        for k in regs:
            sd = regs[k]['actor'].state_dict()
            for n, v0 in frozen_ref[k].items():
                assert torch.equal(sd[n], v0), f'Frozen tensor mutated: {k}.{n}'

    eval_actor = CausalHighZGatedDualActor(
        actor_nom, actor_hz, env,
        dz_gate_lo=float(mc_cfg.get('dz_gate_lo', -0.008)), dz_gate_span=float(mc_cfg.get('dz_gate_span', 0.014)),
        actor_ext_hz=actor_ext, dz_ext_lo=float(mc_cfg.get('dz_ext_lo', 0.014)), dz_ext_span=float(mc_cfg.get('dz_ext_span', 0.014)),
        actor_lf=actor_lf, dy_lf_lo=float(mc_cfg.get('dy_lf_lo', 0.068)), dy_lf_span=float(mc_cfg.get('dy_lf_span', 0.022)),
        fast_lf_hi=float(mc_cfg.get('fast_lf_hi', 2.715)), fast_lf_span=float(mc_cfg.get('fast_lf_span', 0.035)),
    )

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def signed_string_margin(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')): return None
        pt = torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
        ct = torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        qt = torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device)
        loc = inverse_rotate(qt, pt - ct)[0, 1:3]
        if not loc.isfinite().all(): return None
        return float((loc @ inward.T - poly_offsets).min())

    def reset_with_snaps(cases_l, snap_idx_t: torch.Tensor):
        with torch.inference_mode():
            env.cases = list(cases_l)
            env.reset_noise = zero_panel_reset_noise(lanes, args.seed)
            env.snap_override = {k: v[snap_idx_t] for k, v in bank.items()}
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_br_cf, force=True)
            env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
            bridge.reset(); obs0, _ = wrapper.reset(); bms_guard.reset()
            rc0 = env._sm_residual_controller.reference_controller
            rc0.physics['quadratic_drag_k_per_m'] = float(drag_k)
            if float(args.contact_normal_pitch_rad) != 0.0:
                rc0.parameters[:, 37] = (rc0.base[37] + float(args.contact_normal_pitch_rad)).clamp(-0.35, 0.35)
            if float(args.rc_event_residual_s) != 0.0:
                rc0.parameters[:, 25] = rc0.base[25] + float(args.rc_event_residual_s)
            return obs0['policy'].clone()

    def flush_ep0(first_rec, cursor_rec, cursor_cnt):
        with torch.inference_mode():
            rem = torch.tensor([i for i in range(lanes) if i not in first_rec], dtype=torch.long, device=device)
            if rem.numel() > 0:
                env._inside_step = True
                try:
                    env.reset_time_outs[rem] = True; env._reset_idx(rem)
                finally:
                    env._inside_step = False
            else:
                env._flush_contact_log()
        for rec in env.rally_records[cursor_rec:]:
            ln = int(rec['env_id'])
            if rec.get('episode_index', 0) == 0 and ln not in first_rec: first_rec[ln] = rec
        assert len(first_rec) == lanes
        cnt_map = {}
        for c_ent in env.contact_records[cursor_cnt:]:
            ln = int(c_ent['env_id'])
            if c_ent.get('episode_index', 0) == 0 and c_ent.get('first_racket_contact') and ln not in cnt_map: cnt_map[ln] = c_ent
        return [first_rec[i] for i in range(lanes)], cnt_map

    def control_step(p_obs, tick, ep0, explore_fn=None):
        t_sim = env.episode_length_buf.float() * env.step_dt
        jc = t_sim + 2.00
        jobs = p_obs.clone(); jobs[:, 775] = jc; jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
        rc = env._sm_residual_controller.reference_controller
        done_br = bridge.update_tempo_from_rc(rc, ep0)
        in_br = ep0 & (~done_br); in_s28 = ep0 & done_br
        if not bool(in_s28.any()):
            _ = env._sm_residual_controller.base.action({'policy': jobs}, default_q, limits)
            cf_br = bms_guard.clamp_calf_for_bms(full_br_cf, base_calf_nm=23.5)
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, cf_br)
            act = bridge.step_action(env, default_q, limits, active_mask=in_br, anchor_offset_xy=off_xy_t, clamp_pos_err_m=float(args.clamp_pos_err_m))
            if bool(in_br.any()): env._sm_residual_controller.mixer.reset(torch.where(in_br)[0])
            return act, jobs, torch.zeros((lanes, 1), device=device), jc, env.rally.release_time + 2.00, torch.zeros(lanes, dtype=torch.bool, device=device)

        rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
        rg = torch.where(in_s28[:, None], rg, torch.zeros_like(rg))
        lrt = env.rally.release_time + 2.00
        mu = eval_actor._gated_distribution(jobs, rg, release_time=lrt).loc
        res = explore_fn(jobs, rg, jc, lrt, mu, in_s28) if explore_fn is not None else mu
        res = res.clamp(-1.0, 1.0)
        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
            rc, jc, active_mask=in_s28,
            dz_thr_m=float(mc_cfg.get('dz_thr', 0.024)), dz_span_m=float(mc_cfg.get('dz_span', 0.085)),
            base_calf_nm=23.5, max_calf_nm=float(mc_cfg.get('calf_nm', 40.5)),
            base_kp=25.0, max_kp=float(mc_cfg.get('push_kp', 31.8)),
            base_kd=0.50, min_kd=float(mc_cfg.get('push_kd', 0.44)),
            push_lo=float(mc_cfg.get('push_local_lo', 1.04)), push_hi=float(mc_cfg.get('push_local_hi', 1.21)),
        )
        kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, mc_cfg, active_mask=in_s28, rc=rc)
        res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res, kp_l, kd_l, cf_l, mc_cfg, active_mask=in_s28)
        if float(args.oblique_gain) > 0.0:
            from clean_highjump_controller import _sin2_bell
            rloc_xy = (env.robot.data.root_link_pos_w - env.scene.env_origins)[:, :2]
            ryaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
            rvel_xy = env.robot.data.root_com_lin_vel_w[:, :2]
            ev_t_ob = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device, dtype=jc.dtype))
            lt_ob = (jc - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t_ob - 2.75)) * rc.parameters[:, 4]
            bell_ob = _sin2_bell(lt_ob, 1.035, 1.185) * in_s28.to(dtype=jc.dtype)
            if bool((bell_ob > 1e-5).any()):
                d_x_w = (anchor_t[:, 0] - rloc_xy[:, 0]) - 0.22 * rvel_xy[:, 0]
                d_y_w = (anchor_t[:, 1] - rloc_xy[:, 1]) - float(args.oblique_vel_lead_y) * rvel_xy[:, 1]
                cy_ob, sy_ob = torch.cos(ryaw), torch.sin(ryaw)
                need_x = cy_ob * d_x_w + sy_ob * d_y_w
                need_y = -sy_ob * d_x_w + cy_ob * d_y_w
                mag_x = ((need_x.abs() - float(args.oblique_deadzone_m)) / 0.16).clamp(0.0, 1.0)
                mag_y = ((need_y.abs() - float(args.oblique_deadzone_m)) / 0.16).clamp(0.0, 1.0)
                w_x = torch.sign(need_x) * mag_x * float(args.oblique_gain)
                w_y_raw = torch.sign(need_y) * mag_y * float(args.oblique_gain)
                w_y = torch.where(w_y_raw < 0.0, w_y_raw * float(args.oblique_neg_y_scale), w_y_raw)
                eff_x = (w_x * bell_ob).clamp(-0.90, 0.90)
                eff_y = (w_y * bell_ob).clamp(-0.90, 0.90)
                if bool(((eff_x.abs() > 1e-5) | (eff_y.abs() > 1e-5)).any()):
                    res = res.clone()
                    res[:, 4:6] = (res[:, 4:6] - 0.14 * eff_x[:, None]).clamp(-1.0, 1.0)
                    res[:, 6:8] = (res[:, 6:8] - 0.11 * eff_x[:, None]).clamp(-1.0, 1.0)
                    res[:, 0:4] = (res[:, 0:4] - 0.16 * eff_y[:, None]).clamp(-1.0, 1.0)
                    cf4 = cf_l.clone() if cf_l.ndim == 2 else cf_l[:, None].expand(lanes, 4).clone()
                    d_rear = 5.5 * eff_x.clamp_min(0.0); d_front = 5.5 * (-eff_x).clamp_min(0.0)
                    d_right = 5.0 * eff_y.clamp_min(0.0); d_left = 5.0 * (-eff_y).clamp_min(0.0)
                    cf4[:, 0] = (cf4[:, 0] + d_front + d_left).clamp(23.5, 42.0)
                    cf4[:, 1] = (cf4[:, 1] + d_front + d_right).clamp(23.5, 42.0)
                    cf4[:, 2] = (cf4[:, 2] + d_rear + d_left).clamp(23.5, 42.0)
                    cf4[:, 3] = (cf4[:, 3] + d_rear + d_right).clamp(23.5, 42.0)
                    cf_l = cf4
        if bool(in_br.any()):
            kp_l = torch.where(in_br[:, None] if kp_l.ndim == 2 else in_br, full_25[:, None] if kp_l.ndim == 2 else full_25, kp_l)
            kd_l = torch.where(in_br[:, None] if kd_l.ndim == 2 else in_br, full_05[:, None] if kd_l.ndim == 2 else full_05, kd_l)
            cf_l = torch.where(in_br[:, None] if cf_l.ndim == 2 else in_br, full_br_cf[:, None] if cf_l.ndim == 2 else full_br_cf, cf_l)
        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
        act = env._sm_residual_controller.apply_residual({'policy': jobs}, res, default_q, limits).detach()
        if bool(in_br.any()):
            br_act = bridge.step_action(env, default_q, limits, active_mask=in_br, anchor_offset_xy=off_xy_t, clamp_pos_err_m=float(args.clamp_pos_err_m))
            env._sm_residual_controller.mixer.reset(torch.where(in_br)[0])
            act = torch.where(in_br[:, None], br_act, act)
        return act, jobs, rg, jc, lrt, in_s28

    def save_ckpt(path: Path, stage_meta: dict, override_sds=None):
        ck_o = copy.deepcopy(ck_base)
        kmap = {'nom': 'actor', 'lf': 'actor_lf_specialist', 'hz': 'actor_highz_specialist', 'ext': 'actor_ext_highz_specialist'}
        for rk, ckk in kmap.items():
            ck_o[ckk] = copy.deepcopy(override_sds[rk]) if (override_sds and rk in override_sds) else {k: v.detach().cpu().clone() for k, v in regs[rk]['actor'].state_dict().items()}
        mc_save = copy.deepcopy(mc_cfg)
        mc_save['stage_meta'] = stage_meta
        mc_save['fast_crouch_bridge'] = str(args.bridge_ckpt.resolve())
        ck_o['metadata']['robot_usd_path'] = active_usd
        ck_o['metadata']['robot_mass_kg'] = round(phys_mass_kg, 4)
        ck_o['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        ck_o['metadata']['causal_highz_dual'] = mc_save
        torch.save(ck_o, path)

    # === 4. Full val256 Dual Eval: Zone A [0.005, 0.12) (0..255) + Zone B+C1 (256..511) ===
    half = 256
    zs_v = [zf(c) for c in val256_raw]; ys_v = [yf(c) for c in val256_raw]
    ev_bc_zone = [0 if (j % 2 == 0) else 1 for j in range(half)]  # 0=ZB (128), 1=ZC1 (128)
    ev_bc_snaps = [(256 + (j // 2)) if (j % 2 == 0) else (384 + (j // 2)) for j in range(half)]
    ev_za_snaps = [(j // 4) if (j % 4 == 0) else (64 + ((j * 3) % 192)) for j in range(half)]
    ev_snap_idx = torch.cat([
        torch.tensor(ev_za_snaps, dtype=torch.long, device=device),
        torch.tensor(ev_bc_snaps, dtype=torch.long, device=device),
    ])

    def eval_dual(tag: str) -> dict:
        t_ev = time.perf_counter()
        for r in regs.values(): r['actor'].eval()
        p_obs_v = reset_with_snaps(val256_hc + val256_hc, ev_snap_idx)
        cursor_rec = len(env.rally_records); cursor_cnt = len(env.contact_records)
        first_v = {}; ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)
        ev_arm_p = torch.zeros(lanes, device=device)
        with torch.inference_mode():
            for tick in range(args.eval_max_ticks):
                act, *_ = control_step(p_obs_v, tick, ep0_v, explore_fn=None)
                obs_n, _, _, _ = wrapper.step(act); p_obs_v = obs_n['policy'].clone()
                bms_guard.update(env.step_snap['applied_torque'], active_mask=ep0_v)
                ev_arm_p = torch.where(ep0_v, torch.maximum(ev_arm_p, env.step_snap['arm_pow_w']), ev_arm_p)
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_v:
                        first_v[ln] = raw; ep0_v[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_v) == lanes: break
        ordered, _ = flush_ep0(first_v, cursor_rec, cursor_cnt)
        sr = [score_terminal_episode(ordered[i], scoring_rel) for i in range(lanes)]
        ss = [score_terminal_episode(ordered[i], scoring_str) for i in range(lanes)]
        bms_v = bms_guard.summary_dict()
        arm_p_np = ev_arm_p.cpu().numpy()
        arm_p_p95, arm_p_max = round(float(np.percentile(arm_p_np, 95)), 1), round(float(np.max(arm_p_np)), 1)

        def summ(offset: int):
            idxs = range(offset, offset + half)
            rel_c5 = sum(1 for i in idxs if sr[i]['complete5'])
            str_c5 = sum(1 for i in idxs if ss[i]['complete5'])
            qstr = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'])
            bg = sum(1 for i in idxs if ordered[i]['jump'].get('body_landing'))
            rnet = sum(1 for i in idxs if ordered[i].get('robot_net_fault'))
            bnet = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'] and ordered[i].get('shuttle_net_contact'))
            loob = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'] and (not ordered[i].get('shuttle_net_contact')) and math.isfinite(ordered[i]['first_landing_m'][0]) and ordered[i]['first_landing_m'][0] > 4.0)
            lxs = [ordered[i]['first_landing_m'][0] for i in idxs if sr[i]['qualified_airborne_string_contact'] and (not ordered[i].get('shuttle_net_contact')) and math.isfinite(ordered[i]['first_landing_m'][0]) and 1.5 < ordered[i]['first_landing_m'][0] < 8.2]
            def bkt(cond):
                js = [j for j in range(half) if cond(j)]
                rc_ = sum(1 for j in js if sr[offset + j]['complete5'])
                sc_ = sum(1 for j in js if ss[offset + j]['complete5'])
                rn_ = sum(1 for j in js if ordered[offset + j].get('robot_net_fault'))
                return rc_, sc_, len(js), rn_
            nom_b = bkt(lambda j: zs_v[j] < 1.835 and ys_v[j] < 0.085)
            lf_b  = bkt(lambda j: zs_v[j] < 1.835 and ys_v[j] >= 0.085)
            hz_b  = bkt(lambda j: 1.835 <= zs_v[j] < 1.855)
            ext_b = bkt(lambda j: zs_v[j] >= 1.855)
            return dict(
                rel=rel_c5, str=str_c5, qstr=qstr, loob=loob, bnet=bnet, bg=bg, rnet=rnet,
                mean_lx=round(float(np.mean(lxs)), 3) if lxs else 0.0,
                nom=f'{nom_b[0]}/{nom_b[2]}({nom_b[1]})', lf=f'{lf_b[0]}/{lf_b[2]}({lf_b[1]})',
                hz=f'{hz_b[0]}/{hz_b[2]}({hz_b[1]})', ext=f'{ext_b[0]}/{ext_b[2]}({ext_b[1]})',
                rk_nom=nom_b[0] + 0.85 * nom_b[1] - 3.0 * nom_b[3],
                rk_lf=lf_b[0] + 0.85 * lf_b[1] - 3.0 * lf_b[3],
                rk_hz=hz_b[0] + 0.85 * hz_b[1] - 3.0 * hz_b[3],
                rk_ext=ext_b[0] + 0.85 * ext_b[1] - 3.0 * ext_b[3],
            )

        za, bc = summ(0), summ(half)
        zb_ok = sum(1 for j in range(half) if ev_bc_zone[j] == 0 and sr[half + j]['complete5'])
        zc_ok = sum(1 for j in range(half) if ev_bc_zone[j] == 1 and sr[half + j]['complete5'])
        rk_comb = 0.65 * (za['rel'] + 0.85 * za['str'] - 3.0 * za['rnet']) + 0.35 * (bc['rel'] + 0.85 * bc['str'] - 3.0 * bc['rnet'])
        rk_per = {
            'nom': round(0.65 * (za['rk_nom'] + za['rk_hz'] + za['rk_ext']) + 0.35 * (bc['rk_nom'] + bc['rk_hz'] + bc['rk_ext']), 2),
            'lf':  round(0.65 * za['rk_lf'] + 0.35 * bc['rk_lf'], 2),
            'hz':  round(0.65 * za['rk_hz'] + 0.35 * bc['rk_hz'], 2),
            'ext': round(0.65 * za['rk_ext'] + 0.35 * bc['rk_ext'], 2),
        }
        res = dict(tag=tag, dt_s=round(time.perf_counter() - t_ev, 1), za=za, bc=bc,
                   zb_pct=round(100 * zb_ok / 128, 2), zc_pct=round(100 * zc_ok / 128, 2),
                   rk_comb=round(rk_comb, 2), rk_per_reg=rk_per, bms=bms_v,
                   arm_p_p95_w=arm_p_p95, arm_p_max_w=arm_p_max)
        ov_est = (100 * za['rel'] / 256 + res['zb_pct'] + res['zc_pct']) / 3.0
        print(
            f"\n[Step32C REAL-HW VAL256 {tag:8s}] ({res['dt_s']}s) score={res['rk_comb']} per={rk_per} | Est Overall={ov_est:.2f}% | BMS={bms_v['bms_69soc_safe_count']}/{lanes}({bms_v['peak_sum12_tau_nm']}Nm) | PiPER P95={arm_p_p95}W max={arm_p_max}W\n"
            f"  Zone A (256): REL={za['rel']:3d}/256 ({100*za['rel']/256:5.2f}%) [d0={sum(1 for j in range(0,256,4) if sr[j]['complete5'])}/64({100*sum(1 for j in range(0,256,4) if sr[j]['complete5'])/64:.1f}%) | ZA={sum(1 for j in range(256) if j%4!=0 and sr[j]['complete5'])}/192({100*sum(1 for j in range(256) if j%4!=0 and sr[j]['complete5'])/192:.1f}%)] | STR={za['str']:3d}/256 ({100*za['str']/256:5.2f}%) | q={za['qstr']} lob={za['loob']} bnet={za['bnet']} bg={za['bg']} rn={za['rnet']} lx={za['mean_lx']:.3f}m\n"
            f"                nom={za['nom']} lf={za['lf']} hz={za['hz']} ext={za['ext']}\n"
            f"  Zone B+C1C2 : REL={bc['rel']:3d}/256 ({100*bc['rel']/256:5.2f}%) [ZB={zb_ok}/128({res['zb_pct']:.1f}%) | ZC1C2={zc_ok}/128({res['zc_pct']:.1f}%)] | STR={bc['str']:3d}/256 | q={bc['qstr']} lob={bc['loob']} bnet={bc['bnet']} bg={bc['bg']} rn={bc['rnet']}\n"
            f"                nom={bc['nom']} lf={bc['lf']} hz={bc['hz']} ext={bc['ext']}",
            flush=True,
        )
        return res

    # === 5. Training Loop ===
    K_blk = 5; JC_START = 200 + bridge.t_min; JC_END = 310
    B_MAX = (JC_END - JC_START + K_blk - 1) // K_blk
    iter_logs, val_history = [], []
    best_val = eval_dual('init00')
    val_history.append(best_val)
    best_comb = best_val['rk_comb']
    best_per_reg = dict(best_val['rk_per_reg'])
    best_reg_tag = {k: 'init00' for k in ('nom', 'lf', 'hz', 'ext')}
    best_reg_sd = {k: {n: v.detach().cpu().clone() for n, v in regs[k]['actor'].state_dict().items()} for k in ('nom', 'lf', 'hz', 'ext')}
    save_ckpt(args.output / 'step32c_real_hw_best_combined.pt', dict(stage='init00', val=best_val))

    n_srv = lanes // 4
    n_srv_map = {k: (s1 - s0) // 4 for k, (s0, s1) in SLICE_MAP.items()}

    for it in range(args.iterations):
        if stop_request['signal']: break
        t_it = time.perf_counter()
        s_nom, _ = sample_reg('nom', n_srv_map['nom'], draw_nom, it, 9510000)
        s_lf,  _ = sample_reg('lf',  n_srv_map['lf'],  draw_lf,  it, 9520000)
        serves = s_nom + s_lf
        cases_t = [c for c in serves for _ in range(4)]
        wide_flags = [case_wide_y(c) for c in cases_t]

        # Heavy clean Zone A (60%) + Zone B (20%) + Zone C1 (20%)
        rr = np.random.default_rng(args.seed + 7919 * (it + 1))
        u_m = rr.random(n_srv)
        snap_srv = np.empty(n_srv, dtype=np.int64)
        for j in range(n_srv):
            if u_m[j] < 0.60: snap_srv[j] = int(rr.integers(0, 256))
            elif u_m[j] < 0.80: snap_srv[j] = int(rr.integers(256, 384))
            else: snap_srv[j] = int(rr.integers(384, 512))
        snap_t = torch.as_tensor(np.repeat(snap_srv, 4), dtype=torch.long, device=device)
        is_z_lane = torch.as_tensor(np.repeat(snap_srv < 256, 4), dtype=torch.float32, device=device)

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for r in regs.values(): r['opt_a'].param_groups[0]['lr'] = r['lr_a0'] * lr_mult
        sig_vec = torch.tensor([args.sig_leg] * 12 + [args.sig_arm] * 6, device=device) * (1.0 - 0.45 * frac)

        p_obs = reset_with_snaps(cases_t, snap_t)
        cursor_rec = len(env.rally_records); cursor_cnt = len(env.contact_records)
        first_rec = {}; ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rn = torch.zeros(lanes, dtype=torch.bool, device=device)
        min_dist = torch.full((lanes,), 9.9, device=device)
        peak_arm_r = torch.zeros(lanes, device=device)
        peak_arm_pow = torch.zeros(lanes, device=device)

        rng = torch.Generator(device=device).manual_seed(args.seed + 918273 * (it + 1))
        blk_obs = torch.zeros((B_MAX, lanes, 794), dtype=torch.float32)
        blk_meta = torch.zeros((B_MAX, lanes, 3), dtype=torch.float32)
        blk_u0 = torch.zeros((B_MAX, lanes, 18), dtype=torch.float32)
        blk_z = torch.zeros((B_MAX, lanes, 18), dtype=torch.float32)
        blk_gm = torch.zeros((B_MAX, lanes, 18), dtype=torch.bool)
        blk_rew = torch.zeros((B_MAX, lanes), dtype=torch.float32)
        blk_mask = torch.zeros((B_MAX, lanes), dtype=torch.bool)

        z1_all = torch.randn((B_MAX, n_srv, 18), generator=rng, device=device).clamp(-2.2, 2.2)
        z2_all = torch.randn((B_MAX, n_srv, 18), generator=rng, device=device).clamp(-2.2, 2.2)
        eps_table = torch.zeros((B_MAX, lanes, 18), device=device)
        eps_table[:, 1::4] = z1_all * sig_vec[None, None, :]
        eps_table[:, 2::4] = -z1_all * sig_vec[None, None, :]
        eps_table[:, 3::4] = z2_all * sig_vec[None, None, :]

        recorded_blk = torch.zeros((B_MAX, lanes), dtype=torch.bool, device=device)
        cur_blk_id = torch.full((lanes,), -1, dtype=torch.long, device=device)

        def explore_fn(jobs, rg, jc, lrt, mu, in_jump):
            jc_tick = torch.round(jc * 100.0).long()
            in_win = in_jump & (jc_tick >= JC_START) & (jc_tick < JC_END)
            is_rec = (rg.reshape(-1) > 0.5)
            bid = ((jc_tick - JC_START) // K_blk).clamp(0, B_MAX - 1)
            cur_blk_id.copy_(torch.where(in_win, bid, torch.full_like(bid, -1)))
            if not bool(in_win.any()): return mu
            gate_a = actor_nom.approach_action_gate(jobs)
            w_hz, w_ext, w_lf = eval_actor.compute_weights(device, lanes)
            w_reg = torch.zeros(lanes, device=device, dtype=jobs.dtype)
            a, b = SLICE_MAP['nom']; w_reg[a:b] = (1.0 - w_hz[a:b]) * (1.0 - w_lf[a:b])
            a, b = SLICE_MAP['lf'];  w_reg[a:b] = (1.0 - w_hz[a:b]) * w_lf[a:b]
            eff_gate = gate_a * w_reg[:, None] * (~is_rec)[:, None].float() * in_win[:, None].float()
            g_active = (eff_gate > 0.05) & (w_reg[:, None] > 0.15)
            norm_x = norm_mod(jobs)
            u_app0 = torch.empty((lanes, 18), device=device, dtype=jobs.dtype)
            app_sc = torch.empty((lanes, 18), device=device, dtype=jobs.dtype)
            for rn, (s0, s1) in SLICE_MAP.items():
                u_app0[s0:s1] = regs[rn]['app'](norm_x[s0:s1]); app_sc[s0:s1] = regs[rn]['app_scale']
            lane_idx = torch.arange(lanes, device=device)
            cur_eps = eps_table[bid, lane_idx]
            need_rec = in_win & (~recorded_blk[bid, lane_idx])
            if bool(need_rec.any()):
                r_ids = torch.where(need_rec)[0]; r_bids = bid[r_ids]
                recorded_blk[r_bids, r_ids] = True
                alive_now = ep0_active[r_ids] & (~prev_bg[r_ids]) & (~prev_rn[r_ids]) & g_active[r_ids].any(dim=-1)
                t_frac = ((jc_tick[r_ids].float() - float(JC_START)) / float(JC_END - JC_START)).clamp(0.0, 1.0)
                meta_r = torch.stack([t_frac, env.rally.had_contact[r_ids].float(), is_z_lane[r_ids]], dim=-1)
                rc_c, rb_c = r_ids.cpu(), r_bids.cpu()
                blk_obs[rb_c, rc_c] = jobs[r_ids].cpu(); blk_meta[rb_c, rc_c] = meta_r.cpu()
                blk_u0[rb_c, rc_c] = u_app0[r_ids].cpu(); blk_z[rb_c, rc_c] = (u_app0[r_ids] + cur_eps[r_ids]).cpu()
                blk_gm[rb_c, rc_c] = g_active[r_ids].cpu(); blk_mask[rb_c, rc_c] = alive_now.cpu()
            alive_step = ep0_active & (~prev_bg) & (~prev_rn) & in_win
            return mu + cur_eps * eff_gate * app_sc * alive_step[:, None].float()

        for r in regs.values(): r['actor'].eval()
        with torch.inference_mode():
            for tick in range(args.train_max_ticks):
                if stop_request['signal']: break
                cur_blk_id.fill_(-1)
                act, _, _, jc, _, in_jump = control_step(p_obs, tick, ep0_active, explore_fn=explore_fn)
                obs_n, _, _, _ = wrapper.step(act); p_obs = obs_n['policy'].clone()
                sn = env.step_snap
                bms_guard.update(sn['applied_torque'], active_mask=ep0_active)
                arm_r = (sn['applied_torque'][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)
                peak_arm_r = torch.where(ep0_active, torch.maximum(peak_arm_r, arm_r), peak_arm_r)
                peak_arm_pow = torch.where(ep0_active, torch.maximum(peak_arm_pow, sn['arm_pow_w']), peak_arm_pow)
                in_flight = ep0_active & sn['in_flight']; d_br = sn['d_br']
                min_dist = torch.where(in_flight, torch.minimum(min_dist, d_br), min_dist)
                cur_bg = (sn['body'] | sn['low_root']) & ep0_active; cur_rn = sn['net'] & ep0_active
                new_bg = cur_bg & (~prev_bg); new_rn = cur_rn & (~prev_rn)
                prev_bg |= cur_bg; prev_rn |= cur_rn
                has_b = cur_blk_id >= 0
                if bool(has_b.any()):
                    h_ids = torch.where(has_b)[0]; h_bids = cur_blk_id[h_ids]
                    r_prox = torch.where(in_flight[h_ids], 0.30 * torch.exp(-(d_br[h_ids] / 0.22).square()), torch.zeros_like(d_br[h_ids]))
                    blk_rew[h_bids.cpu(), h_ids.cpu()] += (r_prox - 55.0 * new_bg[h_ids].float() - 50.0 * new_rn[h_ids].float()).cpu()
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw; ep0_active[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec) == lanes: break

        ordered_raw, cnt_map = flush_ep0(first_rec, cursor_rec, cursor_cnt)
        min_d_cpu = min_dist.cpu().tolist(); arm_pk_cpu = peak_arm_r.cpu().tolist(); arm_pow_cpu = peak_arm_pow.cpu().tolist()
        term_rews = torch.zeros(lanes, device=device)
        sc_rels, sc_strs = [], []; lx_list = []
        ext_lo = 999999
        for ln in range(lanes):
            raw = ordered_raw[ln]
            sr = score_terminal_episode(raw, scoring_rel); ss = score_terminal_episode(raw, scoring_str)
            sc_rels.append(sr); sc_strs.append(ss)
            sm_m = signed_string_margin(cnt_map.get(ln))
            qstr = 1.0 if sr['qualified_airborne_string_contact'] else 0.0
            fhit = 1.0 if (qstr < 0.5 and raw.get('frame_hit')) else 0.0
            b_rel = 1.0 if sr['ball_side_complete_except_recovery'] else 0.0
            b_str = 1.0 if ss['ball_side_complete_except_recovery'] else 0.0
            bg = 1.0 if raw['jump'].get('body_landing') else 0.0
            rnet = 1.0 if raw.get('robot_net_fault') else 0.0
            bnet = 1.0 if (qstr > 0.5 and raw.get('shuttle_net_contact')) else 0.0
            sm_t = max(-1.5, min(1.0, float(sm_m) / 0.034)) if (sm_m is not None and math.isfinite(sm_m)) else -1.5
            is_ext_lane = (ln >= ext_lo)

            net_z_r = 0.0; vx_r = 0.0
            if qstr > 0.5:
                v_out = raw.get('outgoing_velocity_mps')
                c_ent = cnt_map.get(ln)
                c_pos = c_ent.get('point_m') if c_ent else raw.get('contact_point_m')
                if v_out and len(v_out) == 3 and all(math.isfinite(x) for x in v_out):
                    vx_r = 2.0 * max(-0.5, min(1.0, float(v_out[0]) / 6.0))
                    zn = analytical_outgoing_net_z_real(c_pos, v_out, drag_k=drag_k) if (c_pos and len(c_pos) == 3 and all(math.isfinite(x) for x in c_pos)) else None
                    if zn is not None and math.isfinite(zn):
                        if is_ext_lane:
                            net_z_r = 22.0 * max(-0.6, min(1.0, (zn - 1.32) / 0.26)) - 25.0 * max(0.0, zn - 1.64)
                        else:
                            # Net-protective for nom/lf/hz: never penalize high clearance up to 1.72m!
                            net_z_r = 32.0 * max(-0.6, min(1.0, (zn - 1.38) / 0.28)) - 14.0 * max(0.0, zn - 1.76)

            court_p = 0.0
            if qstr > 0.5 and bnet < 0.5:
                land = raw.get('first_landing_m')
                if land and math.isfinite(land[0]) and math.isfinite(land[1]):
                    lx, ly = float(land[0]), float(land[1])
                    lx_list.append(lx)
                    ly_lim = 0.94 if wide_flags[ln] else 0.85
                    if is_ext_lane:
                        court_p = (14.0 * math.exp(-((lx - 3.18) / 0.50) ** 2)
                                   - 42.0 * max(0.0, lx - 3.70) - 105.0 * max(0.0, lx - 3.94)
                                   - 12.0 * max(0.0, abs(ly) - ly_lim) - 14.0 * max(0.0, 2.25 - lx))
                    else:
                        court_p = (16.0 * math.exp(-((lx - 3.24) / 0.45) ** 2)
                                   - 55.0 * max(0.0, lx - 3.68) - 125.0 * max(0.0, lx - 3.92)
                                   - 14.0 * max(0.0, abs(ly) - ly_lim) - 14.0 * max(0.0, 2.25 - lx))
            dist_p = 0.0 if (qstr > 0.5 or fhit > 0.5) else -28.0 * max(0.0, min(0.55, min_d_cpu[ln] - 0.02))
            arm_p = -0.25 * max(0.0, arm_pk_cpu[ln] - 1.05) - 0.025 * max(0.0, arm_pow_cpu[ln] - 135.0)
            bnet_w = 68.0
            term_rews[ln] = (
                58.0 * b_rel * (1.0 - bg) + 28.0 * b_str * (1.0 - bg)
                + 22.0 * b_rel + 12.0 * b_str + 30.0 * qstr + 5.0 * fhit
                + net_z_r + vx_r + 6.0 * sm_t + court_p + dist_p + arm_p
                - bnet_w * bnet - 72.0 * bg - 60.0 * rnet
            )

        for rname, s_list, (s0, _) in (('nom', s_nom, SLICE_MAP['nom']), ('lf', s_lf, SLICE_MAP['lf'])):
            hp = hard_pools[rname]
            for si, c_s in enumerate(s_list):
                ln0 = s0 + 4 * si; cid = c_s['case_id']
                ok_r = sc_rels[ln0]['ball_side_complete_except_recovery'] and (not ordered_raw[ln0]['jump'].get('body_landing'))
                ok_s = sc_strs[ln0]['ball_side_complete_except_recovery']
                if ok_r and ok_s: hp.pop(cid, None)
                elif (not ok_r) and len(hp) < 120: hp[cid] = c_s

        t_obs_all = blk_obs.to(device); t_meta_all = blk_meta.to(device)
        t_u0_all = blk_u0.to(device); t_z_all = blk_z.to(device)
        t_gm_all = blk_gm.to(device); t_rews_all = blk_rew.to(device); t_mask_all = blk_mask.to(device)

        kls_out = {}
        for rname, (s0, s1) in SLICE_MAP.items():
            n_l = s1 - s0; n_grp = n_l // 4; r = regs[rname]
            t_obs = t_obs_all[:, s0:s1]; t_meta = torch.nan_to_num(t_meta_all[:, s0:s1], nan=0.0, posinf=2.0, neginf=0.0)
            t_u0 = t_u0_all[:, s0:s1]; t_z = t_z_all[:, s0:s1]; t_gm = t_gm_all[:, s0:s1]
            t_rews = torch.nan_to_num(t_rews_all[:, s0:s1].clone(), nan=0.0, posinf=0.0, neginf=0.0)
            t_mask = t_mask_all[:, s0:s1]; tr_r = term_rews[s0:s1]
            last_idx = torch.zeros(n_l, dtype=torch.long, device=device)
            has_any = t_mask.any(dim=0)
            for t in range(B_MAX): last_idx = torch.where(t_mask[t], torch.full_like(last_idx, t), last_idx)
            t_rews[last_idx, torch.arange(n_l, device=device)] += torch.where(has_any, tr_r, torch.zeros_like(tr_r))
            gamma, gae_lam = 0.99, 0.95
            rets = torch.zeros((B_MAX, n_l), device=device); running = torch.zeros(n_l, device=device)
            for t in range(B_MAX - 1, -1, -1):
                running = torch.where(t_mask[t], t_rews[t] + gamma * running, running); rets[t] = running
            g_base = rets.view(B_MAX, n_grp, 4).mean(dim=2, keepdim=True).expand(B_MAX, n_grp, 4).reshape(B_MAX, n_l)
            res_tgt = rets - g_base
            with torch.no_grad():
                t_norm = norm_mod(t_obs.reshape(-1, 794)).view(B_MAX, n_l, 794)
                vals = r['critic'](t_norm.reshape(-1, 794), t_meta.reshape(-1, 3)).view(B_MAX, n_l) * t_mask.float()
            adv = torch.zeros((B_MAX, n_l), device=device); gae = torch.zeros(n_l, device=device)
            for t in range(B_MAX - 1, -1, -1):
                v_next = vals[t + 1] if (t + 1 < B_MAX) else torch.zeros(n_l, device=device)
                r_cent = t_rews[t] - t_rews[t].view(n_grp, 4).mean(dim=1, keepdim=True).expand(n_grp, 4).reshape(n_l)
                delta = r_cent + gamma * v_next * (t_mask[t + 1].float() if t + 1 < B_MAX else 0.0) - vals[t]
                gae = torch.where(t_mask[t], delta + gamma * gae_lam * gae, torch.zeros_like(gae)); adv[t] = gae
            c_idx = t_mask.reshape(-1)
            if int(c_idx.sum().item()) >= 64:
                cn, cm, ct = t_norm.reshape(-1, 794)[c_idx], t_meta.reshape(-1, 3)[c_idx], res_tgt.reshape(-1)[c_idx]
                for _ in range(4):
                    pc = torch.randperm(len(cn), device=device)
                    for s_i in range(0, len(cn), 512):
                        mb = pc[s_i:s_i + 512]; r['opt_c'].zero_grad(set_to_none=True)
                        F.smooth_l1_loss(r['critic'](cn[mb], cm[mb]), ct[mb]).backward()
                        torch.nn.utils.clip_grad_norm_(r['critic'].parameters(), 2.0); r['opt_c'].step()
            exp_mask = t_mask.clone(); exp_mask[:, 0::4] = False
            f_idx = exp_mask.reshape(-1); n_f = int(f_idx.sum().item())
            if n_f < 64: kls_out[rname] = 0.0; continue
            f_norm = t_norm.reshape(-1, 794)[f_idx]; f_u0 = t_u0.reshape(-1, 18)[f_idx]
            f_z = t_z.reshape(-1, 18)[f_idx]; f_gm = t_gm.reshape(-1, 18)[f_idx].float()
            f_sig = sig_vec[None, :].expand(n_f, 18)
            f_adv = torch.nan_to_num(adv.reshape(-1)[f_idx], nan=0.0)
            f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)
            with torch.no_grad():
                logp_old = -0.5 * (((f_z - f_u0) / f_sig).square() * f_gm).sum(-1)
                tot_dims = float(f_gm.sum().clamp_min(1.0).item())
            r['actor'].train(); app_m = r['app']
            sd_start = [prm.detach().clone() for prm in r['ap']]
            def kl_a():
                with torch.no_grad():
                    u_c = app_m(f_norm)
                    return float((((u_c - f_u0) / f_sig).square() * f_gm).sum().item()) / (2.0 * tot_dims)
            stop_kl = False
            for _ep in range(6):
                perm_p = torch.randperm(n_f, device=device)
                for mb_i, s_i in enumerate(range(0, n_f, 512)):
                    mb = perm_p[s_i:s_i + 512]; r['opt_a'].zero_grad(set_to_none=True)
                    u_new = app_m(f_norm[mb])
                    logp_new = -0.5 * (((f_z[mb] - u_new) / f_sig[mb]).square() * f_gm[mb]).sum(-1)
                    ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                    loss_tot = (-torch.minimum(ratio * f_adv[mb], ratio.clamp(0.84, 1.16) * f_adv[mb]).mean()
                                + 0.02 * ((u_new.abs() - 1.15).relu().square() * f_gm[mb]).mean())
                    if not torch.isfinite(loss_tot): stop_kl = True; break
                    loss_tot.backward(); torch.nn.utils.clip_grad_norm_(r['ap'], 0.5); r['opt_a'].step()
                    if ((mb_i + 1) % 2 == 0) and (kl_a() >= r['kl_target']): stop_kl = True; break
                if stop_kl or (kl_a() >= r['kl_target']): break
            ckl = kl_a()
            if not math.isfinite(ckl):
                with torch.no_grad():
                    for prm, p0 in zip(r['ap'], sd_start): prm.copy_(p0)
                ckl = 0.0
            halv = 0
            while ckl > r['kl_hard'] and halv < 10:
                with torch.no_grad():
                    for prm, p0 in zip(r['ap'], sd_start): prm.lerp_(p0, 0.5)
                halv += 1; ckl = kl_a()
            kls_out[rname] = round(ckl, 4)

        assert_frozen()
        det_str = []
        for rname, (s0, s1) in SLICE_MAP.items():
            d_ids = list(range(s0, s1, 4))
            dr = sum(1 for i in d_ids if sc_rels[i]['ball_side_complete_except_recovery'] and (not ordered_raw[i]['jump'].get('body_landing')))
            dq = sum(1 for i in d_ids if sc_rels[i]['qualified_airborne_string_contact'])
            dbn = sum(1 for i in d_ids if sc_rels[i]['qualified_airborne_string_contact'] and ordered_raw[i].get('shuttle_net_contact'))
            dlb = sum(1 for i in d_ids if sc_rels[i]['qualified_airborne_string_contact'] and (not ordered_raw[i].get('shuttle_net_contact')) and math.isfinite(ordered_raw[i]['first_landing_m'][0]) and ordered_raw[i]['first_landing_m'][0] > 4.0)
            dbg = sum(1 for i in d_ids if ordered_raw[i]['jump'].get('body_landing'))
            det_str.append(f"{rname}={dr}/{len(d_ids)}(q={dq},bn={dbn},lb={dlb},bg={dbg})")
        bms_t = bms_guard.summary_dict()
        print(f"[Step32C it={it:02d}/{args.iterations-1}] ({time.perf_counter()-t_it:.1f}s) lx={np.mean(lx_list) if lx_list else 0:.2f}m BMS={bms_t['peak_sum12_tau_nm']}Nm armP95={np.percentile(arm_pow_cpu,95):.1f}W kl={kls_out}\n  DET: {' '.join(det_str)}", flush=True)
        save_ckpt(args.output / f'iter_{it:02d}.pt', dict(stage=f'iter_{it:02d}'))

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            v_now = eval_dual(f'iter{it:02d}')
            val_history.append(v_now)
            if v_now['rk_comb'] > best_comb:
                best_comb = v_now['rk_comb']; best_val = v_now
                save_ckpt(args.output / 'step32c_real_hw_best_combined.pt', dict(stage=f'iter{it:02d}', val=v_now))
            for rk in ('nom', 'lf'):
                if v_now['rk_per_reg'][rk] > best_per_reg[rk]:
                    best_per_reg[rk] = v_now['rk_per_reg'][rk]; best_reg_tag[rk] = f'iter{it:02d}'
                    best_reg_sd[rk] = {n: v.detach().cpu().clone() for n, v in regs[rk]['actor'].state_dict().items()}
                    print(f"  >>> NEW BEST [{rk:3s}] @ iter{it:02d}: rk={best_per_reg[rk]} (ZA={v_now['za'][rk]} BC={v_now['bc'][rk]})", flush=True)
        write_json(args.output / 'progress_summary.json', dict(best_reg_tag=best_reg_tag, best_per_reg=best_per_reg, best_val=best_val, val_history=val_history))

    print(f"\n=== [Step32C STITCHING 4-REGIME CLEAN REAL-HW PEAKS] tags={best_reg_tag} per={best_per_reg} ===", flush=True)
    for rk in ('nom', 'lf', 'hz', 'ext'):
        regs[rk]['actor'].load_state_dict({k: v.to(device) for k, v in best_reg_sd[rk].items()}, strict=True)
    assert_frozen()
    stitched_val = eval_dual('stitched')
    save_ckpt(args.output / 'step32c_real_hw_stitched_champion.pt', dict(stage='stitched', best_reg_tag=best_reg_tag, val=stitched_val), override_sds=best_reg_sd)
    write_json(args.output / 'progress_summary.json', dict(best_reg_tag=best_reg_tag, best_per_reg=best_per_reg, best_val=best_val, stitched_val=stitched_val, val_history=val_history))
    print(f"\n=== [STEP 32C REAL-HW-CAPS DONE] ZA={stitched_val['za']['rel']}/256 ({100*stitched_val['za']['rel']/256:.2f}%) ZB={stitched_val['zb_pct']}% ZC1C2={stitched_val['zc_pct']}% ===", flush=True)


if __name__ == '__main__':
    main()
