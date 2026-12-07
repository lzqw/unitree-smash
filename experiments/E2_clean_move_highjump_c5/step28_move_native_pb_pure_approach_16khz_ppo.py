#!/usr/bin/env python3
"""Step 28: 512-Env Exact 16 kHz (62.5 us) Mixed Move+Native PURE-APPROACH PPO
targeting PB Long-OOB (`loob`) & Ball-Side Margin on Calibrated 21.4696 kg Robot.

Based on non-FIXED128 `val256_strict` (16 kHz) audit of `step27b_it08` (`bg=6` native / `bg=7` move):
  - Landing recovery is now rock-solid (`94.7%` recovery given `qstr`, `rnet=0`).
  - Remaining gap to 85%+ is concentrated on PB ball-side misses under Move+RunInBridge v4:
      * `lf_left (y>=0.085)`: 10/21 (47.6%) on move vs 14/21 native
      * `ext_hz (z>=1.850)`:  23/34 (67.6%, qstr=34/34!) on move vs 30/34 native (mostly `loob`)
      * `lf_fast (ft<=0.715)`: 27/37 (73.0%) on move
      * `nom`: 107/124 (86.3%) on move vs 95/124 native
      * `mid_hz`: ALREADY 40/40 (100.0%) on move -> very gentle low-LR/low-KL polish only!

Design:
  - Starts from `step27b_it08_move_robust_champion.pt` (official FIXED128: 107/128 native, 103/128 move).
  - FREEZES `base`, `normalizer`, AND the new move-hardened `recovery` 100.000% across all 4 actors
    (checked bitwise every iteration via `assert_frozen()`).
  - ONLY `*.actor.approach` trains, with per-lane `j_clock`-aligned exploration blocks (`2.38 <= j_clock < 3.08 s`,
    `K_blk=5` ticks = 14 blocks) so Move and Native lanes align cleanly in strike time.
  - Each iteration mixes 3 start modes across 4-lane antithetic serve groups (all 4 copies share serve + pose):
      * 1/3 Native (bit-exact to `step10d`: no `pre_launch_jump` override on `tick 0..199`)
      * 1/3 Clean Move (`0`-noise -> `RunInBridge v4` + command-based arm slew fix -> handoff at tick 215)
      * 1/3 Perturbed Move (`dx in [-0.08,+0.06], dy in [-0.08,+0.08], dyaw in [-8,+8] deg` -> `loco` + `RunInBridge v4`)
  - Exact 16 kHz simultaneous dual eval: `val256_strict` Native (lanes 0..255) + Move (lanes 256..511) in ONE pass!
  - Saves `step28_best_combined.pt` AND per-regime peaks (`nom`, `lf`, `hz`, `ext`) for zero-loss stitching.

Zero FIXED128 / INDEPENDENT512 exposure; zero `snapshot.restore` (100% uninterrupted `wrapper.reset()`).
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


def case_wide_y(case_dict: dict) -> bool:
    ip = case_dict.get('prediction_only', {}).get('intercept_position_m', [0.0, 0.0, 0.0])
    return abs(float(ip[1])) >= 0.110


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-ckpt', type=Path, default=HERE / 'final_2147kg_calibrated_champion/step27b_it08_move_robust_champion.pt')
    p.add_argument('--run-in-bridge-ckpt', type=Path, default=HERE / 'step26k_bridge_v4_2147kg_polish/run_in_bridge_best.pt')
    p.add_argument('--locomotion-ckpt', type=Path, default=HERE / 'step12a_loco_v3_sim2real/basic_locomotion_best.pt')
    p.add_argument('--bridge-anchor-x', type=float, default=-0.030)
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--robot-usd', type=str, default='measured_calibrated')
    p.add_argument('--output', type=Path, default=HERE / 'step28_2147kg_move_pb_pure_app_16khz')
    p.add_argument('--lanes', type=int, default=512)
    p.add_argument('--physics-dt', type=float, default=6.25e-5, help='Exact 16 kHz = 6.25e-5 (use 5e-4 only for quick smoke test)')
    p.add_argument('--iterations', type=int, default=16)
    p.add_argument('--train-max-ticks', type=int, default=455)
    p.add_argument('--eval-max-ticks', type=int, default=1060)
    p.add_argument('--eval-every', type=int, default=4)
    p.add_argument('--skip-init-eval', action='store_true')
    p.add_argument('--kl-target', type=float, default=0.020)
    p.add_argument('--kl-hard', type=float, default=0.040)
    p.add_argument('--lr-app', type=float, default=2.0e-4)
    p.add_argument('--seed', type=int, default=885072)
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
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1)

    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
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

        def forward(self, norm_obs: torch.Tensor, meta3: torch.Tensor) -> torch.Tensor:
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

    # === 1. Strictly Disjoint Serve Pools (ZERO FIXED128/INDEPENDENT512/val256 leakage!) ===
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

    def draw_bucket(pred, need: int, seed_base: int, panels=('B', 'A')) -> list[dict]:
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

    def draw_nom(need: int, sb: int) -> list[dict]:
        # PB-heavy nominal (75% PB + 25% PA anchor) targeting PB center/right/low-z loob & bnet
        n_pb = int(round(need * 0.40))
        n_rt = int(round(need * 0.20))
        n_lo = int(round(need * 0.15))
        n_pa = need - n_pb - n_rt - n_lo
        return (
            draw_bucket(lambda c: zf(c) <= 1.824 and yf(c) < 0.082 and ff(c) > 0.715, n_pb, sb + 7, panels=('B',))
            + draw_bucket(lambda c: zf(c) <= 1.824 and yf(c) <= -0.092 and ff(c) > 0.715, n_rt, sb + 23, panels=('B',))
            + draw_bucket(lambda c: zf(c) <= 1.798 and yf(c) < 0.082 and ff(c) > 0.715, n_lo, sb + 37, panels=('B', 'A'))
            + draw_bucket(lambda c: zf(c) <= 1.824 and yf(c) < 0.082 and ff(c) > 0.715, n_pa, sb + 11, panels=('A',))
        )

    def draw_lf(need: int, sb: int) -> list[dict]:
        # #1 ROI target: 65% PB Left-Wide (10/21 on move!) + 35% Fast-Ball (27/37 on move!)
        n_lt = int(round(need * 0.65))
        n_fa = need - n_lt
        return (
            draw_bucket(lambda c: zf(c) <= 1.826 and yf(c) >= 0.088, n_lt, sb + 41, panels=('B',))
            + draw_bucket(lambda c: zf(c) <= 1.826 and ff(c) <= 0.712, n_fa, sb + 53, panels=('B', 'A'))
        )

    def draw_hz(need: int, sb: int) -> list[dict]:
        return draw_bucket(lambda c: 1.830 <= zf(c) <= 1.849, need, sb + 67, panels=('B', 'A'))

    def draw_ext(need: int, sb: int) -> list[dict]:
        # #2 ROI target: 100% PB Extreme-High-Z (23/34 on move with 34/34 qstr -> pure loob/court fix!)
        return draw_bucket(lambda c: zf(c) >= 1.852, need, sb + 79, panels=('B',))

    hard_pools = {k: {} for k in ('nom', 'lf', 'hz', 'ext')}

    def sample_reg(name: str, need: int, draw_fn, it_idx: int, seed_base: int) -> tuple[list[dict], int]:
        hl = list(hard_pools[name].values())
        n_h = min(max(4, (need * 2) // 5), len(hl)) if it_idx >= 1 else 0
        if n_h > 0:
            rng_np = np.random.default_rng(args.seed + seed_base + 91237 * (it_idx + 1))
            pick = rng_np.choice(len(hl), size=n_h, replace=False)
            ch = [hl[int(i)] for i in pick]
        else:
            ch = []
        fr = draw_fn(need - n_h, seed_base + 41117 * it_idx)
        return ch + fr, n_h

    # === 2. Build 512-Env Exact 16 kHz Mixed Move+Native Environment ===
    ck_base = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    mc_cfg = copy.deepcopy(ck_base['metadata'].get('causal_highz_dual') or {})
    mc_cfg['schema'] = 'calibrated-2147kg-move-native-pb-pure-app-step28-v1'
    source_path = Path(ck_base['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop('approach_ball_scoring', None)
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

    lanes = int(args.lanes)
    assert lanes % 64 == 0
    # Allocation: nom=160 (40 srv), lf=144 (36 srv), hz=80 (20 srv), ext=128 (32 srv) at 512 lanes
    n_nom = (lanes * 160 // 512 // 4) * 4
    n_lf = (lanes * 144 // 512 // 4) * 4
    n_hz = (lanes * 80 // 512 // 4) * 4
    n_ext = lanes - n_nom - n_lf - n_hz
    SLICE_MAP = {
        'nom': (0, n_nom),
        'lf':  (n_nom, n_nom + n_lf),
        'hz':  (n_nom + n_lf, n_nom + n_lf + n_hz),
        'ext': (n_nom + n_lf + n_hz, lanes),
    }
    for k, (s0, s1) in SLICE_MAP.items():
        assert (s1 - s0) >= 4 and (s1 - s0) % 4 == 0, (k, s0, s1)

    planner = OptimalTakeoffPlanner(
        t_handoff_init_s=2.00, align_yaw_to_zero=True,
        physics_config_path=exec_root / 'configs/shuttle_physics_v2.json',
    )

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
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 12.0
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    MoveEnvBase = build_move_and_jumpspike_env_class()

    class MixedAppEnv(MoveEnvBase):
        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            d = self.robot.data
            root_z = d.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            in_flight = self.rally.in_play & (~self.rally.had_contact)
            d_br = (self.shuttle.data.root_pos_w - d.body_link_pos_w[:, self.racket_body_id]).norm(dim=-1)
            self.step_snap = dict(
                root_z=root_z.detach().clone(),
                in_flight=in_flight.detach().clone(),
                d_br=d_br.detach().clone(),
                body=self.body_ground_seen.detach().clone(),
                net=self.rally.robot_net_fault.detach().clone(),
                applied_torque=d.applied_torque.detach().clone(),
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
    env = MixedAppEnv(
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
    print(
        f"[Step28 Move+Native PB PURE-APP] dt={cfg.sim.dt} | lanes={lanes} | slices={SLICE_MAP} | "
        f"usd={active_usd} | mass={phys_mass_kg:.4f} kg | Forbidden={len(forb)}",
        flush=True,
    )
    assert abs(phys_mass_kg - 21.47) < 0.05

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)
    arm_ids_t = torch.tensor(env.joint_ids[12:], dtype=torch.long, device=device)
    piper_lim_t = torch.tensor([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], device=device)

    loco_cfg = BasicLocomotionConfig(
        kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52, kp_y=2.40, kd_y=0.25, vy_max=0.46,
        kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85, deadband_pos_m=0.015, deadband_yaw_rad=0.020,
        ramp_delay_s=0.04, ramp_duration_s=0.18, walk_actor_gain=1.0, thigh_offset_rad=0.0,
        front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0, arm_prepose_mode='neutral',
        tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.12, settle_ticks=12, settle_leg_blend_alpha=0.0,
        move_timeout_s=7.5, use_crouch_run_in=False, run_in_stage_tol_pos_m=0.038,
        run_in_stage_tol_yaw_rad=0.060, run_in_stage_tol_vel_mps=0.12, run_in_stage_ticks=6,
    )
    loco = BasicLocomotionPolicy(
        lanes, device, cfg=loco_cfg, locomotion_checkpoint=args.locomotion_ckpt,
        run_in_bridge_checkpoint=args.run_in_bridge_ckpt,
        manifest_path=exec_root / 'configs/g07_go2_walk_transfer.json', execution_root=exec_root,
    )
    env._on_reset_callback = loco.reset

    # === 3. Load 4-Regime Actors (ONLY `*.actor.approach` Trainable; `base` & `recovery` 100% FROZEN!) ===
    rec_mode = resolve_contract(ck_base)[0]['recovery_gate']

    def load_pure_app(key_name: str, lr_a: float, kl_t: float, kl_h: float):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck_base.get(key_name, ck_base['actor']), strict=True)
        a.configure_approach_gate(0.25)
        for prm in a.parameters():
            prm.requires_grad_(False)
        ap = list(a.actor.approach.parameters())
        for prm in ap:
            prm.requires_grad_(True)
        return dict(
            actor=a, app=a.actor.approach, ap=ap,
            app_scale=float(a.actor.approach_scale),
            opt_a=torch.optim.Adam(ap, lr=lr_a, eps=1e-5),
            lr_a0=lr_a, kl_target=kl_t, kl_hard=kl_h,
            critic=AppCritic().to(device),
        )

    # Gentle LR/KL on `hz` (already 40/40 on move!), stronger on `lf` (left_wide 10/21) & `ext` (23/34)
    regs = {
        'nom': load_pure_app('actor',                    args.lr_app * 0.85, args.kl_target * 0.90, args.kl_hard * 0.90),
        'lf':  load_pure_app('actor_lf_specialist',      args.lr_app * 1.25, args.kl_target * 1.15, args.kl_hard * 1.15),
        'hz':  load_pure_app('actor_highz_specialist',   args.lr_app * 0.45, args.kl_target * 0.60, args.kl_hard * 0.60),
        'ext': load_pure_app('actor_ext_highz_specialist', args.lr_app * 1.25, args.kl_target * 1.15, args.kl_hard * 1.15),
    }
    for r in regs.values():
        r['opt_c'] = torch.optim.AdamW(r['critic'].parameters(), lr=1.2e-3, weight_decay=1e-4)
        assert all(prm.requires_grad for prm in r['ap'])

    actor_nom, actor_lf, actor_hz, actor_ext = (regs[k]['actor'] for k in ('nom', 'lf', 'hz', 'ext'))
    norm_mod = actor_nom.actor.normalizer
    frozen_ref = {
        k: {n: v.detach().clone() for n, v in regs[k]['actor'].state_dict().items() if '.approach.' not in n}
        for k in regs
    }

    def assert_frozen():
        for k in regs:
            sd = regs[k]['actor'].state_dict()
            for n, v0 in frozen_ref[k].items():
                assert torch.equal(sd[n], v0), f'Frozen tensor mutated: {k}.{n}'
            assert all(prm.requires_grad for prm in regs[k]['ap'])

    eval_actor = CausalHighZGatedDualActor(
        actor_nom, actor_hz, env,
        dz_gate_lo=float(mc_cfg.get('dz_gate_lo', 0.028)), dz_gate_span=float(mc_cfg.get('dz_gate_span', 0.012)),
        actor_ext_hz=actor_ext, dz_ext_lo=float(mc_cfg.get('dz_ext_lo', 0.050)), dz_ext_span=float(mc_cfg.get('dz_ext_span', 0.010)),
        actor_lf=actor_lf, dy_lf_lo=float(mc_cfg.get('dy_lf_lo', 0.085)), dy_lf_span=float(mc_cfg.get('dy_lf_span', 0.030)),
        fast_lf_hi=float(mc_cfg.get('fast_lf_hi', 2.715)), fast_lf_span=float(mc_cfg.get('fast_lf_span', 0.035)),
    )
    ctrl = TwoStageMoveAndJumpSpikeController(
        locomotion_policy=loco, frozen_actor=eval_actor, frozen_guard=None,
        recovery_gate_mode=rec_mode, shadow_warmup_walk=True,
    )

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def signed_string_margin(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
            return None
        pt = torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
        ct = torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        qt = torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device)
        loc = inverse_rotate(qt, pt - ct)[0, 1:3]
        if not loc.isfinite().all():
            return None
        return float((loc @ inward.T - poly_offsets).min())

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
        """Exact step18b Move+Bridge v4 (command-based arm slew fix) + bit-exact step10d Native path."""
        default_q = env._sm_residual_default
        limits = env._sm_residual_limits
        in_move = env.phase_mode == PHASE_MOVE
        move_action = torch.zeros((lanes, 18), device=device, dtype=p_obs.dtype)
        if bool(in_move.any()):
            ctrl._update_shadow_walk_observer(env, p_obs, in_move)
            root_local = env.robot.data.root_link_pos_w - env.scene.env_origins
            prev_arm_cmd = torch.where(
                loco.arm_cmd_init[:, None], loco.last_arm_cmd,
                default_q[12:][None, :].expand(lanes, -1),
            ).clone()
            move_action, info = loco.act(
                public_obs=p_obs, root_xy=root_local[:, :2],
                root_yaw=yaw_from_quat_wxyz(env.robot.data.root_link_quat_w),
                target_xy=env._plan_move_target_xy, target_yaw=env._plan_move_target_yaw,
                default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
            )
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
                env.trigger_handoff(
                    hid, arrived=info['settled_ready'][hid],
                    timed_out=info['timed_out'][hid] & ~info['settled_ready'][hid],
                    pos_err_m=info['pos_err_m'][hid], yaw_err_rad=info['yaw_err_rad'][hid],
                    horiz_speed_mps=info['horiz_speed_mps'][hid],
                )
                env._sm_residual_controller.reference_controller.teacher.walk.last_raw[hid] = ctrl._shadow_walk_raw[hid]

        in_jump = env.phase_mode == PHASE_JUMP_SPIKE
        jc = env.current_jump_clock_s()
        jobs = make_clock_aligned_jump_obs(p_obs, jc, env.phase_mode, goal_time_s=env.goal_time_s)
        # Only override phase on MOVE lanes right after Phase 0 walk (keeps native lanes 100% bit-exact to step10d!)
        pre = in_jump & (~env.native_lane) & (~env.launch_done) & (~env.observed_airborne)
        if bool(pre.any()):
            jobs[pre, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device, dtype=jobs.dtype)
        rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
        rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
        clock_offset = torch.where(
            in_jump, env.handoff_step.float() * env.step_dt - env._plan_t_handoff_init,
            torch.zeros_like(env._plan_t_handoff_init),
        )
        lrt = env.rally.release_time - clock_offset
        mu = eval_actor._gated_distribution(jobs, rg, release_time=lrt).loc
        residual = explore_fn(jobs, rg, jc, lrt, mu, in_jump) if explore_fn is not None else mu
        residual = torch.where(in_jump[:, None], residual.clamp(-1.0, 1.0), torch.zeros_like(residual))

        rc = env._sm_residual_controller.reference_controller
        push_active = in_jump & (jc >= 2.00 - 1e-5)
        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
            rc, jc, active_mask=push_active,
            dz_thr_m=float(mc_cfg.get('dz_thr', 0.024)), dz_span_m=float(mc_cfg.get('dz_span', 0.085)),
            base_calf_nm=float(mc_cfg.get('base_calf_nm', 23.5)), max_calf_nm=float(mc_cfg.get('calf_nm', 40.5)),
            base_kp=25.0, max_kp=float(mc_cfg.get('push_kp', 31.8)), base_kd=0.50, min_kd=float(mc_cfg.get('push_kd', 0.44)),
            push_lo=float(mc_cfg.get('push_local_lo', 1.04)), push_hi=float(mc_cfg.get('push_local_hi', 1.21)),
        )
        kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, mc_cfg, active_mask=push_active, rc=rc)
        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
        jump_action = env._sm_residual_controller.apply_residual({'policy': jobs}, residual, default_q, limits).detach()
        act = torch.where(in_jump[:, None], jump_action, move_action)
        return act, jobs, rg, jc, lrt, in_jump

    def flush_ep0(first_rec: dict[int, dict], cursor_rec: int, cursor_cnt: int):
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
        cnt_map = {}
        for c_ent in env.contact_records[cursor_cnt:]:
            ln = int(c_ent['env_id'])
            if c_ent.get('episode_index', 0) == 0 and c_ent.get('first_racket_contact') and ln not in cnt_map:
                cnt_map[ln] = c_ent
        return [first_rec[i] for i in range(lanes)], cnt_map

    def save_ckpt(path: Path, stage_meta: dict):
        ck_o = copy.deepcopy(ck_base)
        ck_o['actor'] = {k: v.detach().cpu().clone() for k, v in actor_nom.state_dict().items()}
        ck_o['actor_lf_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_lf.state_dict().items()}
        ck_o['actor_highz_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_hz.state_dict().items()}
        ck_o['actor_ext_highz_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_ext.state_dict().items()}
        mc_save = copy.deepcopy(mc_cfg)
        mc_save['stage_meta'] = stage_meta
        mc_save['move_handoff'] = dict(
            bridge=str(args.run_in_bridge_ckpt), anchor_x=args.bridge_anchor_x,
            locomotion=str(args.locomotion_ckpt), arm_slew='command_based',
        )
        ck_o['metadata'].pop('directed_oblique_jump', None)
        ck_o['metadata']['robot_usd_path'] = active_usd
        ck_o['metadata']['robot_mass_kg'] = round(phys_mass_kg, 4)
        ck_o['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        ck_o['metadata']['causal_highz_dual'] = mc_save
        ck_o['metadata']['t2_30nm_complete5'] = mc_save
        ck_o['metadata']['bridge_45nm_coadapt'] = mc_save
        torch.save(ck_o, path)

    # === 4. Simultaneous Exact 16 kHz Dual Eval: val256 Native (0..255) + val256 Move (256..511) ===
    zs_v = [zf(c) for c in val256_cases]
    ys_v = [yf(c) for c in val256_cases]
    fts_v = [ff(c) for c in val256_cases]

    def eval_dual(tag: str) -> dict:
        t_ev = time.perf_counter()
        for r in regs.values():
            r['actor'].eval()
        half = min(256, lanes // 2)
        cases_e = (val256_cases[:half] + val256_cases[:half])[:lanes]
        nat_e = np.array([i < half for i in range(lanes)])
        configure_lanes(cases_e, nat_e, zero_panel_reset_noise(lanes, args.seed))
        p_obs_v = reset_clean()
        cursor_rec = len(env.rally_records)
        cursor_cnt = len(env.contact_records)
        first_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)
        with torch.inference_mode():
            for tick in range(args.eval_max_ticks):
                act, _, _, jc, _, in_jump = control_step(p_obs_v, explore_fn=None)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs_v = obs_n['policy'].clone()
                bms_guard.update(env.step_snap['applied_torque'], active_mask=in_jump & ep0_v & (jc >= 2.00 - 1e-5))
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_v:
                        first_v[ln] = raw; ep0_v[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_v) == lanes:
                    break
        ordered, _ = flush_ep0(first_v, cursor_rec, cursor_cnt)
        sr = [score_terminal_episode(ordered[i], scoring_rel) for i in range(lanes)]
        ss = [score_terminal_episode(ordered[i], scoring_str) for i in range(lanes)]
        bms_v = bms_guard.summary_dict()

        def summ(offset: int):
            idxs = range(offset, offset + half)
            rel_c5 = sum(1 for i in idxs if sr[i]['complete5'])
            str_c5 = sum(1 for i in idxs if ss[i]['complete5'])
            pa_r = sum(1 for j in range(half) if val256_cases[j]['panel'] == 'A' and sr[offset + j]['complete5'])
            pb_r = sum(1 for j in range(half) if val256_cases[j]['panel'] == 'B' and sr[offset + j]['complete5'])
            pa_s = sum(1 for j in range(half) if val256_cases[j]['panel'] == 'A' and ss[offset + j]['complete5'])
            pb_s = sum(1 for j in range(half) if val256_cases[j]['panel'] == 'B' and ss[offset + j]['complete5'])
            qstr = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'])
            b_rel = sum(1 for i in idxs if sr[i]['ball_side_complete_except_recovery'])
            b_str = sum(1 for i in idxs if ss[i]['ball_side_complete_except_recovery'])
            bg = sum(1 for i in idxs if ordered[i]['jump'].get('body_landing'))
            rnet = sum(1 for i in idxs if ordered[i].get('robot_net_fault'))
            bnet = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'] and ordered[i].get('shuttle_net_contact'))
            loob = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'] and (not ordered[i].get('shuttle_net_contact')) and math.isfinite(ordered[i]['first_landing_m'][0]) and ordered[i]['first_landing_m'][0] > 4.0)
            woob = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'] and (not ordered[i].get('shuttle_net_contact')) and math.isfinite(ordered[i]['first_landing_m'][1]) and abs(ordered[i]['first_landing_m'][1]) > 1.0)
            low5 = sum(1 for i in idxs if sr[i]['ball_side_complete_except_recovery'] and (not ss[i]['ball_side_complete_except_recovery']))

            def bkt(cond):
                js = [j for j in range(half) if cond(j)]
                r_c = sum(1 for j in js if sr[offset + j]['complete5'])
                s_c = sum(1 for j in js if ss[offset + j]['complete5'])
                return r_c, s_c, len(js)

            nom_b = bkt(lambda j: zs_v[j] < 1.828 and ys_v[j] < 0.085 and fts_v[j] > 0.715)
            lf_l  = bkt(lambda j: zs_v[j] < 1.828 and ys_v[j] >= 0.085)
            lf_f  = bkt(lambda j: zs_v[j] < 1.828 and ys_v[j] < 0.085 and fts_v[j] <= 0.715)
            hz_b  = bkt(lambda j: 1.828 <= zs_v[j] < 1.850)
            ext_b = bkt(lambda j: zs_v[j] >= 1.850)
            return dict(
                rel=rel_c5, str=str_c5, pa_r=pa_r, pb_r=pb_r, pa_s=pa_s, pb_s=pb_s,
                qstr=qstr, b_rel=b_rel, b_str=b_str, loob=loob, woob=woob, bnet=bnet, low5=low5, bg=bg, rnet=rnet,
                nom=f'{nom_b[0]}/{nom_b[2]}({nom_b[1]})',
                lf_l=f'{lf_l[0]}/{lf_l[2]}({lf_l[1]})',
                lf_f=f'{lf_f[0]}/{lf_f[2]}({lf_f[1]})',
                hz=f'{hz_b[0]}/{hz_b[2]}({hz_b[1]})',
                ext=f'{ext_b[0]}/{ext_b[2]}({ext_b[1]})',
                rk_nom=nom_b[0] + 0.85 * nom_b[1],
                rk_lf=(lf_l[0] + lf_f[0]) + 0.85 * (lf_l[1] + lf_f[1]),
                rk_hz=hz_b[0] + 0.85 * hz_b[1],
                rk_ext=ext_b[0] + 0.85 * ext_b[1],
            )

        an, am = summ(0), summ(half)
        rk_comb = (
            0.60 * (am['rel'] + 0.85 * am['str'] - 2.5 * am['rnet'])
            + 0.40 * (an['rel'] + 0.85 * an['str'] - 2.5 * an['rnet'])
        )
        rk_per = {
            k: round(0.60 * am[f'rk_{k}'] + 0.40 * an[f'rk_{k}'], 2)
            for k in ('nom', 'lf', 'hz', 'ext')
        }
        res = dict(
            tag=tag, half=half, dt_s=round(time.perf_counter() - t_ev, 1),
            native=an, move=am, rk_comb=round(rk_comb, 2), rk_per_reg=rk_per, bms=bms_v,
        )
        print(
            f"\n[Step28 DUAL EVAL {tag:8s}] ({res['dt_s']}s) score={res['rk_comb']} | BMS={bms_v['bms_69soc_safe_count']}/{lanes}({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)\n"
            f"  MOVE  : REL={am['rel']:3d}/{half} ({100*am['rel']/half:5.2f}%) [A={am['pa_r']} B={am['pb_r']}] | STR={am['str']:3d}/{half} ({100*am['str']/half:5.2f}%) | q={am['qstr']} br={am['b_rel']} lob={am['loob']} bnet={am['bnet']} low5={am['low5']} bg={am['bg']} rn={am['rnet']}\n"
            f"          nom={am['nom']} lf_l={am['lf_l']} lf_f={am['lf_f']} hz={am['hz']} ext={am['ext']}\n"
            f"  NATIVE: REL={an['rel']:3d}/{half} ({100*an['rel']/half:5.2f}%) [A={an['pa_r']} B={an['pb_r']}] | STR={an['str']:3d}/{half} ({100*an['str']/half:5.2f}%) | q={an['qstr']} br={an['b_rel']} lob={an['loob']} bnet={an['bnet']} low5={an['low5']} bg={an['bg']} rn={an['rnet']}\n"
            f"          nom={an['nom']} lf_l={an['lf_l']} lf_f={an['lf_f']} hz={an['hz']} ext={an['ext']}",
            flush=True,
        )
        return res

    # === 5. Initial Baseline Eval & Training Loop ===
    K_blk = 5
    iter_logs, val_history = [], []
    if args.skip_init_eval:
        best_val = None
        best_comb = -1e9
        best_per_reg = {k: -1e9 for k in ('nom', 'lf', 'hz', 'ext')}
    else:
        best_val = eval_dual('init00')
        val_history.append(best_val)
        best_comb = best_val['rk_comb']
        best_per_reg = dict(best_val['rk_per_reg'])
        save_ckpt(args.output / 'step28_best_combined.pt', dict(stage='init00', val=best_val))
        for k in ('nom', 'lf', 'hz', 'ext'):
            save_ckpt(args.output / f'step28_best_{k}.pt', dict(stage='init00', val=best_val))

    n_srv = lanes // 4
    n_srv_map = {k: (s1 - s0) // 4 for k, (s0, s1) in SLICE_MAP.items()}

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_it = time.perf_counter()
        s_nom, nh_nom = sample_reg('nom', n_srv_map['nom'], draw_nom, it, 9610000)
        s_lf,  nh_lf  = sample_reg('lf',  n_srv_map['lf'],  draw_lf,  it, 9620000)
        s_hz,  nh_hz  = sample_reg('hz',  n_srv_map['hz'],  draw_hz,  it, 9630000)
        s_ext, nh_ext = sample_reg('ext', n_srv_map['ext'], draw_ext, it, 9640000)
        serves = s_nom + s_lf + s_hz + s_ext
        assert len(serves) == n_srv
        cases_t = [c for c in serves for _ in range(4)]
        wide_flags = [case_wide_y(c) for c in cases_t]

        # Mix 3 start modes evenly within every regime slice:
        #   mode 0 (1/3): Native (bit-exact to step10d)
        #   mode 1 (1/3): Clean Move (0-noise -> RunInBridge v4 -> handoff at tick 215)
        #   mode 2 (1/3): Perturbed Move (dx in [-0.08,+0.06], dy in [-0.08,+0.08], dyaw in [-8,+8] deg)
        mode_srv = np.array([(g + it) % 3 for g in range(n_srv)], dtype=np.int64)
        native_srv = (mode_srv == 0)
        pert_srv = (mode_srv == 2)
        native_t = np.repeat(native_srv, 4)

        # Pure uniform small perturbations (avoid make_small_range_reset_noise's hardcoded 0.45m first-12 lanes)
        # so 100% of perturbed-move lanes settle into RunInBridge v4 and finish j_clock>=3.60s inside train_max_ticks!
        rr_p = np.random.default_rng(args.seed + 7919 * (it + 1))
        root_xy = np.zeros((n_srv, 2), dtype=np.float32)
        root_xy[pert_srv, 0] = rr_p.uniform(-0.07, 0.06, size=int(pert_srv.sum())).astype(np.float32)
        root_xy[pert_srv, 1] = rr_p.uniform(-0.07, 0.07, size=int(pert_srv.sum())).astype(np.float32)
        root_yaw = np.zeros((n_srv,), dtype=np.float32)
        root_yaw[pert_srv] = np.deg2rad(rr_p.uniform(-7.0, 7.0, size=int(pert_srv.sum()))).astype(np.float32)
        jq_p = np.zeros((n_srv, 18), dtype=np.float32)
        jq_p[pert_srv, :12] = rr_p.uniform(-0.03, 0.03, size=(int(pert_srv.sum()), 12)).astype(np.float32)
        jv_p = np.zeros((n_srv, 18), dtype=np.float32)
        noise_t = {
            'root_xy_m': np.repeat(root_xy, 4, axis=0),
            'root_yaw_rad': np.repeat(root_yaw, 4, axis=0),
            'joint_position_rad': np.repeat(jq_p, 4, axis=0),
            'joint_velocity_rad_s': np.repeat(jv_p, 4, axis=0),
        }
        configure_lanes(cases_t, native_t, noise_t)

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for r in regs.values():
            r['opt_a'].param_groups[0]['lr'] = r['lr_a0'] * lr_mult

        # Calibrated strike exploration sigma (gentler on legs, focused on 6D arm + slight leg polish)
        sig_scale = 1.0 - 0.50 * frac
        sig_vec = torch.tensor([0.060] * 12 + [0.145] * 6, device=device) * sig_scale

        p_obs = reset_clean()
        cursor_rec = len(env.rally_records)
        cursor_cnt = len(env.contact_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rn = torch.zeros(lanes, dtype=torch.bool, device=device)
        min_dist = torch.full((lanes,), 9.9, device=device)
        peak_arm_r = torch.zeros(lanes, device=device)

        rng = torch.Generator(device=device).manual_seed(args.seed + 918273 * (it + 1))

        # Per-lane j_clock-aligned 14 strike blocks (k = 0..13 for j_clock in [2.38, 3.08), K_blk = 5 ticks)!
        B_MAX = 14
        blk_obs = torch.zeros((B_MAX, lanes, 794), dtype=torch.float32)
        blk_meta = torch.zeros((B_MAX, lanes, 3), dtype=torch.float32)
        blk_u0 = torch.zeros((B_MAX, lanes, 18), dtype=torch.float32)
        blk_z = torch.zeros((B_MAX, lanes, 18), dtype=torch.float32)
        blk_gm = torch.zeros((B_MAX, lanes, 18), dtype=torch.bool)
        blk_rew = torch.zeros((B_MAX, lanes), dtype=torch.float32)
        blk_mask = torch.zeros((B_MAX, lanes), dtype=torch.bool)

        # Pre-draw all 14 blocks' antithetic noise per 4-lane serve group so every lane gets exact antithetic pairs!
        z1_all = torch.randn((B_MAX, n_srv, 18), generator=rng, device=device).clamp(-2.3, 2.3)
        z2_all = torch.randn((B_MAX, n_srv, 18), generator=rng, device=device).clamp(-2.3, 2.3)
        eps_table = torch.zeros((B_MAX, lanes, 18), device=device)
        eps_table[:, 1::4] = z1_all * sig_vec[None, None, :]
        eps_table[:, 2::4] = -z1_all * sig_vec[None, None, :]
        eps_table[:, 3::4] = z2_all * sig_vec[None, None, :]

        recorded_blk = torch.zeros((B_MAX, lanes), dtype=torch.bool, device=device)
        cur_blk_id = torch.full((lanes,), -1, dtype=torch.long, device=device)

        def explore_fn(jobs, rg, jc, lrt, mu, in_jump):
            jc_tick = torch.round(jc * 100.0).long()
            in_win = in_jump & (jc_tick >= 238) & (jc_tick < 308)
            is_rec = (rg.reshape(-1) > 0.5)
            bid = ((jc_tick - 238) // K_blk).clamp(0, B_MAX - 1)
            cur_blk_id.copy_(torch.where(in_win, bid, torch.full_like(bid, -1)))
            if not bool(in_win.any()):
                return mu

            gate_a = actor_nom.approach_action_gate(jobs)
            w_hz, w_ext, w_lf = eval_actor.compute_weights(device, lanes)
            w_reg = torch.zeros(lanes, device=device, dtype=jobs.dtype)
            a, b = SLICE_MAP['nom']; w_reg[a:b] = (1.0 - w_hz[a:b]) * (1.0 - w_lf[a:b])
            a, b = SLICE_MAP['lf'];  w_reg[a:b] = (1.0 - w_hz[a:b]) * w_lf[a:b]
            a, b = SLICE_MAP['hz'];  w_reg[a:b] = w_hz[a:b] * (1.0 - w_ext[a:b])
            a, b = SLICE_MAP['ext']; w_reg[a:b] = w_hz[a:b] * w_ext[a:b]

            eff_gate = gate_a * w_reg[:, None] * (~is_rec)[:, None].float() * in_win[:, None].float()
            g_active = (eff_gate > 0.05) & (w_reg[:, None] > 0.15)

            norm_x = norm_mod(jobs)
            u_app0 = torch.empty((lanes, 18), device=device, dtype=jobs.dtype)
            app_sc = torch.empty((lanes, 18), device=device, dtype=jobs.dtype)
            for rn, (s0, s1) in SLICE_MAP.items():
                u_app0[s0:s1] = regs[rn]['app'](norm_x[s0:s1])
                app_sc[s0:s1] = regs[rn]['app_scale']

            lane_idx = torch.arange(lanes, device=device)
            cur_eps = eps_table[bid, lane_idx]
            # Record snapshot on the FIRST tick a lane enters each strike block `bid`!
            need_rec = in_win & (~recorded_blk[bid, lane_idx])
            if bool(need_rec.any()):
                r_ids = torch.where(need_rec)[0]
                r_bids = bid[r_ids]
                recorded_blk[r_bids, r_ids] = True
                alive_now = ep0_active[r_ids] & (~prev_bg[r_ids]) & (~prev_rn[r_ids]) & g_active[r_ids].any(dim=-1)
                t_frac = ((jc_tick[r_ids].float() - 238.0) / 70.0).clamp(0.0, 1.0)
                meta_r = torch.stack([t_frac, env.rally.had_contact[r_ids].float(), env.native_lane[r_ids].float()], dim=-1)
                r_ids_c = r_ids.cpu(); r_bids_c = r_bids.cpu()
                blk_obs[r_bids_c, r_ids_c] = jobs[r_ids].cpu()
                blk_meta[r_bids_c, r_ids_c] = meta_r.cpu()
                blk_u0[r_bids_c, r_ids_c] = u_app0[r_ids].cpu()
                blk_z[r_bids_c, r_ids_c] = (u_app0[r_ids] + cur_eps[r_ids]).cpu()
                blk_gm[r_bids_c, r_ids_c] = g_active[r_ids].cpu()
                blk_mask[r_bids_c, r_ids_c] = alive_now.cpu()

            alive_step = ep0_active & (~prev_bg) & (~prev_rn) & in_win
            eps_applied = cur_eps * eff_gate * app_sc * alive_step[:, None].float()
            return mu + eps_applied

        for r in regs.values():
            r['actor'].eval()
        with torch.inference_mode():
            for tick in range(args.train_max_ticks):
                if stop_request['signal']:
                    break
                act, _, _, jc, _, in_jump = control_step(p_obs, explore_fn=explore_fn)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                sn = env.step_snap
                push_m = in_jump & ep0_active & (jc >= 2.00 - 1e-5)
                if bool(push_m.any()):
                    bms_guard.update(sn['applied_torque'], active_mask=push_m)
                    arm_r = (sn['applied_torque'][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)
                    peak_arm_r = torch.where(push_m, torch.maximum(peak_arm_r, arm_r), peak_arm_r)

                in_flight = ep0_active & in_jump & sn['in_flight']
                d_br = sn['d_br']
                min_dist = torch.where(in_flight, torch.minimum(min_dist, d_br), min_dist)

                cur_bg = sn['body'] & ep0_active & in_jump
                cur_rn = sn['net'] & ep0_active
                new_bg = cur_bg & (~prev_bg)
                new_rn = cur_rn & (~prev_rn)
                prev_bg |= cur_bg; prev_rn |= cur_rn

                has_b = cur_blk_id >= 0
                if bool(has_b.any()):
                    h_ids = torch.where(has_b)[0]
                    h_bids = cur_blk_id[h_ids]
                    r_prox = torch.where(in_flight[h_ids], 0.25 * torch.exp(-(d_br[h_ids] / 0.20).square()), torch.zeros_like(d_br[h_ids]))
                    step_r = r_prox - 28.0 * new_bg[h_ids].float() - 45.0 * new_rn[h_ids].float()
                    blk_rew[h_bids.cpu(), h_ids.cpu()] += step_r.cpu()

                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw; ep0_active[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec) == lanes:
                    break

        ordered_raw, cnt_map = flush_ep0(first_rec, cursor_rec, cursor_cnt)
        min_d_cpu = min_dist.cpu().tolist()
        arm_pk_cpu = peak_arm_r.cpu().tolist()

        # Sharpened PB Long-OOB (`loob`) + Strict Depth (`low5`) Terminal Reward
        term_rews = torch.zeros(lanes, device=device)
        sc_rels, sc_strs = [], []
        for ln in range(lanes):
            raw = ordered_raw[ln]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            sc_rels.append(sr); sc_strs.append(ss)
            sm_m = signed_string_margin(cnt_map.get(ln))
            qstr = 1.0 if sr['qualified_airborne_string_contact'] else 0.0
            b_rel = 1.0 if sr['ball_side_complete_except_recovery'] else 0.0
            b_str = 1.0 if ss['ball_side_complete_except_recovery'] else 0.0
            bg = 1.0 if raw['jump'].get('body_landing') else 0.0
            rnet = 1.0 if raw.get('robot_net_fault') else 0.0
            bnet = 1.0 if (qstr > 0.5 and raw.get('shuttle_net_contact')) else 0.0
            sm_t = max(-1.5, min(1.0, float(sm_m) / 0.034)) if (sm_m is not None and math.isfinite(sm_m)) else -1.5
            court_p = 0.0
            if qstr > 0.5 and bnet < 0.5:
                land = raw.get('first_landing_m')
                if land and math.isfinite(land[0]) and math.isfinite(land[1]):
                    lx, ly = float(land[0]), float(land[1])
                    ly_lim = 0.94 if wide_flags[ln] else 0.85
                    court_p = (
                        -14.0 * max(0.0, lx - 3.40)
                        - 26.0 * max(0.0, lx - 3.85)
                        - 8.5 * max(0.0, abs(ly) - ly_lim)
                        - 5.5 * max(0.0, 2.38 - lx)
                    )
            dist_p = 0.0 if (qstr > 0.5 or raw.get('frame_hit')) else -15.0 * max(0.0, min(0.45, min_d_cpu[ln] - 0.03))
            arm_p = -0.25 * max(0.0, arm_pk_cpu[ln] - 2.3)
            term_rews[ln] = (
                30.0 * b_rel * (1.0 - bg) + 18.0 * b_str * (1.0 - bg)
                + 16.0 * b_rel + 12.0 * b_str + 11.0 * qstr
                + 4.5 * sm_t + court_p + dist_p + arm_p - 22.0 * bnet - 28.0 * bg - 45.0 * rnet
            )

        # Hard-pool mining strictly from training serves (zero val/FIXED128 overlap)
        for rname, s_list, (s0, _) in (('nom', s_nom, SLICE_MAP['nom']), ('lf', s_lf, SLICE_MAP['lf']),
                                       ('hz', s_hz, SLICE_MAP['hz']), ('ext', s_ext, SLICE_MAP['ext'])):
            hp = hard_pools[rname]
            for si, c_s in enumerate(s_list):
                ln0 = s0 + 4 * si
                cid = c_s['case_id']
                ok_r = sc_rels[ln0]['ball_side_complete_except_recovery'] and (not ordered_raw[ln0]['jump'].get('body_landing'))
                ok_s = sc_strs[ln0]['ball_side_complete_except_recovery']
                if ok_r and ok_s:
                    hp.pop(cid, None)
                elif (not ok_r) and len(hp) < 100:
                    hp[cid] = c_s

        # === 6. Four Independent Pure-Approach Masked Trust-Region PPO Updates ===
        t_obs_all = blk_obs.to(device); t_meta_all = blk_meta.to(device)
        t_u0_all = blk_u0.to(device); t_z_all = blk_z.to(device)
        t_gm_all = blk_gm.to(device); t_rews_all = blk_rew.to(device); t_mask_all = blk_mask.to(device)

        kls_out = {}
        for rname, (s0, s1) in SLICE_MAP.items():
            n_l = s1 - s0
            n_grp = n_l // 4
            r = regs[rname]
            t_obs = t_obs_all[:, s0:s1]
            t_meta = torch.nan_to_num(t_meta_all[:, s0:s1], nan=0.0, posinf=2.0, neginf=0.0)
            t_u0 = t_u0_all[:, s0:s1]; t_z = t_z_all[:, s0:s1]; t_gm = t_gm_all[:, s0:s1]
            t_rews = torch.nan_to_num(t_rews_all[:, s0:s1].clone(), nan=0.0, posinf=0.0, neginf=0.0)
            t_mask = t_mask_all[:, s0:s1]
            tr_r = term_rews[s0:s1]

            last_idx = torch.zeros(n_l, dtype=torch.long, device=device)
            has_any = t_mask.any(dim=0)
            for t in range(B_MAX):
                last_idx = torch.where(t_mask[t], torch.full_like(last_idx, t), last_idx)
            t_rews[last_idx, torch.arange(n_l, device=device)] += torch.where(has_any, tr_r, torch.zeros_like(tr_r))

            gamma, gae_lam = 0.99, 0.95
            rets = torch.zeros((B_MAX, n_l), device=device)
            running = torch.zeros(n_l, device=device)
            for t in range(B_MAX - 1, -1, -1):
                running = torch.where(t_mask[t], t_rews[t] + gamma * running, running)
                rets[t] = running
            g_base = rets.view(B_MAX, n_grp, 4).mean(dim=2, keepdim=True).expand(B_MAX, n_grp, 4).reshape(B_MAX, n_l)
            res_tgt = rets - g_base

            with torch.no_grad():
                t_norm = norm_mod(t_obs.reshape(-1, 794)).view(B_MAX, n_l, 794)
                vals = r['critic'](t_norm.reshape(-1, 794), t_meta.reshape(-1, 3)).view(B_MAX, n_l) * t_mask.float()
            adv = torch.zeros((B_MAX, n_l), device=device)
            gae = torch.zeros(n_l, device=device)
            for t in range(B_MAX - 1, -1, -1):
                v_next = vals[t + 1] if (t + 1 < B_MAX) else torch.zeros(n_l, device=device)
                r_cent = t_rews[t] - t_rews[t].view(n_grp, 4).mean(dim=1, keepdim=True).expand(n_grp, 4).reshape(n_l)
                delta = r_cent + gamma * v_next * (t_mask[t + 1].float() if t + 1 < B_MAX else 0.0) - vals[t]
                gae = torch.where(t_mask[t], delta + gamma * gae_lam * gae, torch.zeros_like(gae))
                adv[t] = gae

            c_idx = t_mask.reshape(-1)
            if int(c_idx.sum().item()) >= 64:
                cn, cm, ct = t_norm.reshape(-1, 794)[c_idx], t_meta.reshape(-1, 3)[c_idx], res_tgt.reshape(-1)[c_idx]
                for _ in range(4):
                    pc = torch.randperm(len(cn), device=device)
                    for s_i in range(0, len(cn), 512):
                        mb = pc[s_i:s_i + 512]
                        r['opt_c'].zero_grad(set_to_none=True)
                        F.smooth_l1_loss(r['critic'](cn[mb], cm[mb]), ct[mb]).backward()
                        torch.nn.utils.clip_grad_norm_(r['critic'].parameters(), 2.0)
                        r['opt_c'].step()

            exp_mask = t_mask.clone()
            exp_mask[:, 0::4] = False
            f_idx = exp_mask.reshape(-1)
            n_f = int(f_idx.sum().item())
            if n_f < 64:
                kls_out[rname] = 0.0
                continue
            f_norm = t_norm.reshape(-1, 794)[f_idx]
            f_u0 = t_u0.reshape(-1, 18)[f_idx]
            f_z = t_z.reshape(-1, 18)[f_idx]
            f_gm = t_gm.reshape(-1, 18)[f_idx].float()
            f_sig = sig_vec[None, :].expand(n_f, 18)
            f_adv = torch.nan_to_num(adv.reshape(-1)[f_idx], nan=0.0, posinf=0.0, neginf=0.0)
            f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)

            with torch.no_grad():
                logp_old = -0.5 * (((f_z - f_u0) / f_sig).square() * f_gm).sum(-1)
                tot_dims = float(f_gm.sum().clamp_min(1.0).item())

            r['actor'].train()
            app_m = r['app']
            sd_start = [prm.detach().clone() for prm in r['ap']]

            def kl_a():
                with torch.no_grad():
                    u_c = app_m(f_norm)
                    return float((((u_c - f_u0) / f_sig).square() * f_gm).sum().item()) / (2.0 * tot_dims)

            assert kl_a() < 1e-4, f'Nonzero initial KL on {rname}: {kl_a():.6f}'

            stop_kl = False
            for _ep in range(6):
                perm_p = torch.randperm(n_f, device=device)
                for mb_i, s_i in enumerate(range(0, n_f, 512)):
                    mb = perm_p[s_i:s_i + 512]
                    r['opt_a'].zero_grad(set_to_none=True)
                    u_new = app_m(f_norm[mb])
                    logp_new = -0.5 * (((f_z[mb] - u_new) / f_sig[mb]).square() * f_gm[mb]).sum(-1)
                    ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                    loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()
                    loss_sat = 0.02 * ((u_new.abs() - 1.10).relu().square() * f_gm[mb]).mean()
                    loss_tot = loss_ppo + loss_sat
                    if not torch.isfinite(loss_tot):
                        stop_kl = True; break
                    loss_tot.backward()
                    torch.nn.utils.clip_grad_norm_(r['ap'], 0.5)
                    r['opt_a'].step()
                    if ((mb_i + 1) % 2 == 0) and (kl_a() >= r['kl_target']):
                        stop_kl = True; break
                if stop_kl or (kl_a() >= r['kl_target']):
                    break

            ckl = kl_a()
            if not math.isfinite(ckl):
                with torch.no_grad():
                    for prm, p0 in zip(r['ap'], sd_start):
                        prm.copy_(p0)
                ckl = 0.0
            halv = 0
            while ckl > r['kl_hard'] and halv < 10:
                with torch.no_grad():
                    for prm, p0 in zip(r['ap'], sd_start):
                        prm.lerp_(p0, 0.5)
                halv += 1
                ckl = kl_a()
            kls_out[rname] = round(ckl, 4)
            r['actor'].eval()
        assert_frozen()

        def ds(rname: str):
            s0, s1 = SLICE_MAP[rname]
            ids = list(range(s0, s1, 4))
            ok = sum(1 for i in ids if sc_rels[i]['ball_side_complete_except_recovery'] and (not ordered_raw[i]['jump'].get('body_landing')))
            q = sum(1 for i in ids if sc_rels[i]['qualified_airborne_string_contact'])
            br = sum(1 for i in ids if sc_rels[i]['ball_side_complete_except_recovery'])
            lo = sum(1 for i in ids if sc_rels[i]['qualified_airborne_string_contact'] and (not ordered_raw[i].get('shuttle_net_contact')) and math.isfinite(ordered_raw[i]['first_landing_m'][0]) and ordered_raw[i]['first_landing_m'][0] > 4.0)
            bg = sum(1 for i in ids if ordered_raw[i]['jump'].get('body_landing'))
            return f'{ok}/{len(ids)}(q={q},br={br},lob={lo},bg={bg})'

        def dm(mval: int):
            ids = [4 * g for g in range(n_srv) if int(mode_srv[g]) == mval]
            ok = sum(1 for i in ids if sc_rels[i]['ball_side_complete_except_recovery'] and (not ordered_raw[i]['jump'].get('body_landing')))
            arr = sum(1 for i in ids if (ordered_raw[i].get('move_stage') or {}).get('move_arrived', True))
            return f'{ok}/{len(ids)}(arr={arr})'

        bms_it = bms_guard.summary_dict()
        row = dict(
            iter=it, dt_s=round(time.perf_counter() - t_it, 1),
            det_reg={k: ds(k) for k in ('nom', 'lf', 'hz', 'ext')},
            det_mode=dict(nat=dm(0), mv0=dm(1), mvp=dm(2)),
            kl=kls_out, hp_len={k: len(hard_pools[k]) for k in ('nom', 'lf', 'hz', 'ext')},
            bms_pk=bms_it['peak_sum12_tau_nm'], bms_ms=bms_it['max_cont_gt230nm_ms'],
        )
        iter_logs.append(row)
        print(
            f"[Step28 it={it:02d}/{args.iterations-1}] ({row['dt_s']:.1f}s) BMS={row['bms_pk']}Nm({row['bms_ms']}ms) kl={kls_out} | modes={row['det_mode']}\n"
            f"  DET: nom={row['det_reg']['nom']} lf={row['det_reg']['lf']} hz={row['det_reg']['hz']} ext={row['det_reg']['ext']}",
            flush=True,
        )
        save_ckpt(args.output / f'iter_{it:02d}.pt', row)

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_dual(f'iter{it:02d}')
            val_history.append(vres)
            if vres['rk_comb'] > best_comb:
                best_comb, best_val = vres['rk_comb'], vres
                save_ckpt(args.output / 'step28_best_combined.pt', dict(stage=f'iter{it:02d}', val=vres))
                print(f"  >>> NEW BEST Step28 COMBINED @ iter {it:02d}: score={vres['rk_comb']} | MOVE={vres['move']['rel']}/{vres['half']}({vres['move']['str']}) NAT={vres['native']['rel']}/{vres['half']}({vres['native']['str']})", flush=True)
            for k in ('nom', 'lf', 'hz', 'ext'):
                if vres['rk_per_reg'][k] > best_per_reg[k]:
                    best_per_reg[k] = vres['rk_per_reg'][k]
                    save_ckpt(args.output / f'step28_best_{k}.pt', dict(stage=f'iter{it:02d}', val=vres))
                    print(f"    * NEW BEST regime [{k}] @ iter {it:02d}: rk={vres['rk_per_reg'][k]}", flush=True)

        write_json(args.output / 'progress_summary.json', dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4),
            best_val=best_val, best_per_reg=best_per_reg,
            val_history=val_history, iter_logs=iter_logs,
        ))

    print(f"\n=== [STEP 28 DONE] best={best_val} ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
