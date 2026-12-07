#!/usr/bin/env python3
"""Step 23: 100% Uninterrupted (tick 0 -> 370 / 805, ZERO snapshot!) Real-16kHz-PhysX
Co-Adaptation of `T5`'s Surgical Directed Oblique Jump across All Hard Outer Regimes
(Left-Wide `dy > +0.085m` + Fast-Ball `ev_t < 2.715s` + Mid-High-Z `1.802..1.830m` + Extreme-High-Z `> 1.830m`).

Starts 100.000000% BIT-EXACT from `Step 22B` champion `T5`
(`val256_strict: 227/256 = 88.67% REL, 199/256 = 77.73% STR, rnet=0, bg=6`;
 `FIXED128:      102/128 = 79.69% REL,  93/128 = 72.66% STR, ball_norec=4, loob=7`):
  - `actor_nom` (`V37App + S10cRec`, nominal center `dz<=0.022 & dy<=0.085 & ev_t>=2.715`): 100% BIT-FROZEN!
  - Legs (`0:12`), `S10cRec`, `release_arm_reference`, `T5` `SurgicalOblique` takeoff, and `AdaptCatchKd (0.50->0.80->1.45)`:
    100% BIT-FROZEN!
  - Jointly co-adapts ONLY the arm approach layers (`12:18`) of the 3 causal outer specialists:
      1) `actor_lf_specialist` (init from `V37App`): Left-Wide Oblique Jump + Fast-Ball 22ms Early Trigger
      2) `actor_highz_specialist` (init from `CleanSoup134`): Mid-High-Z (1.802..1.830m) + Left/Fast High-Z
      3) `actor_ext_highz_specialist` (init from `S19BEMA`): Extreme-High-Z (>1.830m) + Backward Oblique Jump
  - Strictly disjoint fresh outer serves (0 overlap with FIXED128, INDEPENDENT512, val256_strict, val256_rec).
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
APP_SCRIPTS = Path('/home/autodrive/supermimic_e1_v2_approach_scale/scripts')
for _p in (str(HERE), str(REC_ROOT), str(REC_ROOT / 'scripts'), str(APP_SCRIPTS)):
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


def compute_outer_coadapt_reward(
    sc_rel: dict,
    sc_str: dict,
    raw_ep: dict,
    sm_m: float | None,
    loc_z_m: float | None,
    min_dist_m: float,
    is_wide_y: bool,
    had_bg: bool,
    min_roll_deg: float,
    max_pitch_deg: float,
) -> float:
    """Official `score_terminal_episode`-aligned reward emphasizing qstr, in-bounds downward smash, and rnet=0."""
    qstr = 1.0 if sc_rel['qualified_airborne_string_contact'] else 0.0
    rnet = 1.0 if raw_ep.get('robot_net_fault') else 0.0
    bnet = 1.0 if (qstr > 0.5 and raw_ep.get('shuttle_net_contact')) else 0.0
    ball_rel = 1.0 if sc_rel['ball_side_complete_except_recovery'] else 0.0
    ball_str = 1.0 if sc_str['ball_side_complete_except_recovery'] else 0.0

    v = raw_ep.get('outgoing_velocity_mps') or [float('nan')] * 3
    spd = math.hypot(*v) if all(map(math.isfinite, v)) else 0.0
    vz = float(v[2]) if (len(v) > 2 and math.isfinite(v[2])) else 1.0

    sm_t = max(-1.6, min(1.0, float(sm_m) / 0.034)) if (sm_m is not None and math.isfinite(sm_m)) else -1.6
    rim_pen = 0.0
    if loc_z_m is not None and math.isfinite(loc_z_m):
        rim_pen = (
            -2.60 * max(0.0, float(loc_z_m) - 0.058) / 0.040
            - 1.20 * max(0.0, -0.048 - float(loc_z_m)) / 0.045
        )

    ly_lim = 0.94 if is_wide_y else 0.84
    spd_lim = 4.95 if is_wide_y else 5.22
    spd_w = 2.60 if is_wide_y else 4.40
    vz_w = 2.40 if is_wide_y else 3.80

    spd_term = 0.0
    court_pen = 0.0
    if qstr > 0.5:
        spd_term = (
            1.60 * max(-1.2, min(1.0, (spd - 4.45) / 0.80))
            - spd_w * max(0.0, spd_lim - spd)
            - vz_w * max(0.0, vz + 1.22)
        )
        land = raw_ep.get('first_landing_m')
        if land and math.isfinite(land[0]) and math.isfinite(land[1]):
            lx, ly = float(land[0]), float(land[1])
            court_pen = (
                -8.50 * max(0.0, lx - 3.45)
                - 15.00 * max(0.0, lx - 3.78)
                - 4.00 * max(0.0, abs(ly) - ly_lim)
                - 1.60 * max(0.0, 2.20 - lx)
            )
        nm = raw_ep.get('net_margin_m')
        if nm is not None and math.isfinite(nm):
            court_pen -= 3.20 * max(0.0, 0.105 - float(nm))

    had_c = bool(raw_ep.get('string_hit') or raw_ep.get('frame_hit') or (sm_m is not None))
    dist_pen = 0.0 if had_c else -3.50 * max(0.0, min(0.40, float(min_dist_m) - 0.05))

    stab_pen = (
        (-8.50 if had_bg else 0.0)
        - 2.20 * max(0.0, -min_roll_deg - 15.0) / 20.0
        - 1.50 * max(0.0, max_pitch_deg - 11.0) / 15.0
    )

    return float(
        16.00 * ball_rel
        + 8.50 * ball_str
        + 6.50 * qstr
        + 2.60 * sm_t
        + rim_pen
        + spd_term
        + court_pen
        + dist_pen
        + stab_pen
        - 26.00 * rnet
        - 8.00 * bnet
    )


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-ckpt', type=Path, default=HERE / 'step22b_triband_matched_val256/step22b_grand_champion.pt')
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--wm-warmstart', type=Path, default=HERE / 'step19b_uninterrupted_highz_run1/step19b_uninterrupted_highz_wm_cache.pt')
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--output', type=Path, default=HERE / 'step23_t5_oblique_outer_coadapt_run1')
    p.add_argument('--iterations', type=int, default=5)
    p.add_argument('--block-ticks', type=int, default=4)
    p.add_argument('--ball-max-ticks', type=int, default=370)
    p.add_argument('--wm-fit-steps', type=int, default=360)
    p.add_argument('--max-step-da', type=float, default=0.011)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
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

    from quadsmash.physics.full_racket_v4 import load_racket, string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, zero_panel_reset_noise, validate_sweep_contract,
    )
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
    from quadsmash.rl.supermimic_physical_dataset_v1 import STATE_FIELDS, encode_physical, decode_physical
    from quadsmash.rl.supermimic_physical_observation_v1 import capture_native_inputs
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1), inspect.getfile(SuperMimicEnvV1)

    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        apply_causal_posthit_landing_settle_kd,
        compute_directed_oblique_push_and_steer,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )
    from freeze_full_racket_protocol_v4 import incoming_cases
    from distill_native_approach import compute_delta_schedule
    from train_grpo_physx import reserved_case_ids
    from train_bptt_anchored import (
        ASSET_SHA, SL_START, SL_END, SL_LEN,
        ZeroAnchoredFullBodyDelta, compute_free_ball_traj, fk_from_flat49,
        build_frame69_from_s49, simulate_shuttle_flight_diff,
    )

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

    device = torch.device(args.physics_device)
    CAP_START, CAP_END = 200, 300
    DY_LF_LO = 0.085
    DY_LF_SPAN = 0.030
    FAST_LF_HI = 2.715
    FAST_LF_SPAN = 0.035

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
    val_rec_p = Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json')

    assert sha256_file(args.v33d_ckpt) == 'a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b'
    assert sha256_file(args.v37_ckpt) == 'db542764bf76cfb9038386f20d21ebf6512efe035a2aade986b322263239944d'

    # === 1. Strict Zero-Leakage Disjoint Outer-Regime Serve Samplers ===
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

    def draw_outer_serves(n_left: int, n_fast: int, n_midhz: int, n_exthz: int, seed_base: int) -> list[dict]:
        b_left, b_fast, b_mid, b_ext = [], [], [], []
        salt = 0
        while len(b_left) < n_left or len(b_fast) < n_fast or len(b_mid) < n_midhz or len(b_ext) < n_exthz:
            for pan, n_draw, off in (('B', 700, 1), ('A', 500, 2)):
                for c in incoming_cases(n_draw, seed_base + 10007 * salt + off, pan):
                    cid = c['case_id']
                    if cid in forb:
                        continue
                    po = c['prediction_only']
                    ip = po['intercept_position_m']
                    y_m, z_m = float(ip[1]), float(ip[2])
                    ft_s = float(po.get('flight_time_s', 0.75))
                    if z_m > 1.836 and len(b_ext) < n_exthz:
                        b_ext.append(c); forb.add(cid)
                    elif 1.805 <= z_m <= 1.836 and len(b_mid) < n_midhz:
                        b_mid.append(c); forb.add(cid)
                    elif z_m <= 1.815 and y_m >= 0.092 and len(b_left) < n_left:
                        b_left.append(c); forb.add(cid)
                    elif z_m <= 1.815 and ft_s <= 0.715 and len(b_fast) < n_fast:
                        b_fast.append(c); forb.add(cid)
                    if len(b_left) >= n_left and len(b_fast) >= n_fast and len(b_mid) >= n_midhz and len(b_ext) >= n_exthz:
                        break
            salt += 1
        return b_left[:n_left] + b_fast[:n_fast] + b_mid[:n_midhz] + b_ext[:n_exthz]

    wm_train256 = draw_outer_serves(64, 64, 64, 64, 1140000)
    assert len(wm_train256) == 256
    print(f'[Step23 Panels] 256 disjoint outer WM serves (64L/64F/64MidHZ/64ExtHZ) + untouched val256_strict. Forbidden={len(forb)}', flush=True)

    hard_pool: dict[str, dict] = {}

    def sample_iter_serves64(it_idx: int) -> tuple[list[dict], int]:
        hard_list = list(hard_pool.values())
        n_hard = min(20, len(hard_list))
        if n_hard > 0:
            rng_np = np.random.default_rng(args.seed + 81929 * (it_idx + 1))
            pick_idx = rng_np.choice(len(hard_list), size=n_hard, replace=False)
            chosen_hard = [hard_list[int(i)] for i in pick_idx]
        else:
            chosen_hard = []
        need = 64 - n_hard
        q1 = need // 4
        q2 = need // 4
        q3 = need // 4
        q4 = need - q1 - q2 - q3
        fresh = draw_outer_serves(q1, q2, q3, q4, 1160000 + 37117 * it_idx)
        assert len(chosen_hard) + len(fresh) == 64
        return chosen_hard + fresh, n_hard

    # === 2. Load T5 Base Checkpoint & Build Unified Uninterrupted 8.0s Env ===
    ck_t5 = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    mc_t5 = copy.deepcopy(ck_t5['metadata']['causal_highz_dual'])
    dj_t5 = copy.deepcopy(ck_t5['metadata']['directed_oblique_jump'])
    DZ_GATE_LO = float(mc_t5['dz_gate_lo'])
    DZ_GATE_SPAN = float(mc_t5['dz_gate_span'])
    DZ_EXT_LO = float(mc_t5['dz_ext_lo'])
    DZ_EXT_SPAN = float(mc_t5['dz_ext_span'])

    cb_warm = torch.load(args.wm_warmstart, map_location='cpu', weights_only=False)
    source_path = Path(ck_t5['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop('approach_ball_scoring', None)
    scoring_protocol_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_protocol_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    max_ticks_8s = int(round(cfg.episode_length_s / 0.01)) + 5

    class UninterruptedStep23Env(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = UninterruptedStep23Env(
        cfg, cases=wm_train256, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)
    rec_mode = resolve_contract(ck_t5)[0]['recovery_gate']

    def load_single_actor(sd: dict):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(sd, strict=True)
        a.configure_approach_gate(0.25)
        a.eval()
        for prm in a.parameters():
            prm.requires_grad_(False)
        return a

    def load_full_actor(ck: dict):
        a_nom = load_single_actor(ck['actor'])
        a_hz = load_single_actor(ck['actor_highz_specialist'])
        a_ext = load_single_actor(ck['actor_ext_highz_specialist'])
        a_lf = load_single_actor(ck['actor_lf_specialist']) if 'actor_lf_specialist' in ck else None
        mc = ck['metadata']['causal_highz_dual']
        return CausalHighZGatedDualActor(
            a_nom, a_hz, env,
            dz_gate_lo=float(mc['dz_gate_lo']),
            dz_gate_span=float(mc['dz_gate_span']),
            actor_ext_hz=a_ext,
            dz_ext_lo=float(mc['dz_ext_lo']),
            dz_ext_span=float(mc['dz_ext_span']),
            actor_lf=a_lf,
            dy_lf_lo=float(mc.get('dy_lf_lo', DY_LF_LO)),
            dy_lf_span=float(mc.get('dy_lf_span', DY_LF_SPAN)),
            fast_lf_hi=float(mc.get('fast_lf_hi', FAST_LF_HI)),
            fast_lf_span=float(mc.get('fast_lf_span', FAST_LF_SPAN)),
        )

    act_nom_ref = load_single_actor(ck_t5['actor'])
    act_t5_init = load_full_actor(ck_t5)
    mod_ref = act_nom_ref.actor
    obs_rec_norm = mod_ref.normalizer
    assert getattr(act_nom_ref, 'release_arm_reference', None) is not None, 'S10cRec must have release_arm_reference!'

    def compute_rec_term(actor_mod, norm_obs: torch.Tensor, p_obs: torch.Tensor, rg: torch.Tensor, release_time: torch.Tensor) -> torch.Tensor:
        mod = actor_mod.actor
        rec = mod.recovery(norm_obs)
        ref = getattr(actor_mod, 'release_arm_reference', None)
        if ref is not None:
            ready = p_obs[:, 775:776] - release_time.reshape(-1, 1) >= 0.04
            rec = torch.cat((rec[:, :12], torch.where(ready, rec[:, 12:], ref(norm_obs)[:, 12:])), dim=-1)
        return rg * rec * mod.recovery_scale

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

    def summarize_ball_records(raw_list: list[dict], contact_map: dict[int, dict]):
        n_tot = len(raw_list)
        st = dict(
            n=n_tot, ok=0, okA=0, okB=0, b_str=0, pa_str=0, pb_str=0,
            str=0, frm=0, rnet=0, bnet=0, loob=0, woob=0, low5=0, shlw_vz=0, bg_early=0, med_lz_mm=0.0,
        )
        lzs = []
        for idx_l, raw in enumerate(raw_list):
            sc_r = score_terminal_episode(raw, scoring_protocol_rel)
            sc_s = score_terminal_episode(raw, scoring_protocol_str)
            qstr = bool(sc_r['qualified_airborne_string_contact'])
            frm = bool(raw.get('frame_hit') and not qstr)
            rnet = bool(raw.get('robot_net_fault'))
            bnet = bool(qstr and raw.get('shuttle_net_contact'))
            b_rel = bool(sc_r['ball_side_complete_except_recovery'])
            b_str = bool(sc_s['ball_side_complete_except_recovery'])
            is_a = str(raw.get('case_id', '')).startswith('A-')
            land = raw.get('first_landing_m') or [float('nan')] * 3
            loob = bool(qstr and math.isfinite(land[0]) and float(land[0]) > 4.0)
            woob = bool(qstr and math.isfinite(land[1]) and abs(float(land[1])) > 1.0)
            v = raw.get('outgoing_velocity_mps') or [float('nan')] * 3
            spd = math.hypot(*v) if all(map(math.isfinite, v)) else 0.0
            if raw.get('body_ground_seen'):
                st['bg_early'] += 1
            _, lz = signed_string_margin_and_locz(contact_map.get(idx_l))
            if lz is not None:
                lzs.append(lz)
            st['str'] += int(qstr); st['frm'] += int(frm); st['rnet'] += int(rnet)
            st['bnet'] += int(bnet); st['loob'] += int(loob); st['woob'] += int(woob)
            st['ok'] += int(b_rel); st['b_str'] += int(b_str)
            if b_rel and not b_str:
                if spd < 5.0:
                    st['low5'] += 1
                else:
                    st['shlw_vz'] += 1
            if is_a:
                st['okA'] += int(b_rel); st['pa_str'] += int(b_str)
            else:
                st['okB'] += int(b_rel); st['pb_str'] += int(b_str)
        st['med_lz_mm'] = round(float(np.median(lzs) * 1000.0), 1) if lzs else 0.0
        return st

    def reset_clean_from_tick0(cases256: list[dict]):
        with torch.inference_mode():
            env.cases = list(cases256)
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs0, _ = wrapper.reset()
            bms_guard.reset()
            return env._sm_residual_controller.reference_controller, obs0['policy'].clone()

    def compute_live_band_weights(rc_live) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z0 = torch.zeros(lanes, device=device)
        dz = torch.where(rc_live.planned, rc_live.target_offset_world[:, 2], z0)
        dy = torch.where(rc_live.planned, rc_live.target_offset_world[:, 1], z0)
        ev_t = torch.where(rc_live.planned, rc_live.event_time, torch.full((lanes,), 2.75, device=device))
        w_hz = ((dz - DZ_GATE_LO) / max(DZ_GATE_SPAN, 1e-4)).clamp(0.0, 1.0)
        w_ext = ((dz - DZ_EXT_LO) / max(DZ_EXT_SPAN, 1e-4)).clamp(0.0, 1.0)
        w_left = ((dy - DY_LF_LO) / max(DY_LF_SPAN, 1e-4)).clamp(0.0, 1.0)
        w_fast = ((FAST_LF_HI - ev_t) / max(FAST_LF_SPAN, 1e-4)).clamp(0.0, 1.0)
        w_lf = torch.maximum(w_left, w_fast)
        c_nom = (1.0 - w_hz) * (1.0 - w_lf)
        c_lf = (1.0 - w_hz) * w_lf
        c_hz = w_hz * (1.0 - w_ext)
        c_ext = w_hz * w_ext
        return c_nom, c_lf, c_hz, c_ext

    def apply_t5_physics_and_oblique(rc_live, p_obs, rg, ep0_active, act_in):
        kp_l, kd_l, cf_l, leg_delta, _ = compute_directed_oblique_push_and_steer(
            rc_live, p_obs[:, 775], dj_t5, active_mask=ep0_active,
        )
        act_out = act_in
        if bool((leg_delta != 0.0).any()):
            act_out = act_in.clone()
            act_out[:, :12] = (act_out[:, :12] + leg_delta).clamp(-1.0, 1.0)
        kd_l = apply_causal_posthit_landing_settle_kd(
            kd_l, p_obs, p_obs[:, 775], rg, env.rally.release_time, mc_t5, active_mask=ep0_active, rc=rc_live,
        )
        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
        return act_out

    def flush_ep0_records(first_rec: dict[int, dict], cursor_rec: int, cursor_cnt: int):
        with torch.inference_mode():
            rem_ids = torch.tensor([i for i in range(lanes) if i not in first_rec], dtype=torch.long, device=device)
            if rem_ids.numel() > 0:
                env._inside_step = True
                try:
                    env.reset_time_outs[rem_ids] = True
                    env._reset_idx(rem_ids)
                finally:
                    env._inside_step = False
            else:
                env._flush_contact_log()
        for rec in env.rally_records[cursor_rec:]:
            ln = int(rec['env_id'])
            if rec.get('episode_index', 0) == 0 and ln not in first_rec:
                first_rec[ln] = rec
        assert len(first_rec) == lanes, f'Expected {lanes} ep0 records, got {len(first_rec)}'
        cnt_map: dict[int, dict] = {}
        for c_ent in env.contact_records[cursor_cnt:]:
            ln = int(c_ent['env_id'])
            if c_ent.get('episode_index', 0) == 0 and c_ent.get('first_racket_contact') and ln not in cnt_map:
                cnt_map[ln] = c_ent
        return [first_rec[i] for i in range(lanes)], cnt_map

    # === 3. Leg-Isolated 3-Specialist Arm Parameterization (100% Bit-Exact T5 at iter 0!) ===
    s_vec = torch.ones(794, dtype=torch.float32, device=device)
    s_vec[759:770] = 8.0
    s_vec[775] = 12.0

    st_nom = ck_t5['actor']
    st_hz0 = ck_t5['actor_highz_specialist']
    st_ext0 = ck_t5['actor_ext_highz_specialist']

    W0_leg = st_nom['actor.approach.0.weight'][:24].float().to(device).detach()
    b0_leg = st_nom['actor.approach.0.bias'][:24].float().to(device).detach()
    W2_leg = st_nom['actor.approach.2.weight'][:12, :24].float().to(device).detach()
    b2_leg = st_nom['actor.approach.2.bias'][:12].float().to(device).detach()
    W4_leg = st_nom['actor.approach.4.weight'][:12, :12].float().to(device).detach()
    b4_leg = st_nom['actor.approach.4.bias'][:12].float().to(device).detach()

    def extract_arm_pars(sd: dict, make_param: bool = True):
        vals = [
            (sd['actor.approach.0.weight'][24:].float().to(device) / s_vec[None, :]).clone(),
            sd['actor.approach.0.bias'][24:].float().to(device).clone(),
            sd['actor.approach.2.weight'][12:, 24:].float().to(device).clone(),
            sd['actor.approach.2.bias'][12:].float().to(device).clone(),
            sd['actor.approach.4.weight'][12:18, 12:].float().to(device).clone(),
            sd['actor.approach.4.bias'][12:18].float().to(device).clone(),
        ]
        return [nn.Parameter(v) for v in vals] if make_param else [v.detach() for v in vals]

    nom_arm_ref = extract_arm_pars(st_nom, make_param=False)
    pars_lf = extract_arm_pars(st_nom, make_param=True)
    pars_hz = extract_arm_pars(st_hz0, make_param=True)
    pars_ext = extract_arm_pars(st_ext0, make_param=True)

    ref_lf = [p_.detach().clone() for p_ in pars_lf]
    ref_hz = [p_.detach().clone() for p_ in pars_hz]
    ref_ext = [p_.detach().clone() for p_ in pars_ext]
    ema_lf = [p_.detach().clone() for p_ in pars_lf]
    ema_hz = [p_.detach().clone() for p_ in pars_hz]
    ema_ext = [p_.detach().clone() for p_ in pars_ext]
    all_arm_pars = pars_lf + pars_hz + pars_ext

    def arm_fwd(norm_x: torch.Tensor, ps_list) -> torch.Tensor:
        w0, b0, w2, b2, w4, b4 = ps_list
        return F.linear(F.elu(F.linear(F.elu(F.linear(norm_x * s_vec[None, :], w0, b0)), w2, b2)), w4, b4)

    def write_arm_pars_into_sd(base_sd: dict, ps_list) -> dict:
        w0, b0, w2, b2, w4, b4 = ps_list
        st = copy.deepcopy(base_sd)
        dt = st['actor.approach.0.weight'].dtype
        st['actor.approach.0.weight'][:24] = st_nom['actor.approach.0.weight'][:24].clone()
        st['actor.approach.0.weight'][24:] = (w0 * s_vec[None, :]).detach().cpu().to(dt)
        st['actor.approach.0.bias'][:24] = st_nom['actor.approach.0.bias'][:24].clone()
        st['actor.approach.0.bias'][24:] = b0.detach().cpu().to(dt)
        st['actor.approach.2.weight'].zero_()
        st['actor.approach.2.weight'][:12, :24] = st_nom['actor.approach.2.weight'][:12, :24].clone()
        st['actor.approach.2.weight'][12:, 24:] = w2.detach().cpu().to(dt)
        st['actor.approach.2.bias'][:12] = st_nom['actor.approach.2.bias'][:12].clone()
        st['actor.approach.2.bias'][12:] = b2.detach().cpu().to(dt)
        st['actor.approach.4.weight'].zero_()
        st['actor.approach.4.weight'][:12, :12] = st_nom['actor.approach.4.weight'][:12, :12].clone()
        st['actor.approach.4.weight'][12:18, 12:] = w4.detach().cpu().to(dt)
        st['actor.approach.4.bias'][:12] = st_nom['actor.approach.4.bias'][:12].clone()
        st['actor.approach.4.bias'][12:18] = b4.detach().cpu().to(dt)
        for k in st:
            if not k.startswith('actor.approach.'):
                assert torch.equal(st[k], st_nom[k]), f'Mutated frozen key {k}'
        assert torch.equal(st['actor.approach.4.weight'][:12], st_nom['actor.approach.4.weight'][:12])
        return st

    def pack_step23_ckpt(ps_lf, ps_hz, ps_ext, meta: dict) -> dict:
        ck_o = copy.deepcopy(ck_t5)
        ck_o['actor'] = copy.deepcopy(st_nom)
        ck_o['actor_lf_specialist'] = write_arm_pars_into_sd(st_nom, ps_lf)
        ck_o['actor_highz_specialist'] = write_arm_pars_into_sd(st_hz0, ps_hz)
        ck_o['actor_ext_highz_specialist'] = write_arm_pars_into_sd(st_ext0, ps_ext)
        mc_o = copy.deepcopy(mc_t5)
        mc_o.update(dict(
            schema='monotonic-causal-4regime-oblique-coadapt-step23-v1',
            dy_lf_lo=DY_LF_LO,
            dy_lf_span=DY_LF_SPAN,
            fast_lf_hi=FAST_LF_HI,
            fast_lf_span=FAST_LF_SPAN,
            stage_meta=meta,
        ))
        dj_o = copy.deepcopy(dj_t5)
        dj_o.update(dict(
            dy_lf_lo=DY_LF_LO, dy_lf_span=DY_LF_SPAN,
            fast_lf_hi=FAST_LF_HI, fast_lf_span=FAST_LF_SPAN,
        ))
        ck_o['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        ck_o['metadata']['causal_highz_dual'] = mc_o
        ck_o['metadata']['directed_oblique_jump'] = dj_o
        ck_o['metadata']['t2_30nm_complete5'] = mc_o
        ck_o['metadata']['bridge_45nm_coadapt'] = mc_o
        return ck_o

    # === 4. Phase 1: Calibrate 3-Member Flight WM Directly Under T5 Oblique Physics ===
    geom = PhysicalWorldV2(ASSET_SHA).geometry.to(device)
    rid = geom.ids['Racket']
    poly_wm = torch.tensor(string_polygon(load_racket()), dtype=torch.float32, device=device)
    edge_wm = poly_wm.roll(-1, 0) - poly_wm
    poly_inward = F.normalize(torch.stack((-edge_wm[:, 1], edge_wm[:, 0]), dim=-1), dim=-1)
    poly_boundary = (poly_wm * poly_inward).sum(-1)

    cache_pt = args.output / 'step23_t5_oblique_wm_cache.pt'
    if cache_pt.exists():
        cb = torch.load(cache_pt, map_location='cpu', weights_only=False)
        nom_raws, nom_tape, wm_wide_flags = cb['nom_raws'], cb['nom_tape'], cb['wm_wide_flags']
        wm_c_weights = cb['wm_c_weights'].to(device)
        ens_models = []
        for st_w in cb['ens_states']:
            wm = ZeroAnchoredFullBodyDelta(hidden=384).to(device)
            wm.load_state_dict(st_w, strict=True)
            wm.eval()
            for p_w in wm.parameters():
                p_w.requires_grad_(False)
            ens_models.append(wm)
        print(f"[Step23 WM Cache] Loaded 3-member T5-oblique WM (err={cb['pe_mm']:.2f} mm)", flush=True)
    else:
        def collect_t5_tape(cases256: list[dict], delta_arm_sched: torch.Tensor | None, stop_at_cap_end: bool = False):
            t_c = time.perf_counter()
            rc_live, p_obs = reset_clean_from_tick0(cases256)
            cursor_rec = len(env.rally_records)
            cursor_cnt = len(env.contact_records)
            first_rec: dict[int, dict] = {}
            ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
            frames = []
            c_weights_snap = None
            end_tick = CAP_END if stop_at_cap_end else args.ball_max_ticks
            with torch.inference_mode():
                for tick in range(0, end_tick):
                    rg = recovery_gate(env.rally, p_obs, mode=rec_mode)
                    act = act_t5_init._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                    if delta_arm_sched is not None and CAP_START <= tick < CAP_END:
                        agate = act_nom_ref.approach_action_gate(p_obs)
                        act = act.clone()
                        act[:, 12:18] = (act[:, 12:18] + agate[:, 12:18] * delta_arm_sched[tick - CAP_START]).clamp(-1.0, 1.0)
                    if tick >= 200:
                        act = apply_t5_physics_and_oblique(rc_live, p_obs, rg, ep0_active, act)
                        if tick == 240:
                            c_nom, c_lf, c_hz, c_ext = compute_live_band_weights(rc_live)
                            c_weights_snap = torch.stack([c_nom, c_lf, c_hz, c_ext], dim=-1).cpu()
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
                    p_obs = obs_n['policy'].clone()
                    if tick >= 200:
                        bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)
                    if fr is not None:
                        frames.append(fr)
                    for raw in env.rally_records[cursor_rec:]:
                        ln = int(raw['env_id'])
                        if raw.get('episode_index', 0) == 0 and ln not in first_rec:
                            first_rec[ln] = raw
                            ep0_active[ln] = False
                    cursor_rec = len(env.rally_records)
            tape = {k: torch.stack([f[k] for f in frames], dim=0) for k in frames[0]}
            if stop_at_cap_end:
                return [], {}, tape, c_weights_snap, time.perf_counter() - t_c
            ordered_raw, cnt_map = flush_ep0_records(first_rec, cursor_rec, cursor_cnt)
            return ordered_raw, cnt_map, tape, c_weights_snap, time.perf_counter() - t_c

        print('\n=== [PHASE 1: UNINTERRUPTED T5-OBLIQUE NOMINAL + PROBE WM CALIBRATION] ===', flush=True)
        nom_raws, nom_cnt, nom_tape, wm_c_weights_cpu, dt_a = collect_t5_tape(wm_train256, None, stop_at_cap_end=False)
        s_nom = summarize_ball_records(nom_raws, nom_cnt)
        print(f"  T5-Oblique Outer-256 Nominal ({dt_a:.1f}s): b_rel={s_nom['ok']}/256 b_str={s_nom['b_str']}/256 qstr={s_nom['str']}/256 lob={s_nom['loob']} wob={s_nom['woob']} bnet={s_nom['bnet']} rnet={s_nom['rnet']}", flush=True)

        rng_p = np.random.default_rng(2305)
        d_sched_list = []
        probe_std = np.array([0.032, 0.055, 0.055, 0.032, 0.062, 0.032])
        for i in range(256):
            hc = nom_tape['had_contact'][:, i].numpy()
            pk = float(CAP_START + int(hc.nonzero()[0][0])) if hc.any() else 274.0
            off = np.zeros(18); rmp = np.zeros(18)
            off[12:18] = rng_p.normal(0.0, probe_std, size=6)
            rmp[12:18] = rng_p.normal(0.0, 0.75 * probe_std, size=6)
            d_sched_list.append(compute_delta_schedule(100, CAP_START, off, rmp, pk, 46.0)[:, 12:18])
        delta_sched_gpu = torch.stack(d_sched_list, dim=1).float().to(device)
        _, _, prb_tape, _, dt_b = collect_t5_tape(wm_train256, delta_sched_gpu, stop_at_cap_end=True)

        t_wm = time.perf_counter()
        ctx_l, da_l, y_l, m_l, ct_l, s0_l = [], [], [], [], [], []
        for i in range(lanes):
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
            y = torch.cat([d1['joint_position'] - d0['joint_position'], d1['joint_velocity'] - d0['joint_velocity'],
                           d1['root_position_w'] - d0['root_position_w'], (q1r * sign) - q0r,
                           d1['root_link_velocity_w'] - d0['root_link_velocity_w'],
                           d1['root_angular_velocity_w'] - d0['root_angular_velocity_w']], -1)
            s0 = torch.cat([d0['joint_position'], d0['joint_velocity'], d0['root_position_w'],
                            d0['root_quaternion_w'], d0['root_link_velocity_w'], d0['root_angular_velocity_w']], -1)
            feet0 = nom_tape['observation'][SL_START:SL_END, i, 57:61].float()
            a0 = nom_tape['request'][SL_START:SL_END, i].float(); a1 = prb_tape['request'][SL_START:SL_END, i].float()
            ctx = torch.cat([d0['joint_position'], d0['joint_velocity'] * 0.1, d0['root_position_w'],
                             d0['root_quaternion_w'], d0['root_link_velocity_w'] * 0.2,
                             d0['root_angular_velocity_w'] * 0.2, feet0, a0], -1)
            msk = torch.zeros(SL_LEN); msk[:max(1, min(SL_LEN, min(c0, c1) - SL_START))] = 1.0
            ctx_l.append(ctx); da_l.append(a1 - a0); y_l.append(y); m_l.append(msk)
            ct_l.append(max(0, min(SL_LEN - 1, min(c0, c1) - 1 - SL_START))); s0_l.append(s0)

        ctx_p = torch.stack(ctx_l).to(device); da_p = torch.stack(da_l).to(device)
        y_p = torch.stack(y_l).to(device); m_p = torch.stack(m_l).to(device)
        ct_p = torch.tensor(ct_l, dtype=torch.long, device=device); s0_p = torch.stack(s0_l).to(device)
        n_tot_p = len(ctx_p); n_tr_p = int(0.84 * n_tot_p)
        w_dim = torch.tensor([6.0] * 12 + [15.0] * 6 + [0.3] * 12 + [0.55] * 6 + [38.0] * 3 + [28.0] * 4 + [2.2] * 3 + [1.1] * 3, device=device)

        ens_models, val_preds, ens_states = [], [], []
        for st_w in cb_warm['ens_states']:
            wm = ZeroAnchoredFullBodyDelta(hidden=384).to(device)
            wm.load_state_dict(st_w, strict=True)
            wm_anc = [p_w.detach().clone() for p_w in wm.parameters()]
            opt_w = torch.optim.AdamW(wm.parameters(), lr=5.5e-4, weight_decay=1e-4)
            sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=args.wm_fit_steps, eta_min=8e-5)
            for _ in range(args.wm_fit_steps):
                idx = torch.randint(0, n_tr_p, (min(96, n_tr_p),), device=device)
                B_w = len(idx)
                xw = torch.zeros(B_w, 49, device=device); dap = torch.zeros(B_w, 18, device=device); xw_ct = torch.zeros(B_w, 49, device=device)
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
                prox_w = sum((p_w - pa).square().mean() for p_w, pa in zip(wm.parameters(), wm_anc)) / len(wm_anc)
                loss_w = l_st / (SL_LEN - 1) + 420.0 * pos_l + 55.0 * nrm_l + 3.0 * vel_l + 0.05 * prox_w
                opt_w.zero_grad(set_to_none=True); loss_w.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.5); opt_w.step(); sched_w.step()
            wm.eval()
            for p_w in wm.parameters():
                p_w.requires_grad_(False)
            ens_models.append(wm)
            ens_states.append({k: v.detach().cpu().clone() for k, v in wm.state_dict().items()})
            with torch.no_grad():
                va_sl = slice(n_tr_p, n_tot_p); n_va = n_tot_p - n_tr_p
                xv = torch.zeros(n_va, 49, device=device); dap = torch.zeros(n_va, 18, device=device); ps = [xv]
                for t in range(SL_LEN - 1):
                    xv = wm.step(xv, torch.cat([da_p[va_sl, t], dap], -1), ctx_p[va_sl, t])
                    dap = da_p[va_sl, t]; ps.append(xv)
                val_preds.append(torch.stack(ps, dim=1))
        with torch.no_grad():
            va_sl = slice(n_tr_p, n_tot_p); n_va = n_tot_p - n_tr_p
            pm = sum(val_preds) / len(val_preds); ar = torch.arange(n_va, device=device)
            fkp = fk_from_flat49(geom, s0_p[va_sl][ar, ct_p[va_sl]] + pm[ar, ct_p[va_sl]])
            fkt = fk_from_flat49(geom, s0_p[va_sl][ar, ct_p[va_sl]] + y_p[va_sl][ar, ct_p[va_sl]])
            fk0 = fk_from_flat49(geom, s0_p[va_sl][ar, ct_p[va_sl]])
            pe_mm = float((fkp['position'][:, rid] - fkt['position'][:, rid]).norm(dim=-1).median().item() * 1000.0)
            sh_mm = float((fk0['position'][:, rid] - fkt['position'][:, rid]).norm(dim=-1).median().item() * 1000.0)
            print(f"[Step23 T5-Oblique WM Calibrated] (probe={dt_b:.1f}s, fit={time.perf_counter()-t_wm:.1f}s) Held-out 3D err = {pe_mm:.2f} mm (on {sh_mm:.1f} mm shift)!", flush=True)
        wm_wide_flags = [case_wide_y(c) for c in wm_train256]
        wm_c_weights = wm_c_weights_cpu.to(device)
        torch.save(dict(nom_raws=nom_raws, nom_tape=nom_tape, s_nom=s_nom, pe_mm=pe_mm,
                        ens_states=ens_states, wm_wide_flags=wm_wide_flags, wm_c_weights=wm_c_weights_cpu), cache_pt)

    # Build WM differentiable batch tensors
    bp_free, bv_free = compute_free_ball_traj(nom_tape['state'], start_idx=25, end_idx=SL_END)
    T_s = nom_tape['state'][SL_START:SL_END].float()
    wm_items = dict(ctx=[], a_nom=[], obs_nom=[], s0=[], bp=[], bv=[], feet=[], pres=[], c0_rel=[])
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
        wm_items['ctx'].append(ctx_i); wm_items['a_nom'].append(a_i); wm_items['obs_nom'].append(obs_i)
        wm_items['s0'].append(s0_i); wm_items['bp'].append(bp_free[:, i]); wm_items['bv'].append(bv_free[:, i])
        wm_items['feet'].append(feet_i); wm_items['pres'].append(pres_i); wm_items['c0_rel'].append(c0)
    wm_data = {k: torch.stack(v, 0).to(device) if torch.is_tensor(v[0]) else torch.tensor(v, device=device) for k, v in wm_items.items()}
    wm_wide_t = torch.tensor(wm_wide_flags, dtype=torch.bool, device=device)
    wm_ly_lim = torch.where(wm_wide_t, torch.tensor(0.94, device=device), torch.tensor(0.84, device=device))
    wm_spd_lim = torch.where(wm_wide_t, torch.tensor(4.95, device=device), torch.tensor(5.22, device=device))

    def eval_4head_action_from_obs(obs_b: torch.Tensor, cw_b: torch.Tensor, p_lf, p_hz, p_ext) -> torch.Tensor:
        norm_b = obs_rec_norm(obs_b)
        with torch.no_grad():
            base_b = mod_ref.base(norm_b)
            ag_b = act_nom_ref.approach_action_gate(obs_b)
            app_leg_b = F.linear(F.elu(F.linear(F.elu(F.linear(norm_b, W0_leg, b0_leg)), W2_leg, b2_leg)), W4_leg, b4_leg)
            mu_n = arm_fwd(norm_b, nom_arm_ref)
        mu_l = arm_fwd(norm_b, p_lf)
        mu_h = arm_fwd(norm_b, p_hz)
        mu_e = arm_fwd(norm_b, p_ext)
        mu_arm = cw_b[:, 0:1] * mu_n + cw_b[:, 1:2] * mu_l + cw_b[:, 2:3] * mu_h + cw_b[:, 3:4] * mu_e
        app_full = torch.cat([app_leg_b, mu_arm], dim=-1)
        return (base_b + ag_b * app_full * mod_ref.approach_scale).clamp(-1.0, 1.0)

    def rollout_bptt_4head(idx_b: torch.Tensor, p_lf, p_hz, p_ext, *, obs_noise: float = 0.0):
        B = len(idx_b)
        ctx_b = wm_data['ctx'][idx_b]; a0_b = wm_data['a_nom'][idx_b]; obs0_b = wm_data['obs_nom'][idx_b]
        s0_b = wm_data['s0'][idx_b]; bp_b = wm_data['bp'][idx_b]; bv_b = wm_data['bv'][idx_b]
        f_b = wm_data['feet'][idx_b]; p_b = wm_data['pres'][idx_b]; f0_b = wm_data['frame0_base'][idx_b]
        cw_b = wm_c_weights[idx_b]

        x_cur = torch.zeros((B, 49), device=device)
        da_prev = torch.zeros((B, 18), device=device)
        hist_d = torch.zeros((B, 11, 69), device=device)

        tp_l, tv_l, tw_l, Rr_l = [], [], [], []
        rx_max = s0_b[:, 0, 36].clone()
        tx_max = s0_b[:, 0, 36].clone()
        for t in range(SL_LEN):
            s_cur = s0_b[:, t] + x_cur
            f69_cur, tp_t, Rr_t, tv_t, tw_t = build_frame69_from_s49(
                geom, rid, s_cur, bp_b[:, t], bv_b[:, t], f_b[:, t], p_b[:, t]
            )
            f_delta = f69_cur - f0_b[:, t]
            hist_d = torch.cat([f_delta[:, None, :], hist_d[:, :-1, :]], dim=1)
            obs_t = obs0_b[:, t].clone()
            obs_t[:, :759] = obs_t[:, :759] + hist_d.reshape(B, 759)
            obs_t[:, 776:794] = obs_t[:, 776:794] + da_prev
            if obs_noise > 0.0:
                obs_t = obs_t + torch.randn_like(obs_t) * obs_noise
            tp_l.append(tp_t); Rr_l.append(Rr_t); tv_l.append(tv_t); tw_l.append(tw_t)
            rx_max = torch.maximum(rx_max, s_cur[:, 36])
            tx_max = torch.maximum(tx_max, tp_t[:, 0])
            a_t = eval_4head_action_from_obs(obs_t, cw_b, p_lf, p_hz, p_ext)
            da_t = a_t - a0_b[:, t]
            if t < SL_LEN - 1:
                u_in = torch.cat([da_t, da_prev], dim=-1)
                preds = [m.step(x_cur, u_in, ctx_b[:, t]) for m in ens_models]
                x_cur = sum(preds) / len(preds)
                da_prev = da_t

        tp_all = torch.stack(tp_l, 1); Rr_all = torch.stack(Rr_l, 1)
        tv_all = torch.stack(tv_l, 1); tw_all = torch.stack(tw_l, 1)
        t_lo = 15
        bp_w, bv_w = bp_b[:, t_lo:SL_LEN], bv_b[:, t_lo:SL_LEN]
        tp_w, Rr_w, tv_w, tw_w = tp_all[:, t_lo:], Rr_all[:, t_lo:], tv_all[:, t_lo:], tw_all[:, t_lo:]
        n_raw = Rr_w[:, :, :, 0]
        flip = ((n_raw * bv_w).sum(-1, keepdim=True) > 0.0).float() * (-2.0) + 1.0
        n_in = n_raw * flip
        d_signed = ((bp_w - tp_w) * n_in).sum(-1) - 0.024
        cross = (d_signed[:, :-1] >= 0.0) & (d_signed[:, 1:] < 0.0)
        has_cross = cross.any(dim=1)
        first_idx = cross.float().argmax(dim=1)
        closest_idx = d_signed[:, :-1].abs().argmin(dim=1)
        k_star = torch.where(has_cross, first_idx, closest_idx)
        b_ar = torch.arange(B, device=device)
        d0, d1 = d_signed[b_ar, k_star], d_signed[b_ar, k_star + 1]
        al = (d0 / (d0 - d1).clamp_min(1e-4)).clamp(0.0, 1.0)
        a1 = al[:, None]; a0 = 1.0 - a1
        bp_hit = a0 * bp_w[b_ar, k_star] + a1 * bp_w[b_ar, k_star + 1]
        bv_hit = a0 * bv_w[b_ar, k_star] + a1 * bv_w[b_ar, k_star + 1]
        tp_hit = a0 * tp_w[b_ar, k_star] + a1 * tp_w[b_ar, k_star + 1]
        tv_hit = tv_w[b_ar, k_star]; tw_hit = tw_w[b_ar, k_star]
        R_blend = a0[:, :, None] * Rr_w[b_ar, k_star] + a1[:, :, None] * Rr_w[b_ar, k_star + 1]
        ex = F.normalize(R_blend[:, :, 0], dim=-1)
        ey = F.normalize(R_blend[:, :, 1] - (R_blend[:, :, 1] * ex).sum(-1, keepdim=True) * ex, dim=-1)
        ez = torch.linalg.cross(ex, ey)
        rel_p = bp_hit - tp_hit
        loc_y = (rel_p * ey).sum(-1); loc_z = (rel_p * ez).sum(-1)
        edge_margins = torch.stack([loc_y, loc_z], dim=-1) @ poly_inward.T - poly_boundary[None, :]
        sm_exact = edge_margins.min(dim=-1).values
        sm_smooth = -0.008 * torch.logsumexp(-edge_margins / 0.008, dim=-1)
        n_hit = torch.where(((ex * bv_hit).sum(-1, keepdim=True) > 0.0), -ex, ex)
        v_pt = 0.85 * (tv_hit + torch.linalg.cross(tw_hit, rel_p))
        v_rel = bv_hit - v_pt
        vn = (v_rel * n_hit).sum(-1, keepdim=True).clamp_max(0.0)
        vt = v_rel - vn * n_hit
        v_out = v_pt - 0.58 * vn * n_hit + 0.70 * vt
        spd = v_out.norm(dim=-1); vz = v_out[:, 2]
        lx, ly, nm = simulate_shuttle_flight_diff(bp_hit, v_out, n_steps=90, dt=0.01)
        return dict(loc_z=loc_z, sm_exact=sm_exact, sm_smooth=sm_smooth, lx=lx, ly=ly, nm=nm,
                    spd=spd, vz=vz, rx_max=rx_max, tx_max=tx_max, tp_hit=tp_hit)

    with torch.no_grad():
        wm_data['a_nom'] = torch.stack([
            eval_4head_action_from_obs(wm_data['obs_nom'][:, t], wm_c_weights, ref_lf, ref_hz, ref_ext)
            for t in range(SL_LEN)
        ], dim=1)
        wm_data['frame0_base'] = torch.stack([
            build_frame69_from_s49(geom, rid, wm_data['s0'][:, t], wm_data['bp'][:, t], wm_data['bv'][:, t],
                                   wm_data['feet'][:, t], wm_data['pres'][:, t])[0]
            for t in range(SL_LEN)
        ], dim=1)
        all256 = torch.arange(256, device=device)
        bo0 = rollout_bptt_4head(all256, ref_lf, ref_hz, ref_ext)
        wm_data['tp_anchor'] = bo0['tp_hit'].detach().clone()
        wm_data['base_qstr'] = (bo0['sm_exact'] >= 0.005).detach().clone()
        wm_data['base_safe'] = (
            (bo0['sm_exact'] >= 0.014)
            & (bo0['lx'] >= 2.20) & (bo0['lx'] <= 3.45)
            & (bo0['ly'].abs() <= wm_ly_lim)
            & (bo0['spd'] >= wm_spd_lim)
            & (bo0['vz'] <= -1.16)
            & (bo0['tx_max'] <= 1.37)
        ).detach().clone()
        print(f"[Step23 WM Anchor] base_qstr={int(wm_data['base_qstr'].sum())}/256 base_safe={int(wm_data['base_safe'].sum())}/256", flush=True)

    # === 5. Optimizer, Critic, Retention Buffer ===
    opt_actor = torch.optim.Adam([
        {'params': [pars_lf[0], pars_lf[1], pars_hz[0], pars_hz[1], pars_ext[0], pars_ext[1]], 'lr': 3.2e-5},
        {'params': pars_lf[2:] + pars_hz[2:] + pars_ext[2:], 'lr': 2.0e-4},
    ])
    critic = TemporalResidualCritic().to(device)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=1.2e-3, weight_decay=1e-4)

    ret_z, ret_ag, ret_mu, ret_cw = [], [], [], []
    iter_logs = []
    iter_snaps: dict[int, tuple] = {}
    K_blk = args.block_ticks
    sigma_base_vec = torch.tensor([0.032, 0.052, 0.052, 0.032, 0.058, 0.032], dtype=torch.float32, device=device)

    # === 6. Main 5-Iter Uninterrupted Real-16kHz-PhysX Co-Adaptation Loop ===
    for it in range(args.iterations):
        if stop_request['signal']:
            break
        serves64, n_hard = sample_iter_serves64(it)
        cases256 = [c for c in serves64 for _ in range(4)]
        wide_flags256 = [case_wide_y(c) for c in cases256]
        frac_it = it / max(1, args.iterations - 1)
        sig_vec = sigma_base_vec * (1.0 - 0.48 * frac_it)
        sig_mean = float(sig_vec.mean().item())

        rc_live, p_obs = reset_clean_from_tick0(cases256)
        cursor_rec = len(env.rally_records)
        cursor_cnt = len(env.contact_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        min_dist = torch.full((lanes,), 9.9, dtype=torch.float32, device=device)
        min_roll_deg = torch.zeros((lanes,), dtype=torch.float32, device=device)
        max_pitch_deg = torch.zeros((lanes,), dtype=torch.float32, device=device)
        latched_bg = torch.zeros((lanes,), dtype=torch.bool, device=device)

        rng = torch.Generator(device=device).manual_seed(args.seed + 794729 * (it + 1))
        cur_eps = torch.zeros((lanes, 6), dtype=torch.float32, device=device)

        blk_norm, blk_cw, blk_mu_old, blk_act_z, blk_active, blk_step_pen, blk_tfrac = [], [], [], [], [], [], []
        acc_norm, acc_cw, acc_mu, acc_mask = [], [], [], []
        det_pre_z = [[] for _ in range(64)]
        det_pre_ag = [[] for _ in range(64)]
        det_pre_mu = [[] for _ in range(64)]
        det_pre_cw = [[] for _ in range(64)]

        t_ro = time.perf_counter()
        with torch.inference_mode():
            for tick in range(0, args.ball_max_ticks):
                if stop_request['signal']:
                    break
                norm = obs_rec_norm(p_obs)
                if tick < 200:
                    act = mod_ref.base(norm).clamp(-1.0, 1.0)
                    obs_n, _, _, _ = wrapper.step(act)
                    p_obs = obs_n['policy'].clone()
                    continue

                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                base_all = mod_ref.base(norm)
                rec_all = compute_rec_term(act_nom_ref, norm, p_obs, rg, env.rally.release_time)
                agate = act_nom_ref.approach_action_gate(p_obs)
                app_leg = F.linear(F.elu(F.linear(F.elu(F.linear(norm, W0_leg, b0_leg)), W2_leg, b2_leg)), W4_leg, b4_leg)

                c_nom, c_lf, c_hz, c_ext = compute_live_band_weights(rc_live)
                cw_live = torch.stack([c_nom, c_lf, c_hz, c_ext], dim=-1)
                mu_arm_eff = (
                    c_nom[:, None] * arm_fwd(norm, nom_arm_ref)
                    + c_lf[:, None] * arm_fwd(norm, pars_lf)
                    + c_hz[:, None] * arm_fwd(norm, pars_hz)
                    + c_ext[:, None] * arm_fwd(norm, pars_ext)
                )

                if 236 <= tick < 304 and ((tick - 236) % K_blk == 0):
                    if acc_norm:
                        b_active = acc_mask[0]
                        blk_norm.append(acc_norm[0].cpu())
                        blk_cw.append(acc_cw[0].cpu())
                        mu_blk = acc_mu[0]
                        blk_mu_old.append(mu_blk.cpu())
                        blk_act_z.append((mu_blk + cur_eps).cpu())
                        blk_active.append(b_active.cpu())
                        blk_step_pen.append((-0.012 * (cur_eps / sig_vec[None, :]).square().mean(-1) * b_active.float()).cpu())
                        blk_tfrac.append(torch.full((lanes,), float(tick - 240) / 60.0))
                        acc_norm.clear(); acc_cw.clear(); acc_mu.clear(); acc_mask.clear()
                    e1 = (torch.randn((64, 6), generator=rng, device=device) * sig_vec[None, :]).clamp(-2.3 * sig_vec[None, :], 2.3 * sig_vec[None, :])
                    e2 = (torch.randn((64, 6), generator=rng, device=device) * sig_vec[None, :]).clamp(-2.3 * sig_vec[None, :], 2.3 * sig_vec[None, :])
                    cur_eps.zero_()
                    cur_eps[1::4] = e1
                    cur_eps[2::4] = -e1
                    cur_eps[3::4] = e2
                elif tick == 304 and acc_norm:
                    b_active = acc_mask[0]
                    blk_norm.append(acc_norm[0].cpu())
                    blk_cw.append(acc_cw[0].cpu())
                    mu_blk = acc_mu[0]
                    blk_mu_old.append(mu_blk.cpu())
                    blk_act_z.append((mu_blk + cur_eps).cpu())
                    blk_active.append(b_active.cpu())
                    blk_step_pen.append((-0.012 * (cur_eps / sig_vec[None, :]).square().mean(-1) * b_active.float()).cpu())
                    blk_tfrac.append(torch.full((lanes,), 1.0))
                    acc_norm.clear(); acc_cw.clear(); acc_mu.clear(); acc_mask.clear()
                    cur_eps.zero_()
                elif tick < 236 or tick > 304:
                    cur_eps.zero_()

                outer_w = (1.0 - c_nom).clamp(0.0, 1.0)
                pre_active = ep0_active & (~env.rally.had_contact) & (agate[:, 12:18].amax(-1) > 0.04) & (outer_w > 0.15)
                eff_eps = cur_eps * (pre_active.float() * outer_w)[:, None]
                app_full = torch.cat([app_leg, mu_arm_eff + eff_eps], dim=-1)
                act = (base_all + rec_all + agate * app_full * mod_ref.approach_scale).clamp(-1.0, 1.0)
                act = apply_t5_physics_and_oblique(rc_live, p_obs, rg, ep0_active, act)

                if 236 <= tick < 304:
                    acc_norm.append(norm.detach())
                    acc_cw.append(cw_live.detach())
                    acc_mu.append(mu_arm_eff.detach())
                    acc_mask.append(pre_active.detach())
                    if (tick % 2) == 0:
                        for si in range(64):
                            ln = 4 * si
                            if bool(pre_active[ln].item()):
                                det_pre_z[si].append(norm[ln].cpu())
                                det_pre_ag[si].append(agate[ln, 12:18].cpu())
                                det_pre_mu[si].append(mu_arm_eff[ln].cpu())
                                det_pre_cw[si].append(cw_live[ln].cpu())

                in_flight = ep0_active & env.rally.in_play & (~env.rally.had_contact)
                if in_flight.any():
                    d_br = (env.shuttle.data.root_pos_w - env.robot.data.body_link_pos_w[:, env.racket_body_id]).norm(dim=-1)
                    min_dist = torch.where(in_flight, torch.minimum(min_dist, d_br), min_dist)

                if tick >= 295:
                    g_b = env.robot.data.projected_gravity_b
                    r_deg = torch.atan2(g_b[:, 1], -g_b[:, 2]) * (180.0 / math.pi)
                    p_deg = torch.asin(g_b[:, 0].clamp(-1.0, 1.0)) * (180.0 / math.pi)
                    min_roll_deg = torch.where(ep0_active, torch.minimum(min_roll_deg, r_deg), min_roll_deg)
                    max_pitch_deg = torch.where(ep0_active, torch.maximum(max_pitch_deg, p_deg), max_pitch_deg)
                    latched_bg |= (ep0_active & env.body_ground_seen)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw
                        ep0_active[ln] = False
                cursor_rec = len(env.rally_records)

        ordered_raw, cnt_map = flush_ep0_records(first_rec, cursor_rec, cursor_cnt)
        min_d_cpu = min_dist.cpu().tolist()
        mr_cpu = min_roll_deg.cpu().tolist()
        mp_cpu = max_pitch_deg.cpu().tolist()
        bg_cpu = latched_bg.cpu().tolist()

        term_rews = torch.zeros(lanes, dtype=torch.float32, device=device)
        sc_rels, sc_strs, sms = [], [], []
        for ln in range(lanes):
            sc_r = score_terminal_episode(ordered_raw[ln], scoring_protocol_rel)
            sc_s = score_terminal_episode(ordered_raw[ln], scoring_protocol_str)
            sm_m, lz_m = signed_string_margin_and_locz(cnt_map.get(ln))
            hb = bool(bg_cpu[ln] or ordered_raw[ln].get('body_ground_seen'))
            sc_rels.append(sc_r); sc_strs.append(sc_s); sms.append(sm_m)
            term_rews[ln] = compute_outer_coadapt_reward(
                sc_r, sc_s, ordered_raw[ln], sm_m, lz_m, min_d_cpu[ln], wide_flags256[ln], hb, mr_cpu[ln], mp_cpu[ln]
            )

        for si in range(64):
            ln0 = 4 * si
            raw0, sc_r0, sc_s0, sm0 = ordered_raw[ln0], sc_rels[ln0], sc_strs[ln0], sms[ln0]
            cid = serves64[si]['case_id']
            wy = wide_flags256[ln0]
            ok_rel = bool(sc_r0['ball_side_complete_except_recovery'])
            ok_str = bool(sc_s0['ball_side_complete_except_recovery'])
            l0 = raw0.get('first_landing_m') or [4.0, 0.0, 0.0]
            lx0 = float(l0[0]) if math.isfinite(l0[0]) else 4.0
            ly0 = abs(float(l0[1])) if math.isfinite(l0[1]) else 2.0
            hb0 = bool(bg_cpu[ln0] or raw0.get('body_ground_seen'))
            clean_win = (
                ok_rel and (ok_str or wy) and (not hb0) and lx0 <= 3.55
                and ly0 <= (0.93 if wy else 0.84)
                and (sm0 is not None and sm0 >= 0.014)
            )
            if clean_win:
                hard_pool.pop(cid, None)
                if det_pre_z[si]:
                    ret_z.append(torch.stack(det_pre_z[si], 0))
                    ret_ag.append(torch.stack(det_pre_ag[si], 0))
                    ret_mu.append(torch.stack(det_pre_mu[si], 0))
                    ret_cw.append(torch.stack(det_pre_cw[si], 0))
            elif (not ok_rel) or hb0 or lx0 > 3.65 or ((not wy) and (not ok_str)):
                if len(hard_pool) < 160:
                    hard_pool[cid] = serves64[si]
        if sum(len(x) for x in ret_z) > 20000:
            ret_z = ret_z[-200:]; ret_ag = ret_ag[-200:]; ret_mu = ret_mu[-200:]; ret_cw = ret_cw[-200:]

        # === Hybrid Group-Centered + Temporal Residual GAE(0.99, 0.95) ===
        B_steps = len(blk_norm)
        t_norm = torch.stack(blk_norm, 0).to(device)
        t_cw = torch.stack(blk_cw, 0).to(device)
        t_mu0 = torch.stack(blk_mu_old, 0).to(device)
        t_actz = torch.stack(blk_act_z, 0).to(device)
        t_mask = torch.stack(blk_active, 0).to(device)
        t_rstep = torch.stack(blk_step_pen, 0).to(device)
        t_frac = torch.stack(blk_tfrac, 0).to(device)

        rews = t_rstep.clone()
        last_idx = torch.zeros(lanes, dtype=torch.long, device=device)
        has_any = t_mask.any(dim=0)
        for t in range(B_steps):
            last_idx = torch.where(t_mask[t], torch.full_like(last_idx, t), last_idx)
        rews[last_idx, torch.arange(lanes, device=device)] += torch.where(has_any, term_rews, torch.zeros_like(term_rews))

        gamma, gae_lam = 0.99, 0.95
        rets = torch.zeros((B_steps, lanes), device=device)
        running = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            running = torch.where(t_mask[t], rews[t] + gamma * running, running)
            rets[t] = running
        g_base = rets.view(B_steps, 64, 4).mean(dim=2, keepdim=True).expand(B_steps, 64, 4).reshape(B_steps, lanes)
        res_tgt = rets - g_base

        with torch.no_grad():
            vals = critic(t_norm.reshape(-1, 794), t_frac.reshape(-1)).view(B_steps, lanes) * t_mask.float()
        adv = torch.zeros((B_steps, lanes), device=device)
        gae = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            v_next = vals[t + 1] if (t + 1 < B_steps) else torch.zeros(lanes, device=device)
            r_cent = rews[t] - rews[t].view(64, 4).mean(dim=1, keepdim=True).expand(64, 4).reshape(lanes)
            delta = r_cent + gamma * v_next * (t_mask[t + 1].float() if t + 1 < B_steps else 0.0) - vals[t]
            gae = torch.where(t_mask[t], delta + gamma * gae_lam * gae, torch.zeros_like(gae))
            adv[t] = gae

        exp_mask = t_mask.clone()
        exp_mask[:, 0::4] = False
        f_idx = exp_mask.reshape(-1)
        f_norm = t_norm.reshape(-1, 794)[f_idx]
        f_cw = t_cw.reshape(-1, 4)[f_idx]
        f_mu0 = t_mu0.reshape(-1, 6)[f_idx]
        f_z = t_actz.reshape(-1, 6)[f_idx]
        f_adv = adv.reshape(-1)[f_idx]
        f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)

        c_idx = t_mask.reshape(-1)
        c_norm, c_frac, c_tgt = t_norm.reshape(-1, 794)[c_idx], t_frac.reshape(-1)[c_idx], res_tgt.reshape(-1)[c_idx]
        for _ in range(4):
            perm_c = torch.randperm(len(c_norm), device=device)
            for s_i in range(0, len(c_norm), 256):
                mb = perm_c[s_i:s_i + 256]
                opt_critic.zero_grad(set_to_none=True)
                F.smooth_l1_loss(critic(c_norm[mb], c_frac[mb]), c_tgt[mb]).backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
                opt_critic.step()

        def eval_mu_4head(nx, cw, p_lf, p_hz, p_ext):
            with torch.no_grad():
                mn = arm_fwd(nx, nom_arm_ref)
            return cw[:, 0:1] * mn + cw[:, 1:2] * arm_fwd(nx, p_lf) + cw[:, 2:3] * arm_fwd(nx, p_hz) + cw[:, 3:4] * arm_fwd(nx, p_ext)

        with torch.no_grad():
            logp_old = -0.5 * ((f_z - f_mu0) / sig_vec[None, :]).square().sum(-1)
        pre_lf = [p_.detach().clone() for p_ in pars_lf]
        pre_hz = [p_.detach().clone() for p_ in pars_hz]
        pre_ext = [p_.detach().clone() for p_ in pars_ext]
        rc_z = torch.cat(ret_z, 0) if ret_z else None
        rc_ag = torch.cat(ret_ag, 0) if ret_ag else None
        rc_mu = torch.cat(ret_mu, 0) if ret_mu else None
        rc_cw = torch.cat(ret_cw, 0) if ret_cw else None

        wm_loss_val = 0.0
        for _ep in range(4):
            perm_p = torch.randperm(len(f_norm), device=device)
            for s_i in range(0, len(f_norm), 256):
                mb = perm_p[s_i:s_i + 256]
                opt_actor.zero_grad(set_to_none=True)

                mu_new = eval_mu_4head(f_norm[mb], f_cw[mb], pars_lf, pars_hz, pars_ext)
                logp_new = -0.5 * ((f_z[mb] - mu_new) / sig_vec[None, :]).square().sum(-1)
                ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()

                with torch.no_grad():
                    mu_ref = eval_mu_4head(f_norm[mb], f_cw[mb], ref_lf, ref_hz, ref_ext)
                loss_kl = 0.90 * (mu_new - f_mu0[mb]).square().mean() + 0.040 * (mu_new - mu_ref).square().mean()

                loss_ret = torch.zeros((), device=device)
                if rc_z is not None and len(rc_z) >= 64:
                    ri = torch.randint(0, len(rc_z), (min(512, len(rc_z)),))
                    xz, xag, xmu, xcw = rc_z[ri].to(device), rc_ag[ri].to(device), rc_mu[ri].to(device), rc_cw[ri].to(device)
                    pr_c = xag * eval_mu_4head(xz, xcw, pars_lf, pars_hz, pars_ext)
                    loss_ret = 2.2 * (pr_c - xag * xmu).square().mean()

                loss_tot = loss_ppo + loss_kl + loss_ret

                if s_i == 0:
                    b_wm = torch.randint(0, 256, (96,), device=device)
                    out_w = rollout_bptt_4head(b_wm, pars_lf, pars_hz, pars_ext, obs_noise=0.004)
                    qm = wm_data['base_qstr'][b_wm].float()
                    sf = wm_data['base_safe'][b_wm].float()
                    ly_b = wm_ly_lim[b_wm]; spd_b = wm_spd_lim[b_wm]
                    l_plk = 10000.0 * (out_w['tp_hit'] - wm_data['tp_anchor'][b_wm]).square().sum(-1) * sf
                    l_skp = 2600.0 * F.relu(0.018 - out_w['sm_smooth']).square() + 200.0 * F.relu(out_w['loc_z'] - 0.058).square()
                    l_flt = (
                        200.0 * F.relu(out_w['lx'] - 3.45).square()
                        + 30.0 * F.relu(2.22 - out_w['lx']).square()
                        + 55.0 * F.relu(out_w['ly'].abs() - ly_b).square()
                        + 135.0 * F.relu(spd_b - out_w['spd']).square()
                        + 135.0 * F.relu(out_w['vz'] + 1.22).square()
                        + 130.0 * F.relu(0.11 - out_w['nm']).square()
                    ) * qm
                    l_rnet = 260.0 * F.relu(out_w['tx_max'] - 1.37).square() + 180.0 * F.relu(out_w['rx_max'] - 1.06).square()
                    l_wm = 0.015 * (((l_plk + l_skp + l_flt + l_rnet).clamp(max=22.0)).mean())
                    wm_loss_val = float(l_wm.item())
                    loss_tot = loss_tot + l_wm

                loss_tot.backward()
                torch.nn.utils.clip_grad_norm_(all_arm_pars, 1.0)
                opt_actor.step()

        with torch.no_grad():
            d_step = float((eval_mu_4head(f_norm, f_cw, pars_lf, pars_hz, pars_ext) - f_mu0).square().mean().sqrt())
            if d_step > args.max_step_da:
                al_tr = args.max_step_da / d_step
                for cur_l, old_l in ((pars_lf, pre_lf), (pars_hz, pre_hz), (pars_ext, pre_ext)):
                    for p_c, p_o in zip(cur_l, old_l):
                        p_c.data.copy_(p_o + al_tr * (p_c.data - p_o))
                d_step = args.max_step_da
            d_ref = float((eval_mu_4head(f_norm, f_cw, pars_lf, pars_hz, pars_ext) - eval_mu_4head(f_norm, f_cw, ref_lf, ref_hz, ref_ext)).square().mean().sqrt())
            for em_l, cur_l in ((ema_lf, pars_lf), (ema_hz, pars_hz), (ema_ext, pars_ext)):
                for e_p, p_c in zip(em_l, cur_l):
                    if it >= 1:
                        e_p.mul_(0.65).add_(p_c.data, alpha=0.35)
                    else:
                        e_p.copy_(p_c.data)

        det_raws = [ordered_raw[4 * i] for i in range(64)]
        det_cnt = {i: cnt_map[4 * i] for i in range(64) if (4 * i) in cnt_map}
        sd = summarize_ball_records(det_raws, det_cnt)
        exp_indices = [ln for ln in range(lanes) if (ln % 4) != 0]
        exp_raws = [ordered_raw[ln] for ln in exp_indices]
        exp_cnt = {k_i: cnt_map[ln] for k_i, ln in enumerate(exp_indices) if ln in cnt_map}
        se = summarize_ball_records(exp_raws, exp_cnt)
        bms_it = bms_guard.summary_dict()
        row_log = dict(
            iter=it, sigma_mean=round(sig_mean, 4), dt_s=round(time.perf_counter() - t_ro, 1),
            hard=f'{n_hard}/{len(hard_pool)}',
            det_rel=sd['ok'], det_str=sd['b_str'], det_q=sd['str'], det_frm=sd['frm'],
            det_lob=sd['loob'], det_wob=sd['woob'], det_bnet=sd['bnet'],
            det_bg=sd['bg_early'], det_rnet=sd['rnet'],
            exp_rel=se['ok'], exp_str=se['b_str'],
            lz_mm=sd['med_lz_mm'], step_da=round(d_step, 4), ref_da=round(d_ref, 4), wm_l=round(wm_loss_val, 4),
            bms_safe=bms_it['bms_69soc_safe_count'], bms_pk_nm=bms_it['peak_sum12_tau_nm'],
        )
        iter_logs.append(row_log)
        iter_snaps[it] = (
            [p_.detach().clone() for p_ in pars_lf],
            [p_.detach().clone() for p_ in pars_hz],
            [p_.detach().clone() for p_ in pars_ext],
        )
        print(
            f"[Step23 it={it:02d}] ({row_log['dt_s']:.1f}s) sig={sig_mean:.3f} hard={row_log['hard']} | "
            f"DET b_rel={sd['ok']:2d}/64 b_str={sd['b_str']:2d}/64 (q={sd['str']:2d}/64 frm={sd['frm']:2d} "
            f"lob={sd['loob']:2d} wob={sd['woob']} bnet={sd['bnet']} bg={sd['bg_early']} rnet={sd['rnet']}) | "
            f"EXP b_rel={se['ok']:3d}/192 b_str={se['b_str']:3d}/192 | lz={sd['med_lz_mm']:+.1f}mm "
            f"dS={d_step:.4f} dR={d_ref:.4f} wm={wm_loss_val:.4f} bms={bms_it['bms_69soc_safe_count']}/256({bms_it['peak_sum12_tau_nm']}Nm)",
            flush=True,
        )
        torch.save(pack_step23_ckpt(pars_lf, pars_hz, pars_ext, row_log), args.output / f'iter_{it:02d}.pt')
        write_json(args.output / 'progress_summary.json', dict(iter_logs=iter_logs))

    # === 7. Full 0->805 Uninterrupted Championship on UNTOUCHED val256_strict ===
    ck_ema = pack_step23_ckpt(ema_lf, ema_hz, ema_ext, dict(stage='Step23_EMASoup'))
    ck_fin = pack_step23_ckpt(pars_lf, pars_hz, pars_ext, dict(stage='Step23_Final'))
    torch.save(ck_ema, args.output / 'cand_Step23_EMASoup.pt')
    torch.save(ck_fin, args.output / 'cand_Step23_Final.pt')

    zs = [float(c['prediction_only']['intercept_position_m'][2]) for c in val256_cases]
    ys = [float(c['prediction_only']['intercept_position_m'][1]) for c in val256_cases]
    fts = [float(c['prediction_only'].get('flight_time_s', 0.75)) for c in val256_cases]
    e2e_val = {}
    e2e_cands = [('Step23_EMASoup', ck_ema), ('Step23_Final', ck_fin)]

    print('\n=== [STEP 23: 100% UNINTERRUPTED FULL-8.0s VAL256_STRICT CHAMPIONSHIP] ===', flush=True)
    for nm, ck in e2e_cands:
        t_ev = time.perf_counter()
        act_e = load_full_actor(ck)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rc_live, p_obs_v = reset_clean_from_tick0(val256_cases)
        cursor_rec = len(env.rally_records)
        first_rec_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)

        with torch.inference_mode():
            for tick in range(0, max_ticks_8s):
                rg = recovery_gate(env.rally, p_obs_v, mode=rec_mode)
                act = act_e._gated_distribution(p_obs_v, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    act = apply_t5_physics_and_oblique(rc_live, p_obs_v, rg, ep0_v, act)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs_v = obs_n['policy'].clone()
                if tick >= 200:
                    bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_v)
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec_v:
                        first_rec_v[ln] = raw
                        ep0_v[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec_v) == lanes:
                    break

        assert len(first_rec_v) == lanes
        dt_ev = time.perf_counter() - t_ev
        bms_v = bms_guard.summary_dict()
        s_rel = [score_terminal_episode(first_rec_v[i], scoring_protocol_rel) for i in range(lanes)]
        s_str = [score_terminal_episode(first_rec_v[i], scoring_protocol_str) for i in range(lanes)]

        def bstat(idxs):
            m = len(idxs)
            q = sum(1 for i in idxs if s_rel[i]['qualified_airborne_string_contact'])
            br = sum(1 for i in idxs if s_rel[i]['ball_side_complete_except_recovery'])
            bs = sum(1 for i in idxs if s_str[i]['ball_side_complete_except_recovery'])
            rc_c = sum(1 for i in idxs if s_rel[i]['complete5'])
            sc_c = sum(1 for i in idxs if s_str[i]['complete5'])
            rr = sum(1 for i in idxs if s_rel[i]['recovery_success'])
            sr = sum(1 for i in idxs if s_str[i]['recovery_success'])
            bg = sum(1 for i in idxs if first_rec_v[i]['jump'].get('body_landing'))
            rn = sum(1 for i in idxs if first_rec_v[i].get('robot_net_fault'))
            lob = sum(1 for i in idxs if s_rel[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec_v[i]['first_landing_m'][0]) and first_rec_v[i]['first_landing_m'][0] > 4.0)
            wob = sum(1 for i in idxs if s_rel[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec_v[i]['first_landing_m'][1]) and abs(first_rec_v[i]['first_landing_m'][1]) > 1.0)
            bn = sum(1 for i in idxs if first_rec_v[i].get('shuttle_net_contact') and s_rel[i]['qualified_airborne_string_contact'])
            return dict(n=m, qstr=q, b_rel=br, b_str=bs, rel_c5=rc_c, rel_pct=round(100.0 * rc_c / max(m, 1), 2),
                        str_c5=sc_c, str_pct=round(100.0 * sc_c / max(m, 1), 2), rec_rel=rr, rec_str=sr,
                        loob=lob, woob=wob, bnet=bn, rnet=rn, bg=bg)

        bins = {
            'all': list(range(lanes)),
            'PA': [i for i in range(lanes) if val256_cases[i]['panel'] == 'A'],
            'PB': [i for i in range(lanes) if val256_cases[i]['panel'] == 'B'],
            'z<=1.800': [i for i in range(lanes) if zs[i] <= 1.800],
            'z_1.800_1.832': [i for i in range(lanes) if 1.800 < zs[i] <= 1.832],
            'z_1.832_1.860': [i for i in range(lanes) if 1.832 < zs[i] <= 1.860],
            'z>1.860': [i for i in range(lanes) if zs[i] > 1.860],
            'left_y>=0.10': [i for i in range(lanes) if ys[i] >= 0.10],
            'center_|y|<0.10': [i for i in range(lanes) if abs(ys[i]) < 0.10],
            'right_y<=-0.10': [i for i in range(lanes) if ys[i] <= -0.10],
            'fast_ft<=0.72': [i for i in range(lanes) if fts[i] <= 0.72],
            'slow_ft>=0.80': [i for i in range(lanes) if fts[i] >= 0.80],
        }
        st_b = {k: bstat(v) for k, v in bins.items()}
        e2e_val[nm] = dict(dt_s=round(dt_ev, 1), bms_69soc=bms_v, **st_b)
        a, pa, pb = st_b['all'], st_b['PA'], st_b['PB']
        print(
            f"\n[{nm} ({dt_ev:.1f}s)] REL={a['rel_c5']:3d}/256 ({a['rel_pct']:5.2f}%) [PA={pa['rel_c5']}/128 PB={pb['rel_c5']}/128] "
            f"| STR={a['str_c5']:3d}/256 ({a['str_pct']:5.2f}%) [PA={pa['str_c5']}/128 PB={pb['str_c5']}/128]\n"
            f"  qstr={a['qstr']} b_rel={a['b_rel']} b_str={a['b_str']} rec={a['rec_rel']} srec={a['rec_str']} "
            f"lob={a['loob']} wob={a['woob']} bnet={a['bnet']} rnet={a['rnet']} bg={a['bg']} | "
            f"BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)",
            flush=True,
        )
        for bk in ('z<=1.800', 'z_1.800_1.832', 'z_1.832_1.860', 'z>1.860', 'left_y>=0.10', 'center_|y|<0.10', 'right_y<=-0.10', 'fast_ft<=0.72', 'slow_ft>=0.80'):
            s = st_b[bk]
            print(f"    {bk:16s} (n={s['n']:3d}): REL={s['rel_c5']:3d}({s['rel_pct']:5.1f}%) STR={s['str_c5']:3d}({s['str_pct']:5.1f}%) qstr={s['qstr']:3d} lob={s['loob']:2d} wob={s['woob']:2d} bnet={s['bnet']:2d} bg={s['bg']:2d}", flush=True)

    win_nm, win_ck = max(
        e2e_cands,
        key=lambda x: (
            1.40 * e2e_val[x[0]]['all']['rel_c5']
            + 1.30 * e2e_val[x[0]]['all']['str_c5']
            - 2.00 * e2e_val[x[0]]['all']['rnet']
            - 0.40 * e2e_val[x[0]]['all']['bg'],
        ),
    )
    torch.save(win_ck, args.output / 'step23_grand_champion.pt')
    write_json(args.output / 'summary.json', dict(
        base_ckpt=str(args.base_ckpt.resolve()),
        winner=win_nm,
        val256_strict=e2e_val,
        iter_logs=iter_logs,
    ))
    w = e2e_val[win_nm]['all']
    print(f"\n=== [STEP 23 GRAND CHAMPION] {win_nm}: REL={w['rel_c5']}/256 ({w['rel_pct']}%) STR={w['str_c5']}/256 ({w['str_pct']}%) ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
