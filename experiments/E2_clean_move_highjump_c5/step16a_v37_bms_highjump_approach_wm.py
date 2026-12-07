#!/usr/bin/env python3
"""Step 16A: Real-16kHz-PhysX Causal Height-Adaptive (69%-SoC BMS-Safe) Go2 High-Jump
+ Fresh 3-Member Differentiable Flight WM + 4-Way Antithetic GAE-Critic Approach PPO.

Synthesizes all proven findings to push Official FIXED128 REL_c5 >= 80% AND STR_c5 >= 87/128:
1. Causal Height-Adaptive 69%-SoC BMS-Safe Go2 Takeoff Push-Off (`dz_thr=0.006m`, `calf_nm=31.8Nm`,
   `push_kp=28.2`, `push_kd=0.45`, `calf_vel=30.0`, `chg_ids` PhysX isolation, `tau_ff=0`):
   - Unlocks +10..+22 High-Z `qstr` smashes that hit top-rim (`frm=31/256`) under legacy 23.5 Nm cap,
     while keeping normal/low Panel-A & Panel-B serves 100% bit-exact at 23.5 Nm / Kp=25.0 / Kd=0.50
     and guaranteeing 12-motor `sum|tau| <= 279.8 Nm` (`>230 Nm` <= 40 ms) at 69% SoC.
2. Fresh 3-Member `ZeroAnchoredFullBodyDelta` Analytical-FK + RK4-Flight WM (Phase 1+2):
   - Calibrated directly on the exact 31.8 Nm Height-Adaptive trajectories (`0.00 mm` @ `da=0`).
   - Self-anchored `tp_hit` lock ONLY on already-safe downward smashes (`lx <= 3.60m`, `vz <= -1.08 m/s`,
     `tx_max <= 1.37m`); analytically pulls High-Z frame-hits into sweet-spot, pulls long High-Z balls
     inside `lx <= 3.56m`, enforces official `STR_c5` downward smash (`vz <= -1.14 m/s`), and enforces
     hard `tx_max <= 1.37m` robot-net barrier (`rnet == 0`).
3. Clock- & Target-Preconditioned (`s_vec[759:770]=6.0, s_vec[775]=12.0`) Leg-Isolated Arm PPO:
   - Bit-freezes `base`, `normalizer`, `V30_iter06` `recovery`, and `approach` leg neurons (`[:24]/[:12]`).
   - True court bounds with Wide-Y sideline relaxation (`|ly| <= 0.94m`) + exact `STR_c5` `vz <= -1.03`
     reward + landing roll/pitch stability guard + clean self-anchored retention bank.
   - Strict zero data leakage (`reserved_case_ids` + `P27` specs + `VAL256_REC` excluded).
"""
from __future__ import annotations

import argparse
import builtins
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

HERE = Path(__file__).resolve().parent
APP_ROOT = Path('/home/autodrive/supermimic_e1_v2_approach_scale')
for _p in (str(HERE), str(APP_ROOT), str(APP_ROOT / 'scripts')):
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


def compute_step16a_reward(
    row: dict,
    raw_ep: dict,
    loc_z_m: float | None,
    min_dist_m: float,
    is_wide_y: bool,
    had_bg: bool,
    min_roll_deg: float,
    max_pitch_deg: float,
) -> float:
    """True-court, Wide-Y-relaxed, official-STR (`vz <= -1.0`), backline- & landing-guarded smash reward."""
    qstr = 1.0 if (row['string'] and not row['robot_net']) else 0.0
    rnet = 1.0 if row['robot_net'] else 0.0
    bnet = 1.0 if (qstr > 0 and raw_ep.get('shuttle_net_contact')) else 0.0
    ball_rel = 1.0 if (row['success'] and row['string'] and not row['robot_net'] and not row['low_speed']) else 0.0

    v = raw_ep.get('outgoing_velocity_mps') or [float('nan')] * 3
    spd = math.hypot(*v) if all(map(math.isfinite, v)) else 0.0
    vx = float(v[0]) if (len(v) > 0 and math.isfinite(v[0])) else 0.0
    vz = float(v[2]) if (len(v) > 2 and math.isfinite(v[2])) else 1.0
    # Exact official STR_c5 ball rule requires spd >= 5.0, vx > 0, and vz <= -1.0 m/s!
    ball_str = 1.0 if (ball_rel > 0.5 and spd >= 5.03 and vx > 0.05 and vz <= -1.03) else 0.0

    sm = row.get('string_margin_m')
    sm_t = max(-1.6, min(1.0, float(sm) / 0.036)) if (sm is not None and math.isfinite(sm)) else -1.6

    # Sweet-spot centering (strong pull down from top frame on High-Z serves!)
    top_tip_pen = 0.0
    if loc_z_m is not None and math.isfinite(loc_z_m):
        top_tip_pen = (
            -2.60 * max(0.0, float(loc_z_m) - 0.008) / 0.080
            - 0.80 * max(0.0, -0.045 - float(loc_z_m)) / 0.060
        )

    ly_lim = 0.94 if is_wide_y else 0.84
    spd_lim = 4.92 if is_wide_y else 5.22
    spd_w = 2.80 if is_wide_y else 4.60
    vz_w = 1.80 if is_wide_y else 2.80

    spd_term = 0.0
    court_pen = 0.0
    if qstr > 0.5:
        spd_term = (
            1.60 * max(-1.2, min(1.0, (spd - 4.45) / 0.80))
            - spd_w * max(0.0, spd_lim - spd)
            - vz_w * max(0.0, vz + 1.15)
        )
        land = raw_ep.get('first_landing_m')
        if land and math.isfinite(land[0]) and math.isfinite(land[1]):
            lx, ly = float(land[0]), float(land[1])
            court_pen = (
                -5.60 * max(0.0, lx - 3.58)
                - 8.80 * max(0.0, lx - 3.84)
                - 3.50 * max(0.0, abs(ly) - ly_lim)
                - 1.30 * max(0.0, 2.18 - lx)
            )
        nm = row.get('net_margin_m')
        if nm is not None and math.isfinite(nm):
            court_pen -= 2.60 * max(0.0, 0.105 - float(nm))

    had_c = bool(row['string'] or row['frame'] or (sm is not None))
    dist_pen = 0.0 if had_c else -2.80 * max(0.0, min(0.40, float(min_dist_m) - 0.06))

    stab_pen = (
        (-8.00 if had_bg else 0.0)
        - 2.20 * max(0.0, -min_roll_deg - 15.0) / 20.0
        - 1.50 * max(0.0, max_pitch_deg - 11.0) / 15.0
    )

    return float(
        14.00 * ball_rel
        + 6.80 * ball_str
        + 5.50 * qstr
        + 2.80 * sm_t
        + top_tip_pen
        + spd_term
        + court_pen
        + dist_pen
        + stab_pen
        - 3.50 * bnet
        - 65.00 * rnet
    )


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--init-ckpt', type=Path,
        default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'),
    )
    p.add_argument(
        '--v33d-ckpt', type=Path,
        default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'),
    )
    p.add_argument(
        '--wm-warmstart', type=Path,
        default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_v35d_wm_cache.pt'),
    )
    p.add_argument(
        '--val-spec', type=Path,
        default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json'),
    )
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--dz-thr', type=float, default=0.038)
    p.add_argument('--dz-span', type=float, default=0.066)
    p.add_argument('--calf-nm', type=float, default=32.2)
    p.add_argument('--push-kp', type=float, default=28.4)
    p.add_argument('--push-kd', type=float, default=0.45)
    p.add_argument('--iterations', type=int, default=7)
    p.add_argument('--wm-fit-steps', type=int, default=140)
    p.add_argument('--block-ticks', type=int, default=4)
    p.add_argument('--sigma-init', type=float, default=0.042)
    p.add_argument('--sigma-final', type=float, default=0.020)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--max-ticks', type=int, default=395)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    fault_fd = os.open(args.output / 'native_fault.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    faulthandler.enable(file=fault_fd, all_threads=True)

    app = AppLauncher(args, fast_shutdown=False).app
    faulthandler.enable(file=fault_fd, all_threads=True)
    stop_request = {'signal': None}
    signal.signal(signal.SIGINT, lambda s, _f: stop_request.__setitem__('signal', signal.Signals(s).name))
    signal.signal(signal.SIGTERM, lambda s, _f: stop_request.__setitem__('signal', signal.Signals(s).name))

    try:
        _run(args, stop_request)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        if os.environ.get('QUADSMASH_SKIP_KIT_CLOSE') != '1':
            app.close()
        os._exit(0)


def _run(args, stop_request):
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from clean_highjump_controller import (
        Go2BMS69SoCGuard,
        compute_causal_height_adaptive_push,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )
    from freeze_full_racket_protocol_v4 import incoming_cases
    from distill_native_approach import compute_delta_schedule
    from run_v21_surgical_pitch_reach_climb import summarize_group
    from train_bptt_anchored import (
        ASSET_SHA, SL_START, SL_END, SL_LEN,
        ZeroAnchoredFullBodyDelta, compute_free_ball_traj, fk_from_flat49,
        build_frame69_from_s49, simulate_shuttle_flight_diff,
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
    from quadsmash.rl.supermimic_physical_dataset_v1 import STATE_FIELDS, encode_physical, decode_physical
    from quadsmash.rl.supermimic_physical_observation_v1 import capture_native_inputs
    from quadsmash.rl.supermimic_physical_world_v2 import PhysicalWorldV2
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class Step16AEnv(SuperMimicEnvV1, FrozenPanelEnv):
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

    def rollout_bptt_batch_with_vz(
        actor, ens_models, geom, rid, poly_inward, poly_boundary, data, idx,
        *, use_all_ens: bool = True, obs_noise: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        B = len(idx)
        ctx = data['ctx'][idx]
        a_nom = data['a_nom'][idx]
        obs_nom = data['obs_nom'][idx]
        s0 = data['s0'][idx]
        bp = data['bp'][idx]
        bv = data['bv'][idx]
        feet = data['feet'][idx]
        pres = data['pres'][idx]
        f0_base = data['frame0_base'][idx]
        dev = s0.device

        mod = actor.actor
        x = torch.zeros(B, 49, device=dev)
        da_prev = torch.zeros(B, 18, device=dev)
        hist_d = torch.zeros(B, 11, 69, device=dev)

        tp_l, Rr_l, tv_l, tw_l = [], [], [], []
        da_arm_l, da_leg_l = [], []
        rx_max = s0[:, 0, 36].clone()
        tx_max = s0[:, 0, 36].clone()
        ens_var_acc = 0.0

        for t in range(SL_LEN):
            s_cur = s0[:, t] + x
            f_cur, tp, Rr, tv, tw = build_frame69_from_s49(geom, rid, s_cur, bp[:, t], bv[:, t], feet[:, t], pres[:, t])
            f_delta = f_cur - f0_base[:, t]
            hist_d = torch.cat([f_delta[:, None, :], hist_d[:, :-1, :]], dim=1)

            obs_t = obs_nom[:, t].clone()
            obs_t[:, :759] = obs_t[:, :759] + hist_d.reshape(B, 759)
            obs_t[:, 776:794] = obs_t[:, 776:794] + da_prev

            norm_o = mod.normalizer(obs_t)
            norm_app = norm_o + torch.randn_like(norm_o) * obs_noise if obs_noise > 0.0 else norm_o
            agate = actor.approach_action_gate(obs_t)
            a_sim = (mod.base(norm_o) + agate * mod.approach(norm_app) * mod.approach_scale).clamp(-1.0, 1.0)
            da = a_sim - a_nom[:, t]

            tp_l.append(tp); Rr_l.append(Rr); tv_l.append(tv); tw_l.append(tw)
            da_arm_l.append(da[:, 12:18])
            da_leg_l.append(da[:, 0:12])
            rx_max = torch.maximum(rx_max, s_cur[:, 36])
            tx_max = torch.maximum(tx_max, tp[:, 0])

            if t < SL_LEN - 1:
                u = torch.cat([da, da_prev], dim=-1)
                if use_all_ens:
                    xs = [m.step(x, u, ctx[:, t]) for m in ens_models]
                    x_next = sum(xs) / len(xs)
                    if len(xs) > 1:
                        ens_var_acc = ens_var_acc + sum((xi[:, 12:18] - x_next[:, 12:18]).square().mean() for xi in xs) / len(xs)
                    x = x_next
                else:
                    x = ens_models[0].step(x, u, ctx[:, t])
                da_prev = da

        tp_all = torch.stack(tp_l, dim=1)
        Rr_all = torch.stack(Rr_l, dim=1)
        tv_all = torch.stack(tv_l, dim=1)
        tw_all = torch.stack(tw_l, dim=1)

        t_lo = 15
        bp_w, bv_w = bp[:, t_lo:], bv[:, t_lo:]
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

        b_ar = torch.arange(B, device=dev)
        d0 = d_signed[b_ar, k_star]
        d1 = d_signed[b_ar, k_star + 1]
        alpha = (d0 / (d0 - d1).clamp_min(1e-4)).clamp(0.0, 1.0)
        a1 = alpha[:, None]
        a0 = 1.0 - a1

        bp_hit = a0 * bp_w[b_ar, k_star] + a1 * bp_w[b_ar, k_star + 1]
        bv_hit = a0 * bv_w[b_ar, k_star] + a1 * bv_w[b_ar, k_star + 1]
        tp_hit = a0 * tp_w[b_ar, k_star] + a1 * tp_w[b_ar, k_star + 1]
        tv_hit = tv_w[b_ar, k_star]
        tw_hit = tw_w[b_ar, k_star]

        R_blend = a0[:, :, None] * Rr_w[b_ar, k_star] + a1[:, :, None] * Rr_w[b_ar, k_star + 1]
        ex = F.normalize(R_blend[:, :, 0], dim=-1)
        ey = F.normalize(R_blend[:, :, 1] - (R_blend[:, :, 1] * ex).sum(-1, keepdim=True) * ex, dim=-1)
        ez = torch.linalg.cross(ex, ey)

        rel_p = bp_hit - tp_hit
        loc_y = (rel_p * ey).sum(-1)
        loc_z = (rel_p * ez).sum(-1)
        loc_yz = torch.stack([loc_y, loc_z], dim=-1)

        edge_margins = loc_yz @ poly_inward.T - poly_boundary[None, :]
        sm_exact = edge_margins.min(dim=-1).values
        sm_smooth = -0.008 * torch.logsumexp(-edge_margins / 0.008, dim=-1)

        n_hit = torch.where(((ex * bv_hit).sum(-1, keepdim=True) > 0.0), -ex, ex)
        v_pt = 0.85 * (tv_hit + torch.linalg.cross(tw_hit, rel_p))
        v_rel = bv_hit - v_pt
        vn = (v_rel * n_hit).sum(-1, keepdim=True).clamp_max(0.0)
        vt = v_rel - vn * n_hit
        v_out = v_pt - 0.58 * vn * n_hit + 0.70 * vt
        spd = v_out.norm(dim=-1)
        vz = v_out[:, 2]

        lx, ly, nm = simulate_shuttle_flight_diff(bp_hit, v_out, n_steps=90, dt=0.01)
        return dict(
            loc_y=loc_y, loc_z=loc_z, sm_exact=sm_exact, sm_smooth=sm_smooth,
            lx=lx, ly=ly, nm=nm, spd=spd, vz=vz, rx_max=rx_max, tx_max=tx_max,
            da_arm=torch.stack(da_arm_l, dim=1), da_leg=torch.stack(da_leg_l, dim=1),
            ens_var=ens_var_acc / max(1, SL_LEN - 1), tp_hit=tp_hit, tp_w=tp_w,
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')

    # Verify original checkpoints on disk are untouched before starting
    v33d_sha0 = sha256_file(args.v33d_ckpt)
    v37_sha0 = sha256_file(args.init_ckpt)
    assert v33d_sha0 == 'a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b', f'Unexpected V33d SHA: {v33d_sha0}'
    assert v37_sha0 == 'db542764bf76cfb9038386f20d21ebf6512efe035a2aade986b322263239944d', f'Unexpected V37 SHA: {v37_sha0}'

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

    # 256 strictly disjoint serves for fresh 32.2 Nm BMS WM calibration (128 PA + 128 PB enriched in High-Z & Wide-Y)
    wm_pa_all = [c for c in incoming_cases(240, 983001, 'A') if c['case_id'] not in forb]
    wm_pb_all = [c for c in incoming_cases(420, 983002, 'B') if c['case_id'] not in forb]
    wm_pb_hd = [c for c in wm_pb_all if (
        c['prediction_only']['intercept_position_m'][2] >= 1.825
        or abs(c['prediction_only']['intercept_position_m'][1]) >= 0.110
    )]
    wm_pb_md = [c for c in wm_pb_all if c not in wm_pb_hd]
    wm_train256 = wm_pa_all[:128] + wm_pb_hd[:84] + wm_pb_md[:44]
    assert len(wm_train256) == 256 and all(c['case_id'] not in forb for c in wm_train256)
    forb.update(c['case_id'] for c in wm_train256)
    print(f'[Step16A Panels] 256 fresh BMS-32.2Nm WM serves + isolated VAL256_REC + disjoint PPO stream. Forbidden={len(forb)}', flush=True)

    hard_pool: dict[str, dict] = {}

    def sample_iter_serves64(it_idx: int) -> tuple[list[dict], int]:
        hard_list = list(hard_pool.values())
        n_hard = min(24, len(hard_list))
        if n_hard > 0:
            rng_np = np.random.default_rng(args.seed + 39777 * (it_idx + 1))
            pick_idx = rng_np.choice(len(hard_list), size=n_hard, replace=False)
            chosen_hard = [hard_list[int(i)] for i in pick_idx]
        else:
            chosen_hard = []
        need = 64 - n_hard
        n_pa = min(18, need // 2)
        n_pb = need - n_pa
        pa_raw = [c for c in incoming_cases(240, 985000 + 1091 * it_idx, 'A') if c['case_id'] not in forb]
        pb_raw = [c for c in incoming_cases(440, 986000 + 1091 * it_idx, 'B') if c['case_id'] not in forb]
        pb_hd = [c for c in pb_raw if (
            c['prediction_only']['intercept_position_m'][2] >= 1.825
            or abs(c['prediction_only']['intercept_position_m'][1]) >= 0.110
            or abs(c['prediction_only']['flight_time_s'] - 0.750) >= 0.055
        )]
        pb_md = [c for c in pb_raw if c not in pb_hd]
        n_hd = min(int(round(n_pb * 0.72)), len(pb_hd))
        fresh = pa_raw[:n_pa] + pb_hd[:n_hd] + pb_md[:(n_pb - n_hd)]
        assert len(fresh) == need
        forb.update(c['case_id'] for c in fresh)
        return chosen_hard + fresh, n_hard

    # === 2. Load Checkpoints & Resident Environment ===
    ck_init = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
    ck_v33d = torch.load(args.v33d_ckpt, map_location='cpu', weights_only=False)
    cb_warm = torch.load(args.wm_warmstart, map_location='cpu', weights_only=False)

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
    env = Step16AEnv(
        cfg, cases=val256_cases, reset_noise=noise,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=ab_contract['contact_flight_recovery'],
        relaxed_protocol=None,
        approach_ball_protocol=ab_contract['approach_ball_scoring'],
        relaxed_survival_diagnostic=False,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    # Configure exact base actuators matching CoupledEnvCfg (23.5 Nm, 30.0 rad/s, Kp=25.0, Kd=0.50)
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)

    DZ_THR = float(args.dz_thr)
    DZ_SPAN = float(args.dz_span)
    CALF_NM = float(args.calf_nm)
    PUSH_KP = float(args.push_kp)
    PUSH_KD = float(args.push_kd)

    def apply_bms_push_schedule(rc_live, j_clock_vec: torch.Tensor) -> None:
        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
            rc_live, j_clock_vec,
            dz_thr_m=DZ_THR, dz_span_m=DZ_SPAN,
            base_calf_nm=23.5, max_calf_nm=CALF_NM,
            base_kp=25.0, max_kp=PUSH_KP, base_kd=0.50, min_kd=PUSH_KD,
            push_lo=1.04, push_hi=1.21,
        )
        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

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

    def summarize_ball_strict(rows, raws):
        s = summarize_group(rows, raws)
        b_str, low5, shlw_vz, pa_str, pb_str, bg_cnt = 0, 0, 0, 0, 0, 0
        lzs = []
        for r, raw in zip(rows, raws):
            if raw.get('body_ground_seen'):
                bg_cnt += 1
            _, lz = signed_string_margin_and_locz(raw.get('first_approach_contact_motion'))
            if lz is not None:
                lzs.append(lz)
            ok_rel = bool(r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
            v = raw.get('outgoing_velocity_mps') or [float('nan')] * 3
            spd = math.hypot(*v) if all(map(math.isfinite, v)) else 0.0
            vx = float(v[0]) if (len(v) > 0 and math.isfinite(v[0])) else 0.0
            vz = float(v[2]) if (len(v) > 2 and math.isfinite(v[2])) else 1.0
            if ok_rel:
                if spd >= 5.0 and vx > 0.0 and vz <= -1.0:
                    b_str += 1
                    if raw.get('case_id', '').startswith('A-'):
                        pa_str += 1
                    else:
                        pb_str += 1
                elif spd < 5.0:
                    low5 += 1
                else:
                    shlw_vz += 1
        s.update(b_str=b_str, low5=low5, shlw_vz=shlw_vz, pa_str=pa_str, pb_str=pb_str, bg_early=bg_cnt,
                 med_lz_mm=round(float(np.median(lzs) * 1000.0), 1) if lzs else 0.0)
        return s

    # === 3. Snapshot Tick 197 (pre-launch, 100% ball-independent & 23.5 Nm exact) ===
    t0 = time.perf_counter()
    obs_d, _ = wrapper.reset()
    p_obs = obs_d['policy']
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            act = policy_forward(act_init, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(act_init.approach_action_gate(p_obs))
            obs_d, _, _, _ = wrapper.step(act)
            p_obs = obs_d['policy']
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = p_obs.clone()
    print(f'[Step16A Snapshot] Captured tick {args.snapshot_tick} in {time.perf_counter()-t0:.1f}s!', flush=True)

    def restore_snapshot_clean(cases_list: list):
        with torch.inference_mode():
            snapshot.restore(env)
            env.cases = cases_list
            bms_guard.reset()
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            return env._sm_residual_controller.reference_controller

    # === 4. Phase 1+2: Calibrate FRESH 3-Member Approach WM Directly Around 31.8 Nm BMS Trajectory ===
    CAP_START, CAP_END = 200, 300
    cache_pt = args.output / 'step16a_bms_wm_cache.pt'
    geom = PhysicalWorldV2(ASSET_SHA).geometry.to(device)
    rid = geom.ids['Racket']
    poly = torch.tensor(string_polygon(load_racket()), dtype=torch.float32, device=device)
    edge = poly.roll(-1, 0) - poly
    poly_inward = F.normalize(torch.stack((-edge[:, 1], edge[:, 0]), dim=-1), dim=-1)
    poly_boundary = (poly * poly_inward).sum(-1)

    def rollout_capture(
        actor_eval, cases256: list, delta_arm_sched: torch.Tensor | None = None,
        record_tape: bool = True, stop_at_cap_end: bool = False,
    ):
        rc_live = restore_snapshot_clean(cases256)
        p_obs_c = obs_snap.clone()
        first, cursor, frames = {}, 0, []
        m_eval = actor_eval.actor
        t_s = time.perf_counter()
        end_tick = CAP_END if stop_at_cap_end else args.max_ticks
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, end_tick):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs_c, mode=rec_mode).to(p_obs_c.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                norm = m_eval.normalizer(p_obs_c)
                agate = actor_eval.approach_action_gate(p_obs_c)
                act = (m_eval.base(norm) + rg * m_eval.recovery(norm) * m_eval.recovery_scale
                       + agate * m_eval.approach(norm) * m_eval.approach_scale).clamp(-1.0, 1.0)
                if delta_arm_sched is not None and CAP_START <= tick < CAP_END:
                    act = act.clone()
                    act[:, 12:18] = (act[:, 12:18] + agate[:, 12:18] * delta_arm_sched[tick - CAP_START]).clamp(-1.0, 1.0)
                if tick >= 200:
                    apply_bms_push_schedule(rc_live, p_obs_c[:, 775])
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)

                fr = None
                if record_tape and CAP_START <= tick < CAP_END:
                    phys = capture_native_inputs(env)
                    fr = dict(
                        state=encode_physical({k: getattr(phys, k) for k, _ in STATE_FIELDS}).float().cpu(),
                        observation=p_obs_c.float().cpu(),
                        request=act.float().cpu(),
                        had_contact=env.rally.had_contact.bool().cpu(),
                    )
                obs_n, _, _, _ = wrapper.step(act)
                p_obs_c = obs_n['policy']
                if tick >= 200:
                    bms_guard.update(env.robot.data.applied_torque, active_mask=(env.episode_index == 0))
                if fr is not None:
                    frames.append(fr)
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes and (not record_tape or tick >= CAP_END):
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
                    first_approach_contact_motion=None, body_ground_seen=False,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        tape = {k: torch.stack([f[k] for f in frames], dim=0) for k in frames[0]} if frames else None
        return rows, ordered_raw, tape, time.perf_counter() - t_s

    if cache_pt.exists():
        cb_wm = torch.load(cache_pt, map_location='cpu', weights_only=False)
        nom_rows, nom_raws, nom_tape = cb_wm['nom_rows'], cb_wm['nom_raws'], cb_wm['nom_tape']
        wm_wide_flags = cb_wm['wm_wide_flags']
        ens_models = []
        for st_w in cb_wm['ens_states']:
            wm = ZeroAnchoredFullBodyDelta(hidden=384).to(device)
            wm.load_state_dict(st_w, strict=True)
            wm.eval()
            for p_w in wm.parameters():
                p_w.requires_grad_(False)
            ens_models.append(wm)
        print(f"[PHASE 1+2 RELOADED] Step16A BMS-31.8Nm Fresh WM pe_mm={cb_wm['pe_mm']:.2f}mm", flush=True)
    else:
        nom_rows, nom_raws, nom_tape, dt_a = rollout_capture(act_init, wm_train256, None, record_tape=True, stop_at_cap_end=False)
        s_nom = summarize_ball_strict(nom_rows, nom_raws)
        bms_nom = bms_guard.summary_dict()
        print(
            f"[PHASE 1A V37f+BMS31.8 FRESH 256] ({dt_a:.1f}s) b_rel={s_nom['ok']}/256 [A={s_nom['okA']} B={s_nom['okB']}] "
            f"b_str={s_nom['b_str']}/256 (low<5={s_nom['low5']} shlwVZ={s_nom['shlw_vz']}) qstr={s_nom['str']} frm={s_nom['frm']} "
            f"lob={s_nom['loob']} wob={s_nom['woob']} bnet={s_nom['bnet']} rnet={s_nom['rnet']} bg={s_nom['bg_early']} "
            f"lz={s_nom['med_lz_mm']:+.1f}mm | BMS={bms_nom['bms_69soc_safe_count']}/256 (pk={bms_nom['peak_sum12_tau_nm']}Nm)",
            flush=True,
        )

        rng_p = np.random.default_rng(1601)
        d_sched_list = []
        for i in range(256):
            hc = nom_tape['had_contact'][:, i].numpy()
            pk = float(CAP_START + int(hc.nonzero()[0][0])) if hc.any() else 274.0
            off = np.zeros(18); rmp = np.zeros(18)
            off[12:18] = rng_p.normal(0.0, 0.024, size=6)
            rmp[12:18] = rng_p.normal(0.0, 0.020, size=6)
            d_sched_list.append(compute_delta_schedule(100, CAP_START, off, rmp, pk, 46.0)[:, 12:18])
        delta_sched_gpu = torch.stack(d_sched_list, dim=1).float().to(device)
        _, _, prb_tape, dt_b = rollout_capture(act_init, wm_train256, delta_sched_gpu, record_tape=True, stop_at_cap_end=True)

        t_wm = time.perf_counter()
        ctx_l, da_l, y_l, m_l, ct_l, s0_l = [], [], [], [], [], []
        for i in range(256):
            hc0 = nom_tape['had_contact'][:SL_END, i]; hc1 = prb_tape['had_contact'][:SL_END, i]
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
        n_tot_p = len(ctx_p); n_tr_p = int(0.82 * n_tot_p)
        w_dim = torch.tensor([6.0] * 12 + [15.0] * 6 + [0.3] * 12 + [0.55] * 6 + [38.0] * 3 + [28.0] * 4 + [2.2] * 3 + [1.1] * 3, device=device)

        ens_models, val_preds, ens_states = [], [], []
        for st_w in cb_warm['ens_states']:
            wm = ZeroAnchoredFullBodyDelta(hidden=384).to(device)
            wm.load_state_dict(st_w, strict=True)
            wm_anc = [p_w.detach().clone() for p_w in wm.parameters()]
            opt_w = torch.optim.AdamW(wm.parameters(), lr=3.0e-4, weight_decay=1e-4)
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
                loss_w = l_st / (SL_LEN - 1) + 340.0 * pos_l + 40.0 * nrm_l + 2.5 * vel_l + 0.6 * prox_w
                opt_w.zero_grad(set_to_none=True); loss_w.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.5); opt_w.step()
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
            print(f"[PHASE 2 BMS-31.8Nm FRESH WM CALIBRATED] (probe={dt_b:.1f}s, fit={time.perf_counter()-t_wm:.1f}s) Held-out 3D err = {pe_mm:.2f} mm (on {sh_mm:.1f} mm shift; 0.00 mm @ da=0)!", flush=True)
        wm_wide_flags = [case_wide_y(c) for c in wm_train256]
        torch.save(dict(nom_rows=nom_rows, nom_raws=nom_raws, nom_tape=nom_tape, s_nom=s_nom,
                        pe_mm=pe_mm, ens_states=ens_states, wm_wide_flags=wm_wide_flags), cache_pt)

    # Build fresh self-anchored WM tensors
    bp_free, bv_free = compute_free_ball_traj(nom_tape['state'], start_idx=25, end_idx=SL_END)
    T_s = nom_tape['state'][SL_START:SL_END].float()
    wm_items = dict(ctx=[], a_nom=[], obs_nom=[], s0=[], bp=[], bv=[], feet=[], pres=[], is_panel_a=[], c0_rel=[])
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
        wm_items['feet'].append(feet_i); wm_items['pres'].append(pres_i)
        wm_items['is_panel_a'].append(1.0 if nom_rows[i]['case_id'].startswith('A-') else 0.0)
        wm_items['c0_rel'].append(c0)
    wm_data = {k: torch.stack(v, 0).to(device) if torch.is_tensor(v[0]) else torch.tensor(v, device=device) for k, v in wm_items.items()}
    wm_wide_t = torch.tensor(wm_wide_flags, dtype=torch.bool, device=device)
    wm_ly_lim = torch.where(wm_wide_t, torch.tensor(0.94, device=device), torch.tensor(0.84, device=device))
    wm_spd_lim = torch.where(wm_wide_t, torch.tensor(4.92, device=device), torch.tensor(5.22, device=device))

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
        bo0 = rollout_bptt_batch_with_vz(act_init, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, all256, use_all_ens=True)
        wm_data['tp_anchor'] = bo0['tp_hit'].detach().clone()
        wm_data['base_qstr'] = (bo0['sm_exact'] >= 0.005).detach().clone()
        wm_data['base_safe'] = (
            (bo0['sm_exact'] >= 0.013)
            & (bo0['lx'] >= 2.18) & (bo0['lx'] <= 3.60)
            & (bo0['ly'].abs() <= wm_ly_lim)
            & (bo0['spd'] >= wm_spd_lim)
            & (bo0['vz'] <= -1.08)
            & (bo0['tx_max'] <= 1.37)
        ).detach().clone()
        print(f"[Step16A Fresh-WM Self-Anchor] base_qstr={int(wm_data['base_qstr'].sum())}/256, base_safe={int(wm_data['base_safe'].sum())}/256, wideY={int(wm_wide_t.sum())}/256", flush=True)

    # === 5. Exact Leg-Isolated Arm-Only Parameterization (rnet == 0 mathematical invariant) ===
    s_vec = torch.ones(794, dtype=torch.float32, device=device)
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
        {'params': [W0_m, b0_m], 'lr': 2.5e-5},
        {'params': [W2_m, b2_m, W4_m, b4_m], 'lr': 1.7e-4},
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

    def attach_t2_meta(ck_in: dict, meta: dict) -> dict:
        ck_o = copy.deepcopy(ck_in)
        t2_meta = dict(
            schema='causal-height-adaptive-bms69-v37wm-approach-v1',
            hw_unlocked=True,
            phase_scheduled_calf_effort=True,
            causal_height_adaptive=True,
            dz_thr=DZ_THR,
            dz_span=DZ_SPAN,
            hip_thigh_nm=23.5,
            base_calf_nm=23.5,
            calf_nm=CALF_NM,
            hip_thigh_vel=30.0,
            calf_vel=30.0,
            push_kp=PUSH_KP,
            push_kd=PUSH_KD,
            push_local_lo=1.04,
            push_local_hi=1.21,
            stage_meta=meta,
        )
        ck_o['metadata']['t2_30nm_complete5'] = t2_meta
        ck_o['metadata']['bridge_45nm_coadapt'] = t2_meta
        return ck_o

    def pack_ckpt_from_pars(ps_list, meta: dict) -> dict:
        w0, b0, w2, b2, w4, b4 = ps_list
        ck_o = attach_t2_meta(ck_init, meta)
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
        ck_o['metadata']['step16a_bms_highjump_approach_wm'] = meta
        for k in st:
            if not k.startswith('actor.approach.'):
                assert torch.equal(st[k], ck_init['actor'][k])
        assert torch.equal(st['actor.approach.0.weight'][:24], ck_init['actor']['actor.approach.0.weight'][:24])
        assert torch.equal(st['actor.approach.4.weight'][:12], ck_init['actor']['actor.approach.4.weight'][:12])
        return ck_o

    ret_z, ret_ag, ret_mu = [], [], []
    snap_it3 = [p_t.detach().clone() for p_t in arm_pars]
    snap_it5 = [p_t.detach().clone() for p_t in arm_pars]
    iter_logs = []
    K_blk = args.block_ticks

    # === 6. Main Real-PhysX 4-Way Antithetic GAE-Critic PPO + Fresh-WM Loop ===
    for it in range(args.iterations):
        if stop_request['signal']:
            break
        serves64, n_hard = sample_iter_serves64(it)
        cases256 = [c for c in serves64 for _ in range(4)]
        wide_flags256 = [case_wide_y(c) for c in cases256]
        frac_it = it / max(1, args.iterations - 1)
        sigma = args.sigma_init * (1.0 - frac_it) + args.sigma_final * frac_it

        rc_live = restore_snapshot_clean(cases256)
        p_obs = obs_snap.clone()
        first, cursor = {}, 0
        min_dist = torch.full((lanes,), 9.9, dtype=torch.float32, device=device)
        min_roll_deg = torch.zeros((lanes,), dtype=torch.float32, device=device)
        max_pitch_deg = torch.zeros((lanes,), dtype=torch.float32, device=device)
        latched_bg = torch.zeros((lanes,), dtype=torch.bool, device=device)

        rng = torch.Generator(device=device)
        rng.manual_seed(args.seed + 374729 * (it + 1))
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
                        blk_step_pen.append((-0.020 * cur_eps.square().sum(-1) * b_active.float()).cpu())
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
                    blk_step_pen.append((-0.020 * cur_eps.square().sum(-1) * b_active.float()).cpu())
                    blk_tfrac.append(torch.full((lanes,), 1.0))
                    acc_norm.clear(); acc_ag.clear(); acc_mu.clear(); acc_mask.clear()
                    cur_eps.zero_()
                elif tick < 236 or tick > 304:
                    cur_eps.zero_()

                pre_active = (env.episode_index == 0) & (~env.rally.had_contact) & (agate[:, 12:18].amax(-1) > 0.04)
                eff_eps = cur_eps * pre_active[:, None].float()
                app_full = torch.cat([app_leg, mu_arm + eff_eps], dim=-1)
                act = (base_all + rec_all + agate * app_full * mod_ref.approach_scale).clamp(-1.0, 1.0)

                if tick >= 200:
                    apply_bms_push_schedule(rc_live, p_obs[:, 775])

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

                if tick >= 295:
                    live0 = (env.episode_index == 0)
                    g_b = env.robot.data.projected_gravity_b
                    r_deg = torch.atan2(g_b[:, 1], -g_b[:, 2]) * (180.0 / math.pi)
                    p_deg = torch.asin(g_b[:, 0].clamp(-1.0, 1.0)) * (180.0 / math.pi)
                    min_roll_deg = torch.where(live0, torch.minimum(min_roll_deg, r_deg), min_roll_deg)
                    max_pitch_deg = torch.where(live0, torch.maximum(max_pitch_deg, p_deg), max_pitch_deg)
                    latched_bg |= (live0 & env.body_ground_seen)

                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                if tick >= 200:
                    bms_guard.update(env.robot.data.applied_torque, active_mask=(env.episode_index == 0))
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
                    first_approach_contact_motion=None, body_ground_seen=bool(latched_bg[ln].item()),
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        min_d_cpu = min_dist.cpu().tolist()
        mr_cpu = min_roll_deg.cpu().tolist()
        mp_cpu = max_pitch_deg.cpu().tolist()
        bg_cpu = latched_bg.cpu().tolist()

        term_rews = torch.zeros(lanes, dtype=torch.float32, device=device)
        for ln in range(lanes):
            _, lz = signed_string_margin_and_locz(ordered_raw[ln].get('first_approach_contact_motion'))
            hb = bool(bg_cpu[ln] or ordered_raw[ln].get('body_ground_seen'))
            term_rews[ln] = compute_step16a_reward(
                rows[ln], ordered_raw[ln], lz, min_d_cpu[ln], wide_flags256[ln], hb, mr_cpu[ln], mp_cpu[ln]
            )

        # Update hard curriculum pool & clean retention bank (requiring exact downward STR & lx <= 3.60m!)
        for si in range(64):
            r0, raw0 = rows[4 * si], ordered_raw[4 * si]
            cid = serves64[si]['case_id']
            wy = wide_flags256[4 * si]
            ok_rel = bool(r0['success'] and r0['string'] and not r0['robot_net'] and not r0['low_speed'])
            v0 = raw0.get('outgoing_velocity_mps') or [float('nan')] * 3
            spd0 = math.hypot(*v0) if all(map(math.isfinite, v0)) else 0.0
            vz0 = float(v0[2]) if (len(v0) > 2 and math.isfinite(v0[2])) else 1.0
            l0 = raw0.get('first_landing_m') or [4.0, 0.0, 0.0]
            lx0 = float(l0[0]) if math.isfinite(l0[0]) else 4.0
            ly0 = abs(float(l0[1])) if math.isfinite(l0[1]) else 2.0
            sm0 = float(r0.get('string_margin_m') or 0.0)
            hb0 = bool(bg_cpu[4 * si] or raw0.get('body_ground_seen'))
            clean_win = (
                ok_rel and (not hb0) and lx0 <= 3.62
                and ly0 <= (0.93 if wy else 0.84)
                and spd0 >= (4.92 if wy else 5.15)
                and vz0 <= -1.06 and sm0 >= 0.013
            )
            if clean_win:
                hard_pool.pop(cid, None)
                if det_pre_z[si]:
                    ret_z.append(torch.stack(det_pre_z[si], 0))
                    ret_ag.append(torch.stack(det_pre_ag[si], 0))
                    ret_mu.append(torch.stack(det_pre_mu[si], 0))
            elif (not ok_rel) or hb0 or lx0 > 3.70 or vz0 > -1.02 or ((not wy) and spd0 < 5.05):
                if len(hard_pool) < 160:
                    hard_pool[cid] = serves64[si]
        if sum(len(x) for x in ret_z) > 20000:
            ret_z = ret_z[-200:]; ret_ag = ret_ag[-200:]; ret_mu = ret_mu[-200:]

        # === Hybrid Group-Centered + Temporal Residual GAE(0.99, 0.95) ===
        B_steps = len(blk_norm)
        t_norm = torch.stack(blk_norm, 0).to(device)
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
            vals = critic(t_norm.reshape(-1, 794), t_frac.reshape(-1)).view(B_steps, lanes)
            vals = vals * t_mask.float()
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

        with torch.no_grad():
            logp_old = -0.5 * ((f_z - f_mu0) / sigma).square().sum(-1)
        pre_step_pars = [p_t.detach().clone() for p_t in arm_pars]
        rc_z = torch.cat(ret_z, 0) if ret_z else None
        rc_ag = torch.cat(ret_ag, 0) if ret_ag else None
        rc_mu = torch.cat(ret_mu, 0) if ret_mu else None

        wm_loss_val = 0.0
        for _ep in range(4):
            perm_p = torch.randperm(len(f_norm), device=device)
            for s_i in range(0, len(f_norm), 256):
                mb = perm_p[s_i:s_i + 256]
                opt_actor.zero_grad(set_to_none=True)

                mu_new = arm_forward_from_pars(f_norm[mb], arm_pars)
                logp_new = -0.5 * ((f_z[mb] - mu_new) / sigma).square().sum(-1)
                ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()

                with torch.no_grad():
                    mu_ref = arm_forward_from_pars(f_norm[mb], ref_pars)
                loss_kl = 2.0 * (mu_new - f_mu0[mb]).square().mean() + 0.35 * (mu_new - mu_ref).square().mean()

                loss_ret = torch.zeros((), device=device)
                if rc_z is not None and len(rc_z) >= 64:
                    ri = torch.randint(0, len(rc_z), (min(512, len(rc_z)),))
                    xz, xag, xmu = rc_z[ri].to(device), rc_ag[ri].to(device), rc_mu[ri].to(device)
                    pr_c = xag * arm_forward_from_pars(xz, arm_pars)
                    tg_c = xag * xmu
                    loss_ret = 3.0 * (pr_c - tg_c).square().mean()

                (loss_ppo + loss_kl + loss_ret).backward()

                # Fresh BMS-31.8Nm Self-Anchored 3-Member Differentiable Flight WM Auxiliary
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
                    out_w = rollout_bptt_batch_with_vz(
                        wm_proxy, ens_models, geom, rid, poly_inward, poly_boundary, wm_data, b_wm,
                        use_all_ens=False, obs_noise=0.004,
                    )
                    qm = wm_data['base_qstr'][b_wm].float()
                    sf = wm_data['base_safe'][b_wm].float()
                    ly_b = wm_ly_lim[b_wm]
                    spd_b = wm_spd_lim[b_wm]
                    l_plk = 14000.0 * (out_w['tp_hit'] - wm_data['tp_anchor'][b_wm]).square().sum(-1) * sf
                    l_skp = 2600.0 * F.relu(0.019 - out_w['sm_smooth']).square() + 180.0 * F.relu(out_w['loc_z'] - 0.012).square()
                    l_flt = (
                        135.0 * F.relu(out_w['lx'] - 3.56).square()
                        + 24.0 * F.relu(2.20 - out_w['lx']).square()
                        + 55.0 * F.relu(out_w['ly'].abs() - ly_b).square()
                        + 125.0 * F.relu(spd_b - out_w['spd']).square()
                        + 95.0 * F.relu(out_w['vz'] + 1.14).square()
                        + 115.0 * F.relu(0.11 - out_w['nm']).square()
                    ) * qm
                    l_rnet = 220.0 * F.relu(out_w['tx_max'] - 1.37).square() + 160.0 * F.relu(out_w['rx_max'] - 1.06).square()
                    l_wm = 0.024 * (((l_plk + l_skp + l_flt + l_rnet).clamp(max=18.0)).mean())
                    wm_loss_val = float(l_wm.item())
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
                        sc_g = min(1.0, 0.25 / float(gn_wm))
                        W0_m.grad.add_(gw0 * sc_g); b0_m.grad.add_(gb0 * sc_g)
                        W2_m.grad.add_(gw2 * sc_g); b2_m.grad.add_(gb2 * sc_g)
                        W4_m.grad.add_(gw4 * sc_g); b4_m.grad.add_(gb4 * sc_g)

                torch.nn.utils.clip_grad_norm_(arm_pars, 1.0)
                opt_actor.step()

        with torch.no_grad():
            d_step = float((arm_forward_from_pars(f_norm, arm_pars) - f_mu0).square().mean().sqrt())
            if d_step > 0.0105:
                al_tr = 0.0105 / d_step
                for p_cur, p_old in zip(arm_pars, pre_step_pars):
                    p_cur.data.copy_(p_old + al_tr * (p_cur.data - p_old))
                d_step = 0.0105
            d_ref = float((arm_forward_from_pars(f_norm, arm_pars) - arm_forward_from_pars(f_norm, ref_pars)).square().mean().sqrt())
            for e_p, p_cur in zip(ema_pars, arm_pars):
                e_p.mul_(0.74).add_(p_cur.data, alpha=0.26)

        det_rows = [rows[4 * i] for i in range(64)]
        det_raws = [ordered_raw[4 * i] for i in range(64)]
        sd = summarize_ball_strict(det_rows, det_raws)
        exp_rows = [rows[ln] for ln in range(lanes) if (ln % 4) != 0]
        exp_raws = [ordered_raw[ln] for ln in range(lanes) if (ln % 4) != 0]
        se = summarize_ball_strict(exp_rows, exp_raws)
        bms_it = bms_guard.summary_dict()
        row_log = dict(
            iter=it, sigma=round(sigma, 4), dt_s=round(time.perf_counter() - t_ro, 1),
            hard=f'{n_hard}/{len(hard_pool)}',
            det_rel=sd['ok'], det_str=sd['b_str'], det_q=sd['str'], det_frm=sd['frm'],
            det_lob=sd['loob'], det_wob=sd['woob'], det_low5=sd['low5'], det_shlw=sd['shlw_vz'], det_bg=sd['bg_early'],
            exp_rel=se['ok'], exp_str=se['b_str'], det_rnet=sd['rnet'],
            lz_mm=sd['med_lz_mm'], step_da=round(d_step, 4), ref_da=round(d_ref, 4), wm_l=round(wm_loss_val, 4),
            bms_safe=bms_it['bms_69soc_safe_count'], bms_pk_nm=bms_it['peak_sum12_tau_nm'],
        )
        iter_logs.append(row_log)
        print(
            f"[Step16A it={it:02d}] ({row_log['dt_s']:.1f}s) sig={sigma:.3f} hard={row_log['hard']} | "
            f"DET b_rel={sd['ok']:2d}/64 b_str={sd['b_str']:2d}/64 (q={sd['str']:2d} frm={sd['frm']:2d} "
            f"lob={sd['loob']} wob={sd['woob']} low5={sd['low5']} shVZ={sd['shlw_vz']} bg={sd['bg_early']} rnet={sd['rnet']}) | "
            f"EXP b_rel={se['ok']:3d}/192 b_str={se['b_str']:3d}/192 | lz={sd['med_lz_mm']:+.1f}mm "
            f"dS={d_step:.4f} dR={d_ref:.4f} wm={wm_loss_val:.4f} bms={bms_it['bms_69soc_safe_count']}/256({bms_it['peak_sum12_tau_nm']}Nm)",
            flush=True,
        )
        if it == 3:
            snap_it3 = [p_t.detach().clone() for p_t in arm_pars]
        if it == 4:
            snap_it5 = [p_t.detach().clone() for p_t in arm_pars]
        torch.save(pack_ckpt_from_pars(arm_pars, row_log), args.output / f'iter_{it:02d}.pt')
        write_json(args.output / 'progress_summary.json', dict(iter_logs=iter_logs))

    # === 7. Real 16 kHz PhysX Isolated VAL256_REC Championship (with BMS-31.8Nm Push-Off!) ===
    ck_v33d_bms = attach_t2_meta(ck_v33d, dict(stage='Base_V33d_BMS'))
    ck_v37f_bms = attach_t2_meta(ck_init, dict(stage='Base_V37f_BMS'))
    ck_it3 = pack_ckpt_from_pars(snap_it3, dict(stage='Step16a_iter03'))
    ck_it4 = pack_ckpt_from_pars(snap_it5, dict(stage='Step16a_iter04'))
    ck_ema = pack_ckpt_from_pars(ema_pars, dict(stage='Step16a_EMASoup'))
    ck_fin = pack_ckpt_from_pars(arm_pars, dict(stage='Step16a_Final'))
    finalists = [
        ('Base_V33d_BMS', ck_v33d_bms),
        ('Base_V37f_BMS', ck_v37f_bms),
        ('Step16a_iter03', ck_it3),
        ('Step16a_iter04', ck_it4),
        ('Step16a_EMASoup', ck_ema),
        ('Step16a_Final', ck_fin),
    ]
    for nm, ck in finalists:
        torch.save(ck, args.output / f'cand_{nm}.pt')

    val_summary = {}
    print('\n=== [STEP 16A REAL 16 kHz PHYSX ISOLATED VAL256_REC CHAMPIONSHIP (BMS 31.8 Nm)] ===', flush=True)
    for nm, ck in finalists:
        t_v = time.perf_counter()
        act_e = ld_act(ck)
        m_e = act_e.actor
        rc_live = restore_snapshot_clean(val256_cases)
        p_obs_v = obs_snap.clone()
        first, cursor = {}, 0
        v_min_roll = torch.zeros((lanes,), dtype=torch.float32, device=device)
        v_bg = torch.zeros((lanes,), dtype=torch.bool, device=device)
        with torch.inference_mode():
            for tick in range(args.snapshot_tick, args.max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs_v, mode=rec_mode).to(p_obs_v.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                norm = m_e.normalizer(p_obs_v)
                ag = act_e.approach_action_gate(p_obs_v)
                act = (m_e.base(norm) + rg * m_e.recovery(norm) * m_e.recovery_scale
                       + ag * m_e.approach(norm) * m_e.approach_scale).clamp(-1.0, 1.0)
                if tick >= 200:
                    apply_bms_push_schedule(rc_live, p_obs_v[:, 775])
                if tick >= 295:
                    live0 = (env.episode_index == 0)
                    g_b = env.robot.data.projected_gravity_b
                    r_deg = torch.atan2(g_b[:, 1], -g_b[:, 2]) * (180.0 / math.pi)
                    v_min_roll = torch.where(live0, torch.minimum(v_min_roll, r_deg), v_min_roll)
                    v_bg |= (live0 & env.body_ground_seen)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(ag)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs_v = obs_n['policy']
                if tick >= 200:
                    bms_guard.update(env.robot.data.applied_torque, active_mask=(env.episode_index == 0))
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
                    first_approach_contact_motion=None, body_ground_seen=bool(v_bg[ln].item()),
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows_v = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        sv = summarize_ball_strict(rows_v, ordered_raw)
        bms_v = bms_guard.summary_dict()
        sv['dt_s'] = round(time.perf_counter() - t_v, 1)
        sv['bg_latched'] = int(v_bg.sum().item())
        sv['roll_p10_deg'] = round(float(torch.quantile(v_min_roll, 0.10).item()), 1)
        sv['bms_69soc'] = bms_v
        val_summary[nm] = sv
        write_json(args.output / 'summary.json', dict(val256=val_summary, iter_logs=iter_logs))
        print(
            f"  {nm:18s} ({sv['dt_s']:.1f}s): b_rel={sv['ok']:3d}/256 [A={sv['okA']:3d} B={sv['okB']:3d}] | "
            f"b_str={sv['b_str']:3d}/256 [A={sv['pa_str']:3d} B={sv['pb_str']:3d}] (low<5={sv['low5']:2d} shVZ={sv['shlw_vz']:2d}) | "
            f"qstr={sv['str']:3d} frm={sv['frm']:2d} lob={sv['loob']:2d} wob={sv['woob']} bnet={sv['bnet']} "
            f"bg={sv['bg_latched']:2d} rP10={sv['roll_p10_deg']:+.1f}deg rnet={sv['rnet']} lz={sv['med_lz_mm']:+.1f}mm "
            f"| BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm)",
            flush=True,
        )

    valid = [(nm, ck, val_summary[nm]) for nm, ck in finalists if val_summary[nm]['rnet'] == 0]
    if not valid:
        valid = [(nm, ck, val_summary[nm]) for nm, ck in finalists]
    win_nm, win_ck, win_s = max(
        valid,
        key=lambda x: (-x[2]['rnet'], 1.6 * x[2]['ok'] + 1.2 * x[2]['b_str'] + 0.35 * x[2]['str'] - 1.5 * x[2]['bg_latched'], x[2]['ok'], x[2]['b_str']),
    )
    torch.save(win_ck, args.output / 'step16a_grand_champion.pt')
    assert sha256_file(args.v33d_ckpt) == v33d_sha0
    assert sha256_file(args.init_ckpt) == v37_sha0
    write_json(args.output / 'summary.json', dict(winner=win_nm, val256=val_summary, iter_logs=iter_logs))
    print(f"\n[STEP 16A CHAMPION] Winner={win_nm}: b_rel={win_s['ok']}/256, b_str={win_s['b_str']}/256, qstr={win_s['str']}, lob={win_s['loob']}, bg={win_s['bg_latched']}, rnet={win_s['rnet']}", flush=True)


if __name__ == '__main__':
    main()
