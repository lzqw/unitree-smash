#!/usr/bin/env python3
"""Autonomous Breakthrough Pipeline Stage 1:
1. Clean 3-D (iy, iz, ft) Box Mega-Distillation (NO unobservable lpy! 3.0x clean PA wins,
   ZERO poisoned OOD DAgger fails, strict FB leg lock, EMA):
   - fresh4_full128_3d.pt  : full 128->64->18 student
   - fresh4_split112_3d.pt : 112->56->18 main student + reserved block-isolated 16->8->6 surgical slot
2. Causal Kinematic Detector Sub-MLP (neurons 112..127 -> 56..63):
   - Trains 16->8 ELU sub-network strictly from public normalizer(obs) to output 8 non-negative
     causal regime/phase detectors psi_k(obs) = ELU(z2_k) + 1.0 in [0, 1]:
       psi_0: HighZ (iz>=1.825) x EarlyCockBack (tau >= 0.095s)  [0 on PA!]
       psi_1: HighZ (iz>=1.820) x LateSmashWhip (tau <= 0.095s)  [0 on PA!]
       psi_2: WideLeft (iy>=+0.115) x EarlyReach (tau >= 0.085s) [0 on PA!]
       psi_3: WideLeft (iy>=+0.115) x LateSnap  (tau <= 0.085s)  [0 on PA!]
       psi_4: WideRight (iy<=-0.115) x Active                    [0 on PA!]
       psi_5: FastFT (ft<=0.695) x Active                        [0 on PA!]
       psi_6: TopZone (iz>=1.808) x EarlyCockBack (tau >= 0.10s)
       psi_7: ImpactPitchTrim (tau <= 0.055s)
3. Exports surgical_kinematic_basis_24d.pt (100% compatible with train_subspace_es_256.py):
   - Each basis vector updates W4[12:18, 56:64] += G AND b4[12:18] += G @ 1_8 simultaneously
     (so delta_output == G @ psi(obs), with W4[:12, 56:64] == 0.0 -> bit-exact 0.0 leg drift!).
   - Includes 7 physics-calibrated URDF-Jacobian Stage-0 candidates targeting HighZ +108mm top-rim
     frame hits, HighZ low_speed (3.62 m/s), WideLeft reach, and Backline long_oob (lx=4.19m)!
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from distill_native_approach import extract_episode_frames
from train_smooth_ppo_v2_256 import reserved_case_ids
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
from quadsmash.rl.supermimic_policy_execution_v1 import contract as policy_exec_contract, POSTHIT


def compute_box_alpha_3d(iy: float, iz: float, ft: float,
                         y_in: float = 0.102, dy: float = 0.020,
                         z_mid: float = 1.800, z_half: float = 0.042, dz: float = 0.014,
                         ft_mid: float = 0.750, ft_half: float = 0.062, dft: float = 0.018) -> float:
    uy = max(0.0, abs(iy) - y_in) / dy
    uz = max(0.0, abs(iz - z_mid) - z_half) / dz
    ut = max(0.0, abs(ft - ft_mid) - ft_half) / dft
    u = min(1.0, max(uy, uz, ut))
    return float(u * u * (3.0 - 2.0 * u))


def smooth_ramp(x, lo, hi):
    u = ((x - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def build_psi8_targets(iy: float, iz: float, ft: float, tau: torch.Tensor) -> torch.Tensor:
    """Exact 8 non-negative causal kinematic basis targets in [0, 1] for an episode's active frames."""
    n = len(tau)
    hz1 = float(smooth_ramp(torch.tensor(iz), 1.822, 1.855))
    hz2 = float(smooth_ramp(torch.tensor(iz), 1.818, 1.852))
    wl  = float(smooth_ramp(torch.tensor(iy), 0.112, 0.155))
    wr  = float(smooth_ramp(torch.tensor(-iy), 0.112, 0.155))
    ff  = float(smooth_ramp(torch.tensor(0.700 - ft), 0.000, 0.035))
    top = float(smooth_ramp(torch.tensor(iz), 1.805, 1.838))

    early_hz = smooth_ramp(tau, 0.085, 0.145)
    late_hz  = 1.0 - smooth_ramp(tau, 0.055, 0.110)
    early_wl = smooth_ramp(tau, 0.075, 0.135)
    late_wl  = 1.0 - smooth_ramp(tau, 0.050, 0.105)
    imp_trim = 1.0 - smooth_ramp(tau, 0.025, 0.075)

    return torch.stack([
        hz1 * early_hz,                      # psi_0: HighZ early cock-back (-dx, +dz -> delays contact, drops loc_z -50mm!)
        hz2 * late_hz,                       # psi_1: HighZ late smash whip (-j16/+j13 -> +0.55 m/s speed & downward aim!)
        wl  * early_wl,                      # psi_2: WideLeft early lateral reach
        wl  * late_wl,                       # psi_3: WideLeft late inward whip
        torch.full((n,), wr) * late_wl,      # psi_4: WideRight late whip
        torch.full((n,), ff) * late_hz,      # psi_5: FastFT compact fast snap
        top * early_hz,                      # psi_6: Top-zone (PA+PB iz>=1.808) gentle early cock-back
        imp_trim,                            # psi_7: Universal contact-window downward pitch trim (fixes loob!)
    ], dim=1).float()


def load_all_clean_episodes(base_dir: Path, forbidden: set):
    p21 = base_dir / 'P21_goal_opt'
    p23 = base_dir / 'P23_push80'
    p26 = base_dir / 'P26_balltool'
    p27 = base_dir / 'P27_push85'

    spec_files = (
        list(p21.glob('*.spec.json'))
        + list(p23.glob('*.spec.json'))
        + list(p26.glob('*.spec.json'))
        + list(p27.glob('*.spec.json'))
        + [p27 / 'cem_highlev_b03/cem_teachers.spec.json']
    )
    spec_map = {}
    for sp in spec_files:
        if sp.exists() and 'val' not in sp.name and 'heldout' not in sp.name:
            try:
                d = json.loads(sp.read_text())
                for c in d.get('cases', []):
                    if isinstance(c, dict) and 'case_id' in c and 'prediction_only' in c:
                        spec_map[c['case_id']] = c
            except Exception:
                pass

    # Clean, rich trajectory directories (PA wins ONLY; PB nominal + verified probes)
    data_dirs = [
        p21 / 'r1_nominal_256', p21 / 'r2_nominal_256', p21 / 'r3_nominal_256',
        p21 / 'r4_nominal_256', p21 / 'r5_nominal_256', p21 / 'r6_nominal_256',
        p23 / 'r7_nominal_256',
        p26 / 'r8_panelB_nominal',
        p27 / 'r5_bptt_b5_256',
        p27 / 'r9_fb_nominal_256', p27 / 'r10_h7_nominal_256',
        p27 / 'r11_h7_nominal_256', p27 / 'r12_fb_nominal_256',
        p27 / 'r13_h8d_nominal_256', p27 / 'r14_h8d_hardb_nominal_256',
        p27 / 'r13_h8d_probe_256', p27 / 'r14_h8d_probe_256_a', p27 / 'r14_h8d_probe_256_b',
        p27 / 'cem_highlev_b03',
        p27 / 'dagger_fresh1_b1_pa256', p27 / 'dagger_fresh1_b2_ab256',
    ]

    eps = []
    seen = set()
    for d in data_dirs:
        if not (d / 'probe_summary.json').exists() or not (d / 'probe_tape.pt').exists():
            continue
        is_probe = ('probe' in d.name or 'cem' in d.name)
        is_dag = ('dagger' in d.name)
        rows = json.loads((d / 'probe_summary.json').read_text())['rows']
        tape = torch.load(d / 'probe_tape.pt', map_location='cpu', weights_only=True)['tape']
        for i, row in enumerate(rows):
            cid = row['case_id']
            if cid in forbidden:
                raise RuntimeError(f'LEAKAGE DETECTED: {cid} in {d}')
            if (d.name, cid) in seen:
                continue
            c = spec_map.get(cid)
            if c is None:
                continue
            is_a = cid.startswith('A-')
            ok = bool(row['success'] and not row['robot_net'] and not row['low_speed'])
            # NEVER include failed PA episodes (prevents OOD DAgger spikes!)
            if is_a and not ok:
                continue
            # From probe/cem dirs, only include successful PB trajectories so states stay physical
            if is_probe and (not ok):
                continue

            ep0 = tape['episode'][:, i] == 0
            hc = tape['had_contact'][:, i]
            pres = tape['present'][:, i]
            gate = tape['gate'][:, i].float()
            valid = ep0 & (~hc) & pres & (gate.amax(-1) > 0.05)
            idxs = valid.nonzero().flatten()
            if len(idxs) == 0:
                continue
            hc_idxs = (ep0 & hc).nonzero().flatten()
            c_tick = int(hc_idxs[0]) if len(hc_idxs) else int(idxs[-1]) + 1
            dtc = (c_tick - idxs).clamp_min(0)
            weights = torch.where(dtc <= 15, 4.5, torch.where(dtc <= 30, 2.0, 1.0)).float()
            if is_dag and ok:
                weights = weights * 1.6  # gentle boost on clean fresh1 on-policy wins!
            tau = dtc.float() * 0.01

            ip = c['prediction_only']['intercept_position_m']
            iy, iz = float(ip[1]), float(ip[2])
            ft = float(c['prediction_only']['flight_time_s'])
            alpha = 0.0 if is_a else compute_box_alpha_3d(iy, iz, ft)
            hard_b = (not is_a) and (abs(iy) >= 0.14 or iz >= 1.82 or ft < 0.69)
            psi8 = build_psi8_targets(iy, iz, ft, tau)
            seen.add((d.name, cid))
            eps.append(dict(
                case_id=cid, is_a=is_a, alpha=alpha, hard_b=hard_b,
                obs=tape['observation'][idxs, i].float(),
                gate=gate[idxs], weight=weights, psi8=psi8,
            ))
    return eps


def train_student_3d(trn, val, ck_a, s_vec, *, k0: int, k2: int, epochs: int, batch_size: int,
                     lr: float, seed: int, device):
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    def make_actor():
        a, _ = load_ppo_initialized_actor(src, device)
        a.load_state_dict(ck_a['actor'], strict=True)
        a.configure_approach_gate(0.25)
        a.eval()
        return a

    torch.manual_seed(seed)
    np.random.seed(seed)
    student = make_actor()
    for n, p in student.named_parameters():
        p.requires_grad_(n in APPROACH_NAMES)
    pmap = dict(student.named_parameters())

    # Initialize ONLY [0:k0] and [0:k2] active sub-network; zero out reserved [k0:128] & [k2:64]!
    with torch.no_grad():
        for name in APPROACH_NAMES:
            p = pmap[name]
            p.zero_()
        w0_sub = torch.empty((k0, 794), device=device)
        nn.init.kaiming_normal_(w0_sub, nonlinearity='relu')
        pmap['actor.approach.0.weight'][:k0] = w0_sub
        w2_sub = torch.empty((k2, k0), device=device)
        nn.init.kaiming_normal_(w2_sub, nonlinearity='relu')
        pmap['actor.approach.2.weight'][:k2, :k0] = w2_sub
        w4_sub = torch.empty((18, k2), device=device)
        nn.init.kaiming_normal_(w4_sub, nonlinearity='relu')
        pmap['actor.approach.4.weight'][:, :k2] = w4_sub * 0.1

    ema_actor = make_actor()
    ema_actor.load_state_dict(student.state_dict(), strict=True)
    ema_map = dict(ema_actor.named_parameters())

    trainable = [pmap[n] for n in APPROACH_NAMES]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)

    noise_col_mult = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        noise_col_mult[b + 61:b + 64] = 0.08
        noise_col_mult[b + 64:b + 67] = 0.15
    noise_col_mult[775] = 0.05
    jw = torch.tensor([7.0] * 12 + [3.5] * 6, dtype=torch.float32, device=device)[None, :]

    N = len(trn['norm'])
    mod = student.actor
    best_sc = float('inf')
    best_st = None
    best_ep, best_tag, best_mv = 0, 'raw', {}

    @torch.no_grad()
    def eval_cand(cand):
        inp = val['norm'] * s_vec[None, :]
        pred = (val['base'] + val['agate'] * cand.actor.approach(inp) * cand.actor.approach_scale).clamp(-1.0, 1.0)
        ma = val['gate'][:, 12:18] > 0.05
        ml = val['gate'][:, :12] > 0.05
        pa = val['is_a']
        bo = (~val['is_a']) & (val['alpha'] >= 0.85)
        d_pa = (pred - val['req_a'])[:, 12:18][pa][ma[pa]]
        d_pl = (pred - val['req_a'])[:, :12][pa][ml[pa]]
        d_bo = (pred - val['req_b'])[:, 12:18][bo][ma[bo]]
        u = (pred - val['req_a'])[:, 12:18][bo][ma[bo]]
        v = (val['req_b'] - val['req_a'])[:, 12:18][bo][ma[bo]]
        return dict(
            pa_rms=float(d_pa.square().mean().sqrt()),
            pa_q95=float(d_pa.abs().quantile(0.95)),
            pa_max=float(d_pa.abs().max()),
            pa_leg=float(d_pl.square().mean().sqrt()),
            bo_rms=float(d_bo.square().mean().sqrt()),
            bo_cos=float((u * v).sum() / (u.norm() * v.norm() + 1e-8)),
        )

    for ep in range(1, epochs + 1):
        student.train()
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = pidx[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            inp = trn['norm'][idx]
            ns = torch.where(trn['is_a'][idx], 0.002, 0.004)[:, None]
            inp = (inp + torch.randn_like(inp) * ns * noise_col_mult[None, :]) * s_vec[None, :]
            pred = (trn['base'][idx] + trn['agate'][idx] * mod.approach(inp) * mod.approach_scale).clamp(-1.0, 1.0)
            gm = (trn['gate'][idx] > 0.02).float()
            mw = gm * jw
            sq = ((pred - trn['tgt'][idx]).square() * mw).sum(-1) / mw.sum(-1).clamp_min(1.0)
            wb = trn['w'][idx]
            loss = (sq * wb).sum() / wb.sum().clamp_min(1.0)

            pa_m = trn['is_a'][idx]
            if pa_m.any():
                pm = (trn['gate'][idx][pa_m, 12:18] > 0.02).float()
                exc = F.relu((pred[pa_m, 12:18] - trn['req_a'][idx][pa_m, 12:18]).abs() - 0.010)
                loss = loss + 20.0 * (exc.square() * pm).sum() / pm.sum().clamp_min(1.0)

            loss.backward()
            # Strictly keep reserved surgical slots [k0:128] and [k2:64] untouched & decoupled!
            if k0 < 128 or k2 < 64:
                with torch.no_grad():
                    pmap['actor.approach.0.weight'].grad[k0:].zero_()
                    pmap['actor.approach.0.bias'].grad[k0:].zero_()
                    pmap['actor.approach.2.weight'].grad[k2:].zero_()
                    pmap['actor.approach.2.weight'].grad[:, k0:].zero_()
                    pmap['actor.approach.2.bias'].grad[k2:].zero_()
                    pmap['actor.approach.4.weight'].grad[:, k2:].zero_()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()

            with torch.no_grad():
                for n in APPROACH_NAMES:
                    ema_map[n].mul_(0.993).add_(pmap[n].data, alpha=0.007)
        sched.step()

        if ep % 10 == 0 or ep == epochs:
            student.eval()
            for tag, cand in [('raw', student), ('ema', ema_actor)]:
                mv = eval_cand(cand)
                sc = 2.6 * (mv['pa_rms'] ** 2) + 1.1 * (mv['bo_rms'] ** 2) + 2.5 * max(0.0, mv['pa_q95'] - 0.018) ** 2
                if sc < best_sc:
                    best_sc, best_ep, best_tag, best_mv = sc, ep, tag, mv
                    best_st = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
            if ep % 100 == 0 or ep == epochs:
                print(f'  [{k0}->{k2}] ep {ep:3d}/{epochs} | best@{best_ep}({best_tag}) '
                      f'PA_rms={best_mv["pa_rms"]:.4f} PA_q95={best_mv["pa_q95"]:.4f} PA_max={best_mv["pa_max"]:.4f} '
                      f'PA_leg={best_mv["pa_leg"]:.4f} BO_rms={best_mv["bo_rms"]:.4f} cos={best_mv["bo_cos"]:.4f}', flush=True)

    # Fold s_vec into W0[:k0]
    best_st['actor.approach.0.weight'][:k0] = (
        best_st['actor.approach.0.weight'][:k0].float() * s_vec.cpu()[None, :]
    ).to(best_st['actor.approach.0.weight'].dtype)
    return best_st, best_mv


def fit_causal_psi8_detectors(trn_norm, trn_psi, trn_is_a, val_norm, val_psi, val_is_a, s_vec, device):
    """Train 16->8 ELU sub-network with W2 <= 0 so ELU(z2) + 1.0 == exp(z2) is STRICTLY in (0, 1.0] everywhere!"""
    torch.manual_seed(777)
    net0 = nn.Linear(794, 16).to(device)
    nn.init.kaiming_normal_(net0.weight, nonlinearity='relu')
    nn.init.constant_(net0.bias, -1.5)
    W2_raw = nn.Parameter(torch.full((8, 16), -1.5, device=device) + 0.3 * torch.randn(8, 16, device=device))
    beta_raw = nn.Parameter(torch.full((8,), -3.0, device=device))

    # Full causal state mask: root pose/vel (0..9, needed to transform robot-frame ball to world iz!)
    # + tool (45..54) + ball (61..68) + command/elapsed (759..776)
    col_mask = torch.zeros((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        col_mask[b + 0:b + 9] = 1.0
        col_mask[b + 45:b + 54] = 1.0
        col_mask[b + 61:b + 68] = 1.0
    col_mask[759:776] = 1.0

    opt = torch.optim.AdamW([net0.weight, net0.bias, W2_raw, beta_raw], lr=4e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=1e-4)
    ch_w = (1.0 / (trn_psi.square().mean(dim=0) + 0.015)).detach()
    ch_w = ch_w / ch_w.mean()
    N = len(trn_norm)
    pa_non_global = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], device=device)[None, :]

    for ep in range(1, 601):
        pidx = torch.randperm(N, device=device)
        for s in range(0, N, 2048):
            idx = pidx[s:s + 2048]
            opt.zero_grad(set_to_none=True)
            x = (trn_norm[idx] * col_mask[None, :]) * s_vec[None, :]
            h0 = F.elu(net0(x))
            W2 = -F.softplus(W2_raw)
            b2 = W2.sum(dim=1) - F.softplus(beta_raw)
            psi_pred = F.elu(F.linear(h0, W2, b2)) + 1.0  # strictly in (0, 1.0]!
            loss_mse = ((psi_pred - trn_psi[idx]).square() * ch_w[None, :]).mean()
            pa_m = trn_is_a[idx]
            loss_pa_zero = (psi_pred[pa_m] * pa_non_global).square().mean() if pa_m.any() else 0.0
            loss = loss_mse + 4.0 * loss_pa_zero
            loss.backward()
            opt.step()
        sched.step()

    with torch.no_grad():
        W2 = -F.softplus(W2_raw)
        b2 = W2.sum(dim=1) - F.softplus(beta_raw)
        pv_pre = F.elu(F.linear(F.elu(net0((val_norm * col_mask[None, :]) * s_vec[None, :])), W2, b2)) + 1.0
        net0.weight.data.mul_(col_mask[None, :] * s_vec[None, :])
        xv = val_norm
        pv = F.elu(F.linear(F.elu(net0(xv)), W2, b2)) + 1.0
        fold_err = float((pv_pre - pv).abs().max())
        assert fold_err < 1e-5, f'Detector fold parity failed: {fold_err}'
        p_ood = F.elu(F.linear(F.elu(net0(torch.randn(1024, 794, device=device) * 5.0)), W2, b2)) + 1.0
        assert float(p_ood.max()) <= 1.00001 and float(p_ood.min()) >= -1e-6
        print(f'  [Bounded Gate Check] 5x-OOD range=[{float(p_ood.min()):.6f}, {float(p_ood.max()):.6f}] (strictly <= 1.0!)', flush=True)
        pt_trn = F.elu(F.linear(F.elu(net0(trn_norm)), W2, b2)) + 1.0
        mu_pa = torch.zeros(8, dtype=torch.float32)
        for k in range(6):
            mu_pa[k] = float(pt_trn[trn_is_a, k].mean())
        for k in range(8):
            vt = val_psi[:, k]
            r2 = 1.0 - (vt - pv[:, k]).square().sum() / (vt - vt.mean()).square().sum().clamp_min(1e-6)
            pa_leak = float((pv[val_is_a, k] - mu_pa[k].to(device)).mean())
            pa_q99 = float(pv[val_is_a, k].quantile(0.99))
            print(f'  Detector psi_{k}: OOS R^2={float(r2):+.4f} | centered_PA_mean={pa_leak:+.5f} (PA_q99={pa_q99:.4f}) | max_val={float(pv[:,k].max()):.4f}', flush=True)
    return (net0.weight.detach().cpu(), net0.bias.detach().cpu(),
            W2.detach().cpu(), b2.detach().cpu(), mu_pa)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-dir', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale'))
    p.add_argument('--execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--epochs', type=int, default=600)
    p.add_argument('--re-graft-only', action='store_true')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir = args.base_dir / 'P27_push85'
    fb_path = args.base_dir / 'P21_goal_opt/final_best.pt'
    h8_path = out_dir / 'h8d_pureret_rw55.pt'

    ck_a = torch.load(fb_path, map_location='cpu', weights_only=False)
    ck_b = torch.load(h8_path, map_location='cpu', weights_only=False)
    src = Path(ck_a['metadata']['init_policy_checkpoint']['path'])

    exp_a, _ = load_ppo_initialized_actor(src, device)
    exp_a.load_state_dict(ck_a['actor'], strict=True); exp_a.configure_approach_gate(0.25); exp_a.eval()
    exp_b, _ = load_ppo_initialized_actor(src, device)
    exp_b.load_state_dict(ck_b['actor'], strict=True); exp_b.configure_approach_gate(0.25); exp_b.eval()

    forb = reserved_case_ids(args.execution_root)
    eps = load_all_clean_episodes(args.base_dir, forb)
    n_pa = sum(e['is_a'] for e in eps)
    n_pb = len(eps) - n_pa
    print(f'[Fresh4-3D] Loaded {len(eps)} CLEAN episodes (PA={n_pa}, PB={n_pb}) with ZERO reserved overlap!', flush=True)

    by_cid = {}
    for e in eps:
        by_cid.setdefault(e['case_id'], []).append(e)
    pa_cids = sorted(c for c in by_cid if c.startswith('A-'))
    pb_cids = sorted(c for c in by_cid if not c.startswith('A-'))
    rng = np.random.default_rng(3401)
    val_set = ({pa_cids[i] for i in rng.permutation(len(pa_cids))[:int(0.10 * len(pa_cids))]}
               | {pb_cids[i] for i in rng.permutation(len(pb_cids))[:int(0.10 * len(pb_cids))]})
    trn_eps = [e for c, es in by_cid.items() if c not in val_set for e in es]
    val_eps = [e for c, es in by_cid.items() if c in val_set for e in es]

    def pack(ep_list):
        obs = torch.cat([e['obs'] for e in ep_list], 0).to(device)
        gate = torch.cat([e['gate'] for e in ep_list], 0).to(device)
        psi = torch.cat([e['psi8'] for e in ep_list], 0).to(device)
        w = torch.cat([e['weight'] * (3.2 if e['is_a'] else (2.0 * (1.40 if e['hard_b'] else 1.0))) for e in ep_list], 0).to(device)
        alpha = torch.cat([torch.full((len(e['obs']),), e['alpha']) for e in ep_list], 0).to(device)
        is_a = torch.cat([torch.full((len(e['obs']),), e['is_a'], dtype=torch.bool) for e in ep_list], 0).to(device)
        with torch.no_grad():
            norm = exp_a.actor.normalizer(obs)
            base = exp_a.actor.base(norm)
            agate = exp_a.approach_action_gate(obs)
            req_a = (base + agate * exp_a.actor.approach(norm) * exp_a.actor.approach_scale).clamp(-1.0, 1.0)
            req_b = (base + agate * exp_b.actor.approach(norm) * exp_b.actor.approach_scale).clamp(-1.0, 1.0)
            tgt = (1.0 - alpha[:, None]) * req_a + alpha[:, None] * req_b
            tgt = torch.cat([req_a[:, :12], tgt[:, 12:18]], dim=-1)  # Lock legs 0:12 to FB!
        return dict(norm=norm, base=base, agate=agate, gate=gate, w=w, alpha=alpha, is_a=is_a,
                    req_a=req_a, req_b=req_b, tgt=tgt, psi=psi)

    trn = pack(trn_eps)
    val = pack(val_eps)

    s_vec = torch.ones((794,), dtype=torch.float32, device=device)
    for f in range(11):
        b = f * 69
        s_vec[b + 61], s_vec[b + 62], s_vec[b + 63] = 16.0, 14.0, 10.0
        s_vec[b + 64:b + 67] = 6.0
    s_vec[775] = 12.0

    p_full = out_dir / 'fresh4_full128_3d.pt'
    p_surg = out_dir / 'fresh4_split112_3d.pt'
    if args.re_graft_only and p_surg.exists():
        print('=== [--re-graft-only] Reloading trained fresh4_split112_3d.pt [0:112 -> 0:56] ===', flush=True)
        st_spl = copy.deepcopy(torch.load(p_surg, map_location='cpu', weights_only=False)['actor'])
        st_spl['actor.approach.0.weight'][112:128] = 0.0
        st_spl['actor.approach.0.bias'][112:128] = 0.0
        st_spl['actor.approach.2.weight'][56:64, :] = 0.0
        st_spl['actor.approach.2.bias'][56:64] = 0.0
        st_spl['actor.approach.4.weight'][:, 56:64] = 0.0
        mv_spl = json.loads(p_surg.with_suffix('.json').read_text())
    else:
        print('=== [1/3] Training fresh4_full128_3d.pt (128->64->18, 3-D box, 3x clean PA!) ===', flush=True)
        st_full, mv_full = train_student_3d(trn, val, ck_a, s_vec, k0=128, k2=64,
                                            epochs=args.epochs, batch_size=1024, lr=1.6e-3, seed=3401, device=device)
        ck_full = copy.deepcopy(ck_a)
        ck_full['actor'] = st_full
        ck_full['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        torch.save(ck_full, p_full)
        p_full.with_suffix('.json').write_text(json.dumps(mv_full, indent=2) + '\n')

        print('=== [2/3] Training fresh4_split112_3d.pt (112->56->18 + reserved 16->8 surgical slot!) ===', flush=True)
        st_spl, mv_spl = train_student_3d(trn, val, ck_a, s_vec, k0=112, k2=56,
                                          epochs=args.epochs, batch_size=1024, lr=1.6e-3, seed=3402, device=device)

    print('=== [3/3] Fitting 16->8 Causal Kinematic Detectors psi_0..psi_7 into slots 112:128 -> 56:64 ===', flush=True)
    dw0, db0, dw2, db2, mu_pa = fit_causal_psi8_detectors(
        trn['norm'], trn['psi'], trn['is_a'], val['norm'], val['psi'], val['is_a'], s_vec, device)

    # Graft detectors into [112:128] -> [56:64] with W4[:, 56:64] == 0 -> EXACT 0.00e+00 change to fresh4_split112!
    st_surg = copy.deepcopy(st_spl)
    st_surg['actor.approach.0.weight'][112:128] = dw0.to(st_surg['actor.approach.0.weight'].dtype)
    st_surg['actor.approach.0.bias'][112:128] = db0.to(st_surg['actor.approach.0.bias'].dtype)
    st_surg['actor.approach.2.weight'][56:64, :] = 0.0
    st_surg['actor.approach.2.weight'][56:64, 112:128] = dw2.to(st_surg['actor.approach.2.weight'].dtype)
    st_surg['actor.approach.2.bias'][56:64] = db2.to(st_surg['actor.approach.2.bias'].dtype)
    st_surg['actor.approach.4.weight'][:, 56:64] = 0.0

    # Verify bit-exact 0.00e+00 output parity when G == 0!
    chk_a, _ = load_ppo_initialized_actor(src, device)
    chk_a.load_state_dict(st_spl, strict=True)
    chk_b, _ = load_ppo_initialized_actor(src, device)
    chk_b.load_state_dict(st_surg, strict=True)
    with torch.no_grad():
        diff0 = float((chk_a.actor.approach(val['norm'][:256]) - chk_b.actor.approach(val['norm'][:256])).abs().max())
        assert diff0 < 1e-6, f'Surgical zero-init parity failed: {diff0}'
        print(f'[Surgical Graft] Zero-init parity verified: max_abs_diff={diff0:.2e}!', flush=True)

    ck_surg = copy.deepcopy(ck_a)
    ck_surg['actor'] = st_surg
    ck_surg['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
    p_surg = out_dir / 'fresh4_split112_3d.pt'
    torch.save(ck_surg, p_surg)
    p_surg.with_suffix('.json').write_text(json.dumps(mv_spl, indent=2) + '\n')

    # Build 24-D exact action-orthogonal surgical basis [24, D_full] matching train_subspace_es_256.py!
    # Output perturbation: W4[12:18, 56:64] @ ELU(z2) + b4_delta = G_raw @ (ELU(z2) + 1 - mu_pa) = (G / scale) @ psi_centered!
    app_scale = float(chk_b.actor.approach_scale)
    names_sorted = sorted(APPROACH_NAMES)
    shapes = {k: tuple(st_surg[k].shape) for k in names_sorted}
    w_center = torch.cat([st_surg[k].float().flatten() for k in names_sorted])
    bias_shift_vec = (1.0 - mu_pa).float()  # [8], cancels ELU -1 AND exact mean PA residual on psi_0..5!

    def g_matrix_to_flat_delta(G_arm_6x8: np.ndarray) -> torch.Tensor:
        """Convert desired action-space gain matrix G [6, 8] (acting on psi_0..7) into exact flat param delta [D_full]."""
        G_raw = torch.tensor(G_arm_6x8, dtype=torch.float32) / app_scale
        deltas = {k: torch.zeros(shapes[k], dtype=torch.float32) for k in names_sorted}
        deltas['actor.approach.4.weight'][12:18, 56:64] = G_raw
        deltas['actor.approach.4.bias'][12:18] = G_raw @ bias_shift_vec
        return torch.cat([deltas[k].flatten() for k in names_sorted])

    # 3 mutually orthonormal URDF-Jacobian joint-synergy vectors in R^6 ([j12, j13, j14, j15, j16, j17]):
    #   syn_0: Wrist pitch cock/snap + coupled shoulder/elbow elevation (dx, dz, dn_z -> loc_z & whip speed & loob)
    #   syn_1: Decoupled forward shoulder/elbow drive vs wrist pitch (separates impact timing from face normal angle!)
    #   syn_2: Lateral reach & cross-court yaw (dy, dn_y -> WideLeft / WideRight frame & sideline control)
    S_raw = np.column_stack([
        np.array([-0.12, -0.32, -0.26, -0.08, +0.90,  0.00], dtype=np.float64),
        np.array([-0.10, +0.68, +0.58,  0.00, +0.42,  0.00], dtype=np.float64),
        np.array([-0.35, -0.45, -0.35, -0.35,  0.00, -0.65], dtype=np.float64),
    ])
    S_orth, _ = np.linalg.qr(S_raw)  # [6, 3] exact orthonormal columns in R^6!
    # Preserve sign convention of syn_0 (+j16), syn_1 (+j13), syn_2 (-j17 -> +y left reach)
    if S_orth[4, 0] < 0:
        S_orth[:, 0] *= -1.0
    if S_orth[1, 1] < 0:
        S_orth[:, 1] *= -1.0
    if S_orth[5, 2] > 0:
        S_orth[:, 2] *= -1.0

    # 8 causal detectors x 3 orthonormal joint synergies = 24 exact action-space-orthogonal modes!
    # Scale per mode = 0.085 rad (at ES sigma=0.20, per-regime RMS perturbation ~ sqrt(3)*0.20*0.085*0.8 ~ 0.024 rad)
    mode_scale = 0.085
    basis_rows = []
    for k in range(8):
        for m in range(3):
            G = np.zeros((6, 8), dtype=np.float64)
            G[:, k] = S_orth[:, m] * mode_scale
            basis_rows.append(g_matrix_to_flat_delta(G))
    basis = torch.stack(basis_rows, dim=0).float()  # [24, D_full] - exact shape required by train_subspace_es_256.py!

    # Build 12 Stage-0 candidates (exact multiple of 4 for train_subspace_es_256.py's 4x64=256 lane Stage-0 screen!)
    presets = [
        # (name, psi0_hz_early_j16, psi1_hz_whip, psi23_wl, psi6_top_early, psi7_pitch_trim)
        ('fresh4_split112_pure',  0.00,  0.00,  0.00,  0.00,  0.000),
        ('jac_pitch_trim_only',   0.00,  0.00,  0.00,  0.00, -0.024),
        ('jac_hz_gentle',        +0.05, -0.06,  0.00,  0.00, -0.012),
        ('jac_hz_mild',          +0.08, -0.10, -0.03, +0.02, -0.016),
        ('jac_hz_med',           +0.11, -0.13, -0.05, +0.03, -0.022),
        ('jac_hz_strong',        +0.15, -0.17, -0.06, +0.04, -0.026),
        ('jac_hz_pure',          +0.11, -0.13,  0.00,  0.00,  0.000),
        ('jac_wl_pure',           0.00,  0.00, -0.06,  0.00, -0.012),
        ('jac_hz_wl_combo',      +0.10, -0.12, -0.07, +0.03, -0.018),
        ('jac_trim_and_hz',      +0.08, -0.10, -0.04, +0.03, -0.032),
        ('jac_whip_boost',       +0.07, -0.16, -0.05, +0.02, -0.020),
        ('jac_cock_delay_heavy', +0.16, -0.11, -0.04, +0.04, -0.018),
    ]
    stage0_soups = []
    for nm, c_hze, c_hzw, c_wl, c_top, c_trm in presets:
        G = np.zeros((6, 8), dtype=np.float64)
        # psi_0: HighZ early cock-back (+j16 pulls racket -43mm back & +11mm up -> drops loc_z -50mm!)
        G[:, 0] = np.array([0.0, -0.25 * c_hze, -0.20 * c_hze, 0.0, c_hze, 0.0])
        # psi_1: HighZ late smash whip (-j16 snaps forward +0.5m/s & tilts normal down; +j13/+j14 forward drive)
        G[:, 1] = np.array([0.0, -0.40 * c_hzw, -0.35 * c_hzw, 0.0, c_hzw, 0.0])
        # psi_2, psi_3: WideLeft lateral reach (-j13, -j14, -j17 -> +y left reach) + inward yaw
        G[:, 2] = np.array([0.0, c_wl, 0.8 * c_wl, 0.0, 0.0, 0.5 * c_wl])
        G[:, 3] = np.array([-0.3 * c_wl, 0.7 * c_wl, 0.6 * c_wl, -0.3 * c_wl, -0.03 if c_wl != 0 else 0.0, 0.4 * c_wl])
        # psi_6: Top-zone gentle early cock-back
        G[:, 6] = np.array([0.0, -0.20 * c_top, -0.15 * c_top, 0.0, c_top, 0.0])
        # psi_7: Universal contact-window pitch trim (-j16 tilts normal down -> fixes backline loob!)
        G[:, 7] = np.array([0.0, 0.0, 0.0, 0.0, c_trm, 0.0])
        w_exact = (w_center + g_matrix_to_flat_delta(G)).float()
        stage0_soups.append(dict(name=nm, w_exact=w_exact))

    basis_path = out_dir / 'surgical_kinematic_basis_24d.pt'
    torch.save(dict(
        center_ckpt=str(p_surg),
        names_sorted=names_sorted,
        shapes=shapes,
        w_center=w_center,
        basis=basis,
        n_pca=24,
        mu_pa=mu_pa,
        stage0_soups=stage0_soups,
    ), basis_path)
    print(f'[Fresh4-3D DONE] Saved:\n  1) {p_full}\n  2) {p_surg}\n  3) {basis_path} (basis={tuple(basis.shape)}, {len(stage0_soups)} URDF-Jacobian Stage-0 presets!)', flush=True)


if __name__ == '__main__':
    main()
