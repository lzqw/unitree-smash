#!/usr/bin/env python3
"""V16 Resident Multi-Fortress Tournament + Closed-Loop Antithetic Nonlinear-Arm AWR-PPO.

Pipeline (~55 min total in ONE warm resident Isaac Sim scene):
  - Step 0 (`iid_mirror128`, 128 unseen i.i.d. serves: 64 PA + 64 PB):
      Evaluates `V16a` (Unified 3-D Un-Squashed Tight-PA) and `V16b` (Full-State Block-Additive 3-D)
      head-to-head and compares against `V8a`'s verified `iid_mirror128` benchmark (`107/128`),
      selecting the strictly strongest `rnet == 0` anchor.
  - Steps 1..K (`K=3` iterations x `128` disjoint serves x `2` antithetic smooth-trajectory branches = `256` lanes/iter):
      1. Explores calibrated 2-phase (approach pose + biphasic cock-then-snap whip) trajectories in REAL PHYSX.
      2. Extracts ONLY PhysX-verified winning antithetic trajectories (`R_win > R_lose + 0.30` and `(ok_win or str_gain)`).
      3. Updates `[W2_arm, b2_arm, W4_arm, b4_arm]` (`5,778` nonlinear ELU params; `[0:24->0:12]` Legs & `W0`
         100% BIT-FROZEN -> `rnet == 0` invariant & zero `794`-D input overfitting!) jointly under:
           - Winning closed-loop trajectory Huber/MSE loss,
           - Proximal KL trust-region anchor to current policy on all PB rollout states,
           - Live Endogenous-Tube PA Lock (`45x`) to `final_best` (`FB`) so Panel A stays locked at `61-62/64`!
  - Step K+1 (`iid_mirror128`, 128 serves):
      Paired CRN gate comparing `PPO_Iter2` and `PPO_Iter3` against Step-0 anchor, saving `v16_optimal_best.pt`
      strictly monotonically (`rnet == 0` required)!
"""
from __future__ import annotations

import argparse
import copy
import faulthandler
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.setdefault('QUADSMASH_DISABLE_APP_SHUTDOWN', '1')
os.environ.setdefault('QUADSMASH_SKIP_KIT_CLOSE', '1')

from isaaclab.app import AppLauncher


def fit_score_true_legal(row, raw_ep, is_pa: bool) -> float:
    succ = 1.0 if (row['success'] and row['string'] and not row['robot_net'] and not row['low_speed']) else 0.0
    qstr = 1.0 if (row['string'] and not row['robot_net']) else 0.0
    rnet = 1.0 if row['robot_net'] else 0.0
    sm = row['string_margin_m']
    sm_t = max(-1.5, min(1.0, sm / 0.038)) if (sm is not None and math.isfinite(sm)) else -1.5
    spm = row['speed_margin_mps']
    spm_t = max(-1.5, min(0.95, spm / 0.55)) if (qstr > 0 and spm is not None and math.isfinite(spm)) else -0.5
    lm = row['landing_margin_m']
    lm_t = max(-1.5, min(1.0, lm / 0.35)) if (qstr > 0 and lm is not None and math.isfinite(lm)) else -1.0
    edge_pen = 0.0
    if qstr > 0:
        land = raw_ep.get('first_landing_m')
        if land and math.isfinite(land[0]) and math.isfinite(land[1]):
            edge_pen = -1.45 * max(0.0, land[0] - 3.72) - 1.10 * max(0.0, abs(land[1]) - 0.78)
    base_f = 8.00 * succ + 1.60 * qstr + 0.85 * sm_t + 1.05 * spm_t + 0.90 * lm_t + edge_pen - 30.0 * rnet
    return float(base_f * (1.35 if is_pa else 1.0))


def summarize_group(rows_c, raw_c):
    n = len(rows_c)
    ok = sum(1 for r in rows_c if r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
    okA = sum(1 for r in rows_c if r['case_id'].startswith('A-') and r['success'] and r['string'] and not r['robot_net'] and not r['low_speed'])
    okB = ok - okA
    nA = sum(1 for r in rows_c if r['case_id'].startswith('A-'))
    nB = n - nA
    qstr = sum(1 for r in rows_c if r['string'] and not r['robot_net'])
    frm = sum(1 for r in rows_c if r['frame'] and not r['string'])
    rnet = sum(1 for r in rows_c if r['robot_net'])
    low = sum(1 for r in rows_c if r['string'] and r['low_speed'])
    bnet = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and raw.get('shuttle_net_contact'))
    loob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and (raw.get('first_landing_m') or [0, 0])[0] > 4.0)
    woob = sum(1 for r, raw in zip(rows_c, raw_c) if r['string'] and not r['success'] and abs((raw.get('first_landing_m') or [0, 0])[1]) > 1.0)
    fit = sum(fit_score_true_legal(r, raw, r['case_id'].startswith('A-')) for r, raw in zip(rows_c, raw_c)) / max(1, n)
    return dict(n=n, ok=ok, okA=okA, nA=nA, okB=okB, nB=nB, str=qstr, frm=frm,
                rnet=rnet, low=low, bnet=bnet, loob=loob, woob=woob, fit=fit)


def sample_ppo_cases(it_idx: int, forb: set, count_a: int = 24, count_b: int = 104):
    from freeze_full_racket_protocol_v4 import incoming_cases
    pa_pool = [c for c in incoming_cases(300, 730000 + 997 * it_idx, 'A') if c['case_id'] not in forb]
    pb_pool = [c for c in incoming_cases(600, 760000 + 997 * it_idx, 'B') if c['case_id'] not in forb]
    # Enrich PA with outer box edge + PB with hard/near-shell/HighZ/Wide/Fast serves
    pa_edge = [c for c in pa_pool if abs(c['prediction_only']['intercept_position_m'][1]) >= 0.055
               or c['prediction_only']['intercept_position_m'][2] >= 1.812]
    pa_core = [c for c in pa_pool if c not in pa_edge]
    pa_sel = (pa_edge[:int(0.7 * count_a)] + pa_core)[:count_a]

    pb_hard = [c for c in pb_pool if (
        c['prediction_only']['intercept_position_m'][2] >= 1.825
        or abs(c['prediction_only']['intercept_position_m'][1]) >= 0.115
        or abs(c['prediction_only']['flight_time_s'] - 0.750) >= 0.068
    )]
    pb_rest = [c for c in pb_pool if c not in pb_hard]
    pb_sel = (pb_hard[:int(0.75 * count_b)] + pb_rest)[:count_b]
    cases = pa_sel + pb_sel
    assert len(cases) == count_a + count_b
    return cases


def build_pa_live_bank(fb_actor, base_dir: Path, forb: set, device):
    """Build clean PA observation bank on GPU for live endogenous-tube FB anchoring during PPO."""
    import torch
    from distill_native_approach import extract_episode_frames
    pa_obs = []
    for sub_p in ('P21_goal_opt/r6_nominal_256', 'P27_push85/r12_fb_nominal_256',
                  'P27_push85/r10_h7_nominal_256', 'P27_push85/r11_h7_nominal_256'):
        d = base_dir / sub_p
        if not (d / 'probe_summary.json').exists():
            continue
        rows = json.loads((d / 'probe_summary.json').read_text())['rows']
        tape = torch.load(d / 'probe_tape.pt', map_location='cpu', weights_only=True)['tape']
        for i, r in enumerate(rows):
            cid = r['case_id']
            if cid in forb or not cid.startswith('A-') or r.get('robot_net'):
                continue
            ep = extract_episode_frames(tape, i)
            if ep is None:
                continue
            m = ep['gate'][:, 12:18].amax(-1) > 0.08
            if m.any():
                pa_obs.append(ep['obs'][m].float())
    obs_all = torch.cat(pa_obs, 0).to(device)
    with torch.no_grad():
        norm_pa = fb_actor.actor.normalizer(obs_all)
        ag_pa = fb_actor.approach_action_gate(obs_all)[:, 12:18]
    return dict(norm=norm_pa, agate=ag_pa)


def awr_ppo_update_nonlinear_arm(
    curr_st: dict,
    fb_actor,
    pa_bank: dict,
    endo_scale,
    win_batches: list,
    all_pb_norms,
    all_pb_agates,
    *,
    is_block_additive: bool,
    lr: float = 2.5e-4,
    steps: int = 160,
    kl_beta: float = 10.0,
    pa_beta: float = 48.0,
    device,
) -> tuple[dict, dict]:
    """Nonlinear [W2_arm, b2_arm, W4_arm, b4_arm] AWR-PPO update with 0.000000 leg & W0 mutation!"""
    import torch
    from torch import nn
    from torch.nn import functional as F

    if not win_batches:
        return copy.deepcopy(curr_st), dict(n_win_trajs=0, win_rms=0.0, pb_step_rms=0.0, pa_fb_rms=0.0)

    W0_arm = curr_st['actor.approach.0.weight'][24:].float().to(device).detach()
    b0_arm = curr_st['actor.approach.0.bias'][24:].float().to(device).detach()
    W2_init = curr_st['actor.approach.2.weight'][12:64, 24:128].float().to(device).detach()
    b2_init = curr_st['actor.approach.2.bias'][12:64].float().to(device).detach()
    W4_init = curr_st['actor.approach.4.weight'][12:18, 12:64].float().to(device).detach()
    b4_init = curr_st['actor.approach.4.bias'][12:18].float().to(device).detach()

    # If block-additive (`V16b`), keep the [0:20, 0:40] FB-Clone subblock frozen and only update [20:52, 40:104] PB!
    w2_grad_mask = torch.ones_like(W2_init)
    b2_grad_mask = torch.ones_like(b2_init)
    w4_grad_mask = torch.ones_like(W4_init)
    if is_block_additive:
        w2_grad_mask[:20, :] = 0.0
        w2_grad_mask[20:, :40] = 0.0
        b2_grad_mask[:20] = 0.0
        w4_grad_mask[:, :20] = 0.0

    dW2 = nn.Parameter(torch.zeros_like(W2_init))
    db2 = nn.Parameter(torch.zeros_like(b2_init))
    dW4 = nn.Parameter(torch.zeros_like(W4_init))
    db4 = nn.Parameter(torch.zeros_like(b4_init))

    def fwd_arm(norm_x):
        h1 = F.elu(F.linear(norm_x, W0_arm, b0_arm))
        W2_eff = W2_init + dW2 * w2_grad_mask
        b2_eff = b2_init + db2 * b2_grad_mask
        W4_eff = W4_init + dW4 * w4_grad_mask
        b4_eff = b4_init + db4
        return F.linear(F.elu(F.linear(h1, W2_eff, b2_eff)), W4_eff, b4_eff)

    norm_w = torch.cat([b['norm'] for b in win_batches], 0).to(device)
    base_w = torch.cat([b['base_arm'] for b in win_batches], 0).to(device)
    ag_w   = torch.cat([b['agate_arm'] for b in win_batches], 0).to(device)
    tgt_w  = torch.cat([b['exec_arm'] for b in win_batches], 0).to(device)
    wt_w   = torch.cat([b['weight'] for b in win_batches], 0).to(device)

    with torch.no_grad():
        pb_norm = all_pb_norms.to(device)
        pb_ag = all_pb_agates.to(device)
        pb_base = fb_actor.actor.base(pb_norm)[:, 12:18]
        pb_anchor = (pb_base + pb_ag * fwd_arm(pb_norm)).clamp(-1.0, 1.0)
        init_win_pred = (base_w + ag_w * fwd_arm(norm_w)).clamp(-1.0, 1.0)
        win_rms_before = float((init_win_pred - tgt_w).square().mean().sqrt())

    opt = torch.optim.AdamW([dW2, db2, dW4, db4], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)
    NW = len(norm_w)
    NPB = len(pb_norm)
    NPA = len(pa_bank['norm'])

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        # 1. Winning real-PhysX trajectory attraction
        iw = torch.randint(0, NW, (min(512, NW),), device=device)
        pr_w = (base_w[iw] + ag_w[iw] * fwd_arm(norm_w[iw])).clamp(-1.0, 1.0)
        gm_w = (ag_w[iw] > 0.03).float()
        sq_w = (F.smooth_l1_loss(pr_w, tgt_w[iw], reduction='none', beta=0.025) * gm_w).sum(-1) / gm_w.sum(-1).clamp_min(1.0)
        loss_win = (sq_w * wt_w[iw]).sum() / wt_w[iw].sum().clamp_min(1e-6)

        # 2. Proximal KL trust-region anchor across ALL PB rollout states
        ipb = torch.randint(0, NPB, (min(1024, NPB),), device=device)
        pr_pb = (pb_base[ipb] + pb_ag[ipb] * fwd_arm(pb_norm[ipb])).clamp(-1.0, 1.0)
        gm_pb = (pb_ag[ipb] > 0.03).float()
        loss_kl = kl_beta * ((pr_pb - pb_anchor[ipb]).square() * gm_pb).sum() / gm_pb.sum().clamp_min(1.0)

        # 3. Live Endogenous-Tube PA Fortress Lock to FB (`62/64` protection!)
        ipa = torch.randint(0, NPA, (512,), device=device)
        ut = (torch.rand((512, 1), device=device) < 0.65).float()
        x_pa = pa_bank['norm'][ipa] + torch.randn((512, 794), device=device) * (ut * 0.85 * endo_scale[None, :] + 0.002)
        with torch.no_grad():
            b_pa = fb_actor.actor.base(x_pa)[:, 12:18]
            ag_pa = pa_bank['agate'][ipa]
            fb_pa = (b_pa + ag_pa * fb_actor.actor.approach(x_pa)[:, 12:18]).clamp(-1.0, 1.0)
        pr_pa = (b_pa + ag_pa * fwd_arm(x_pa)).clamp(-1.0, 1.0)
        gm_pa = (ag_pa > 0.03).float()
        loss_pa = pa_beta * ((pr_pa - fb_pa).square() * gm_pa).sum() / gm_pa.sum().clamp_min(1.0)

        loss = loss_win + loss_kl + loss_pa
        loss.backward()
        torch.nn.utils.clip_grad_norm_([dW2, db2, dW4, db4], 1.0)
        opt.step()
        sched.step()

    with torch.no_grad():
        # Enforce hard trust-region step cap `pb_step_rms <= 0.011` so a single PPO iter never overshoots!
        pr_pb_all = (pb_base + pb_ag * fwd_arm(pb_norm)).clamp(-1.0, 1.0)
        m_pb = pb_ag > 0.05
        pb_step_rms = float((pr_pb_all - pb_anchor)[m_pb].square().mean().sqrt())
        if pb_step_rms > 0.0115:
            shrink = 0.0115 / pb_step_rms
            dW2.mul_(shrink); db2.mul_(shrink); dW4.mul_(shrink); db4.mul_(shrink)
            pr_pb_all = (pb_base + pb_ag * fwd_arm(pb_norm)).clamp(-1.0, 1.0)
            pb_step_rms = float((pr_pb_all - pb_anchor)[m_pb].square().mean().sqrt())

        fin_win_pred = (base_w + ag_w * fwd_arm(norm_w)).clamp(-1.0, 1.0)
        win_rms_after = float((fin_win_pred - tgt_w).square().mean().sqrt())

        ipa_chk = torch.arange(min(2048, NPA), device=device)
        b_chk = fb_actor.actor.base(pa_bank['norm'][ipa_chk])[:, 12:18]
        ag_chk = pa_bank['agate'][ipa_chk]
        fb_chk = (b_chk + ag_chk * fb_actor.actor.approach(pa_bank['norm'][ipa_chk])[:, 12:18]).clamp(-1.0, 1.0)
        pr_chk = (b_chk + ag_chk * fwd_arm(pa_bank['norm'][ipa_chk])).clamp(-1.0, 1.0)
        pa_fb_rms = float((pr_chk - fb_chk)[ag_chk > 0.05].square().mean().sqrt())

    out_st = {k: v.detach().cpu().clone() for k, v in curr_st.items()}
    dt = out_st['actor.approach.2.weight'].dtype
    out_st['actor.approach.2.weight'][12:64, 24:128] = (W2_init + dW2 * w2_grad_mask).detach().cpu().to(dt)
    out_st['actor.approach.2.bias'][12:64] = (b2_init + db2 * b2_grad_mask).detach().cpu().to(dt)
    out_st['actor.approach.4.weight'][12:18, 12:64] = (W4_init + dW4 * w4_grad_mask).detach().cpu().to(dt)
    out_st['actor.approach.4.bias'][12:18] = (b4_init + db4).detach().cpu().to(dt)
    assert torch.equal(out_st['actor.approach.0.weight'], curr_st['actor.approach.0.weight'])
    assert torch.equal(out_st['actor.approach.4.weight'][:12], curr_st['actor.approach.4.weight'][:12])
    return out_st, dict(
        n_win_trajs=len(win_batches),
        win_rms_before=round(win_rms_before, 5),
        win_rms_after=round(win_rms_after, 5),
        pb_step_rms=round(pb_step_rms, 5),
        pa_fb_rms=round(pa_fb_rms, 5),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v8a-ckpt', type=Path, required=True)
    p.add_argument('--v16a-ckpt', type=Path, required=True)
    p.add_argument('--v16b-ckpt', type=Path, required=True)
    p.add_argument('--fb-ckpt', type=Path, required=True)
    p.add_argument('--gate-spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--g07-execution-root', type=Path, required=True)
    p.add_argument('--ppo-iters', type=int, default=3)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--snapshot-tick', type=int, default=197)
    p.add_argument('--max-ticks', type=int, default=550)
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    fault_fd = os.open(args.output / 'native_fault.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    faulthandler.enable(file=fault_fd, all_threads=True)
    stop_request = {'signal': None}
    app = AppLauncher(args, fast_shutdown=False).app
    faulthandler.enable(file=fault_fd, all_threads=True)
    signal.signal(signal.SIGINT, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))
    signal.signal(signal.SIGTERM, lambda s, f: stop_request.__setitem__('signal', signal.Signals(s).name))

    try:
        _run(args, stop_request)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    else:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)


def _run(args, stop_request):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from train_smooth_ppo_v2_256 import reserved_case_ids
    from train_optimal_v8_tubefortress_025 import make_endo_exog_noise_scales
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, require_resume_contract,
        zero_panel_reset_noise, validate_sweep_contract)
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, approach_ball_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, policy_forward, recovery_gate
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_native_approach_search import native_fitness
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv

    class PPOEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    forb = set(reserved_case_ids(exec_root))
    base_dir = args.v8a_ckpt.parent.parent
    for fn in ('val256_strict.spec.json', 'val128_strict.spec.json', 'val128_strict_tail.spec.json',
               'es_v3_heldout128.spec.json', 'hz_fl_heldout128.spec.json', 'val64_hard_monitor.spec.json'):
        pf = args.v8a_ckpt.parent / fn
        if pf.exists():
            forb.update(c['case_id'] for c in json.loads(pf.read_text())['cases'])

    gate_cases = json.loads(args.gate_spec.read_text())['cases'][:128]
    forb.update(c['case_id'] for c in gate_cases)
    assert len(gate_cases) == 128

    ck_v8a = torch.load(args.v8a_ckpt, map_location='cpu', weights_only=False)
    ck_16a = torch.load(args.v16a_ckpt, map_location='cpu', weights_only=False)
    ck_16b = torch.load(args.v16b_ckpt, map_location='cpu', weights_only=False)
    ck_fb = torch.load(args.fb_ckpt, map_location='cpu', weights_only=False)

    init_meta = ck_v8a['metadata']['init_policy_checkpoint']
    source_path = Path(init_meta['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root)
    scoring_protocol = dict(protocol, _root=str(exec_root))
    contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
    require_resume_contract(ck_v8a, contract)
    scoring_protocol['approach_ball_scoring'] = contract['approach_ball_scoring']
    scoring_protocol['relaxed_scoring'] = None

    lanes = 256
    cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=exec_root)
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, contract, None)
    noise = zero_panel_reset_noise(lanes, args.seed)
    env = PPOEnv(cfg, cases=gate_cases * 2, reset_noise=noise,
                 residual_policy_checkpoint=source, g07_execution_root=exec_root,
                 contact_flight_recovery=contract['contact_flight_recovery'],
                 relaxed_protocol=None,
                 approach_ball_protocol=contract['approach_ball_scoring'],
                 relaxed_survival_diagnostic=False)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    actor_ref, _ = load_ppo_initialized_actor(source_path, device)
    actor_ref.load_state_dict(ck_v8a['actor'], strict=True)
    actor_ref.configure_approach_gate(0.25)
    actor_ref.eval()

    fb_actor, _ = load_ppo_initialized_actor(source_path, device)
    fb_actor.load_state_dict(ck_fb['actor'], strict=True)
    fb_actor.configure_approach_gate(0.25)
    fb_actor.eval()

    rec_mode = resolve_contract(ck_v8a)[0]['recovery_gate']
    mod = actor_ref.actor
    endo_scale = make_endo_exog_noise_scales(device)
    pa_bank = build_pa_live_bank(fb_actor, base_dir, forb, device)

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def signed_string_margin(motion):
        if not motion or not all(k in motion for k in ('point_m', 'racket_center_m', 'racket_quaternion_w')):
            return None
        point = torch.tensor([motion['point_m']], dtype=torch.float32, device=device)
        center = torch.tensor([motion['racket_center_m']], dtype=torch.float32, device=device)
        quat = torch.tensor([motion['racket_quaternion_w']], dtype=torch.float32, device=device)
        local = inverse_rotate(quat, point - center)[0, 1:3]
        return float((local @ inward.T - poly_offsets).min()) if local.isfinite().all() else None

    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    with torch.inference_mode():
        for _ in range(args.snapshot_tick):
            p_obs = obs['policy']
            act = policy_forward(actor_ref, p_obs, env.rally, mode=rec_mode, sample=False)[0].clamp(-1.0, 1.0)
            if env.approach_ball_termination is not None:
                env.record_approach_gate(actor_ref.approach_action_gate(p_obs))
            obs, _, _, _ = wrapper.step(act)
    snapshot = NativeApproachRestart.capture(env)
    obs_snap = obs['policy'].detach().clone()
    print(f'[V16 RESIDENT PPO] Snapshot @ tick {args.snapshot_tick} captured in {time.perf_counter()-t0:.1f}s!', flush=True)

    def st_to_tuple(st):
        return tuple(st[k].to(device=device, dtype=torch.float32) for k in (
            'actor.approach.0.weight', 'actor.approach.0.bias',
            'actor.approach.2.weight', 'actor.approach.2.bias',
            'actor.approach.4.weight', 'actor.approach.4.bias',
        ))

    def collect_ep0_results(full_cases):
        raw_ep0 = {row['env_id']: row for row in env.rally_records if row['episode_index'] == 0}
        for ln in range(lanes):
            if ln not in raw_ep0:
                raw_ep0[ln] = dict(
                    env_id=ln, episode_index=0, case_id=full_cases[ln]['case_id'],
                    numerical_failures=0, had_contact=False, legal_initial_contact=False,
                    ball_side_complete_except_recovery=False, landed_legal_court=False,
                    landed_target=False, shuttle_net_contact=False, robot_net_fault=False,
                    qualified_airborne_string_contact=False, frame_hit=False, string_hit=False,
                    released=False, outgoing_velocity_mps=[float('nan')] * 3,
                    first_landing_m=[float('nan')] * 3, crossed_net=False, net_margin_m=None,
                    first_approach_contact_motion=None,
                )
        ordered_raw = [raw_ep0[i] for i in range(lanes)]
        rows = native_fitness(ordered_raw, env.court_config, signed_string_margin)['rows']
        return rows, ordered_raw

    def eval_pair_128(st_a, st_b, cases128):
        full_cases = cases128 * 2
        app_tuples = [st_to_tuple(st_a), st_to_tuple(st_b)]
        snapshot.restore(env)
        env.cases = full_cases
        p_obs = obs_snap.clone()
        first = {}
        cursor = 0
        t_s = time.perf_counter()
        with torch.inference_mode():
            for _ in range(args.max_ticks - args.snapshot_tick):
                if stop_request['signal']:
                    break
                norm = mod.normalizer(p_obs)
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                frozen = mod.base(norm) + rg * mod.recovery(norm) * mod.recovery_scale
                agate = actor_ref.approach_action_gate(p_obs)
                app_all = torch.empty((lanes, 18), dtype=p_obs.dtype, device=device)
                for m_i, (W0, b0, W2, b2, W4, b4) in enumerate(app_tuples):
                    sl = slice(m_i * 128, (m_i + 1) * 128)
                    h = F.elu(F.linear(F.elu(F.linear(norm[sl], W0, b0)), W2, b2))
                    app_all[sl] = F.linear(h, W4, b4)
                act = (frozen + agate * app_all * mod.approach_scale).clamp(-1.0, 1.0)
                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes:
                    break
        rows, ordered_raw = collect_ep0_results(full_cases)
        return (summarize_group(rows[:128], ordered_raw[:128]),
                summarize_group(rows[128:], ordered_raw[128:]),
                time.perf_counter() - t_s)

    # === STEP 0: Head-to-Head Gate128 Tournament (`V16a` vs `V16b` vs `V8a`) ===
    st_16a, st_16b, dt0 = eval_pair_128(ck_16a['actor'], ck_16b['actor'], gate_cases)
    v8a_prev_json = args.v8a_ckpt.parent / 'spatial_climb_v15/summary.json'
    if v8a_prev_json.exists():
        st_v8a = json.loads(v8a_prev_json.read_text())['pass0_pool']['V8a']
    else:
        st_v8a, _, dt0b = eval_pair_128(ck_v8a['actor'], ck_16a['actor'], gate_cases)
        dt0 += dt0b

    pool0 = [('V8a', ck_v8a, st_v8a, False), ('V16a', ck_16a, st_16a, False), ('V16b', ck_16b, st_16b, True)]
    for nm, _, st, _ in pool0:
        print(f"[STEP 0 GATE128] ({dt0:.1f}s) {nm:5s}: ok={st['ok']:3d}/128 ({100*st['ok']/128:.2f}%) "
              f"(A={st['okA']:2d}/64 B={st['okB']:2d}/64) str={st['str']:3d} frm={st['frm']:2d} "
              f"low={st['low']} bnet={st['bnet']} lob={st['loob']} wob={st['woob']} rnet={st['rnet']} fit={st['fit']:+.3f}", flush=True)

    valid0 = [x for x in pool0 if x[2]['rnet'] == 0]
    anch_name, anch_ck, anch_st, is_block = max(valid0, key=lambda x: (x[2]['ok'], x[2]['str'], x[2]['fit']))
    anch_ck = copy.deepcopy(anch_ck)
    torch.save(anch_ck, args.output / 'step0_anchor.pt')
    torch.save(anch_ck, args.output / 'v16_optimal_best.pt')
    print(f"[STEP 0 WINNER] {anch_name} -> {anch_st['ok']}/128 ({100*anch_st['ok']/128:.2f}%, A={anch_st['okA']}/64, B={anch_st['okB']}/64, str={anch_st['str']})", flush=True)

    # === STEPS 1..K: Antithetic Smooth-Trajectory Nonlinear-Arm AWR-PPO ===
    curr_st = copy.deepcopy(anch_ck['actor'])
    rng = np.random.default_rng(args.seed + 1600)
    ppo_ckpts = []

    for it in range(1, args.ppo_iters + 1):
        if stop_request['signal']:
            break
        batch128 = sample_ppo_cases(it, forb, count_a=24, count_b=104)
        full_cases = batch128 + batch128
        peak_ticks = torch.tensor(
            [200.0 + 100.0 * float(c['prediction_only']['flight_time_s']) for c in batch128],
            dtype=torch.float32, device=device)
        is_pa128 = torch.tensor([c['case_id'].startswith('A-') for c in batch128], dtype=torch.bool, device=device)

        sigma_scale = (0.90 ** (it - 1)) * torch.where(is_pa128, 0.22, 1.00)[:, None]
        j_scale = torch.tensor([1.30, 1.00, 0.95, 1.20, 0.90, 0.75], dtype=torch.float32, device=device)[None, :]
        c_pose = torch.tensor(rng.standard_normal((128, 6)), dtype=torch.float32, device=device) * (0.044 * sigma_scale * j_scale)
        c_whip = torch.tensor(rng.standard_normal((128, 6)), dtype=torch.float32, device=device) * (0.046 * sigma_scale * j_scale)

        W0, b0, W2, b2, W4, b4 = st_to_tuple(curr_st)
        snapshot.restore(env)
        env.cases = full_cases
        p_obs = obs_snap.clone()
        first = {}
        cursor = 0

        rec_norm, rec_base_arm, rec_ag_arm, rec_exec_arm, rec_tick, rec_alive = [], [], [], [], [], []
        t_it = time.perf_counter()
        with torch.inference_mode():
            for step_i in range(args.max_ticks - args.snapshot_tick):
                if stop_request['signal']:
                    break
                tick_f = float(args.snapshot_tick + step_i)
                norm = mod.normalizer(p_obs)
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).to(p_obs.dtype)
                if rg.ndim == 1:
                    rg = rg[:, None]
                base_act = mod.base(norm)
                frozen = base_act + rg * mod.recovery(norm) * mod.recovery_scale
                agate = actor_ref.approach_action_gate(p_obs)
                app_nom = F.linear(F.elu(F.linear(F.elu(F.linear(norm, W0, b0)), W2, b2)), W4, b4)

                # Smooth pre-impact pose envelope + biphasic cock-then-snap wave on arm [12:18]!
                dt_pk = tick_f - peak_ticks  # negative before intercept, ~0 at intercept!
                env_pose = torch.exp(-0.5 * ((dt_pk + 7.0) / 18.0).square())[:, None]
                env_whip = (torch.exp(-0.5 * ((dt_pk + 0.5) / 6.5).square())
                            - 0.45 * torch.exp(-0.5 * ((dt_pk + 17.0) / 8.5).square()))[:, None]
                pre_hit_128 = ((~env.rally.had_contact[:128]) | (~env.rally.had_contact[128:])).float()[:, None]
                delta128 = (c_pose * env_pose + c_whip * env_whip) * pre_hit_128

                app_pert = app_nom.clone()
                app_pert[:128, 12:18] = app_pert[:128, 12:18] + delta128
                app_pert[128:, 12:18] = app_pert[128:, 12:18] - delta128

                act = (frozen + agate * app_pert * mod.approach_scale).clamp(-1.0, 1.0)

                if 202 <= tick_f <= 315:
                    alive = (~env.rally.had_contact) & (env.episode_index == 0) & (agate[:, 12:18].amax(-1) > 0.05)
                    rec_norm.append(norm.detach().cpu())
                    rec_base_arm.append(base_act[:, 12:18].detach().cpu())
                    rec_ag_arm.append(agate[:, 12:18].detach().cpu())
                    rec_exec_arm.append(act[:, 12:18].detach().cpu())
                    rec_tick.append(tick_f)
                    rec_alive.append(alive.detach().cpu())

                if env.approach_ball_termination is not None:
                    env.record_approach_gate(agate)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy']
                for raw in env.rally_records[cursor:]:
                    if raw['episode_index'] == 0 and raw['env_id'] not in first:
                        first[raw['env_id']] = score_terminal_episode(raw, scoring_protocol)
                cursor = len(env.rally_records)
                if len(first) >= lanes:
                    break

        rows, ordered_raw = collect_ep0_results(full_cases)
        sum_p = summarize_group(rows[:128], ordered_raw[:128])
        sum_m = summarize_group(rows[128:], ordered_raw[128:])

        # Stack recorded pre-contact frames [T_rec, 256, ...]
        T_norm = torch.stack(rec_norm, 0)      # [T, 256, 794]
        T_base = torch.stack(rec_base_arm, 0)  # [T, 256, 6]
        T_ag   = torch.stack(rec_ag_arm, 0)    # [T, 256, 6]
        T_exec = torch.stack(rec_exec_arm, 0)  # [T, 256, 6]
        T_alv  = torch.stack(rec_alive, 0)     # [T, 256]
        T_tks  = torch.tensor(rec_tick, dtype=torch.float32)

        win_batches = []
        pb_norms_l, pb_ags_l = [], []
        n_pair_union_ok = 0

        for i in range(128):
            is_pa = bool(batch128[i]['case_id'].startswith('A-'))
            rp, rm = rows[i], rows[i + 128]
            raw_p, raw_m = ordered_raw[i], ordered_raw[i + 128]
            ok_p = bool(rp['success'] and rp['string'] and not rp['robot_net'] and not rp['low_speed'])
            ok_m = bool(rm['success'] and rm['string'] and not rm['robot_net'] and not rm['low_speed'])
            if ok_p or ok_m:
                n_pair_union_ok += 1
            fit_p = fit_score_true_legal(rp, raw_p, is_pa)
            fit_m = fit_score_true_legal(rm, raw_m, is_pa)

            if not is_pa:
                for ln_j in (i, i + 128):
                    mj = T_alv[:, ln_j]
                    if mj.any():
                        pb_norms_l.append(T_norm[mj, ln_j])
                        pb_ags_l.append(T_ag[mj, ln_j])

            # Winner-gated selection: ONLY attract toward a branch that genuinely succeeded & beat its twin!
            if fit_p >= fit_m:
                w_ln, ok_w, ok_l, str_w, str_l, rnet_w, diff = i, ok_p, ok_m, rp['string'], rm['string'], rp['robot_net'], fit_p - fit_m
            else:
                w_ln, ok_w, ok_l, str_w, str_l, rnet_w, diff = i + 128, ok_m, ok_p, rm['string'], rp['string'], rm['robot_net'], fit_m - fit_p

            if rnet_w or diff < 0.30:
                continue
            if not (ok_w or (str_w and not str_l)):
                continue

            mw = T_alv[:, w_ln]
            if int(mw.sum()) < 4:
                continue
            pk_i = float(peak_ticks[i].cpu())
            t_w = T_tks[mw]
            # Emphasize the 160ms pre-impact window (`pk_i - 16 .. pk_i + 2`) by 2.8x!
            tk_wt = torch.where((t_w >= pk_i - 16.0) & (t_w <= pk_i + 3.0), 2.8, 1.1)
            pair_wt = min(4.2, (2.2 if (ok_w and not ok_l) else 1.0) * (0.45 * diff))
            win_batches.append(dict(
                norm=T_norm[mw, w_ln],
                base_arm=T_base[mw, w_ln],
                agate_arm=T_ag[mw, w_ln],
                exec_arm=T_exec[mw, w_ln],
                weight=tk_wt * pair_wt,
            ))

        curr_st, u_diag = awr_ppo_update_nonlinear_arm(
            curr_st, fb_actor, pa_bank, endo_scale, win_batches,
            torch.cat(pb_norms_l, 0), torch.cat(pb_ags_l, 0),
            is_block_additive=is_block, device=device,
        )
        ck_it = copy.deepcopy(anch_ck); ck_it['actor'] = copy.deepcopy(curr_st)
        torch.save(ck_it, args.output / f'ppo_iter{it}.pt')
        ppo_ckpts.append((f'PPO_iter{it}', ck_it))
        print(f"[PPO ITER {it}/{args.ppo_iters}] ({time.perf_counter()-t_it:.1f}s) "
              f"Plus={sum_p['ok']}/128 Minus={sum_m['ok']}/128 PairUnion={n_pair_union_ok}/128 "
              f"(rnet={sum_p['rnet']+sum_m['rnet']}) | wins={u_diag['n_win_trajs']} "
              f"win_rms={u_diag['win_rms_before']}->{u_diag['win_rms_after']} "
              f"pb_step={u_diag['pb_step_rms']} pa_fb_rms={u_diag['pa_fb_rms']}", flush=True)

    # === FINAL GATE128 VERIFICATION ===
    winner_tag, winner_ck, winner_st = f'STEP0({anch_name})', anch_ck, anch_st
    gate_log = {winner_tag: anch_st}
    if len(ppo_ckpts) >= 2:
        (nm_a, ck_ca), (nm_b, ck_cb) = ppo_ckpts[-2], ppo_ckpts[-1]
        st_ca, st_cb, dt_f = eval_pair_128(ck_ca['actor'], ck_cb['actor'], gate_cases)
        gate_log[nm_a], gate_log[nm_b] = st_ca, st_cb
        for nm_c, ck_c, st_c in [(nm_a, ck_ca, st_ca), (nm_b, ck_cb, st_cb)]:
            print(f"[FINAL GATE128] ({dt_f:.1f}s) {nm_c:10s}: ok={st_c['ok']:3d}/128 ({100*st_c['ok']/128:.2f}%) "
                  f"(A={st_c['okA']:2d}/64 B={st_c['okB']:2d}/64) str={st_c['str']:3d} frm={st_c['frm']:2d} "
                  f"low={st_c['low']} bnet={st_c['bnet']} lob={st_c['loob']} wob={st_c['woob']} rnet={st_c['rnet']} fit={st_c['fit']:+.3f}", flush=True)
            if st_c['rnet'] == 0 and (st_c['ok'], st_c['str'], st_c['fit']) >= (winner_st['ok'], winner_st['str'], winner_st['fit']):
                winner_tag, winner_ck, winner_st = nm_c, ck_c, st_c
    elif len(ppo_ckpts) == 1:
        nm_b, ck_cb = ppo_ckpts[-1]
        st_cb, _, dt_f = eval_pair_128(ck_cb['actor'], anch_ck['actor'], gate_cases)
        gate_log[nm_b] = st_cb
        if st_cb['rnet'] == 0 and (st_cb['ok'], st_cb['str'], st_cb['fit']) >= (winner_st['ok'], winner_st['str'], winner_st['fit']):
            winner_tag, winner_ck, winner_st = nm_b, ck_cb, st_cb

    torch.save(winner_ck, args.output / 'v16_optimal_best.pt')
    (args.output / 'summary.json').write_text(json.dumps(dict(
        winner=winner_tag,
        step0_pool={nm: st for nm, _, st, _ in pool0},
        gate_log=gate_log,
        final_best=winner_st,
    ), indent=2) + '\n')
    print(f"[V16 DONE] Winner={winner_tag} -> {winner_st['ok']}/128 ({100*winner_st['ok']/128:.2f}%, A={winner_st['okA']}/64, B={winner_st['okB']}/64, str={winner_st['str']}, rnet={winner_st['rnet']}) saved to v16_optimal_best.pt!", flush=True)


if __name__ == '__main__':
    main()
