#!/usr/bin/env python3
"""Step 29C: Zero-Wait Simultaneous Launch PURE-RECOVERY 2 kHz PPO (512 envs, ~25 min).

Adapts our proven Step 27B pure-recovery recipe directly to Zero-Wait `FastCrouchBridge (0..0.28 s) -> Step 28`:
  - Ball launches at `t_sim = 0.00 s` (`rally_preparation_seconds = 0.0`, ZERO 2.00 s pre-launch wait!).
  - Starts from Step 28 champion (`step28_it15_move_pb_champion.pt`) after frozen `FastCrouchBridge v3`.
  - FREEZES `FastCrouchBridge`, `base`, `normalizer`, and ALL 4 `*.actor.approach` heads 100% bitwise
    (asserted every iteration via `assert_frozen()`); trains ONLY `*.actor.recovery` across all 4 regimes!
  - Mixes 50% exact `d=0` + 50% small simultaneous offset (`r <= 0.08 m`, `vel <= 0.15 m/s`) so landing
    recovery becomes rock-solid both on `FIXED128` zero-wait (`d=0`) and exogenous `loco_v3` handoffs.
  - Zero FIXED128 / INDEPENDENT512 / val256_strict training leakage!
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
    p.add_argument('--base-ckpt', type=Path, default=HERE / 'final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt')
    p.add_argument('--bridge-ckpt', type=Path, default=HERE / 'step29_fast_crouch_bridge_028s_v3/fast_crouch_bridge_best.pt')
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--output', type=Path, default=HERE / 'step29c_zerowait_pure_rec_2khz')
    p.add_argument('--lanes', type=int, default=512)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--max-ticks', type=int, default=370)
    p.add_argument('--eval-every', type=int, default=2)
    p.add_argument('--kl-target', type=float, default=0.020)
    p.add_argument('--kl-hard', type=float, default=0.042)
    p.add_argument('--lr-rec', type=float, default=1.6e-4)
    p.add_argument('--xy-rand', type=float, default=0.08)
    p.add_argument('--seed', type=int, default=889172)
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

    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_robot_usd_override,
        compute_causal_height_adaptive_push, configure_env_actuators,
        resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner
    from simultaneous_jump_controller import build_zero_wait_env_class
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
    usd_ov = resolve_robot_usd_override('measured_calibrated')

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
        n_sl = int(round(need * 0.35)); n_lo = int(round(need * 0.25)); n_pa = int(round(need * 0.25)); n_rt = need - n_sl - n_lo - n_pa
        return (draw_bucket(lambda c: zf(c) <= 1.820 and yf(c) < 0.080 and ff(c) >= 0.775, n_sl, sb + 5)
                + draw_bucket(lambda c: zf(c) <= 1.795 and yf(c) < 0.080 and ff(c) > 0.720, n_lo, sb + 37)
                + draw_bucket(lambda c: zf(c) <= 1.820 and yf(c) < 0.080 and ff(c) > 0.720, n_pa, sb + 11, panels=('A',))
                + draw_bucket(lambda c: zf(c) <= 1.820 and yf(c) <= -0.095 and ff(c) > 0.720, n_rt, sb + 23, panels=('B',)))

    def draw_lf(need, sb):
        n_lt = int(round(need * 0.50)); n_fa = need - n_lt
        return (draw_bucket(lambda c: zf(c) <= 1.820 and yf(c) >= 0.095, n_lt, sb + 41, panels=('B',))
                + draw_bucket(lambda c: zf(c) <= 1.820 and ff(c) <= 0.706, n_fa, sb + 53))

    def draw_hz(need, sb):
        return draw_bucket(lambda c: 1.834 <= zf(c) <= 1.848, need, sb + 67)

    def draw_ext(need, sb):
        return draw_bucket(lambda c: zf(c) >= 1.856, need, sb + 79, panels=('B',))

    ck_base = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    mc_cfg = copy.deepcopy(ck_base['metadata'].get('causal_highz_dual') or {})
    mc_cfg['schema'] = 'calibrated-2147kg-zerowait-pure-rec-step29c-v1'
    source_path = Path(ck_base['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    lanes = int(args.lanes)
    assert lanes % 64 == 0
    SLICE_MAP = {'nom': (0, lanes * 160 // 512), 'lf': (lanes * 160 // 512, lanes * 288 // 512),
                 'hz': (lanes * 288 // 512, lanes * 400 // 512), 'ext': (lanes * 400 // 512, lanes)}
    for k, (s0, s1) in SLICE_MAP.items():
        assert (s1 - s0) % 4 == 0

    bridge = FastCrouchBridgeRunner(args.bridge_ckpt, lanes, device)
    ax, ay = bridge.anchor_xy
    T_H = bridge.t_handoff_idx

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.episode_length_s = 3.80
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    ZeroWaitEnv = build_zero_wait_env_class()
    init_cases = (val256_cases * ((lanes + 255) // 256))[:lanes]
    env = ZeroWaitEnv(
        cfg, cases=init_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    assert abs(phys_mass_kg - 21.47) < 0.05
    print(f"[Step29C Zero-Wait PURE-REC 2kHz] bridge={args.bridge_ckpt.name} (t_h={T_H/100:.2f}s) | mass={phys_mass_kg:.4f} kg | lanes={lanes} | Forbidden={len(forb)}", flush=True)

    act_state = configure_env_actuators(env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
                                        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50)
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    default_q = env._sm_residual_default; limits = env._sm_residual_limits
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)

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
    frozen_ref = {k: {n: v.detach().clone() for n, v in regs[k]['actor'].state_dict().items() if '.recovery.' not in n}
                  for k in regs}

    eval_actor = CausalHighZGatedDualActor(
        actor_nom, actor_hz, env,
        dz_gate_lo=float(mc_cfg.get('dz_gate_lo', 0.028)), dz_gate_span=float(mc_cfg.get('dz_gate_span', 0.012)),
        actor_ext_hz=actor_ext, dz_ext_lo=float(mc_cfg.get('dz_ext_lo', 0.050)), dz_ext_span=float(mc_cfg.get('dz_ext_span', 0.010)),
        actor_lf=actor_lf, dy_lf_lo=float(mc_cfg.get('dy_lf_lo', 0.085)), dy_lf_span=float(mc_cfg.get('dy_lf_span', 0.030)),
        fast_lf_hi=float(mc_cfg.get('fast_lf_hi', 2.715)), fast_lf_span=float(mc_cfg.get('fast_lf_span', 0.035)),
    )

    def reset_with_poses(cases_l, dx_l, dy_l, dyaw_l):
        with torch.inference_mode():
            env.cases = list(cases_l)
            nz = zero_panel_reset_noise(lanes, args.seed)
            nz['root_xy_m'][:, 0] = ax + dx_l
            nz['root_xy_m'][:, 1] = ay + dy_l
            nz['root_yaw_rad'][:] = dyaw_l
            env.reset_noise = nz
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            bridge.reset()
            obs0, _ = wrapper.reset()
            bms_guard.reset()
            return obs0['policy'].clone()

    def flush_ep0(first_rec, cursor_rec):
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
        mc_save['fast_crouch_bridge'] = str(args.bridge_ckpt.resolve())
        ck_o['metadata']['robot_usd_path'] = active_usd
        ck_o['metadata']['robot_mass_kg'] = round(phys_mass_kg, 4)
        ck_o['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        ck_o['metadata']['causal_highz_dual'] = mc_save
        torch.save(ck_o, path)

    def assert_frozen():
        for k in regs:
            sd = regs[k]['actor'].state_dict()
            for n, v0 in frozen_ref[k].items():
                assert torch.equal(sd[n], v0), f'Frozen tensor changed: {k}.{n}'

    def control_step(p_obs, tick, ep0, explore_fn=None):
        t_sim = env.episode_length_buf.float() * env.step_dt
        jc = t_sim + 2.00
        jobs = p_obs.clone()
        jobs[:, 775] = jc
        jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
        rc = env._sm_residual_controller.reference_controller
        done_br = bridge.update_tempo_from_rc(rc, ep0)
        in_br = ep0 & (~done_br)
        in_s28 = ep0 & done_br
        if not bool(in_s28.any()):
            _ = env._sm_residual_controller.base.action({'policy': jobs}, default_q, limits)
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235)
            act = bridge.step_action(env, default_q, limits, active_mask=in_br)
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
        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
        act = env._sm_residual_controller.apply_residual({'policy': jobs}, res, default_q, limits).detach()
        if bool(in_br.any()):
            br_act = bridge.step_action(env, default_q, limits, active_mask=in_br)
            env._sm_residual_controller.mixer.reset(torch.where(in_br)[0])
            act = torch.where(in_br[:, None], br_act, act)
        return act, jobs, rg, jc, lrt, in_s28

    # Deterministic eval offsets for second half (lanes 256..511): r in [0.02, xy_rand]
    rng_ev = np.random.default_rng(20261208)
    ev_dx = np.zeros(lanes, dtype=np.float32); ev_dy = np.zeros(lanes, dtype=np.float32)
    half = lanes // 2
    for k in range(half):
        r_m = float(rng_ev.uniform(0.02, max(0.03, args.xy_rand)))
        ang = [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi][k % 4]
        ev_dx[half + k] = r_m * math.cos(ang); ev_dy[half + k] = r_m * math.sin(ang)

    def eval_val(tag):
        t_ev = time.perf_counter()
        for r in regs.values():
            r['actor'].eval()
        cases_e = (val256_cases[:half] + val256_cases[:half]) if half <= 256 else (val256_cases * 2)[:lanes]
        p_obs = reset_with_poses(cases_e, ev_dx, ev_dy, np.zeros(lanes, dtype=np.float32))
        cursor = len(env.rally_records); first = {}; ep0 = torch.ones(lanes, dtype=torch.bool, device=device)
        with torch.inference_mode():
            for tick in range(args.max_ticks):
                act, *_ = control_step(p_obs, tick, ep0)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                bms_guard.update(env.step_snap['applied_torque'], active_mask=ep0)
                for raw in env.rally_records[cursor:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first:
                        first[ln] = raw; ep0[ln] = False
                cursor = len(env.rally_records)
                if len(first) == lanes:
                    break
        ordered = flush_ep0(first, cursor)
        sr = [score_terminal_episode(ordered[i], scoring_rel) for i in range(lanes)]
        ss = [score_terminal_episode(ordered[i], scoring_str) for i in range(lanes)]

        def agg(ids):
            return dict(
                qstr=sum(1 for i in ids if sr[i]['qualified_airborne_string_contact']),
                rec=sum(1 for i in ids if sr[i]['recovery_success']),
                srec=sum(1 for i in ids if ss[i]['recovery_success']),
                bg=sum(1 for i in ids if ordered[i]['jump'].get('body_landing')),
                rnet=sum(1 for i in ids if ordered[i].get('robot_net_fault')),
            )
        a0, ao = agg(list(range(half))), agg(list(range(half, lanes)))
        score = (a0['rec'] + a0['srec'] - 2.5 * a0['bg']) + 0.7 * (ao['rec'] + ao['srec'] - 2.5 * ao['bg']) - 5.0 * (a0['rnet'] + ao['rnet'])
        res = dict(tag=tag, dt_s=round(time.perf_counter() - t_ev, 1), d0=a0, offs=ao, score=round(score, 2), bms=bms_guard.summary_dict())
        print(f"\n[Step29C EVAL {tag}] ({res['dt_s']}s) d=0({half}): {a0} | Offs({half}): {ao} | score={res['score']} | BMS={res['bms']['bms_69soc_safe_count']}/{lanes}({res['bms']['peak_sum12_tau_nm']}Nm,{res['bms']['max_cont_gt230nm_ms']}ms)", flush=True)
        return res

    K_blk = 10
    iter_logs, val_history = [], []
    best_val = eval_val('init00')
    best_score = best_val['score']
    val_history.append(best_val)
    save_ckpt(args.output / 'step29c_best.pt', dict(stage='init00', val=best_val))

    n_srv = lanes // 4
    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_it = time.perf_counter()
        sb = 9600000 + 41117 * it
        serves = (
            draw_nom((SLICE_MAP['nom'][1] - SLICE_MAP['nom'][0]) // 4, sb + 100000)
            + draw_lf((SLICE_MAP['lf'][1] - SLICE_MAP['lf'][0]) // 4, sb + 200000)
            + draw_hz((SLICE_MAP['hz'][1] - SLICE_MAP['hz'][0]) // 4, sb + 300000)
            + draw_ext((SLICE_MAP['ext'][1] - SLICE_MAP['ext'][0]) // 4, sb + 400000)
        )
        cases_t = [c for c in serves for _ in range(4)]
        rr = np.random.default_rng(args.seed + 7001 * (it + 1))
        is_z = rr.random(n_srv) < 0.50
        r_g = np.where(is_z, 0.0, rr.uniform(0.01, args.xy_rand, size=n_srv))
        th_g = rr.uniform(0.0, 2.0 * math.pi, size=n_srv)
        dx_t = np.repeat((r_g * np.cos(th_g)).astype(np.float32), 4)
        dy_t = np.repeat((r_g * np.sin(th_g)).astype(np.float32), 4)
        dyaw_t = np.repeat(np.where(is_z, 0.0, np.radians(rr.uniform(-3.0, 3.0, size=n_srv))).astype(np.float32), 4)

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for r in regs.values():
            r['opt_r'].param_groups[0]['lr'] = r['lr_r0'] * lr_mult
        sig_vec = torch.tensor([0.090] * 12 + [0.045] * 6, device=device) * (1.0 - 0.50 * frac)

        p_obs = reset_with_poses(cases_t, dx_t, dy_t, dyaw_t)
        cursor = len(env.rally_records); first = {}; ep0 = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rn = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_ss = torch.zeros(lanes, device=device); prev_rs = torch.zeros(lanes, device=device)
        rng = torch.Generator(device=device).manual_seed(args.seed + 918273 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)
        blk = {k: [] for k in ('obs', 'meta', 'u0', 'z', 'gm', 'rew', 'mask')}
        rew_acc = torch.zeros(lanes, device=device)
        state = dict(open=False, snap=None)
        is_rec_holder = {}

        def explore_fn(jobs, rg, jc, lrt, mu, in_jump):
            is_rec = (rg.reshape(-1) > 0.5) & in_jump
            win = is_rec & (jc >= 2.55) & (jc < 5.75)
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
                g_active[s0:s1, 12:] = (rec_ok[s0:s1] & arm_ready[s0:s1])[:, None] if regs[rn]['has_rel_ref'] else rec_ok[s0:s1, None]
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
                t_frac = ((jc - 2.55) / 3.20).clamp(0.0, 1.0)
                is_zero_t = torch.as_tensor(np.repeat(is_z, 4), dtype=jobs.dtype, device=device)
                state['snap'] = dict(obs=jobs.clone(),
                                     meta=torch.stack([t_frac, dt_rel, is_zero_t], dim=-1),
                                     u0=u_rec0.clone(), z=(u_rec0 + cur_eps).clone(), gm=g_active.clone(),
                                     mask=alive_now.clone())
                state['open'] = True
            alive_step = ep0 & (~prev_bg) & (~prev_rn)
            return mu + cur_eps * g_active.float() * w_reg[:, None] * rec_sc * alive_step[:, None].float()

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
                act, jobs, rg, jc, lrt, in_jump = control_step(p_obs, tick, ep0, explore_fn)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                sn = env.step_snap
                bms_guard.update(sn['applied_torque'], active_mask=ep0)
                alive_step = ep0 & (~prev_bg) & (~prev_rn)
                cur_bg = (sn['body'] | sn['low_root']) & ep0 & in_jump
                cur_rn = sn['net'] & ep0
                new_bg = cur_bg & (~prev_bg); new_rn = cur_rn & (~prev_rn)
                prev_bg |= cur_bg; prev_rn |= cur_rn
                if state['open']:
                    rec_m = alive_step & is_rec_holder.get('win', torch.zeros_like(ep0))
                    roll, pitch, root_z = sn['roll'], sn['pitch'], sn['pos'][:, 2]
                    tilt = torch.maximum(roll.abs(), pitch.abs())
                    lin_xy = sn['vel'][:, :2].norm(dim=-1)
                    ang_v = env.robot.data.root_ang_vel_w.norm(dim=-1)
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
                        + 0.06 * torch.exp(-(ang_v / 0.65).square())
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
        T_d = {k: torch.stack(v, 0).to(device) for k, v in blk.items()}
        kls = {}
        for rn, (s0, s1) in SLICE_MAP.items():
            n_l = s1 - s0; n_g = n_l // 4; r = regs[rn]
            t_obs = T_d['obs'][:, s0:s1]; t_meta = torch.nan_to_num(T_d['meta'][:, s0:s1], nan=0.0, posinf=2.5, neginf=0.0)
            t_u0 = T_d['u0'][:, s0:s1]; t_z = T_d['z'][:, s0:s1]; t_gm = T_d['gm'][:, s0:s1]
            t_rew = torch.nan_to_num(T_d['rew'][:, s0:s1].clone(), nan=0.0, posinf=0.0, neginf=0.0)
            t_mask = T_d['mask'][:, s0:s1]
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

        ids_det = list(range(0, lanes, 4))
        d_rec = sum(1 for i in ids_det if sc_r[i]['recovery_success'])
        d_srec = sum(1 for i in ids_det if sc_s[i]['recovery_success'])
        d_bg = sum(1 for i in ids_det if ordered[i]['jump'].get('body_landing'))
        d_q = sum(1 for i in ids_det if sc_r[i]['qualified_airborne_string_contact'])
        row = dict(iter=it, dt_s=round(time.perf_counter() - t_it, 1), blocks=B, kl=kls,
                   det=f'{d_rec}/{n_srv}(srec={d_srec},bg={d_bg},q={d_q})')
        iter_logs.append(row)
        print(f"[Step29C it={it:02d}/{args.iterations-1}] ({row['dt_s']}s, blk={B}) kl={kls} | DET={row['det']}", flush=True)
        save_ckpt(args.output / f'iter_{it:02d}.pt', row)

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_val(f'iter{it:02d}')
            val_history.append(vres)
            if vres['score'] > best_score:
                best_score, best_val = vres['score'], vres
                save_ckpt(args.output / 'step29c_best.pt', dict(stage=f'iter{it:02d}', val=vres))
                print(f"  >>> NEW BEST Step29C @ iter {it:02d}: score={vres['score']}", flush=True)
        write_json(args.output / 'progress_summary.json', dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4), best=best_val,
            val_history=val_history, iter_logs=iter_logs))

    print(f"\n=== [STEP 29C DONE] best={best_val} ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
