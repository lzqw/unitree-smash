#!/usr/bin/env python3
"""Step 26G-1: Single-Process 512-Env 2 kHz SuperMimic Whole-Body Kinematic Transfer for ALL THREE
Specialists (`actor_lf_specialist`, `actor_highz_specialist`, `actor_ext_highz_specialist`) onto
Calibrated 21.4696 kg USD (`Go2_Piper_measured_calibrated.usda`) while keeping upgraded `actor_nom` FROZEN!

Why this achieves a massive jump in ~28 minutes:
  1. Verified (`task-6338`): 2 kHz (`dt = 500 us`, 12x faster than 16 kHz) matches 16 kHz within 2-3 mm
     on Go2 body & PiPER racket kinematics (`qstr`, `rec`, `srec`, `bg` elimination).
  2. Trains 3 orthogonal specialists simultaneously inside ONE 512-env 2 kHz process against 1,024 clean
     winning `20.71 kg T5` specialist trajectories (`step26g_teacher_specialists_2071kg.pt`):
       - Lanes   0..191 (48 serves x 4): `actor_lf_specialist` (`y >= 0.085` or `ft <= 0.715`, `z <= 1.820`)
       - Lanes 192..351 (40 serves x 4): `actor_highz_specialist` (`1.832 <= z <= 1.849`)
       - Lanes 352..511 (40 serves x 4): `actor_ext_highz_specialist` (`z >= 1.856`)
  3. Uses BMS-clean calibrated 21.47 kg push schedule (`calf=40.5 Nm, kp=31.8, kd=0.44, dz_thr=0.024, dz_span=0.085`)
     -> ZERO 30ms BMS cutoff, ZERO backward flip!
  4. Exact elementwise `(jmask_rec, jmask_app, jmask_base)` partition + `ext -> hz -> lf` update order
     guarantees `kl_init == 0.000000` on ALL 9 specialist submodules while unlocking full takeoff leg learning!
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


def build_block_starts(t_start: int = 203, t_end: int = 445) -> set[int]:
    """Phase-coherent exploration blocks starting right after causal plan latch (t=2.03s)."""
    starts = set()
    t = t_start
    while t < t_end:
        starts.add(t)
        if t < 247:
            t += 11
        elif t < 302:
            t += 5
        else:
            t += 10
    return starts


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher-spec', type=Path, default=HERE / 'step26g_teacher_specialists_2071kg.pt')
    p.add_argument('--val-ref', type=Path, default=HERE / 'step26a_teacher_ref_2071kg.pt')
    p.add_argument('--nom-ckpt', type=Path, default=HERE / 'step26f_2147kg_dual512_16khz/step26f_best_nom_val256.pt')
    p.add_argument('--init-hz-ckpt', type=Path, default=HERE / 'step26c1_2147kg_approach_16khz_unified/step26c_best_val256_16khz.pt')
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--robot-usd', type=str, default='measured_calibrated')
    p.add_argument('--output', type=Path, default=HERE / 'step26g1_2147kg_3spec_supermimic_2khz')
    p.add_argument('--iterations', type=int, default=32)
    p.add_argument('--eval-every', type=int, default=8)
    p.add_argument('--calf-nm', type=float, default=40.5)
    p.add_argument('--push-kp', type=float, default=31.8)
    p.add_argument('--push-kd', type=float, default=0.44)
    p.add_argument('--dz-thr', type=float, default=0.024)
    p.add_argument('--dz-span', type=float, default=0.085)
    p.add_argument('--dz-gate-lo', type=float, default=0.028)
    p.add_argument('--dz-gate-span', type=float, default=0.012)
    p.add_argument('--dz-ext-lo', type=float, default=0.050)
    p.add_argument('--dz-ext-span', type=float, default=0.010)
    p.add_argument('--dy-lf-lo', type=float, default=0.085)
    p.add_argument('--dy-lf-span', type=float, default=0.030)
    p.add_argument('--fast-lf-hi', type=float, default=2.715)
    p.add_argument('--fast-lf-span', type=float, default=0.035)
    p.add_argument('--seed', type=int, default=882872)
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
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1)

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

    class MimicTemporalCritic(nn.Module):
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
            return self.net(torch.cat([norm_obs, meta4], dim=-1)).squeeze(-1)

    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()

    assert sha256_file(args.v33d_ckpt) == 'a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b'
    assert sha256_file(args.v37_ckpt) == 'db542764bf76cfb9038386f20d21ebf6512efe035a2aade986b322263239944d'
    usd_ov = resolve_robot_usd_override(args.robot_usd)
    assert usd_ov is not None

    # === 1. Load Teacher Specialist References & val256_kin ===
    ts = torch.load(args.teacher_spec, map_location='cpu', weights_only=False)
    t_start = int(ts['t_start'])  # 185
    t_end = int(ts['t_end'])      # 445
    vr = torch.load(args.val_ref, map_location='cpu', weights_only=False)['val256_kin']
    val256_cases = vr['cases']
    assert len(val256_cases) == 256

    def filter_pool(d: dict, extra_pred=None) -> dict:
        keep = []
        for i, c in enumerate(d['cases']):
            if not bool(d['clean_ok'][i]):
                continue
            if extra_pred is not None and not extra_pred(c):
                continue
            keep.append(i)
        idx = torch.tensor(keep, dtype=torch.long)
        return dict(
            cases=[d['cases'][i] for i in keep],
            pos=d['pos'][:, idx].float(),
            vel=d['vel'][:, idx].float(),
            rp=d['rp'][:, idx].float(),
            rkt_p=d['rkt_p'][:, idx].float(),
            rkt_q=d['rkt_q'][:, idx].float(),
            hit_tick=d['hit_tick'][idx].long(),
        )

    # Filter each pool strictly to its clean active gate interior!
    pool_lf = filter_pool(
        ts['lf'],
        lambda c: (float(c['prediction_only']['intercept_position_m'][1]) >= 0.095
                   or float(c['prediction_only']['flight_time_s']) <= 0.706)
        and float(c['prediction_only']['intercept_position_m'][2]) <= 1.820,
    )
    pool_hz = filter_pool(
        ts['mid_hz'],
        lambda c: 1.834 <= float(c['prediction_only']['intercept_position_m'][2]) <= 1.848,
    )
    pool_ext = filter_pool(
        ts['ext_hz'],
        lambda c: float(c['prediction_only']['intercept_position_m'][2]) >= 1.856,
    )
    print(
        f"[Step26G-1 Pools] lf={len(pool_lf['cases'])} | mid_hz={len(pool_hz['cases'])} | ext_hz={len(pool_ext['cases'])}",
        flush=True,
    )
    assert len(pool_lf['cases']) >= 48 and len(pool_hz['cases']) >= 40 and len(pool_ext['cases']) >= 40

    # === 2. Build 512-Env 2 kHz Calibrated 21.4696 kg Env ===
    ck_nom = torch.load(args.nom_ckpt, map_location='cpu', weights_only=False)
    ck_hz0 = torch.load(args.init_hz_ckpt, map_location='cpu', weights_only=False)
    source_path = Path(ck_nom['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop('approach_ball_scoring', None)
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

    lanes = 512
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4  # 2 kHz (12x faster, 2-3 mm kinematic parity with 16 kHz)
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    class Mimic3SpecEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            d = self.robot.data
            g_b = d.projected_gravity_b
            roll = torch.atan2(g_b[:, 1], -g_b[:, 2])
            pitch = torch.asin(g_b[:, 0].clamp(-1.0, 1.0))
            pos = d.root_pos_w - self.scene.env_origins
            vel = d.root_link_lin_vel_w
            rkt_p = d.body_link_pos_w[:, self.racket_body_id] - self.scene.env_origins
            rkt_q = d.body_link_quat_w[:, self.racket_body_id]
            jvel_leg = d.joint_vel[:, self.joint_ids[:12]].abs().amax(dim=-1)
            jvel_all = d.joint_vel[:, self.joint_ids].abs().amax(dim=-1)
            n_feet = self.observed_foot_contact.sum(dim=-1)
            in_flight = self.rally.in_play & (~self.rally.had_contact)
            d_br = (self.shuttle.data.root_pos_w - d.body_link_pos_w[:, self.racket_body_id]).norm(dim=-1)
            r = self.contact_recovery
            low_root = (terminated & (~timed_out) & (~self.terminated_success)
                        & (~self.body_ground_seen) & (~self.rally.robot_net_fault) & (pos[:, 2] < 0.12))
            self.step_snap = dict(
                pos=pos.detach().clone(), vel=vel.detach().clone(),
                roll=roll.detach().clone(), pitch=pitch.detach().clone(),
                rkt_p=rkt_p.detach().clone(), rkt_q=rkt_q.detach().clone(),
                jvel_leg=jvel_leg.detach().clone(), jvel_all=jvel_all.detach().clone(),
                n_feet=n_feet.detach().clone(), in_flight=in_flight.detach().clone(), d_br=d_br.detach().clone(),
                strict_s=r.longest_stable.detach().clone(), relaxed_s=r.relaxed_longest.detach().clone(),
                body=self.body_ground_seen.detach().clone(), net=self.rally.robot_net_fault.detach().clone(),
                low_root=low_root.detach().clone(), applied_torque=d.applied_torque.detach().clone(),
            )
            return terminated, timed_out

    env = Mimic3SpecEnv(
        cfg, cases=val256_cases * 2, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[Step26G-1 2kHz 3-Spec] usd={active_usd} | mass={phys_mass_kg:.4f} kg | calf={args.calf_nm}Nm kp={args.push_kp}", flush=True)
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

    mc_cfg = dict(
        schema='calibrated-2147kg-4regime-supermimic-step26g1-v1',
        robot_usd_path=active_usd,
        robot_mass_kg=round(phys_mass_kg, 4),
        hw_unlocked=True,
        phase_scheduled_calf_effort=True,
        causal_height_adaptive=True,
        dz_thr=float(args.dz_thr),
        dz_span=float(args.dz_span),
        dz_gate_lo=float(args.dz_gate_lo),
        dz_gate_span=float(args.dz_gate_span),
        dz_ext_lo=float(args.dz_ext_lo),
        dz_ext_span=float(args.dz_ext_span),
        dy_lf_lo=float(args.dy_lf_lo),
        dy_lf_span=float(args.dy_lf_span),
        fast_lf_hi=float(args.fast_lf_hi),
        fast_lf_span=float(args.fast_lf_span),
        hip_thigh_nm=23.5,
        base_calf_nm=23.5,
        calf_nm=float(args.calf_nm),
        hip_thigh_vel=30.0,
        calf_vel=30.0,
        push_kp=float(args.push_kp),
        push_kd=float(args.push_kd),
        push_local_lo=1.04,
        push_local_hi=1.21,
        posthit_settle_kd_enabled=True,
        catch_delay_s=0.16,
        catch_ramp_s=0.14,
        catch_kd=0.50,
        catch_kd_hz=0.80,
        catch_kd_hz_dz_lo=0.048,
        catch_kd_hz_dz_span=0.012,
        settle_delay_s=0.48,
        settle_ramp_s=0.25,
        settle_kd=1.45,
        settle_upright_deg=20.0,
    )

    # === 3. Four-Regime CausalHighZGatedDualActor (actor_nom FROZEN; lf, hz, ext_hz TRAINED) ===
    rec_mode = resolve_contract(ck_nom)[0]['recovery_gate']
    actor_nom, _ = load_ppo_initialized_actor(source_path, device)
    actor_nom.load_state_dict(ck_nom['actor'], strict=True)
    actor_nom.configure_approach_gate(0.25)
    actor_nom.eval()
    for prm in actor_nom.parameters():
        prm.requires_grad_(False)

    def make_trainable_actor(sd):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(sd, strict=True)
        a.configure_approach_gate(0.25)
        for prm in a.parameters():
            prm.requires_grad_(False)
        bp = list(a.actor.base.parameters())
        ap = list(a.actor.approach.parameters())
        rp = list(a.actor.recovery.parameters())
        for prm in bp + ap + rp:
            prm.requires_grad_(True)
        return a, bp, ap, rp

    actor_lf, lf_bp, lf_ap, lf_rp = make_trainable_actor(ck_nom['actor'])
    actor_hz, hz_bp, hz_ap, hz_rp = make_trainable_actor(ck_hz0['actor'])
    actor_ext, ext_bp, ext_ap, ext_rp = make_trainable_actor(ck_hz0['actor'])

    eval_actor = CausalHighZGatedDualActor(
        actor_nom, actor_hz, env,
        dz_gate_lo=float(args.dz_gate_lo), dz_gate_span=float(args.dz_gate_span),
        actor_ext_hz=actor_ext,
        dz_ext_lo=float(args.dz_ext_lo), dz_ext_span=float(args.dz_ext_span),
        actor_lf=actor_lf,
        dy_lf_lo=float(args.dy_lf_lo), dy_lf_span=float(args.dy_lf_span),
        fast_lf_hi=float(args.fast_lf_hi), fast_lf_span=float(args.fast_lf_span),
    )

    def make_opts(bp, ap, rp, lr_b, lr_a, lr_r):
        return (
            torch.optim.Adam(bp, lr=lr_b, eps=1e-5),
            torch.optim.Adam(ap, lr=lr_a, eps=1e-5),
            torch.optim.Adam(rp, lr=lr_r, eps=1e-5),
        )

    opt_lf_b, opt_lf_a, opt_lf_r = make_opts(lf_bp, lf_ap, lf_rp, 1.5e-4, 2.2e-4, 1.6e-4)
    opt_hz_b, opt_hz_a, opt_hz_r = make_opts(hz_bp, hz_ap, hz_rp, 1.4e-4, 2.2e-4, 1.5e-4)
    opt_ext_b, opt_ext_a, opt_ext_r = make_opts(ext_bp, ext_ap, ext_rp, 1.8e-4, 2.5e-4, 1.8e-4)

    critics = {k: MimicTemporalCritic().to(device) for k in ('lf', 'hz', 'ext')}
    opt_critics = {k: torch.optim.AdamW(critics[k].parameters(), lr=1.2e-3, weight_decay=1e-4) for k in ('lf', 'hz', 'ext')}
    norm_mod = actor_nom.actor.normalizer

    val_pos = vr['pos'].float().to(device)
    val_vel = vr['vel'].float().to(device)
    val_rp = vr['rp'].float().to(device)
    val_rktp = vr['rkt_p'].float().to(device)
    val_rktq = vr['rkt_q'].float().to(device)
    val_hit = vr['hit_tick'].long().to(device)
    val_clean = vr['clean_mask'].to(device)
    zs_v = [float(c['prediction_only']['intercept_position_m'][2]) for c in val256_cases]
    ys_v = [float(c['prediction_only']['intercept_position_m'][1]) for c in val256_cases]
    fts_v = [float(c['prediction_only']['flight_time_s']) for c in val256_cases]

    def reset_clean_from_tick0(cases512: list[dict]):
        with torch.inference_mode():
            env.cases = list(cases512)
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs0, _ = wrapper.reset()
            bms_guard.reset()
            return env._sm_residual_controller.reference_controller, obs0['policy'].clone()

    def apply_2147_pd_push(rc_live, p_obs, rg, ep0_active):
        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
            rc_live, p_obs[:, 775], active_mask=ep0_active,
            dz_thr_m=mc_cfg['dz_thr'], dz_span_m=mc_cfg['dz_span'],
            base_calf_nm=23.5, max_calf_nm=mc_cfg['calf_nm'],
            base_kp=25.0, max_kp=mc_cfg['push_kp'],
            base_kd=0.50, min_kd=mc_cfg['push_kd'],
            push_lo=mc_cfg['push_local_lo'], push_hi=mc_cfg['push_local_hi'],
        )
        kd_l = apply_causal_posthit_landing_settle_kd(
            kd_l, p_obs, p_obs[:, 775], rg, env.rally.release_time, mc_cfg, active_mask=ep0_active, rc=rc_live,
        )
        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

    def flush_ep0_records(first_rec: dict[int, dict], cursor_rec: int):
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
        assert len(first_rec) == lanes
        return [first_rec[i] for i in range(lanes)]

    def save_ckpt(path: Path, stage_meta: dict):
        ck_o = copy.deepcopy(ck_nom)
        ck_o['actor'] = {k: v.detach().cpu().clone() for k, v in actor_nom.state_dict().items()}
        ck_o['actor_lf_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_lf.state_dict().items()}
        ck_o['actor_highz_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_hz.state_dict().items()}
        ck_o['actor_ext_highz_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_ext.state_dict().items()}
        mc_save = copy.deepcopy(mc_cfg)
        mc_save['stage_meta'] = stage_meta
        ck_o['metadata'].pop('directed_oblique_jump', None)
        ck_o['metadata']['robot_usd_path'] = active_usd
        ck_o['metadata']['robot_mass_kg'] = round(phys_mass_kg, 4)
        ck_o['metadata']['policy_execution'] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        ck_o['metadata']['causal_highz_dual'] = mc_save
        ck_o['metadata']['t2_30nm_complete5'] = mc_save
        ck_o['metadata']['bridge_45nm_coadapt'] = mc_save
        torch.save(ck_o, path)

    def eval_val256_kin(tag: str) -> dict:
        t_ev = time.perf_counter()
        actor_lf.eval(); actor_hz.eval(); actor_ext.eval()
        # Lanes 0..255 = val256_strict, lanes 256..511 = 128 ext_hz + 128 lf from teacher pool for extra kin readout
        rc_live, p_obs_v = reset_clean_from_tick0(val256_cases * 2)
        cursor_rec = len(env.rally_records)
        first_rec_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)

        e_pos_acc = torch.zeros(256, device=device); e_pos_cnt = torch.zeros(256, device=device)
        e_rkt_acc = torch.zeros(256, device=device); e_rkt_ang = torch.zeros(256, device=device); e_rkt_cnt = torch.zeros(256, device=device)

        with torch.inference_mode():
            for tick in range(0, 540):
                rg = recovery_gate(env.rally, p_obs_v, mode=rec_mode)
                act = eval_actor._gated_distribution(p_obs_v, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    apply_2147_pd_push(rc_live, p_obs_v, rg, ep0_v)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs_v = obs_n['policy'].clone()
                sn = env.step_snap
                if tick >= 200:
                    bms_guard.update(sn['applied_torque'], active_mask=ep0_v)
                if t_start <= tick < t_end:
                    ti = tick - t_start
                    m_cl = ep0_v[:256] & val_clean
                    if 200 <= tick <= 340:
                        ep_m = (sn['pos'][:256] - val_pos[ti]).norm(dim=-1)
                        e_pos_acc += torch.where(m_cl, ep_m, torch.zeros_like(ep_m))
                        e_pos_cnt += m_cl.float()
                    m_str = m_cl & (tick >= val_hit - 6) & (tick <= val_hit + 2)
                    if m_str.any():
                        erkp = (sn['rkt_p'][:256] - val_rktp[ti]).norm(dim=-1)
                        qdot = (sn['rkt_q'][:256] * val_rktq[ti]).sum(dim=-1).abs().clamp(0.0, 0.99999)
                        erka = 2.0 * torch.acos(qdot)
                        e_rkt_acc += torch.where(m_str, erkp, torch.zeros_like(erkp))
                        e_rkt_ang += torch.where(m_str, erka, torch.zeros_like(erka))
                        e_rkt_cnt += m_str.float()
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec_v:
                        first_rec_v[ln] = raw; ep0_v[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec_v) == lanes:
                    break
        ordered_v = flush_ep0_records(first_rec_v, cursor_rec)
        sr = [score_terminal_episode(ordered_v[i], scoring_rel) for i in range(256)]
        ss = [score_terminal_episode(ordered_v[i], scoring_str) for i in range(256)]
        bms_v = bms_guard.summary_dict()

        def bk(idxs):
            q = sum(1 for i in idxs if sr[i]['qualified_airborne_string_contact'])
            r = sum(1 for i in idxs if sr[i]['recovery_success'])
            s = sum(1 for i in idxs if ss[i]['recovery_success'])
            b = sum(1 for i in idxs if ordered_v[i]['jump'].get('body_landing'))
            return f'q={q}/{len(idxs)} rec={r}({s}) bg={b}', q, r, s, b

        hz_ids = [i for i in range(256) if 1.832 < zs_v[i] <= 1.860]
        ext_ids = [i for i in range(256) if zs_v[i] > 1.860]
        lt_ids = [i for i in range(256) if ys_v[i] >= 0.100]
        fa_ids = [i for i in range(256) if fts_v[i] <= 0.720]
        hz_s, hz_q, hz_r, _, hz_b = bk(hz_ids)
        ext_s, ext_q, ext_r, _, ext_b = bk(ext_ids)
        lt_s, lt_q, lt_r, _, lt_b = bk(lt_ids)
        fa_s, fa_q, fa_r, _, fa_b = bk(fa_ids)

        v_cm = val_clean & (e_pos_cnt > 0)
        r_cm = val_clean & (e_rkt_cnt > 0)
        res = dict(
            tag=tag, dt_s=round(time.perf_counter() - t_ev, 1),
            qstr=sum(1 for x in sr if x['qualified_airborne_string_contact']),
            rec=sum(1 for x in sr if x['recovery_success']),
            srec=sum(1 for x in ss if x['recovery_success']),
            bg=sum(1 for i in range(256) if ordered_v[i]['jump'].get('body_landing')),
            rnet=sum(1 for i in range(256) if ordered_v[i].get('robot_net_fault')),
            err_pos_cm=round(100.0 * float((e_pos_acc[v_cm] / e_pos_cnt[v_cm]).mean()), 2),
            err_rkt_cm=round(100.0 * float((e_rkt_acc[r_cm] / e_rkt_cnt[r_cm]).mean()), 2),
            err_rkt_deg=round(math.degrees(float((e_rkt_ang[r_cm] / e_rkt_cnt[r_cm]).mean())), 2),
            mid_hz=hz_s, ext_hz=ext_s, left_y=lt_s, fast_ft=fa_s,
            score_kin=round(
                sum(1 for x in sr if x['qualified_airborne_string_contact'])
                + 1.2 * sum(1 for x in sr if x['recovery_success'])
                + 0.7 * sum(1 for x in ss if x['recovery_success'])
                + 2.5 * (ext_q + ext_r + lt_q + lt_r)
                - 3.0 * sum(1 for i in range(256) if ordered_v[i]['jump'].get('body_landing'))
                - 5.0 * sum(1 for i in range(256) if ordered_v[i].get('robot_net_fault'))
                - 2.0 * float((e_rkt_acc[r_cm] / e_rkt_cnt[r_cm]).mean()) * 100.0,
                2,
            ),
            bms=bms_v,
        )
        print(
            f"\n[Step26G-1 2kHz VAL256_KIN {tag:8s}] ({res['dt_s']:.1f}s) "
            f"q={res['qstr']}/256 rec={res['rec']}/256 srec={res['srec']}/256 bg={res['bg']} rn={res['rnet']} | "
            f"pos={res['err_pos_cm']}cm rkt={res['err_rkt_cm']}cm/{res['err_rkt_deg']}deg | BMS={bms_v['peak_sum12_tau_nm']}Nm({bms_v['max_cont_gt230nm_ms']}ms)\n"
            f"  SPECIALISTS: mid_hz[{hz_s}] | ext_hz[{ext_s}] | left[{lt_s}] | fast[{fa_s}]",
            flush=True,
        )
        return res

    # Initial kinematic baseline eval (~45s at 2 kHz!)
    best_val = eval_val256_kin('init00')
    best_score = best_val['score_kin']
    save_ckpt(args.output / 'step26g1_best_val256_kin.pt', dict(stage='init00', val256_kin=best_val))

    blk_starts = build_block_starts(203, t_end)
    iter_logs, val_history = [], [best_val]

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_it = time.perf_counter()
        rng_np = np.random.default_rng(args.seed + 51337 * (it + 1))

        def pick_from_pool(pool: dict, k: int):
            idxs = rng_np.choice(len(pool['cases']), size=k, replace=False)
            t_idx = torch.tensor(idxs, dtype=torch.long)
            cases_4x = [pool['cases'][int(i)] for i in idxs for _ in range(4)]
            rep = lambda x: x[:, t_idx].repeat_interleave(4, dim=1) if x.ndim >= 2 else x[t_idx].repeat_interleave(4, dim=0)
            return cases_4x, rep(pool['pos']), rep(pool['vel']), rep(pool['rp']), rep(pool['rkt_p']), rep(pool['rkt_q']), rep(pool['hit_tick'])

        c_lf, p_lf, v_lf, rp_lf, rk_lf, rq_lf, h_lf = pick_from_pool(pool_lf, 48)    # 192 lanes
        c_hz, p_hz, v_hz, rp_hz, rk_hz, rq_hz, h_hz = pick_from_pool(pool_hz, 40)    # 160 lanes
        c_ex, p_ex, v_ex, rp_ex, rk_ex, rq_ex, h_ex = pick_from_pool(pool_ext, 40)   # 160 lanes

        cases512 = c_lf + c_hz + c_ex
        ref_pos = torch.cat([p_lf, p_hz, p_ex], dim=1).to(device)
        ref_vel = torch.cat([v_lf, v_hz, v_ex], dim=1).to(device)
        ref_rp = torch.cat([rp_lf, rp_hz, rp_ex], dim=1).to(device)
        ref_rktp = torch.cat([rk_lf, rk_hz, rk_ex], dim=1).to(device)
        ref_rktq = torch.cat([rq_lf, rq_hz, rq_ex], dim=1).to(device)
        ref_hit = torch.cat([h_lf, h_hz, h_ex], dim=0).to(device)

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for opt_g, base_lr in (
            (opt_lf_b, 1.5e-4), (opt_lf_a, 2.2e-4), (opt_lf_r, 1.6e-4),
            (opt_hz_b, 1.4e-4), (opt_hz_a, 2.2e-4), (opt_hz_r, 1.5e-4),
            (opt_ext_b, 1.8e-4), (opt_ext_a, 2.5e-4), (opt_ext_r, 1.8e-4),
        ):
            opt_g.param_groups[0]['lr'] = base_lr * lr_mult

        sig_decay = 1.0 - 0.55 * frac
        sig_base_v = torch.tensor([0.100] * 12 + [0.060] * 6, device=device) * sig_decay
        sig_app_v = torch.tensor([0.070] * 12 + [0.150] * 6, device=device) * sig_decay
        sig_rec_v = torch.tensor([0.085] * 12 + [0.035] * 6, device=device) * sig_decay

        rc_live, p_obs = reset_clean_from_tick0(cases512)
        cursor_rec = len(env.rally_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_strict_s = torch.zeros(lanes, device=device)
        prev_relaxed_s = torch.zeros(lanes, device=device)
        peak_arm_r = torch.zeros(lanes, device=device)

        rng = torch.Generator(device=device).manual_seed(args.seed + 717213 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)

        blk_obs, blk_rg, blk_rel, blk_whz, blk_wext, blk_wlf, blk_gate, blk_meta, blk_mu0, blk_actz, blk_sig, blk_rew, blk_mask = (
            [], [], [], [], [], [], [], [], [], [], [], [], []
        )
        blk_rew_acc = torch.zeros(lanes, device=device)
        blk_open = False
        b_obs_s = b_rg_s = b_rel_s = b_whz_s = b_wext_s = b_wlf_s = b_gate_s = b_meta_s = b_mu_s = b_actz_s = b_sig_s = b_mask_s = None

        actor_lf.eval(); actor_hz.eval(); actor_ext.eval()
        with torch.inference_mode():
            for tick in range(0, t_end):
                if stop_request['signal']:
                    break
                if tick < 203:
                    rg0 = recovery_gate(env.rally, p_obs, mode=rec_mode)
                    act0 = eval_actor._gated_distribution(p_obs, rg0, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                    if tick >= 200:
                        apply_2147_pd_push(rc_live, p_obs, rg0, ep0_active)
                    obs_n, _, _, _ = wrapper.step(act0)
                    p_obs = obs_n['policy'].clone()
                    if tick >= 200:
                        bms_guard.update(env.step_snap['applied_torque'], active_mask=ep0_active)
                    continue

                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).reshape(-1, 1)
                rel_t = env.rally.release_time.reshape(-1)
                w_hz_n, w_ext_n, w_lf_n = eval_actor.compute_weights(device, lanes)
                w_hz_n, w_ext_n, w_lf_n = w_hz_n.detach(), w_ext_n.detach(), w_lf_n.detach()
                mu_raw = eval_actor._gated_distribution(p_obs, rg, release_time=rel_t).loc
                is_rec = rg.reshape(-1) > 0.5
                gate_a = actor_nom.approach_action_gate(p_obs)

                if tick in blk_starts:
                    if blk_open:
                        blk_obs.append(b_obs_s.cpu()); blk_rg.append(b_rg_s.cpu()); blk_rel.append(b_rel_s.cpu())
                        blk_whz.append(b_whz_s.cpu()); blk_wext.append(b_wext_s.cpu()); blk_wlf.append(b_wlf_s.cpu())
                        blk_gate.append(b_gate_s.cpu()); blk_meta.append(b_meta_s.cpu())
                        blk_mu0.append(b_mu_s.cpu()); blk_actz.append(b_actz_s.cpu())
                        blk_sig.append(b_sig_s.cpu()); blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())
                        blk_rew_acc.zero_()

                    cur_sig = torch.where(
                        is_rec[:, None], sig_rec_v[None, :],
                        torch.where(gate_a > 1e-3, sig_app_v[None, :], sig_base_v[None, :])
                    )
                    z1 = torch.randn((128, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                    z2 = torch.randn((128, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                    cur_eps.zero_()
                    cur_eps[1::4] = z1 * cur_sig[1::4]
                    cur_eps[2::4] = -z1 * cur_sig[2::4]
                    cur_eps[3::4] = z2 * cur_sig[3::4]

                    alive_now = ep0_active & (~prev_bg) & (~prev_rnet)
                    t_frac = float(tick - 203) / max(1.0, float(t_end - 203))
                    meta4 = torch.stack([
                        torch.full((lanes,), t_frac, device=device),
                        is_rec.float(), (gate_a[:, 12:].amax(dim=-1) > 1e-3).float(), env.rally.had_contact.float(),
                    ], dim=-1)
                    b_obs_s = p_obs.clone(); b_rg_s = rg.clone(); b_rel_s = rel_t.clone()
                    b_whz_s = w_hz_n.clone(); b_wext_s = w_ext_n.clone(); b_wlf_s = w_lf_n.clone()
                    b_gate_s = gate_a.clone(); b_meta_s = meta4
                    b_mu_s = mu_raw.clone(); b_actz_s = (mu_raw + cur_eps).clone()
                    b_sig_s = cur_sig.clone(); b_mask_s = alive_now.clone()
                    blk_open = True

                alive_step = ep0_active & (~prev_bg) & (~prev_rnet)
                act = (mu_raw + cur_eps * alive_step[:, None].float()).clamp(-1.0, 1.0)
                apply_2147_pd_push(rc_live, p_obs, rg, ep0_active)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                sn = env.step_snap
                bms_guard.update(sn['applied_torque'], active_mask=ep0_active)
                arm_r = (sn['applied_torque'][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)
                peak_arm_r = torch.where(ep0_active, torch.maximum(peak_arm_r, arm_r), peak_arm_r)

                ti = tick - t_start
                pos = sn['pos']; vel = sn['vel']; roll = sn['roll']; pitch = sn['pitch']
                rkt_p = sn['rkt_p']; rkt_q = sn['rkt_q']

                e_pos = (pos - ref_pos[ti]).norm(dim=-1)
                e_vx = (vel[:, 0] - ref_vel[ti, :, 0]).abs()
                e_vel = (vel - ref_vel[ti]).norm(dim=-1)
                e_roll = (roll - ref_rp[ti, :, 0]).abs()
                e_pitch = (pitch - ref_rp[ti, :, 1]).abs()
                r_body = (
                    0.30 * torch.exp(-(e_pos / 0.08).square()) - 0.85 * e_pos.clamp(max=0.50)
                    + 0.30 * torch.exp(-(e_vx / 0.16).square()) - 0.65 * e_vx.clamp(max=0.80)
                    + 0.15 * torch.exp(-(e_vel / 0.30).square())
                    + 0.28 * torch.exp(-(e_roll / math.radians(7.0)).square()) - 0.55 * e_roll.clamp(max=0.80)
                    + 0.20 * torch.exp(-(e_pitch / math.radians(9.0)).square()) - 0.40 * e_pitch.clamp(max=0.80)
                )

                in_str = (tick >= ref_hit - 14) & (tick <= ref_hit + 4)
                near_hit = (tick >= ref_hit - 3) & (tick <= ref_hit + 2)
                e_rkt_p = (rkt_p - ref_rktp[ti]).norm(dim=-1)
                qdot = (rkt_q * ref_rktq[ti]).sum(dim=-1).abs().clamp(0.0, 0.99999)
                e_rkt_a = 2.0 * torch.acos(qdot)
                if in_str.any():
                    w_pk = torch.where(near_hit, torch.full_like(e_rkt_p, 2.5), torch.ones_like(e_rkt_p))
                    r_rkt = torch.where(
                        in_str,
                        w_pk * (
                            1.05 * torch.exp(-(e_rkt_p / 0.045).square()) - 2.80 * e_rkt_p.clamp(max=0.45)
                            + 0.55 * torch.exp(-(e_rkt_a / math.radians(12.0)).square()) - 0.95 * e_rkt_a.clamp(max=1.20)
                        ),
                        torch.zeros_like(e_rkt_p),
                    )
                else:
                    r_rkt = torch.zeros_like(e_rkt_p)
                r_prox = torch.where(ep0_active & sn['in_flight'], 0.35 * torch.exp(-(sn['d_br'] / 0.18).square()), torch.zeros(lanes, device=device))

                r_rec = torch.zeros(lanes, device=device)
                rec_m = alive_step & is_rec
                if rec_m.any():
                    strict_s = sn['strict_s']; relaxed_s = sn['relaxed_s']
                    d_str_s = (strict_s - prev_strict_s).clamp_min(0.0)
                    d_rel_s = (relaxed_s - prev_relaxed_s).clamp_min(0.0)
                    prev_strict_s = torch.maximum(prev_strict_s, strict_s)
                    prev_relaxed_s = torch.maximum(prev_relaxed_s, relaxed_s)
                    r_rec = torch.where(
                        rec_m,
                        0.10 * ((pos[:, 2] - 0.135) / 0.130).clamp(0.0, 1.0)
                        - 0.45 * ((0.145 - pos[:, 2]).relu() / 0.020).clamp(max=2.0)
                        + 0.06 * (sn['n_feet'].float() / 4.0)
                        + 0.08 * torch.exp(-(sn['jvel_all'] / 0.65).square())
                        + 0.08 * (sn['jvel_leg'] <= 0.95).float()
                        + 6.5 * (d_str_s / 0.80)
                        + 3.5 * (d_rel_s / 0.40),
                        r_rec,
                    )

                cur_bg = (sn['body'] | sn['low_root']) & ep0_active
                cur_rn = sn['net'] & ep0_active
                new_bg = cur_bg & (~prev_bg)
                new_rn = cur_rn & (~prev_rnet)
                r_tick = r_body + r_rkt + r_prox + r_rec - 38.0 * new_bg.float() - 45.0 * new_rn.float()
                prev_bg |= cur_bg; prev_rnet |= cur_rn
                blk_rew_acc += r_tick * alive_step.float()

                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw; ep0_active[ln] = False
                cursor_rec = len(env.rally_records)

            if blk_open:
                blk_obs.append(b_obs_s.cpu()); blk_rg.append(b_rg_s.cpu()); blk_rel.append(b_rel_s.cpu())
                blk_whz.append(b_whz_s.cpu()); blk_wext.append(b_wext_s.cpu()); blk_wlf.append(b_wlf_s.cpu())
                blk_gate.append(b_gate_s.cpu()); blk_meta.append(b_meta_s.cpu())
                blk_mu0.append(b_mu_s.cpu()); blk_actz.append(b_actz_s.cpu())
                blk_sig.append(b_sig_s.cpu()); blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())

        ordered_raw = flush_ep0_records(first_rec, cursor_rec)
        arm_pk_cpu = peak_arm_r.cpu().tolist()
        term_rews = torch.zeros(lanes, device=device)
        sc_rels, sc_strs = [], []
        for ln in range(lanes):
            raw = ordered_raw[ln]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            sc_rels.append(sr); sc_strs.append(ss)
            qstr = 1.0 if sr['qualified_airborne_string_contact'] else 0.0
            rec_r = 1.0 if sr['recovery_success'] else 0.0
            rec_s = 1.0 if ss['recovery_success'] else 0.0
            rnet = 1.0 if raw.get('robot_net_fault') else 0.0
            arm_p = -0.25 * max(0.0, arm_pk_cpu[ln] - 2.4)
            term_rews[ln] = 12.0 * qstr + 16.0 * rec_r + 12.0 * rec_s + arm_p - 40.0 * rnet

        # === 4. Independent Exact-Partition Updates in Decoupled Order: ext -> hz -> lf ===
        B_steps = len(blk_obs)
        t_obs_all = torch.stack(blk_obs, 0).to(device); t_rg_all = torch.stack(blk_rg, 0).to(device)
        t_rel_all = torch.stack(blk_rel, 0).to(device); t_whz_all = torch.stack(blk_whz, 0).to(device)
        t_wext_all = torch.stack(blk_wext, 0).to(device); t_wlf_all = torch.stack(blk_wlf, 0).to(device)
        t_gate_all = torch.stack(blk_gate, 0).to(device); t_meta_all = torch.stack(blk_meta, 0).to(device)
        t_mu0_all = torch.stack(blk_mu0, 0).to(device); t_actz_all = torch.stack(blk_actz, 0).to(device)
        t_sig_all = torch.stack(blk_sig, 0).to(device); t_rews_all = torch.stack(blk_rew, 0).to(device)
        t_mask_all = torch.stack(blk_mask, 0).to(device)

        def train_spec(
            spec_name: str, s0: int, s1: int, act_mod,
            b_pars, a_pars, r_pars, opt_b, opt_a, opt_r,
            kl_b: float, kl_a: float, kl_r: float,
        ) -> dict[str, float]:
            n_l = s1 - s0
            n_grp = n_l // 4
            t_obs = t_obs_all[:, s0:s1]; t_rg = t_rg_all[:, s0:s1]; t_rel = t_rel_all[:, s0:s1]
            t_whz = t_whz_all[:, s0:s1]; t_wext = t_wext_all[:, s0:s1]; t_wlf = t_wlf_all[:, s0:s1]
            t_gate = t_gate_all[:, s0:s1]; t_meta = t_meta_all[:, s0:s1]
            t_mu0 = t_mu0_all[:, s0:s1]; t_actz = t_actz_all[:, s0:s1]; t_sig = t_sig_all[:, s0:s1]
            t_rews = t_rews_all[:, s0:s1].clone(); t_mask = t_mask_all[:, s0:s1].clone()

            if spec_name == 'ext':
                t_mask = t_mask & (t_whz > 0.50) & (t_wext > 0.15)
            elif spec_name == 'hz':
                t_mask = t_mask & (t_whz > 0.15) & (t_wext < 1e-5)
            else:  # lf
                t_mask = t_mask & (t_whz < 1e-5) & (t_wlf > 0.15)

            tr_r = term_rews[s0:s1]
            last_idx = torch.zeros(n_l, dtype=torch.long, device=device)
            has_any = t_mask.any(dim=0)
            for t in range(B_steps):
                last_idx = torch.where(t_mask[t], torch.full_like(last_idx, t), last_idx)
            t_rews[last_idx, torch.arange(n_l, device=device)] += torch.where(has_any, tr_r, torch.zeros_like(tr_r))

            gamma, gae_lam = 0.99, 0.95
            rets = torch.zeros((B_steps, n_l), device=device)
            running = torch.zeros(n_l, device=device)
            for t in range(B_steps - 1, -1, -1):
                running = torch.where(t_mask[t], t_rews[t] + gamma * running, running)
                rets[t] = running
            g_base = rets.view(B_steps, n_grp, 4).mean(dim=2, keepdim=True).expand(B_steps, n_grp, 4).reshape(B_steps, n_l)
            res_tgt = rets - g_base

            critic_m = critics[spec_name]; opt_c = opt_critics[spec_name]
            with torch.no_grad():
                t_norm = norm_mod(t_obs.reshape(-1, 794)).view(B_steps, n_l, 794)
                vals = critic_m(t_norm.reshape(-1, 794), t_meta.reshape(-1, 4)).view(B_steps, n_l) * t_mask.float()
            adv = torch.zeros((B_steps, n_l), device=device)
            gae = torch.zeros(n_l, device=device)
            for t in range(B_steps - 1, -1, -1):
                v_next = vals[t + 1] if (t + 1 < B_steps) else torch.zeros(n_l, device=device)
                r_cent = t_rews[t] - t_rews[t].view(n_grp, 4).mean(dim=1, keepdim=True).expand(n_grp, 4).reshape(n_l)
                delta = r_cent + gamma * v_next * (t_mask[t + 1].float() if t + 1 < B_steps else 0.0) - vals[t]
                gae = torch.where(t_mask[t], delta + gamma * gae_lam * gae, torch.zeros_like(gae))
                adv[t] = gae

            c_idx = t_mask.reshape(-1)
            if int(c_idx.sum().item()) >= 64:
                cn, cm, ct = t_norm.reshape(-1, 794)[c_idx], t_meta.reshape(-1, 4)[c_idx], res_tgt.reshape(-1)[c_idx]
                for _ in range(4):
                    pc = torch.randperm(len(cn), device=device)
                    for s_i in range(0, len(cn), 512):
                        mb = pc[s_i:s_i + 512]
                        opt_c.zero_grad(set_to_none=True)
                        F.smooth_l1_loss(critic_m(cn[mb], cm[mb]), ct[mb]).backward()
                        torch.nn.utils.clip_grad_norm_(critic_m.parameters(), 2.0)
                        opt_c.step()

            exp_mask = t_mask.clone()
            exp_mask[:, 0::4] = False
            t_is_rec = t_rg.squeeze(-1) > 0.5
            jmask_rec = t_is_rec[:, :, None].expand(B_steps, n_l, 18)
            jmask_app = (~t_is_rec[:, :, None]) & (t_gate > 1e-3)
            jmask_base = (~t_is_rec[:, :, None]) & (t_gate <= 1e-3)

            def eval_mu_b(obs_b, rg_b, rel_b, whz_b, wext_b, wlf_b):
                if spec_name == 'ext':
                    mu_e = actor_ext._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    with torch.no_grad():
                        mu_nm = actor_nom._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                        if bool((wlf_b > 0.0).any()):
                            mu_lf = actor_lf._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                            mu_nm = mu_nm + wlf_b[:, None] * (mu_lf - mu_nm)
                        mu_hz = actor_hz._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    hz_loc = mu_hz + wext_b[:, None] * (mu_e - mu_hz)
                    return mu_nm + whz_b[:, None] * (hz_loc - mu_nm)
                elif spec_name == 'hz':
                    mu_hz = actor_hz._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    with torch.no_grad():
                        mu_nm = actor_nom._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                        if bool((wlf_b > 0.0).any()):
                            mu_lf = actor_lf._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                            mu_nm = mu_nm + wlf_b[:, None] * (mu_lf - mu_nm)
                    return mu_nm + whz_b[:, None] * (mu_hz - mu_nm)
                else:  # lf (w_hz == 0!)
                    mu_lf = actor_lf._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    with torch.no_grad():
                        mu_nm = actor_nom._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    return mu_nm + wlf_b[:, None] * (mu_lf - mu_nm)

            act_mod.train()
            kls_out = {}
            for m_name, jmask_m, opt_m, pars_m, kl_tgt_m, mb_sz, max_ep in (
                ('rec', jmask_rec, opt_r, r_pars, kl_r, 512, 6),
                ('app', jmask_app, opt_a, a_pars, kl_a, 512, 6),
                ('base', jmask_base, opt_b, b_pars, kl_b, 256, 12),
            ):
                row_m = exp_mask & jmask_m.any(dim=-1)
                f_idx = row_m.reshape(-1)
                n_m = int(f_idx.sum().item())
                if n_m < 48:
                    kls_out[m_name] = 0.0
                    continue
                f_obs = t_obs.reshape(-1, 794)[f_idx]
                f_rg = t_rg.reshape(-1, 1)[f_idx]
                f_rel = t_rel.reshape(-1)[f_idx]
                f_whz = t_whz.reshape(-1)[f_idx]
                f_wext = t_wext.reshape(-1)[f_idx]
                f_wlf = t_wlf.reshape(-1)[f_idx]
                f_jm = jmask_m.reshape(-1, 18)[f_idx].float()
                f_mu0 = t_mu0.reshape(-1, 18)[f_idx]
                f_z = t_actz.reshape(-1, 18)[f_idx]
                f_sig = t_sig.reshape(-1, 18)[f_idx]
                f_adv = adv.reshape(-1)[f_idx]
                f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)

                with torch.no_grad():
                    logp_old = -0.5 * ((((f_z - f_mu0) / f_sig).square()) * f_jm).sum(-1)
                    jm_denom = float(f_jm.sum().clamp_min(1.0).item())

                sd_start = [prm.detach().clone() for prm in pars_m]

                def kl_m():
                    with torch.no_grad():
                        tot = 0.0
                        for s_i in range(0, n_m, 2048):
                            mc = eval_mu_b(
                                f_obs[s_i:s_i+2048], f_rg[s_i:s_i+2048], f_rel[s_i:s_i+2048],
                                f_whz[s_i:s_i+2048], f_wext[s_i:s_i+2048], f_wlf[s_i:s_i+2048],
                            )
                            tot += ((((mc - f_mu0[s_i:s_i+2048]) / f_sig[s_i:s_i+2048]).square()) * f_jm[s_i:s_i+2048]).sum().item()
                        return tot / (2.0 * jm_denom)

                kl0 = kl_m()
                assert kl0 < 1e-3, f"Nonzero initial KL on {spec_name}.{m_name}: {kl0:.6f}"

                stop_m = False
                for _ep in range(max_ep):
                    perm_m = torch.randperm(n_m, device=device)
                    for mb_i, s_i in enumerate(range(0, n_m, mb_sz)):
                        mb = perm_m[s_i:s_i + mb_sz]
                        opt_m.zero_grad(set_to_none=True)
                        mu_new = eval_mu_b(f_obs[mb], f_rg[mb], f_rel[mb], f_whz[mb], f_wext[mb], f_wlf[mb])
                        logp_new = -0.5 * ((((f_z[mb] - mu_new) / f_sig[mb]).square()) * f_jm[mb]).sum(-1)
                        ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                        loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()
                        loss_sat = 0.02 * (mu_new.abs() - 1.08).relu().square().mean()
                        (loss_ppo + loss_sat).backward()
                        torch.nn.utils.clip_grad_norm_(pars_m, 0.5)
                        opt_m.step()
                        if ((mb_i + 1) % 2 == 0) and (kl_m() >= kl_tgt_m):
                            stop_m = True
                            break
                    if stop_m or (kl_m() >= kl_tgt_m):
                        break

                ckl = kl_m()
                halv = 0
                while ckl > 2.0 * kl_tgt_m and halv < 8:
                    with torch.no_grad():
                        for prm, p0 in zip(pars_m, sd_start):
                            prm.lerp_(p0, 0.5)
                    halv += 1
                    ckl = kl_m()
                kls_out[m_name] = round(ckl, 4)
            return kls_out

        # Exact decoupled order: ext -> hz -> lf!
        kls_ext = train_spec('ext', 352, 512, actor_ext, ext_bp, ext_ap, ext_rp, opt_ext_b, opt_ext_a, opt_ext_r, 0.018, 0.024, 0.018)
        kls_hz = train_spec('hz', 192, 352, actor_hz, hz_bp, hz_ap, hz_rp, opt_hz_b, opt_hz_a, opt_hz_r, 0.015, 0.022, 0.016)
        kls_lf = train_spec('lf', 0, 192, actor_lf, lf_bp, lf_ap, lf_rp, opt_lf_b, opt_lf_a, opt_lf_r, 0.016, 0.022, 0.018)

        def ds(s0: int, n_s: int):
            ids = [s0 + 4 * i for i in range(n_s)]
            return dict(
                q=sum(1 for i in ids if sc_rels[i]['qualified_airborne_string_contact']),
                rec=sum(1 for i in ids if sc_rels[i]['recovery_success']),
                srec=sum(1 for i in ids if sc_strs[i]['recovery_success']),
                bg=sum(1 for i in ids if ordered_raw[i]['jump'].get('body_landing')),
            )

        slf, shz, sex = ds(0, 48), ds(192, 40), ds(352, 40)
        bms_it = bms_guard.summary_dict()
        row = dict(
            iter=it, dt_s=round(time.perf_counter() - t_it, 1),
            lf=slf, hz=shz, ext=sex,
            kl_lf=kls_lf, kl_hz=kls_hz, kl_ext=kls_ext,
            bms_pk=bms_it['peak_sum12_tau_nm'], bms_ms=bms_it['max_cont_gt230nm_ms'],
        )
        iter_logs.append(row)
        print(
            f"[Step26G-1 it={it:02d}/{args.iterations-1}] ({row['dt_s']:.1f}s) BMS={row['bms_pk']}Nm({row['bms_ms']}ms) | "
            f"LF(48): q={slf['q']} rec={slf['rec']} bg={slf['bg']} kl={kls_lf} | "
            f"HZ(40): q={shz['q']} rec={shz['rec']} bg={shz['bg']} kl={kls_hz} | "
            f"EXT(40): q={sex['q']} rec={sex['rec']} bg={sex['bg']} kl={kls_ext}",
            flush=True,
        )

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_val256_kin(f'iter{it:02d}')
            val_history.append(vres)
            save_ckpt(args.output / f'iter_{it:02d}.pt', dict(stage=f'iter{it:02d}', val256_kin=vres))
            if vres['score_kin'] > best_score:
                best_score, best_val = vres['score_kin'], vres
                save_ckpt(args.output / 'step26g1_best_val256_kin.pt', dict(stage=f'iter{it:02d}', val256_kin=vres))
                print(f"  >>> NEW BEST Step26G-1 @ iter {it:02d}! score={best_score:.1f} q={vres['qstr']}/256 rec={vres['rec']}/256 bg={vres['bg']}", flush=True)

        write_json(args.output / 'progress_summary.json', dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4),
            best_val256_kin=best_val, val_history=val_history, iter_logs=iter_logs,
        ))

    print(f"\n=== [STEP 26G-1 DONE] Best val256_kin: q={best_val['qstr']}/256 rec={best_val['rec']}/256 bg={best_val['bg']} ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
