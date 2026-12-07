#!/usr/bin/env python3
"""Step 26A-1: SuperMimic Kinematic Whole-Body Transfer (`20.71 kg T5 -> 21.4696 kg Calibrated Model`)
at 2 kHz (`dt = 500 us`, 2-3 mm body/racket parity with 16 kHz) with Phase-Coherent Block Exploration!

Why this solves the 20.71 kg -> 21.470 kg transfer cleanly and rapidly:
  1. Verified (`task-6338`): 2 kHz matches 16 kHz to 2-3 mm on Go2 body & PiPER racket kinematics,
     while ONLY thin-string shuttlecock impact restitution diverges at 2 kHz (`lob` artifact).
  2. Therefore Step 26A-1 trains `21.4696 kg` (`actor.base + actor.approach + actor.recovery` ALL unlocked)
     strictly against DENSE winning `OLD 20.71 kg` (`T5`) teacher kinematics `X*(t)`:
       - Body CoM position/velocity/roll/pitch (`tick 195..445`) -> pulls `vx: -0.35 -> +0.13 m/s`, `R: -19 -> -5 deg`!
       - Racket 6-DoF world pose (`rkt_pos*`, `rkt_quat*` in `[hit_t*-14, hit_t*+4]`) -> solves the
         (-67.0 mm X, +58.7 mm Z) PiPER base mount shift in task space WITHOUT relying on 2 kHz ball bounce!
       - Post-hit landing catch & native standing recovery (`rec_rel`, `rec_str`, `-bg`, `-rnet`)!
  3. Uses phase-coherent exploration blocks (`120 ms` takeoff, `60 ms` strike, `100 ms` recovery -> 27 blocks total)
     instead of 50 ms white noise, plus exact unclamped `mu_raw` PPO ratio (`kl_init < 1e-4`, `h = 0`)!
  4. Output checkpoint is 100% compatible with exact 16 kHz `step10d_eval_official_fixed128_t2.py` & `step18b`!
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


def build_block_starts(t_start: int = 185, t_end: int = 445) -> set[int]:
    """Phase-coherent exploration block boundaries: 120ms takeoff, 60ms strike, 100ms recovery."""
    starts = set()
    t = t_start
    while t < t_end:
        starts.add(t)
        if t < 257:
            t += 12
        elif t < 293:
            t += 6
        else:
            t += 10
    return starts


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher-ref', type=Path, default=HERE / 'step26a_teacher_ref_2071kg.pt')
    p.add_argument('--base-ckpt', type=Path, default=HERE / 'archive_legacy_2071kg_best/t5_best_fixed128_102rel_93str.pt')
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--robot-usd', type=str, default='measured_calibrated')
    p.add_argument('--output', type=Path, default=HERE / 'step26a_2147kg_supermimic_2khz_run1')
    p.add_argument('--iterations', type=int, default=30)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--kl-target', type=float, default=0.018)
    p.add_argument('--kl-hard', type=float, default=0.036)
    p.add_argument('--lr-base', type=float, default=5.5e-5)
    p.add_argument('--lr-app', type=float, default=1.2e-4)
    p.add_argument('--lr-rec', type=float, default=1.2e-4)
    p.add_argument('--rkt-mult', type=float, default=1.0)
    p.add_argument('--sig-mult', type=float, default=1.0)
    p.add_argument('--calf-nm', type=float, default=35.0)
    p.add_argument('--push-kp', type=float, default=29.2)
    p.add_argument('--adaptive-hard', action='store_true')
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

    # === 1. Load Winning OLD 20.71 kg Teacher Reference Bank ===
    ref_db = torch.load(args.teacher_ref, map_location='cpu', weights_only=False)
    t_start = int(ref_db['t_start'])
    t_end = int(ref_db['t_end'])
    tr_raw = ref_db['train']
    clean_ids = torch.where(tr_raw['clean_mask'])[0].tolist()
    assert len(clean_ids) >= 200, f'Too few clean teacher trajectories: {len(clean_ids)}'
    # Keep clean teacher pool compact in CPU RAM
    tr_cases = [tr_raw['cases'][i] for i in clean_ids]
    tr_pos = tr_raw['pos'][:, clean_ids].float()       # (T, M, 3)
    tr_vel = tr_raw['vel'][:, clean_ids].float()       # (T, M, 3)
    tr_rp = tr_raw['rp'][:, clean_ids].float()         # (T, M, 2)
    tr_rktp = tr_raw['rkt_p'][:, clean_ids].float()    # (T, M, 3)
    tr_rktq = tr_raw['rkt_q'][:, clean_ids].float()    # (T, M, 4)
    tr_hit = tr_raw['hit_tick'][clean_ids].long()      # (M,)
    M_pool = len(tr_cases)

    val_ref = ref_db['val256_kin']
    val_cases = val_ref['cases']
    val_pos = val_ref['pos'].float().to(device)
    val_vel = val_ref['vel'].float().to(device)
    val_rp = val_ref['rp'].float().to(device)
    val_rktp = val_ref['rkt_p'].float().to(device)
    val_rktq = val_ref['rkt_q'].float().to(device)
    val_hit = val_ref['hit_tick'].long().to(device)
    val_clean = val_ref['clean_mask'].to(device)

    # === 2. Build 2 kHz Calibrated 21.4696 kg Uninterrupted SuperMimicEnvV1 ===
    ck_base = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    source_path = Path(ck_base['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop('approach_ball_scoring', None)
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4  # 2 kHz (2-3 mm kinematic parity with 16 kHz)
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    class CalibratedMimicEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            d = self.robot.data
            g_b = d.projected_gravity_b
            roll = torch.atan2(g_b[:, 1], -g_b[:, 2])
            pitch = torch.asin(g_b[:, 0].clamp(-1.0, 1.0))
            pos = d.root_pos_w - self.scene.env_origins
            vel = d.root_link_lin_vel_w
            ang_v = d.root_ang_vel_w.norm(dim=-1)
            rkt_p = d.body_link_pos_w[:, self.racket_body_id] - self.scene.env_origins
            rkt_q = d.body_link_quat_w[:, self.racket_body_id]
            jvel_leg = d.joint_vel[:, self.joint_ids[:12]].abs().amax(dim=-1)
            jvel_all = d.joint_vel[:, self.joint_ids].abs().amax(dim=-1)
            n_feet = self.observed_foot_contact.sum(dim=-1)
            r = self.contact_recovery
            low_root = (terminated & (~timed_out) & (~self.terminated_success)
                        & (~self.body_ground_seen) & (~self.rally.robot_net_fault) & (pos[:, 2] < 0.12))
            self.step_snap = dict(
                pos=pos.detach().clone(),
                vel=vel.detach().clone(),
                roll=roll.detach().clone(),
                pitch=pitch.detach().clone(),
                ang_v=ang_v.detach().clone(),
                rkt_p=rkt_p.detach().clone(),
                rkt_q=rkt_q.detach().clone(),
                jvel_leg=jvel_leg.detach().clone(),
                jvel_all=jvel_all.detach().clone(),
                n_feet=n_feet.detach().clone(),
                strict_s=r.longest_stable.detach().clone(),
                relaxed_s=r.relaxed_longest.detach().clone(),
                body=self.body_ground_seen.detach().clone(),
                net=self.rally.robot_net_fault.detach().clone(),
                low_root=low_root.detach().clone(),
                applied_torque=d.applied_torque.detach().clone(),
            )
            return terminated, timed_out

    env = CalibratedMimicEnv(
        cfg, cases=val_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[Step26A-1 SuperMimic 21.47kg] usd={active_usd} | mass={phys_mass_kg:.4f} kg | teacher_pool={M_pool} | t=[{t_start},{t_end})", flush=True)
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
        schema='calibrated-2147kg-supermimic-transfer-step26a-v1',
        robot_usd_path=active_usd,
        robot_mass_kg=round(phys_mass_kg, 4),
        hw_unlocked=True,
        phase_scheduled_calf_effort=True,
        causal_height_adaptive=True,
        dz_thr=0.020,
        dz_span=0.095,
        hip_thigh_nm=23.5,
        base_calf_nm=23.5,
        calf_nm=float(args.calf_nm),
        hip_thigh_vel=30.0,
        calf_vel=30.0,
        push_kp=float(args.push_kp),
        push_kd=0.44,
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

    # === 3. Load Unified Clean Actor (`actor.base + actor.approach + actor.recovery` ALL Trainable) ===
    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(ck_base['actor'], strict=True)
    actor.configure_approach_gate(0.25)
    for prm in actor.parameters():
        prm.requires_grad_(False)
    base_pars = list(actor.actor.base.parameters())
    app_pars = list(actor.actor.approach.parameters())
    rec_pars = list(actor.actor.recovery.parameters())
    for prm in base_pars + app_pars + rec_pars:
        prm.requires_grad_(True)
    train_pars = base_pars + app_pars + rec_pars
    rec_mode = resolve_contract(ck_base)[0]['recovery_gate']

    opt_actor = torch.optim.Adam([
        {'params': base_pars, 'lr': args.lr_base},
        {'params': app_pars, 'lr': args.lr_app},
        {'params': rec_pars, 'lr': args.lr_rec},
    ], eps=1e-5)
    critic = MimicTemporalCritic().to(device)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=1.2e-3, weight_decay=1e-4)

    def reset_clean_from_tick0(cases256: list[dict]):
        with torch.inference_mode():
            env.cases = list(cases256)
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

    def save_unified_ckpt(path: Path, stage_meta: dict):
        ck_o = copy.deepcopy(ck_base)
        ck_o['actor'] = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        for k_rm in ('actor_highz_specialist', 'actor_ext_highz_specialist', 'actor_lf_specialist'):
            ck_o.pop(k_rm, None)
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
        """Evaluate kinematic mimic parity + recovery on val256_strict (2 kHz; immune to 2 kHz shuttle bounce!)."""
        t_ev = time.perf_counter()
        actor.eval()
        rc_live, p_obs_v = reset_clean_from_tick0(val_cases)
        cursor_rec = len(env.rally_records)
        first_rec_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)

        e_pos_acc = torch.zeros(lanes, device=device); e_pos_cnt = torch.zeros(lanes, device=device)
        e_vx_acc = torch.zeros(lanes, device=device); e_vx_cnt = torch.zeros(lanes, device=device)
        e_r_acc = torch.zeros(lanes, device=device); e_p_acc = torch.zeros(lanes, device=device)
        e_rkt_acc = torch.zeros(lanes, device=device); e_rkt_ang_acc = torch.zeros(lanes, device=device)
        e_rkt_cnt = torch.zeros(lanes, device=device)
        vx_lo_acc = torch.zeros(lanes, device=device); vx_lo_cnt = torch.zeros(lanes, device=device)

        with torch.inference_mode():
            for tick in range(0, 560):
                rg = recovery_gate(env.rally, p_obs_v, mode=rec_mode)
                act = actor._gated_distribution(p_obs_v, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    apply_2147_pd_push(rc_live, p_obs_v, rg, ep0_v)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs_v = obs_n['policy'].clone()
                sn = env.step_snap
                if tick >= 200:
                    bms_guard.update(sn['applied_torque'], active_mask=ep0_v)
                if t_start <= tick < t_end:
                    ti = tick - t_start
                    m_cl = ep0_v & val_clean
                    if 200 <= tick <= 340:
                        ep_m = (sn['pos'] - val_pos[ti]).norm(dim=-1)
                        evx = (sn['vel'][:, 0] - val_vel[ti, :, 0]).abs()
                        er = (sn['roll'] - val_rp[ti, :, 0]).abs()
                        ep = (sn['pitch'] - val_rp[ti, :, 1]).abs()
                        e_pos_acc += torch.where(m_cl, ep_m, torch.zeros_like(ep_m))
                        e_vx_acc += torch.where(m_cl, evx, torch.zeros_like(evx))
                        e_r_acc += torch.where(m_cl, er, torch.zeros_like(er))
                        e_p_acc += torch.where(m_cl, ep, torch.zeros_like(ep))
                        e_pos_cnt += m_cl.float()
                    if 250 <= tick <= 275:
                        vx_lo_acc += torch.where(ep0_v, sn['vel'][:, 0], torch.zeros_like(sn['vel'][:, 0]))
                        vx_lo_cnt += ep0_v.float()
                    # Strike window around teacher hit_tick
                    m_str = m_cl & (tick >= val_hit - 6) & (tick <= val_hit + 2)
                    if m_str.any():
                        erkp = (sn['rkt_p'] - val_rktp[ti]).norm(dim=-1)
                        qdot = (sn['rkt_q'] * val_rktq[ti]).sum(dim=-1).abs().clamp(0.0, 0.99999)
                        erka = 2.0 * torch.acos(qdot)
                        e_rkt_acc += torch.where(m_str, erkp, torch.zeros_like(erkp))
                        e_rkt_ang_acc += torch.where(m_str, erka, torch.zeros_like(erka))
                        e_rkt_cnt += m_str.float()
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec_v:
                        first_rec_v[ln] = raw; ep0_v[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec_v) == lanes:
                    break
        ordered_v = flush_ep0_records(first_rec_v, cursor_rec)
        sr = [score_terminal_episode(ordered_v[i], scoring_rel) for i in range(lanes)]
        ss = [score_terminal_episode(ordered_v[i], scoring_str) for i in range(lanes)]
        bms_v = bms_guard.summary_dict()
        v_cm = val_clean & (e_pos_cnt > 0)
        r_cm = val_clean & (e_rkt_cnt > 0)
        res = dict(
            tag=tag, dt_s=round(time.perf_counter() - t_ev, 1),
            qstr=sum(1 for x in sr if x['qualified_airborne_string_contact']),
            rec=sum(1 for x in sr if x['recovery_success']),
            srec=sum(1 for x in ss if x['recovery_success']),
            bg=sum(1 for i in range(lanes) if ordered_v[i]['jump'].get('body_landing')),
            rnet=sum(1 for i in range(lanes) if ordered_v[i].get('robot_net_fault')),
            err_pos_cm=round(100.0 * float((e_pos_acc[v_cm] / e_pos_cnt[v_cm]).mean()), 2),
            err_vx=round(float((e_vx_acc[v_cm] / e_pos_cnt[v_cm]).mean()), 3),
            err_roll_deg=round(math.degrees(float((e_r_acc[v_cm] / e_pos_cnt[v_cm]).mean())), 2),
            err_pitch_deg=round(math.degrees(float((e_p_acc[v_cm] / e_pos_cnt[v_cm]).mean())), 2),
            err_rkt_cm=round(100.0 * float((e_rkt_acc[r_cm] / e_rkt_cnt[r_cm]).mean()), 2),
            err_rkt_deg=round(math.degrees(float((e_rkt_ang_acc[r_cm] / e_rkt_cnt[r_cm]).mean())), 2),
            liftoff_vx=round(float((vx_lo_acc / vx_lo_cnt.clamp_min(1.0)).mean()), 3),
            bms=bms_v,
        )
        print(
            f"\n[Step26A VAL256_KIN {tag:8s}] ({res['dt_s']:.1f}s) "
            f"qstr={res['qstr']:3d}/256 rec={res['rec']:3d}/256 srec={res['srec']:3d}/256 bg={res['bg']:3d} rnet={res['rnet']}\n"
            f"  MIMIC ERR: pos={res['err_pos_cm']:5.2f}cm vx={res['err_vx']:.3f}m/s (lo_vx={res['liftoff_vx']:+.2f}) "
            f"R={res['err_roll_deg']:.1f}deg P={res['err_pitch_deg']:.1f}deg | "
            f"STRIKE RKT: pos={res['err_rkt_cm']:5.2f}cm ang={res['err_rkt_deg']:.1f}deg | "
            f"BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)",
            flush=True,
        )
        actor.train()
        return res

    blk_starts = build_block_starts(t_start, t_end)
    pre180_z_buf, pre180_tgt_buf = [], []
    init_base_anchor_done = False
    norm_mod = actor.actor.normalizer
    base_mod = actor.actor.base

    # Zero-shot initial kinematic baseline on val256_strict (takes ~2.8 min -> exact before/after reference!)
    v0 = eval_val256_kin('init00')
    val_history = [v0]
    best_score = -1e9
    best_val = v0
    iter_logs = []

    rng_np = np.random.default_rng(args.seed + 26001)
    # Optional adaptive per-serve difficulty weights (strictly on the disjoint 415-serve training pool!)
    pool_hard_w = np.ones(M_pool, dtype=np.float64)
    if args.adaptive_hard:
        for pi_idx, pc in enumerate(tr_cases):
            ip_c = pc['prediction_only']['intercept_position_m']
            ft_c = float(pc['prediction_only']['flight_time_s'])
            w0 = 1.0
            if float(ip_c[2]) <= 1.800: w0 += 0.6
            if float(ip_c[2]) >= 1.855: w0 += 1.2
            if float(ip_c[1]) >= 0.095: w0 += 1.5
            if ft_c <= 0.720: w0 += 0.5
            pool_hard_w[pi_idx] = w0

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_it = time.perf_counter()
        if args.adaptive_hard:
            probs = pool_hard_w / pool_hard_w.sum()
            pick64 = rng_np.choice(M_pool, size=64, replace=False, p=probs)
        else:
            pick64 = rng_np.choice(M_pool, size=64, replace=False)
        pick256 = [int(idx) for idx in pick64 for _ in range(4)]
        cases256 = [tr_cases[idx] for idx in pick256]

        # Move batch teacher tensors to GPU (tiny: 260 x 256 x ~15 floats = 4 MB!)
        idx_t = torch.tensor(pick256, dtype=torch.long)
        ref_pos = tr_pos[:, idx_t].to(device)
        ref_vel = tr_vel[:, idx_t].to(device)
        ref_rp = tr_rp[:, idx_t].to(device)
        ref_rktp = tr_rktp[:, idx_t].to(device)
        ref_rktq = tr_rktq[:, idx_t].to(device)
        ref_hit = tr_hit[idx_t].to(device)

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt_actor.param_groups[0]['lr'] = args.lr_base * lr_mult
        opt_actor.param_groups[1]['lr'] = args.lr_app * lr_mult
        opt_actor.param_groups[2]['lr'] = args.lr_rec * lr_mult

        # Phase-coherent exploration noise decaying smoothly across training
        sig_scale = (1.0 - 0.60 * frac) * float(args.sig_mult)
        sig_takeoff = torch.tensor([0.082] * 12 + [0.055] * 6, device=device) * sig_scale
        sig_strike = torch.tensor([0.045] * 12 + [0.095] * 6, device=device) * sig_scale
        sig_recov = torch.tensor([0.075] * 12 + [0.035] * 6, device=device) * sig_scale

        rc_live, p_obs = reset_clean_from_tick0(cases256)
        cursor_rec = len(env.rally_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_strict_s = torch.zeros(lanes, device=device)
        prev_relaxed_s = torch.zeros(lanes, device=device)
        peak_arm_r = torch.zeros(lanes, device=device)
        liftoff_vx_sum = torch.zeros(lanes, device=device)
        liftoff_cnt = torch.zeros(lanes, device=device)
        e_rkt_sum = torch.zeros(lanes, device=device)
        e_rkt_cnt = torch.zeros(lanes, device=device)

        rng = torch.Generator(device=device).manual_seed(args.seed + 712913 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)
        cur_sig = sig_takeoff[None, :].expand(lanes, 18).clone()

        blk_obs, blk_rg, blk_rel, blk_meta, blk_mu0, blk_actz, blk_sig, blk_rew, blk_mask = [], [], [], [], [], [], [], [], []
        blk_rew_acc = torch.zeros(lanes, device=device)
        blk_open = False
        b_obs_s = b_rg_s = b_rel_s = b_meta_s = b_mu_s = b_actz_s = b_sig_s = b_mask_s = None

        actor.eval()
        with torch.inference_mode():
            for tick in range(0, t_end):
                if stop_request['signal']:
                    break
                if tick < t_start:
                    rg0 = recovery_gate(env.rally, p_obs, mode=rec_mode)
                    if (not init_base_anchor_done) and (tick % 3 == 0):
                        norm0 = norm_mod(p_obs)
                        pre180_z_buf.append(norm0[0::4].cpu())
                        pre180_tgt_buf.append(base_mod(norm0)[0::4].cpu())
                    act0 = actor._gated_distribution(p_obs, rg0, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                    obs_n, _, _, _ = wrapper.step(act0)
                    p_obs = obs_n['policy'].clone()
                    continue

                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).reshape(-1, 1)
                rel_t = env.rally.release_time.reshape(-1)
                mu_raw = actor._gated_distribution(p_obs, rg, release_time=rel_t).loc
                is_rec = rg.reshape(-1) > 0.5
                is_str_win = (~is_rec) & (tick >= 252) & (tick <= 300)

                if tick in blk_starts:
                    if blk_open:
                        blk_obs.append(b_obs_s.cpu()); blk_rg.append(b_rg_s.cpu()); blk_rel.append(b_rel_s.cpu())
                        blk_meta.append(b_meta_s.cpu()); blk_mu0.append(b_mu_s.cpu()); blk_actz.append(b_actz_s.cpu())
                        blk_sig.append(b_sig_s.cpu()); blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())
                        blk_rew_acc.zero_()

                    cur_sig = torch.where(
                        is_rec[:, None], sig_recov[None, :],
                        torch.where(is_str_win[:, None], sig_strike[None, :], sig_takeoff[None, :])
                    )
                    z1 = torch.randn((64, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                    z2 = torch.randn((64, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                    cur_eps.zero_()
                    cur_eps[1::4] = z1 * cur_sig[1::4]
                    cur_eps[2::4] = -z1 * cur_sig[2::4]
                    cur_eps[3::4] = z2 * cur_sig[3::4]

                    alive_now = ep0_active & (~prev_bg) & (~prev_rnet)
                    t_frac = float(tick - t_start) / max(1.0, float(t_end - t_start))
                    meta4 = torch.stack([
                        torch.full((lanes,), t_frac, device=device),
                        is_rec.float(),
                        is_str_win.float(),
                        env.rally.had_contact.float(),
                    ], dim=-1)
                    b_obs_s = p_obs.clone()
                    b_rg_s = rg.clone()
                    b_rel_s = rel_t.clone()
                    b_meta_s = meta4
                    b_mu_s = mu_raw.clone()
                    b_actz_s = (mu_raw + cur_eps).clone()
                    b_sig_s = cur_sig.clone()
                    b_mask_s = alive_now.clone()
                    blk_open = True

                alive_step = ep0_active & (~prev_bg) & (~prev_rnet)
                act = (mu_raw + cur_eps * alive_step[:, None].float()).clamp(-1.0, 1.0)
                if tick >= 200:
                    apply_2147_pd_push(rc_live, p_obs, rg, ep0_active)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                sn = env.step_snap
                if tick >= 200:
                    bms_guard.update(sn['applied_torque'], active_mask=ep0_active)
                    arm_r = (sn['applied_torque'][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)
                    peak_arm_r = torch.where(ep0_active, torch.maximum(peak_arm_r, arm_r), peak_arm_r)

                ti = tick - t_start
                pos = sn['pos']; vel = sn['vel']; roll = sn['roll']; pitch = sn['pitch']
                rkt_p = sn['rkt_p']; rkt_q = sn['rkt_q']

                if 250 <= tick <= 275:
                    liftoff_vx_sum += torch.where(ep0_active, vel[:, 0], torch.zeros_like(vel[:, 0]))
                    liftoff_cnt += ep0_active.float()

                # === Dense SuperMimic Task-Space Reward against OLD 20.71kg T5 Teacher ===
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

                # Strike window: 6-DoF racket world pose mimic (solves -67mm X, +58.7mm Z PiPER shift cleanly!)
                in_str = (tick >= ref_hit - 14) & (tick <= ref_hit + 4)
                near_hit = (tick >= ref_hit - 3) & (tick <= ref_hit + 2)
                e_rkt_p = (rkt_p - ref_rktp[ti]).norm(dim=-1)
                qdot = (rkt_q * ref_rktq[ti]).sum(dim=-1).abs().clamp(0.0, 0.99999)
                e_rkt_a = 2.0 * torch.acos(qdot)
                if in_str.any():
                    w_pk = torch.where(near_hit, torch.full_like(e_rkt_p, 2.4), torch.ones_like(e_rkt_p)) * float(args.rkt_mult)
                    r_rkt = torch.where(
                        in_str,
                        w_pk * (
                            0.95 * torch.exp(-(e_rkt_p / 0.045).square()) - 2.60 * e_rkt_p.clamp(max=0.45)
                            + 0.50 * torch.exp(-(e_rkt_a / math.radians(12.0)).square()) - 0.85 * e_rkt_a.clamp(max=1.20)
                        ),
                        torch.zeros_like(e_rkt_p),
                    )
                    m_diag = ep0_active & near_hit
                    e_rkt_sum += torch.where(m_diag, e_rkt_p, torch.zeros_like(e_rkt_p))
                    e_rkt_cnt += m_diag.float()
                else:
                    r_rkt = torch.zeros_like(e_rkt_p)

                # Post-hit native landing recovery bonus
                r_rec = torch.zeros(lanes, device=device)
                rec_m = alive_step & is_rec
                if rec_m.any():
                    strict_s = sn['strict_s']
                    relaxed_s = sn['relaxed_s']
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
                        + 6.0 * (d_str_s / 0.80)
                        + 3.5 * (d_rel_s / 0.40),
                        r_rec,
                    )

                cur_bg = (sn['body'] | sn['low_root']) & ep0_active
                cur_rn = sn['net'] & ep0_active
                new_bg = cur_bg & (~prev_bg)
                new_rn = cur_rn & (~prev_rnet)
                r_tick = r_body + r_rkt + r_rec - 35.0 * new_bg.float() - 40.0 * new_rn.float()
                prev_bg |= cur_bg
                prev_rnet |= cur_rn

                blk_rew_acc += r_tick * alive_step.float()

                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw; ep0_active[ln] = False
                cursor_rec = len(env.rally_records)

            if blk_open:
                blk_obs.append(b_obs_s.cpu()); blk_rg.append(b_rg_s.cpu()); blk_rel.append(b_rel_s.cpu())
                blk_meta.append(b_meta_s.cpu()); blk_mu0.append(b_mu_s.cpu()); blk_actz.append(b_actz_s.cpu())
                blk_sig.append(b_sig_s.cpu()); blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())

        if not init_base_anchor_done:
            pre180_z = torch.cat(pre180_z_buf, dim=0)
            pre180_tgt = torch.cat(pre180_tgt_buf, dim=0)
            init_base_anchor_done = True
            print(f"[Step26A Pre180 Anchor] Locked {len(pre180_z)} unclamped tick 0..184 base states!", flush=True)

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
            # Note: NO 2kHz b_rel/lob here (2kHz bounce is fake); racket 6-DoF mimic handles strike precision!
            term_rews[ln] = 10.0 * qstr + 14.0 * rec_r + 12.0 * rec_s + arm_p - 35.0 * rnet

        if args.adaptive_hard:
            for si in range(64):
                pidx = int(pick64[si])
                ln0 = 4 * si
                failed_det = (not sc_rels[ln0]['qualified_airborne_string_contact']) or (not sc_rels[ln0]['recovery_success']) or bool(ordered_raw[ln0]['jump'].get('body_landing'))
                rkt_e_i = float((e_rkt_sum[ln0] / e_rkt_cnt[ln0].clamp_min(1.0)).item())
                tgt_w = (3.5 if failed_det else 0.8) + min(2.5, 14.0 * rkt_e_i)
                pool_hard_w[pidx] = 0.65 * pool_hard_w[pidx] + 0.35 * tgt_w

        # === 4. Group-Centered Hybrid Temporal GAE & Per-Minibatch Trust-Region PPO ===
        B_steps = len(blk_obs)
        t_obs = torch.stack(blk_obs, 0).to(device)
        t_rg = torch.stack(blk_rg, 0).to(device)
        t_rel = torch.stack(blk_rel, 0).to(device)
        t_meta = torch.stack(blk_meta, 0).to(device)
        t_mu0 = torch.stack(blk_mu0, 0).to(device)
        t_actz = torch.stack(blk_actz, 0).to(device)
        t_sig = torch.stack(blk_sig, 0).to(device)
        t_rews = torch.stack(blk_rew, 0).to(device)
        t_mask = torch.stack(blk_mask, 0).to(device)

        last_idx = torch.zeros(lanes, dtype=torch.long, device=device)
        has_any = t_mask.any(dim=0)
        for t in range(B_steps):
            last_idx = torch.where(t_mask[t], torch.full_like(last_idx, t), last_idx)
        t_rews[last_idx, torch.arange(lanes, device=device)] += torch.where(has_any, term_rews, torch.zeros_like(term_rews))

        gamma, gae_lam = 0.985, 0.95
        rets = torch.zeros((B_steps, lanes), device=device)
        running = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            running = torch.where(t_mask[t], t_rews[t] + gamma * running, running)
            rets[t] = running
        g_base = rets.view(B_steps, 64, 4).mean(dim=2, keepdim=True).expand(B_steps, 64, 4).reshape(B_steps, lanes)
        res_tgt = rets - g_base

        with torch.no_grad():
            t_norm = norm_mod(t_obs.reshape(-1, 794)).view(B_steps, lanes, 794)
            vals = critic(t_norm.reshape(-1, 794), t_meta.reshape(-1, 4)).view(B_steps, lanes) * t_mask.float()
        adv = torch.zeros((B_steps, lanes), device=device)
        gae = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            v_next = vals[t + 1] if (t + 1 < B_steps) else torch.zeros(lanes, device=device)
            r_cent = t_rews[t] - t_rews[t].view(64, 4).mean(dim=1, keepdim=True).expand(64, 4).reshape(lanes)
            delta = r_cent + gamma * v_next * (t_mask[t + 1].float() if t + 1 < B_steps else 0.0) - vals[t]
            gae = torch.where(t_mask[t], delta + gamma * gae_lam * gae, torch.zeros_like(gae))
            adv[t] = gae

        c_idx = t_mask.reshape(-1)
        cn, cm, ct = t_norm.reshape(-1, 794)[c_idx], t_meta.reshape(-1, 4)[c_idx], res_tgt.reshape(-1)[c_idx]
        for _ in range(4):
            pc = torch.randperm(len(cn), device=device)
            for s_i in range(0, len(cn), 512):
                mb = pc[s_i:s_i + 512]
                opt_critic.zero_grad(set_to_none=True)
                F.smooth_l1_loss(critic(cn[mb], cm[mb]), ct[mb]).backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
                opt_critic.step()

        exp_mask = t_mask.clone()
        exp_mask[:, 0::4] = False
        f_idx = exp_mask.reshape(-1)
        f_obs = t_obs.reshape(-1, 794)[f_idx]
        f_rg = t_rg.reshape(-1, 1)[f_idx]
        f_rel = t_rel.reshape(-1)[f_idx]
        f_mu0 = t_mu0.reshape(-1, 18)[f_idx]
        f_z = t_actz.reshape(-1, 18)[f_idx]
        f_sig = t_sig.reshape(-1, 18)[f_idx]
        f_adv = adv.reshape(-1)[f_idx]
        f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)

        with torch.no_grad():
            logp_old = -0.5 * ((f_z - f_mu0) / f_sig).square().sum(-1)

        actor.train()
        iter_start_sd = {k: v.detach().clone() for k, v in actor.state_dict().items()}

        def compute_kl():
            with torch.no_grad():
                tot = 0.0
                for s_i in range(0, len(f_obs), 2048):
                    mu_c = actor._gated_distribution(f_obs[s_i:s_i + 2048], f_rg[s_i:s_i + 2048], release_time=f_rel[s_i:s_i + 2048]).loc
                    tot += ((mu_c - f_mu0[s_i:s_i + 2048]) / f_sig[s_i:s_i + 2048]).square().sum().item()
                return tot / (2.0 * 18.0 * max(1, len(f_obs)))

        kl_init = compute_kl()
        assert kl_init < 1e-4, f'Expected exact 0 initial KL, got {kl_init}'

        stop_kl = False
        for _ep in range(4):
            perm_p = torch.randperm(len(f_obs), device=device)
            for mb_idx, s_i in enumerate(range(0, len(f_obs), 512)):
                mb = perm_p[s_i:s_i + 512]
                opt_actor.zero_grad(set_to_none=True)
                mu_new = actor._gated_distribution(f_obs[mb], f_rg[mb], release_time=f_rel[mb]).loc
                logp_new = -0.5 * ((f_z[mb] - mu_new) / f_sig[mb]).square().sum(-1)
                ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()
                loss_sat = 0.02 * (mu_new.abs() - 1.05).relu().square().mean()

                pi = torch.randint(0, len(pre180_z), (512,))
                mse_pre180 = (base_mod(pre180_z[pi].to(device)) - pre180_tgt[pi].to(device)).square().mean()
                loss_pre180 = 3.0 * (mse_pre180 - 0.0004).relu()

                (loss_ppo + loss_sat + loss_pre180).backward()
                torch.nn.utils.clip_grad_norm_(train_pars, 0.5)
                opt_actor.step()
                if ((mb_idx + 1) % 3 == 0) and (compute_kl() >= args.kl_target):
                    stop_kl = True
                    break
            if stop_kl or (compute_kl() >= args.kl_target):
                break

        acc_kl = compute_kl()
        halvings = 0
        while acc_kl > args.kl_hard and halvings < 10:
            with torch.no_grad():
                cur_sd = actor.state_dict()
                for k in cur_sd:
                    if cur_sd[k].is_floating_point():
                        cur_sd[k].lerp_(iter_start_sd[k], 0.5)
            halvings += 1
            acc_kl = compute_kl()

        det_ids = [4 * i for i in range(64)]
        exp_ids = [ln for ln in range(lanes) if ln % 4 != 0]
        d_q = sum(1 for i in det_ids if sc_rels[i]['qualified_airborne_string_contact'])
        d_rec = sum(1 for i in det_ids if sc_rels[i]['recovery_success'])
        d_srec = sum(1 for i in det_ids if sc_strs[i]['recovery_success'])
        d_bg = sum(1 for i in det_ids if ordered_raw[i]['jump'].get('body_landing'))
        d_rn = sum(1 for i in det_ids if ordered_raw[i].get('robot_net_fault'))
        e_rec = sum(1 for i in exp_ids if sc_rels[i]['recovery_success'])
        det_vx = float((liftoff_vx_sum[det_ids] / liftoff_cnt[det_ids].clamp_min(1.0)).mean().item())
        det_rkt_cm = 100.0 * float((e_rkt_sum[det_ids] / e_rkt_cnt[det_ids].clamp_min(1.0)).mean().item())
        det_ret = float(rets[0, det_ids].mean().item())
        exp_ret = float(rets[0, exp_ids].mean().item())
        bms_it = bms_guard.summary_dict()

        row = dict(
            iter=it, dt_s=round(time.perf_counter() - t_it, 1), B_steps=B_steps,
            det_q=d_q, det_rec=d_rec, det_srec=d_srec, det_bg=d_bg, det_rnet=d_rn, exp_rec=e_rec,
            det_vx=round(det_vx, 3), det_rkt_cm=round(det_rkt_cm, 2),
            det_ret=round(det_ret, 1), exp_ret=round(exp_ret, 1),
            kl=round(acc_kl, 5), h=halvings, bms_pk=bms_it['peak_sum12_tau_nm'],
        )
        iter_logs.append(row)
        print(
            f"[Step26A it={it:02d}/{args.iterations-1}] ({row['dt_s']:.1f}s) | "
            f"DET q={d_q:2d}/64 rec={d_rec:2d} srec={d_srec:2d} bg={d_bg:2d} rn={d_rn} | EXP rec={e_rec:3d}/192 | "
            f"vx={det_vx:+.2f} rkt_err={det_rkt_cm:5.1f}cm ret={det_ret:+6.1f}({exp_ret:+6.1f}) "
            f"kl={acc_kl:.4f}(h={halvings}) BMS={bms_it['peak_sum12_tau_nm']}Nm",
            flush=True,
        )
        save_unified_ckpt(args.output / f'iter_{it:02d}.pt', row)

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_val256_kin(f'iter{it:02d}')
            val_history.append(vres)
            # Composite score: maximize qstr + rec + srec, minimize racket pose error + body error + rnet
            sc_v = (
                1.0 * vres['qstr'] + 1.4 * vres['rec'] + 0.8 * vres['srec']
                - 3.0 * vres['rnet'] - 8.0 * vres['err_rkt_cm'] - 3.0 * vres['err_pos_cm']
            )
            if sc_v > best_score:
                best_score, best_val = sc_v, vres
                save_unified_ckpt(args.output / 'step26a_best_val256_kin.pt', dict(stage=f'iter{it:02d}', val256_kin=vres))
                print(
                    f"  >>> NEW BEST 21.47kg SUPERMIMIC @ iter {it:02d}! "
                    f"qstr={vres['qstr']}/256 rec={vres['rec']}/256 bg={vres['bg']} "
                    f"pos={vres['err_pos_cm']}cm rkt={vres['err_rkt_cm']}cm/{vres['err_rkt_deg']}deg",
                    flush=True,
                )

        write_json(args.output / 'progress_summary.json', dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4),
            best_val256_kin=best_val, val_history=val_history, iter_logs=iter_logs,
        ))

    print(
        f"\n=== [STEP 26A-1 SUPERMIMIC DONE] Best val256_kin: qstr={best_val['qstr']}/256 "
        f"rec={best_val['rec']}/256 bg={best_val['bg']} rkt_err={best_val['err_rkt_cm']}cm ===",
        flush=True,
    )
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
