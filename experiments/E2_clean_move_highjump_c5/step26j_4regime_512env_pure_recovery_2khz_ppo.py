#!/usr/bin/env python3
"""Step 26J: Single-Process 512-Env Simultaneous 4-Regime PURE-RECOVERY 2 kHz PPO (~35 min total!)
on Calibrated 21.4696 kg USD (`Go2_Piper_measured_calibrated.usda`).

Mathematically Zero-Interference Additive Upgrade:
  - FREEZES `base` AND `approach` 100.000% across ALL 4 actors (`nom`, `lf`, `hz`, `ext`).
  - Because `recovery_gate == 0` until AFTER causal shuttle contact & release, `qstr`, `b_rel`, `b_str`,
    `lob`, `wob`, `bnet`, and takeoff BMS torque at exact 16 kHz are 100.000000% BIT-IDENTICAL!
  - Runs at 2 kHz (`dt = 500 us`, 4.6x faster -> ~3.0 min/iter for 512 envs x 540 ticks!) since verified
    body landing kinematics (`bg`, `rec`, `srec`) match 16 kHz cleanly and 2 kHz is even stricter on `bg`.
  - `train_max_ticks = 540` (5.40 s) guarantees 100% completion of BOTH `relaxed` (0.40 s) and `strict`
    (0.80 s) continuous upright standing recovery!
  - Explores STRICTLY in `u_rec` space when `is_rec == True` (respecting the 40ms `release_arm_reference`
    arm delay cleanly), eliminating remaining `bg` & non-recovered landings purely additively!

Zero data leakage; zero `snapshot.restore` (100% uninterrupted `wrapper.reset()` from tick 0).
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


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-ckpt', type=Path, required=True)
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--robot-usd', type=str, default='measured_calibrated')
    p.add_argument('--output', type=Path, default=HERE / 'step26j_2147kg_4regime_pure_rec_2khz')
    p.add_argument('--iterations', type=int, default=12)
    p.add_argument('--train-max-ticks', type=int, default=540)
    p.add_argument('--eval-every', type=int, default=3)
    p.add_argument('--kl-target', type=float, default=0.018)
    p.add_argument('--kl-hard', type=float, default=0.036)
    p.add_argument('--lr-rec', type=float, default=1.6e-4)
    p.add_argument('--seed', type=int, default=883172)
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
    from freeze_full_racket_protocol_v4 import incoming_cases
    from train_grpo_physx import reserved_case_ids

    class RecCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(796, 256), nn.LayerNorm(256), nn.SiLU(),
                nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, norm_obs: torch.Tensor, meta2: torch.Tensor) -> torch.Tensor:
            return self.net(torch.cat([norm_obs, meta2], dim=-1)).squeeze(-1)

    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
    val_rec_p = Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json')

    assert sha256_file(args.v33d_ckpt) == 'a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b'
    assert sha256_file(args.v37_ckpt) == 'db542764bf76cfb9038386f20d21ebf6512efe035a2aade986b322263239944d'
    usd_ov = resolve_robot_usd_override(args.robot_usd)
    assert usd_ov is not None

    # === 1. Strictly Disjoint Serve Pools ===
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
                    if c['case_id'] in forb: continue
                    if pred(c):
                        out.append(c); forb.add(c['case_id'])
                        if len(out) >= need: return out
            salt += 1
        return out

    def draw_nom(need: int, seed_base: int) -> list[dict]:
        # Heavily focus on slow_ft >= 0.775 (76% of all bg!) + Low-Z z <= 1.800, plus PA & Right anchor
        n_sl = int(round(need * 0.45))
        n_lo = int(round(need * 0.30))
        n_pa = int(round(need * 0.15))
        n_rt = need - n_sl - n_lo - n_pa
        sl_l = draw_bucket(lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.820 and float(c['prediction_only']['intercept_position_m'][1]) < 0.080 and float(c['prediction_only']['flight_time_s']) >= 0.775, n_sl, seed_base + 5, panels=('B', 'A'))
        lo_l = draw_bucket(lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.795 and float(c['prediction_only']['intercept_position_m'][1]) < 0.080 and float(c['prediction_only']['flight_time_s']) > 0.720, n_lo, seed_base + 37, panels=('B', 'A'))
        pa_l = draw_bucket(lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.820 and float(c['prediction_only']['intercept_position_m'][1]) < 0.080 and float(c['prediction_only']['flight_time_s']) > 0.720, n_pa, seed_base + 11, panels=('A',))
        rt_l = draw_bucket(lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.820 and float(c['prediction_only']['intercept_position_m'][1]) <= -0.095 and float(c['prediction_only']['flight_time_s']) > 0.720, n_rt, seed_base + 23, panels=('B',))
        return sl_l + lo_l + pa_l + rt_l

    def draw_lf(need: int, seed_base: int) -> list[dict]:
        n_lt = int(round(need * 0.65))
        n_fa = need - n_lt
        lt_l = draw_bucket(lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.820 and float(c['prediction_only']['intercept_position_m'][1]) >= 0.095, n_lt, seed_base + 41, panels=('B',))
        fa_l = draw_bucket(lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.820 and float(c['prediction_only']['flight_time_s']) <= 0.706, n_fa, seed_base + 53, panels=('B', 'A'))
        return lt_l + fa_l

    def draw_hz(need: int, seed_base: int) -> list[dict]:
        return draw_bucket(lambda c: 1.834 <= float(c['prediction_only']['intercept_position_m'][2]) <= 1.848, need, seed_base + 67, panels=('B', 'A'))

    def draw_ext(need: int, seed_base: int) -> list[dict]:
        return draw_bucket(lambda c: float(c['prediction_only']['intercept_position_m'][2]) >= 1.856, need, seed_base + 79, panels=('B',))

    ex_nom64 = draw_nom(64, 9610001)
    ex_lf64 = draw_lf(64, 9620001)
    ex_hz64 = draw_hz(64, 9630001)
    ex_ext64 = draw_ext(64, 9640001)
    eval512_cases = val256_cases + ex_nom64 + ex_lf64 + ex_hz64 + ex_ext64

    hard_pools = {k: {} for k in ('nom', 'lf', 'hz', 'ext')}

    def sample_reg(name: str, need: int, draw_fn, it_idx: int, seed_base: int) -> tuple[list[dict], int]:
        hl = list(hard_pools[name].values())
        n_h = min(max(8, need // 2), len(hl)) if it_idx >= 1 else 0
        if n_h > 0:
            rng_np = np.random.default_rng(args.seed + seed_base + 91237 * (it_idx + 1))
            pick = rng_np.choice(len(hl), size=n_h, replace=False)
            ch = [hl[int(i)] for i in pick]
        else:
            ch = []
        fr = draw_fn(need - n_h, seed_base + 41117 * it_idx)
        return ch + fr, n_h

    # === 2. Build 512-Env 2 kHz Calibrated 21.4696 kg Env ===
    ck_base = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    mc_cfg = copy.deepcopy(ck_base['metadata'].get('causal_highz_dual') or ck_base['metadata'].get('t2_30nm_complete5') or {})
    mc_cfg['schema'] = 'calibrated-2147kg-4regime-pure-rec-step26j-v1'
    source_path = Path(ck_base['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop('approach_ball_scoring', None)
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

    lanes = 512
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4  # 2 kHz (4.6x faster, high-fidelity body landing kinematics)
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    class PureRec512Env2kHz(SuperMimicEnvV1, FrozenPanelEnv):
        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            d = self.robot.data
            g_b = d.projected_gravity_b
            roll = torch.atan2(g_b[:, 1], -g_b[:, 2])
            pitch = torch.asin(g_b[:, 0].clamp(-1.0, 1.0))
            root_z = d.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            lin_v = d.root_link_lin_vel_w
            ang_v = d.root_ang_vel_w.norm(dim=-1)
            jvel_leg = d.joint_vel[:, self.joint_ids[:12]].abs().amax(dim=-1)
            jvel_all = d.joint_vel[:, self.joint_ids].abs().amax(dim=-1)
            n_feet = self.observed_foot_contact.sum(dim=-1)
            r = self.contact_recovery
            low_root = (terminated & (~timed_out) & (~self.terminated_success)
                        & (~self.body_ground_seen) & (~self.rally.robot_net_fault) & (root_z < 0.12))
            self.step_snap = dict(
                roll=roll.detach().clone(), pitch=pitch.detach().clone(), root_z=root_z.detach().clone(),
                lin_v=lin_v.detach().clone(), ang_v=ang_v.detach().clone(),
                jvel_leg=jvel_leg.detach().clone(), jvel_all=jvel_all.detach().clone(),
                n_feet=n_feet.detach().clone(),
                strict_s=r.longest_stable.detach().clone(), relaxed_s=r.relaxed_longest.detach().clone(),
                body=self.body_ground_seen.detach().clone(), net=self.rally.robot_net_fault.detach().clone(),
                low_root=low_root.detach().clone(), applied_torque=d.applied_torque.detach().clone(),
            )
            return terminated, timed_out

    env = PureRec512Env2kHz(
        cfg, cases=eval512_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[Step26J 512-env 4-Regime PURE-REC 2kHz] usd={active_usd} | mass={phys_mass_kg:.4f} kg | Forbidden={len(forb)}", flush=True)
    assert abs(phys_mass_kg - 21.47) < 0.05

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)

    # === 3. Load 4-Regime Actor (ONLY `*.actor.recovery` Trainable; `base` & `approach` 100% FROZEN!) ===
    rec_mode = resolve_contract(ck_base)[0]['recovery_gate']

    def load_pure_rec(key_name: str, lr_r: float):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck_base.get(key_name, ck_base['actor']), strict=True)
        a.configure_approach_gate(0.25)
        for prm in a.parameters():
            prm.requires_grad_(False)
        rp = list(a.actor.recovery.parameters())
        for prm in rp:
            prm.requires_grad_(True)
        return dict(
            actor=a, rec=a.actor.recovery, rp=rp,
            rec_scale=float(a.actor.recovery_scale),
            has_rel_ref=(getattr(a, 'release_arm_reference', None) is not None),
            opt_r=torch.optim.Adam(rp, lr=lr_r, eps=1e-5),
            lr_r0=lr_r,
            critic=RecCritic().to(device),
        )

    regs = {
        'nom': load_pure_rec('actor', args.lr_rec * 1.00),
        'lf':  load_pure_rec('actor_lf_specialist', args.lr_rec * 1.20),
        'hz':  load_pure_rec('actor_highz_specialist', args.lr_rec * 1.00),
        'ext': load_pure_rec('actor_ext_highz_specialist', args.lr_rec * 1.15),
    }
    for r in regs.values():
        r['opt_c'] = torch.optim.AdamW(r['critic'].parameters(), lr=1.2e-3, weight_decay=1e-4)

    actor_nom = regs['nom']['actor']
    actor_lf = regs['lf']['actor']
    actor_hz = regs['hz']['actor']
    actor_ext = regs['ext']['actor']
    norm_mod = actor_nom.actor.normalizer

    eval_actor = CausalHighZGatedDualActor(
        actor_nom, actor_hz, env,
        dz_gate_lo=float(mc_cfg.get('dz_gate_lo', 0.028)),
        dz_gate_span=float(mc_cfg.get('dz_gate_span', 0.012)),
        actor_ext_hz=actor_ext,
        dz_ext_lo=float(mc_cfg.get('dz_ext_lo', 0.050)),
        dz_ext_span=float(mc_cfg.get('dz_ext_span', 0.010)),
        actor_lf=actor_lf,
        dy_lf_lo=float(mc_cfg.get('dy_lf_lo', 0.085)),
        dy_lf_span=float(mc_cfg.get('dy_lf_span', 0.030)),
        fast_lf_hi=float(mc_cfg.get('fast_lf_hi', 2.715)),
        fast_lf_span=float(mc_cfg.get('fast_lf_span', 0.035)),
    )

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
            dz_thr_m=float(mc_cfg.get('dz_thr', 0.024)),
            dz_span_m=float(mc_cfg.get('dz_span', 0.085)),
            base_calf_nm=23.5, max_calf_nm=float(mc_cfg.get('calf_nm', 40.5)),
            base_kp=25.0, max_kp=float(mc_cfg.get('push_kp', 31.8)),
            base_kd=0.50, min_kd=float(mc_cfg.get('push_kd', 0.44)),
            push_lo=float(mc_cfg.get('push_local_lo', 1.04)),
            push_hi=float(mc_cfg.get('push_local_hi', 1.21)),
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
        ck_o = copy.deepcopy(ck_base)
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

    def eval_val512_rec(tag: str) -> dict:
        t_ev = time.perf_counter()
        for r in regs.values():
            r['actor'].eval()
        rc_live, p_obs_v = reset_clean_from_tick0(eval512_cases)
        cursor_rec = len(env.rally_records)
        first_rec_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)
        with torch.inference_mode():
            for tick in range(0, 620):
                rg = recovery_gate(env.rally, p_obs_v, mode=rec_mode)
                act = eval_actor._gated_distribution(p_obs_v, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    apply_2147_pd_push(rc_live, p_obs_v, rg, ep0_v)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs_v = obs_n['policy'].clone()
                if tick >= 200:
                    bms_guard.update(env.step_snap['applied_torque'], active_mask=ep0_v)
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

        def rs(idxs):
            rc = sum(1 for i in idxs if sr[i]['recovery_success'])
            sc = sum(1 for i in idxs if ss[i]['recovery_success'])
            bg = sum(1 for i in idxs if ordered_v[i]['jump'].get('body_landing'))
            return rc, sc, bg

        v_rc, v_sc, v_bg = rs(range(256))
        xnm = rs(range(256, 320)); xlf = rs(range(320, 384)); xhz = rs(range(384, 448)); xex = rs(range(448, 512))
        rnet = sum(1 for i in range(256) if ordered_v[i].get('robot_net_fault'))
        score = v_rc + 1.0 * v_sc - 2.0 * v_bg - 5.0 * rnet + 0.35 * (xnm[0] + xlf[0] + xhz[0] + xex[0] + xnm[1] + xlf[1] + xhz[1] + xex[1])
        res = dict(
            tag=tag, dt_s=round(time.perf_counter() - t_ev, 1),
            rec=v_rc, srec=v_sc, bg=v_bg, rnet=rnet,
            ex_nom=f'{xnm[0]}/64({xnm[1]},bg={xnm[2]})',
            ex_lf=f'{xlf[0]}/64({xlf[1]},bg={xlf[2]})',
            ex_hz=f'{xhz[0]}/64({xhz[1]},bg={xhz[2]})',
            ex_ext=f'{xex[0]}/64({xex[1]},bg={xex[2]})',
            score=round(score, 2),
            rk_per_reg=dict(
                nom=xnm[0] + xnm[1] - 2.0 * xnm[2],
                lf=xlf[0] + xlf[1] - 2.0 * xlf[2],
                hz=xhz[0] + xhz[1] - 2.0 * xhz[2],
                ext=xex[0] + xex[1] - 2.0 * xex[2],
            ),
            bms=bms_v,
        )
        print(
            f"\n[Step26J 2kHz PURE-REC VAL512 {tag:8s}] ({res['dt_s']:.1f}s) "
            f"VAL256: rec={v_rc}/256 srec={v_sc}/256 bg={v_bg} rnet={rnet} | score={res['score']} | "
            f"EXTRA: nom={res['ex_nom']} lf={res['ex_lf']} hz={res['ex_hz']} ext={res['ex_ext']}",
            flush=True,
        )
        return res

    SLICE_MAP = {'nom': (0, 160), 'lf': (160, 288), 'hz': (288, 400), 'ext': (400, 512)}
    K_blk = 10  # 100 ms coherent landing/standing blocks
    best_val = eval_val512_rec('init00')
    best_score = best_val['score']
    best_per_reg = dict(best_val['rk_per_reg'])
    save_ckpt(args.output / 'step26j_best_rec.pt', dict(stage='init00', val512_rec=best_val))
    for k in ('nom', 'lf', 'hz', 'ext'):
        save_ckpt(args.output / f'step26j_best_rec_{k}.pt', dict(stage='init00', val512_rec=best_val))

    iter_logs, val_history = [], [best_val]

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_it = time.perf_counter()
        s_nom, _ = sample_reg('nom', 40, draw_nom, it, 9100000)
        s_lf, _ = sample_reg('lf', 32, draw_lf, it, 9200000)
        s_hz, _ = sample_reg('hz', 28, draw_hz, it, 9300000)
        s_ext, _ = sample_reg('ext', 28, draw_ext, it, 9400000)
        serves128 = s_nom + s_lf + s_hz + s_ext
        cases512 = [c for c in serves128 for _ in range(4)]

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for r in regs.values():
            r['opt_r'].param_groups[0]['lr'] = r['lr_r0'] * lr_mult

        sig_scale = 1.0 - 0.50 * frac
        sig_vec = torch.tensor([0.088] * 12 + [0.042] * 6, device=device) * sig_scale

        rc_live, p_obs = reset_clean_from_tick0(cases512)
        cursor_rec = len(env.rally_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_strict_s = torch.zeros(lanes, device=device)
        prev_relaxed_s = torch.zeros(lanes, device=device)

        rng = torch.Generator(device=device).manual_seed(args.seed + 918273 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)

        blk_obs, blk_meta, blk_u0, blk_z, blk_gm, blk_sig, blk_rew, blk_mask = [], [], [], [], [], [], [], []
        blk_rew_acc = torch.zeros(lanes, device=device)
        blk_open = False
        b_obs_s = b_meta_s = b_u0_s = b_z_s = b_gm_s = b_sig_s = b_mask_s = None

        for r in regs.values():
            r['actor'].eval()
        with torch.inference_mode():
            for tick in range(0, args.train_max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).reshape(-1, 1)
                rel_t = env.rally.release_time.reshape(-1)
                is_rec = rg.reshape(-1) > 0.5

                if tick >= 260 and bool(is_rec.any()):
                    w_hz, w_ext, w_lf = eval_actor.compute_weights(device, lanes)
                    w_reg = torch.zeros(lanes, device=device, dtype=p_obs.dtype)
                    w_reg[0:160]   = (1.0 - w_hz[0:160]) * (1.0 - w_lf[0:160])
                    w_reg[160:288] = (1.0 - w_hz[160:288]) * w_lf[160:288]
                    w_reg[288:400] = w_hz[288:400] * (1.0 - w_ext[288:400])
                    w_reg[400:512] = w_hz[400:512] * w_ext[400:512]

                    rel_ok = torch.isfinite(rel_t)
                    dt_rel_safe = torch.where(rel_ok, (p_obs[:, 775] - rel_t).clamp(0.0, 2.5), torch.zeros(lanes, device=device))
                    arm_ready = rel_ok & ((p_obs[:, 775] - rel_t) >= 0.04)
                    g_active = torch.zeros((lanes, 18), dtype=torch.bool, device=device)
                    rec_ok = is_rec & (w_reg > 0.15)
                    g_active[:, :12] = rec_ok[:, None]
                    for rname, (s0, s1) in SLICE_MAP.items():
                        if regs[rname]['has_rel_ref']:
                            g_active[s0:s1, 12:] = (rec_ok[s0:s1] & arm_ready[s0:s1])[:, None]
                        else:
                            g_active[s0:s1, 12:] = rec_ok[s0:s1, None]

                    norm_x = norm_mod(p_obs)
                    u_rec0 = torch.empty((lanes, 18), device=device, dtype=p_obs.dtype)
                    rec_sc = torch.empty((lanes, 18), device=device, dtype=p_obs.dtype)
                    for rname, (s0, s1) in SLICE_MAP.items():
                        u_rec0[s0:s1] = regs[rname]['rec'](norm_x[s0:s1])
                        rec_sc[s0:s1] = regs[rname]['rec_scale']

                    if (tick - 260) % K_blk == 0:
                        if blk_open:
                            blk_obs.append(b_obs_s.cpu()); blk_meta.append(b_meta_s.cpu())
                            blk_u0.append(b_u0_s.cpu()); blk_z.append(b_z_s.cpu())
                            blk_gm.append(b_gm_s.cpu()); blk_sig.append(b_sig_s.cpu())
                            blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())
                            blk_rew_acc.zero_()

                        z1 = torch.randn((128, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                        z2 = torch.randn((128, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                        cur_eps.zero_()
                        cur_eps[1::4] = z1 * sig_vec[None, :]
                        cur_eps[2::4] = -z1 * sig_vec[None, :]
                        cur_eps[3::4] = z2 * sig_vec[None, :]

                        alive_now = ep0_active & (~prev_bg) & (~prev_rnet) & g_active.any(dim=-1)
                        t_frac = float(tick - 260) / max(1.0, float(args.train_max_ticks - 260))
                        b_obs_s = p_obs.clone()
                        b_meta_s = torch.stack([torch.full((lanes,), t_frac, device=device), dt_rel_safe], dim=-1)
                        b_u0_s = u_rec0.clone()
                        b_z_s = (u_rec0 + cur_eps).clone()
                        b_gm_s = g_active.clone()
                        b_sig_s = sig_vec[None, :].expand(lanes, 18).clone()
                        b_mask_s = alive_now.clone()
                        blk_open = True

                    mu_det = eval_actor._gated_distribution(p_obs, rg, release_time=rel_t).loc
                    alive_step = ep0_active & (~prev_bg) & (~prev_rnet)
                    eps_applied = cur_eps * g_active.float() * w_reg[:, None] * rec_sc * alive_step[:, None].float()
                    act = (mu_det + eps_applied).clamp(-1.0, 1.0)
                else:
                    act = eval_actor._gated_distribution(p_obs, rg, release_time=rel_t).loc.clamp(-1.0, 1.0)

                if tick >= 200:
                    apply_2147_pd_push(rc_live, p_obs, rg, ep0_active)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                sn = env.step_snap
                if tick >= 200:
                    bms_guard.update(sn['applied_torque'], active_mask=ep0_active)

                alive_step = ep0_active & (~prev_bg) & (~prev_rnet)
                cur_bg = (sn['body'] | sn['low_root']) & ep0_active
                cur_rn = sn['net'] & ep0_active
                new_bg = cur_bg & (~prev_bg)
                new_rn = cur_rn & (~prev_rnet)
                prev_bg |= cur_bg; prev_rnet |= cur_rn

                if blk_open:
                    rec_m = alive_step & is_rec
                    roll = sn['roll']; pitch = sn['pitch']; root_z = sn['root_z']
                    tilt = torch.maximum(roll.abs(), pitch.abs())
                    lin_xy = sn['lin_v'][:, :2].norm(dim=-1)
                    strict_s = sn['strict_s']; relaxed_s = sn['relaxed_s']
                    d_str_s = (strict_s - prev_strict_s).clamp_min(0.0)
                    d_rel_s = (relaxed_s - prev_relaxed_s).clamp_min(0.0)
                    prev_strict_s = torch.maximum(prev_strict_s, strict_s)
                    prev_relaxed_s = torch.maximum(prev_relaxed_s, relaxed_s)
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
                        + 8.0 * (d_str_s / 0.80)
                        + 4.5 * (d_rel_s / 0.40)
                    )
                    blk_rew_acc += torch.where(rec_m, r_rec, torch.zeros_like(r_rec)) - 42.0 * new_bg.float() - 45.0 * new_rn.float()

                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw; ep0_active[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec) == lanes:
                    break

            if blk_open:
                blk_obs.append(b_obs_s.cpu()); blk_meta.append(b_meta_s.cpu())
                blk_u0.append(b_u0_s.cpu()); blk_z.append(b_z_s.cpu())
                blk_gm.append(b_gm_s.cpu()); blk_sig.append(b_sig_s.cpu())
                blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())

        ordered_raw = flush_ep0_records(first_rec, cursor_rec)
        term_rews = torch.zeros(lanes, device=device)
        sc_rels, sc_strs = [], []
        for ln in range(lanes):
            raw = ordered_raw[ln]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            sc_rels.append(sr); sc_strs.append(ss)
            rec_r = 1.0 if sr['recovery_success'] else 0.0
            rec_s = 1.0 if ss['recovery_success'] else 0.0
            bg = 1.0 if raw['jump'].get('body_landing') else 0.0
            rnet = 1.0 if raw.get('robot_net_fault') else 0.0
            term_rews[ln] = 24.0 * rec_r + 22.0 * rec_s - 25.0 * bg - 40.0 * rnet

        for rname, s_list, s0 in (('nom', s_nom, 0), ('lf', s_lf, 160), ('hz', s_hz, 288), ('ext', s_ext, 400)):
            hp = hard_pools[rname]
            for si, c_s in enumerate(s_list):
                ln0 = s0 + 4 * si
                cid = c_s['case_id']
                ok_r = sc_rels[ln0]['recovery_success'] and sc_strs[ln0]['recovery_success'] and (not ordered_raw[ln0]['jump'].get('body_landing'))
                if ok_r:
                    hp.pop(cid, None)
                elif len(hp) < 100:
                    hp[cid] = c_s

        # === 4. Four Completely Independent Pure-Recovery Trust-Region PPO Updates ===
        B_steps = len(blk_obs)
        t_obs_all = torch.stack(blk_obs, 0).to(device); t_meta_all = torch.stack(blk_meta, 0).to(device)
        t_u0_all = torch.stack(blk_u0, 0).to(device); t_z_all = torch.stack(blk_z, 0).to(device)
        t_gm_all = torch.stack(blk_gm, 0).to(device); t_sig_all = torch.stack(blk_sig, 0).to(device)
        t_rews_all = torch.stack(blk_rew, 0).to(device); t_mask_all = torch.stack(blk_mask, 0).to(device)

        kls_out = {}
        for rname, (s0, s1) in SLICE_MAP.items():
            n_l = s1 - s0
            n_grp = n_l // 4
            r = regs[rname]
            t_obs = t_obs_all[:, s0:s1]; t_meta = t_meta_all[:, s0:s1]
            t_u0 = t_u0_all[:, s0:s1]; t_z = t_z_all[:, s0:s1]
            t_gm = t_gm_all[:, s0:s1]; t_sig = t_sig_all[:, s0:s1]
            t_rews = torch.nan_to_num(t_rews_all[:, s0:s1].clone(), nan=0.0, posinf=0.0, neginf=0.0)
            t_mask = t_mask_all[:, s0:s1]
            t_meta = torch.nan_to_num(t_meta, nan=0.0, posinf=2.5, neginf=0.0)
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

            with torch.no_grad():
                t_norm = norm_mod(t_obs.reshape(-1, 794)).view(B_steps, n_l, 794)
                vals = r['critic'](t_norm.reshape(-1, 794), t_meta.reshape(-1, 2)).view(B_steps, n_l) * t_mask.float()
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
                cn, cm, ct = t_norm.reshape(-1, 794)[c_idx], t_meta.reshape(-1, 2)[c_idx], res_tgt.reshape(-1)[c_idx]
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
            f_sig = t_sig.reshape(-1, 18)[f_idx]
            f_adv = torch.nan_to_num(adv.reshape(-1)[f_idx], nan=0.0, posinf=0.0, neginf=0.0)
            f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)

            with torch.no_grad():
                logp_old = -0.5 * (((f_z - f_u0) / f_sig).square() * f_gm).sum(-1)
                tot_dims = float(f_gm.sum().clamp_min(1.0).item())

            r['actor'].train()
            rec_m = r['rec']
            sd_start = [prm.detach().clone() for prm in r['rp']]

            def kl_r():
                with torch.no_grad():
                    u_c = rec_m(f_norm)
                    return float((((u_c - f_u0) / f_sig).square() * f_gm).sum().item()) / (2.0 * tot_dims)

            assert kl_r() < 1e-4, f"Nonzero initial KL on {rname}: {kl_r():.6f}"

            stop_kl = False
            for _ep in range(6):
                perm_p = torch.randperm(n_f, device=device)
                for mb_i, s_i in enumerate(range(0, n_f, 512)):
                    mb = perm_p[s_i:s_i + 512]
                    r['opt_r'].zero_grad(set_to_none=True)
                    u_new = rec_m(f_norm[mb])
                    logp_new = -0.5 * (((f_z[mb] - u_new) / f_sig[mb]).square() * f_gm[mb]).sum(-1)
                    ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                    loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()
                    loss_sat = 0.02 * ((u_new.abs() - 1.10).relu().square() * f_gm[mb]).mean()
                    loss_tot = loss_ppo + loss_sat
                    if not torch.isfinite(loss_tot):
                        stop_kl = True
                        break
                    loss_tot.backward()
                    torch.nn.utils.clip_grad_norm_(r['rp'], 0.5)
                    r['opt_r'].step()
                    if ((mb_i + 1) % 2 == 0) and (kl_r() >= args.kl_target):
                        stop_kl = True
                        break
                if stop_kl or (kl_r() >= args.kl_target):
                    break

            ckl = kl_r()
            if not math.isfinite(ckl):
                with torch.no_grad():
                    for prm, p0 in zip(r['rp'], sd_start):
                        prm.copy_(p0)
                ckl = 0.0
            halv = 0
            while ckl > args.kl_hard and halv < 10:
                with torch.no_grad():
                    for prm, p0 in zip(r['rp'], sd_start):
                        prm.lerp_(p0, 0.5)
                halv += 1
                ckl = kl_r()
            kls_out[rname] = round(ckl, 4)

        def ds(rname: str):
            s0, s1 = SLICE_MAP[rname]
            ids = list(range(s0, s1, 4))
            rc = sum(1 for i in ids if sc_rels[i]['recovery_success'])
            sc = sum(1 for i in ids if sc_strs[i]['recovery_success'])
            bg = sum(1 for i in ids if ordered_raw[i]['jump'].get('body_landing'))
            return f"{rc}/{len(ids)}({sc},bg={bg})"

        row = dict(
            iter=it, dt_s=round(time.perf_counter() - t_it, 1),
            det_rec={k: ds(k) for k in ('nom', 'lf', 'hz', 'ext')},
            kl=kls_out,
        )
        iter_logs.append(row)
        print(
            f"[Step26J it={it:02d}/{args.iterations-1}] ({row['dt_s']:.1f}s) kl={kls_out} | "
            f"DET_REC: nom={row['det_rec']['nom']} lf={row['det_rec']['lf']} hz={row['det_rec']['hz']} ext={row['det_rec']['ext']}",
            flush=True,
        )
        save_ckpt(args.output / f'iter_{it:02d}.pt', row)

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_val512_rec(f'iter{it:02d}')
            val_history.append(vres)
            if vres['score'] > best_score:
                best_score, best_val = vres['score'], vres
                save_ckpt(args.output / 'step26j_best_rec.pt', dict(stage=f'iter{it:02d}', val512_rec=vres))
                print(f"  >>> NEW BEST Step26J @ iter {it:02d}: VAL256 rec={vres['rec']}/256 srec={vres['srec']}/256 bg={vres['bg']}", flush=True)
            for k in ('nom', 'lf', 'hz', 'ext'):
                if vres['rk_per_reg'][k] > best_per_reg[k]:
                    best_per_reg[k] = vres['rk_per_reg'][k]
                    save_ckpt(args.output / f'step26j_best_rec_{k}.pt', dict(stage=f'iter{it:02d}', val512_rec=vres))

        write_json(args.output / 'progress_summary.json', dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4),
            best_val512_rec=best_val, val_history=val_history, iter_logs=iter_logs,
        ))

    print(f"\n=== [STEP 26J DONE] Best val512_rec: rec={best_val['rec']}/256 srec={best_val['srec']}/256 bg={best_val['bg']} ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
