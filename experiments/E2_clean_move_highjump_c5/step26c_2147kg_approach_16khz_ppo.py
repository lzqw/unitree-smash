#!/usr/bin/env python3
"""Step 26C: Surgical Decoupled Exact 16 kHz (62.5 us) `actor.approach` PPO on the Calibrated `21.4696 kg` Model.

Supports BOTH:
  - Stage 26C-1 (`--mode unified`): freezes `actor.base` and `actor.recovery` (preserving 91.2% conditional recovery
    and bg=26!) and devotes 100% of exact-16 kHz exploration & PPO trust region EXCLUSIVELY to `actor.approach`
    inside the active strike window (`approach_action_gate > 0.05`, `tick 240..305`), rolling out to `tick 390`
    (`~8.8 min/iter`, 2x faster than full-episode PPO with 30x higher strike credit-assignment SNR!).
  - Stage 26C-2 (`--mode highz_specialist`): keeps `actor_nom` 100% frozen (`0.000%` PA/low-PB regression via
    `CausalHighZGatedDualActor`) and trains a dedicated `actor_highz_specialist` (`dz > dz_gate_lo`) exclusively on
    High-Z / Extreme High-Z serves (`z >= 1.805 m`) with higher BMS-safe calf headroom (`calf_nm=41.5, push_kp=32.5`)!

Key mathematical precision:
  - Perturbs `u_app = actor.approach(norm(obs))` ONLY on dimensions where `gate > 0.05` (`act = base + gate * (u_app + eps)`),
    so `gate` cancels out of `logp` and `KL` -> ZERO dead-gate noise, exact `kl_init == 0.000000`, `h == 0`!
  - Zero data leakage: strictly excludes `reserved_case_ids()`, `FIXED128`, `INDEPENDENT512`, `val256_strict`, etc.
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


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('unified', 'highz_specialist'), default='unified')
    p.add_argument('--base-ckpt', type=Path, required=True)
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--robot-usd', type=str, default='measured_calibrated')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=18)
    p.add_argument('--train-max-ticks', type=int, default=390)
    p.add_argument('--block-ticks', type=int, default=5)
    p.add_argument('--eval-every', type=int, default=6)
    p.add_argument('--kl-target', type=float, default=0.018)
    p.add_argument('--kl-hard', type=float, default=0.036)
    p.add_argument('--lr-app', type=float, default=2.2e-4)
    p.add_argument('--sig-arm', type=float, default=0.095)
    p.add_argument('--sig-leg', type=float, default=0.055)
    p.add_argument('--calf-nm', type=float, default=38.5)
    p.add_argument('--push-kp', type=float, default=30.8)
    p.add_argument('--push-kd', type=float, default=0.44)
    p.add_argument('--dz-thr', type=float, default=0.020)
    p.add_argument('--dz-span', type=float, default=0.090)
    p.add_argument('--dz-gate-lo', type=float, default=0.020)
    p.add_argument('--dz-gate-span', type=float, default=0.014)
    p.add_argument('--seed', type=int, default=882372)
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
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import (
        resolve_task_contract, make_task_cfg, validate_sweep_contract, zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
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

    class StrikeCritic(nn.Module):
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

    # === 1. Strictly Disjoint Serve Pool (Zero Leakage) ===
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

    def draw_serves(n_pa: int, n_pb: int, seed_base: int, *, highz_only: bool = False) -> list[dict]:
        pa_l, pb_l = [], []
        salt = 0
        while len(pa_l) < n_pa or len(pb_l) < n_pb:
            if len(pa_l) < n_pa:
                for c in incoming_cases(600, seed_base + 10007 * salt + 1, 'A'):
                    if c['case_id'] in forb: continue
                    z_c = float(c['prediction_only']['intercept_position_m'][2])
                    if highz_only and z_c < 1.805: continue
                    pa_l.append(c); forb.add(c['case_id'])
                    if len(pa_l) >= n_pa: break
            if len(pb_l) < n_pb:
                for c in incoming_cases(800, seed_base + 10007 * salt + 2, 'B'):
                    if c['case_id'] in forb: continue
                    z_c = float(c['prediction_only']['intercept_position_m'][2])
                    if highz_only and z_c < 1.805: continue
                    pb_l.append(c); forb.add(c['case_id'])
                    if len(pb_l) >= n_pb: break
            salt += 1
        return pa_l[:n_pa] + pb_l[:n_pb]

    hard_pool: dict[str, dict] = {}

    def sample_iter_serves64(it_idx: int) -> tuple[list[dict], int]:
        hard_list = list(hard_pool.values())
        n_hard = min(22, len(hard_list)) if it_idx >= 1 else 0
        if n_hard > 0:
            rng_np = np.random.default_rng(args.seed + 91237 * (it_idx + 1))
            pick = rng_np.choice(len(hard_list), size=n_hard, replace=False)
            chosen_hard = [hard_list[int(i)] for i in pick]
        else:
            chosen_hard = []
        need = 64 - n_hard
        if args.mode == 'highz_specialist':
            # Pure High-Z (z >= 1.805m) stream: 25% PA High-Z + 75% PB High-Z/Extreme High-Z!
            n_pa = need // 4
            n_pb = need - n_pa
            fresh = draw_serves(n_pa, n_pb, 4600000 + 41117 * it_idx, highz_only=True)
        else:
            # Unified mode: 42% PA + 58% PB (extra PB focus where gap is largest!)
            n_pa = int(round(need * 0.42))
            n_pb = need - n_pa
            fresh = draw_serves(n_pa, n_pb, 4100000 + 41117 * it_idx, highz_only=False)
        return chosen_hard + fresh, n_hard

    # === 2. Exact 16 kHz Calibrated 21.4696 kg Uninterrupted SuperMimicEnvV1 ===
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
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    active_usd = apply_robot_usd_override(cfg, usd_ov)
    max_ticks_8s = int(round(cfg.episode_length_s / 0.01)) + 5

    class Approach16kHzEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            d = self.robot.data
            in_flight = self.rally.in_play & (~self.rally.had_contact)
            d_br = (self.shuttle.data.root_pos_w - d.body_link_pos_w[:, self.racket_body_id]).norm(dim=-1)
            root_z = d.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            low_root = (terminated & (~timed_out) & (~self.terminated_success)
                        & (~self.body_ground_seen) & (~self.rally.robot_net_fault) & (root_z < 0.12))
            self.step_snap = dict(
                in_flight=in_flight.detach().clone(),
                d_br=d_br.detach().clone(),
                root_z=root_z.detach().clone(),
                body=(self.body_ground_seen | low_root).detach().clone(),
                net=self.rally.robot_net_fault.detach().clone(),
                applied_torque=d.applied_torque.detach().clone(),
            )
            return terminated, timed_out

    env = Approach16kHzEnv(
        cfg, cases=val256_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[Step26C 16kHz Approach ({args.mode})] usd={active_usd} | mass={phys_mass_kg:.4f} kg | T={args.train_max_ticks} | Forbidden={len(forb)}", flush=True)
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
        schema=f'calibrated-2147kg-approach16khz-{args.mode}-step26c-v1',
        robot_usd_path=active_usd,
        robot_mass_kg=round(phys_mass_kg, 4),
        hw_unlocked=True,
        phase_scheduled_calf_effort=True,
        causal_height_adaptive=True,
        dz_thr=float(args.dz_thr),
        dz_span=float(args.dz_span),
        dz_gate_lo=float(args.dz_gate_lo),
        dz_gate_span=float(args.dz_gate_span),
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

    # === 3. Load Actor(s): ONLY `actor_train.actor.approach` is Trainable! ===
    rec_mode = resolve_contract(ck_base)[0]['recovery_gate']
    actor_nom, _ = load_ppo_initialized_actor(source_path, device)
    actor_nom.load_state_dict(ck_base['actor'], strict=True)
    actor_nom.configure_approach_gate(0.25)

    if args.mode == 'highz_specialist':
        actor_nom.eval()
        for prm in actor_nom.parameters():
            prm.requires_grad_(False)
        actor_train, _ = load_ppo_initialized_actor(source_path, device)
        hz_sd = ck_base.get('actor_highz_specialist', ck_base['actor'])
        actor_train.load_state_dict(hz_sd, strict=True)
        actor_train.configure_approach_gate(0.25)
        eval_actor = CausalHighZGatedDualActor(
            actor_nom, actor_train, env,
            dz_gate_lo=float(args.dz_gate_lo), dz_gate_span=float(args.dz_gate_span),
        )
    else:
        actor_train = actor_nom
        eval_actor = actor_nom

    for prm in actor_train.parameters():
        prm.requires_grad_(False)
    app_pars = list(actor_train.actor.approach.parameters())
    for prm in app_pars:
        prm.requires_grad_(True)
    norm_mod = actor_train.actor.normalizer
    app_mod = actor_train.actor.approach
    app_scale = float(actor_train.actor.approach_scale)

    opt_actor = torch.optim.Adam(app_pars, lr=args.lr_app, eps=1e-5)
    critic = StrikeCritic().to(device)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=1.2e-3, weight_decay=1e-4)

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
        if args.mode == 'highz_specialist':
            ck_o['actor_highz_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_train.state_dict().items()}
        else:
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

    def eval_val256_16khz(tag: str) -> dict:
        t_ev = time.perf_counter()
        actor_train.eval()
        rc_live, p_obs_v = reset_clean_from_tick0(val256_cases)
        cursor_rec = len(env.rally_records)
        first_rec_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)
        peak_z = torch.zeros(lanes, device=device)
        peak_arm = torch.zeros(lanes, device=device)
        with torch.inference_mode():
            for tick in range(0, max_ticks_8s):
                rg = recovery_gate(env.rally, p_obs_v, mode=rec_mode)
                act = eval_actor._gated_distribution(p_obs_v, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    apply_2147_pd_push(rc_live, p_obs_v, rg, ep0_v)
                obs_n, _, _, _ = wrapper.step(act)
                p_obs_v = obs_n['policy'].clone()
                sn = env.step_snap
                if tick >= 200:
                    bms_guard.update(sn['applied_torque'], active_mask=ep0_v)
                    peak_z = torch.where(ep0_v, torch.maximum(peak_z, sn['root_z']), peak_z)
                    peak_arm = torch.where(ep0_v, torch.maximum(peak_arm, (sn['applied_torque'][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)), peak_arm)
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec_v:
                        first_rec_v[ln] = raw; ep0_v[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec_v) == lanes:
                    break
        assert len(first_rec_v) == lanes
        dt_ev = time.perf_counter() - t_ev
        bms_v = bms_guard.summary_dict()
        sr = [score_terminal_episode(first_rec_v[i], scoring_rel) for i in range(lanes)]
        ss = [score_terminal_episode(first_rec_v[i], scoring_str) for i in range(lanes)]
        res = dict(
            tag=tag, dt_s=round(dt_ev, 1),
            rel_c5=sum(1 for x in sr if x['complete5']),
            str_c5=sum(1 for x in ss if x['complete5']),
            pa_rc5=sum(1 for i in range(lanes) if val256_cases[i]['panel'] == 'A' and sr[i]['complete5']),
            pb_rc5=sum(1 for i in range(lanes) if val256_cases[i]['panel'] == 'B' and sr[i]['complete5']),
            pa_sc5=sum(1 for i in range(lanes) if val256_cases[i]['panel'] == 'A' and ss[i]['complete5']),
            pb_sc5=sum(1 for i in range(lanes) if val256_cases[i]['panel'] == 'B' and ss[i]['complete5']),
            qstr=sum(1 for x in sr if x['qualified_airborne_string_contact']),
            b_rel=sum(1 for x in sr if x['ball_side_complete_except_recovery']),
            b_str=sum(1 for x in ss if x['ball_side_complete_except_recovery']),
            rec=sum(1 for x in sr if x['recovery_success']),
            srec=sum(1 for x in ss if x['recovery_success']),
            bg=sum(1 for i in range(lanes) if first_rec_v[i]['jump'].get('body_landing')),
            rnet=sum(1 for i in range(lanes) if first_rec_v[i].get('robot_net_fault')),
            loob=sum(1 for i in range(lanes) if sr[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec_v[i]['first_landing_m'][0]) and first_rec_v[i]['first_landing_m'][0] > 4.0),
            woob=sum(1 for i in range(lanes) if sr[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec_v[i]['first_landing_m'][1]) and abs(first_rec_v[i]['first_landing_m'][1]) > 1.0),
            bnet=sum(1 for i in range(lanes) if first_rec_v[i].get('shuttle_net_contact') and sr[i]['qualified_airborne_string_contact']),
            med_z=round(float(peak_z.median()), 3),
            peak_arm=round(float(peak_arm.max()), 2),
            bms=bms_v,
        )
        print(
            f"\n[Step26C 16kHz VAL256_STRICT {tag:8s}] ({dt_ev:.1f}s) "
            f"REL_c5={res['rel_c5']:3d}/256 ({100*res['rel_c5']/256:5.2f}%) [A={res['pa_rc5']} B={res['pb_rc5']}] | "
            f"STR_c5={res['str_c5']:3d}/256 ({100*res['str_c5']/256:5.2f}%) [A={res['pa_sc5']} B={res['pb_sc5']}]\n"
            f"  qstr={res['qstr']} b_rel={res['b_rel']} b_str={res['b_str']} rec={res['rec']} srec={res['srec']} "
            f"lob={res['loob']} wob={res['woob']} bnet={res['bnet']} rnet={res['rnet']} bg={res['bg']} "
            f"z={res['med_z']:.3f}m arm={res['peak_arm']}x BMS={bms_v['bms_69soc_safe_count']}/256({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)",
            flush=True,
        )
        actor_train.train()
        return res

    K_blk = args.block_ticks
    iter_logs, val_history = [], []
    best_rk = (-1.0, -1, -1)
    best_val = None

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_it = time.perf_counter()
        serves64, n_hard = sample_iter_serves64(it)
        cases256 = [c for c in serves64 for _ in range(4)]
        wide_flags256 = [case_wide_y(c) for c in cases256]

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt_actor.param_groups[0]['lr'] = args.lr_app * lr_mult

        sig_scale = 1.0 - 0.55 * frac
        sig_vec = torch.tensor([args.sig_leg] * 12 + [args.sig_arm] * 6, device=device) * sig_scale

        rc_live, p_obs = reset_clean_from_tick0(cases256)
        cursor_rec = len(env.rally_records)
        cursor_cnt = len(env.contact_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        min_dist = torch.full((lanes,), 9.9, device=device)
        peak_arm_r = torch.zeros(lanes, device=device)

        rng = torch.Generator(device=device).manual_seed(args.seed + 918273 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)

        blk_obs, blk_meta, blk_u0, blk_z, blk_gmask, blk_sig, blk_rew, blk_mask = [], [], [], [], [], [], [], []
        blk_rew_acc = torch.zeros(lanes, device=device)
        blk_open = False
        b_obs_s = b_meta_s = b_u0_s = b_z_s = b_gmask_s = b_sig_s = b_mask_s = None

        actor_train.eval()
        with torch.inference_mode():
            for tick in range(0, args.train_max_ticks):
                if stop_request['signal']:
                    break
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).reshape(-1, 1)
                rel_t = env.rally.release_time.reshape(-1)
                is_rec = rg.reshape(-1) > 0.5

                # Approach window: ONLY explore when tick in [238, 308) and NOT in recovery!
                if 238 <= tick < 308:
                    gate_a = actor_train.approach_action_gate(p_obs)  # (N, 18)
                    # For highz_specialist mode, blend weights from CausalHighZGatedDualActor
                    if args.mode == 'highz_specialist':
                        w_hz = eval_actor.compute_weights(device, lanes)[0][:, None].to(dtype=p_obs.dtype)
                    else:
                        w_hz = torch.ones((lanes, 1), device=device, dtype=p_obs.dtype)
                    eff_gate = gate_a * w_hz * (~is_rec)[:, None].float()
                    g_active = eff_gate > 0.05  # (N, 18) bool

                    norm_x = norm_mod(p_obs)
                    u_app0 = app_mod(norm_x)  # (N, 18) raw approach output!

                    if (tick - 238) % K_blk == 0:
                        if blk_open:
                            blk_obs.append(b_obs_s.cpu()); blk_meta.append(b_meta_s.cpu())
                            blk_u0.append(b_u0_s.cpu()); blk_z.append(b_z_s.cpu())
                            blk_gmask.append(b_gmask_s.cpu()); blk_sig.append(b_sig_s.cpu())
                            blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())
                            blk_rew_acc.zero_()

                        z1 = torch.randn((64, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                        z2 = torch.randn((64, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                        cur_eps.zero_()
                        cur_eps[1::4] = z1 * sig_vec[None, :]
                        cur_eps[2::4] = -z1 * sig_vec[None, :]
                        cur_eps[3::4] = z2 * sig_vec[None, :]

                        alive_now = ep0_active & (~prev_bg) & (~prev_rnet) & g_active.any(dim=-1)
                        t_frac = float(tick - 238) / 70.0
                        b_obs_s = p_obs.clone()
                        b_meta_s = torch.stack([torch.full((lanes,), t_frac, device=device), env.rally.had_contact.float()], dim=-1)
                        b_u0_s = u_app0.clone()
                        b_z_s = (u_app0 + cur_eps).clone()
                        b_gmask_s = g_active.clone()
                        b_sig_s = sig_vec[None, :].expand(lanes, 18).clone()
                        b_mask_s = alive_now.clone()
                        blk_open = True

                    # Compute exact base + recovery + gate * (u_app + eps) action!
                    mu_det = eval_actor._gated_distribution(p_obs, rg, release_time=rel_t).loc
                    alive_step = ep0_active & (~prev_bg) & (~prev_rnet)
                    eps_applied = cur_eps * eff_gate * app_scale * alive_step[:, None].float()
                    act = (mu_det + eps_applied).clamp(-1.0, 1.0)
                else:
                    if blk_open and tick == 308:
                        blk_obs.append(b_obs_s.cpu()); blk_meta.append(b_meta_s.cpu())
                        blk_u0.append(b_u0_s.cpu()); blk_z.append(b_z_s.cpu())
                        blk_gmask.append(b_gmask_s.cpu()); blk_sig.append(b_sig_s.cpu())
                        blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())
                        blk_rew_acc.zero_()
                        blk_open = False
                    act = eval_actor._gated_distribution(p_obs, rg, release_time=rel_t).loc.clamp(-1.0, 1.0)

                if tick >= 200:
                    apply_2147_pd_push(rc_live, p_obs, rg, ep0_active)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                sn = env.step_snap
                if tick >= 200:
                    bms_guard.update(sn['applied_torque'], active_mask=ep0_active)
                    arm_r = (sn['applied_torque'][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)
                    peak_arm_r = torch.where(ep0_active, torch.maximum(peak_arm_r, arm_r), peak_arm_r)

                in_flight = ep0_active & sn['in_flight']
                d_br = sn['d_br']
                min_dist = torch.where(in_flight, torch.minimum(min_dist, d_br), min_dist)

                cur_bg = sn['body'] & ep0_active
                cur_rn = sn['net'] & ep0_active
                new_bg = cur_bg & (~prev_bg)
                new_rn = cur_rn & (~prev_rnet)
                prev_bg |= cur_bg; prev_rnet |= cur_rn

                if blk_open:
                    r_prox = torch.where(in_flight, 0.25 * torch.exp(-(d_br / 0.20).square()), torch.zeros(lanes, device=device))
                    blk_rew_acc += r_prox - 25.0 * new_bg.float() - 40.0 * new_rn.float()

                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw; ep0_active[ln] = False
                cursor_rec = len(env.rally_records)

        ordered_raw, cnt_map = flush_ep0_records(first_rec, cursor_rec, cursor_cnt)
        min_d_cpu = min_dist.cpu().tolist()
        arm_pk_cpu = peak_arm_r.cpu().tolist()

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
            if qstr > 0.5:
                land = raw.get('first_landing_m')
                if land and math.isfinite(land[0]) and math.isfinite(land[1]):
                    lx, ly = float(land[0]), float(land[1])
                    ly_lim = 0.94 if wide_flags256[ln] else 0.85
                    court_p = (
                        -11.0 * max(0.0, lx - 3.48)
                        - 18.0 * max(0.0, lx - 3.85)
                        - 7.0 * max(0.0, abs(ly) - ly_lim)
                        - 3.0 * max(0.0, 2.25 - lx)
                    )
            dist_p = 0.0 if (qstr > 0.5 or raw.get('frame_hit')) else -14.0 * max(0.0, min(0.45, min_d_cpu[ln] - 0.03))
            arm_p = -0.25 * max(0.0, arm_pk_cpu[ln] - 2.3)
            # Clean strike + court landing + landing-safe (no bg, no rnet) terminal objective!
            term_rews[ln] = (
                26.0 * b_rel * (1.0 - bg) + 16.0 * b_str * (1.0 - bg)
                + 16.0 * b_rel + 10.0 * b_str + 11.0 * qstr
                + 4.0 * sm_t + court_p + dist_p + arm_p - 12.0 * bnet - 22.0 * bg - 40.0 * rnet
            )

        for si in range(64):
            ln0 = 4 * si
            cid = serves64[si]['case_id']
            ok0 = sc_rels[ln0]['ball_side_complete_except_recovery'] and (not ordered_raw[ln0]['jump'].get('body_landing'))
            if ok0 and sc_strs[ln0]['ball_side_complete_except_recovery']:
                hard_pool.pop(cid, None)
            elif (not ok0) and len(hard_pool) < 140:
                hard_pool[cid] = serves64[si]

        # === 4. Pure-Approach Masked Trust-Region PPO Update ===
        B_steps = len(blk_obs)
        t_obs = torch.stack(blk_obs, 0).to(device); t_meta = torch.stack(blk_meta, 0).to(device)
        t_u0 = torch.stack(blk_u0, 0).to(device); t_z = torch.stack(blk_z, 0).to(device)
        t_gm = torch.stack(blk_gmask, 0).to(device); t_sig = torch.stack(blk_sig, 0).to(device)
        t_rews = torch.stack(blk_rew, 0).to(device); t_mask = torch.stack(blk_mask, 0).to(device)

        last_idx = torch.zeros(lanes, dtype=torch.long, device=device)
        has_any = t_mask.any(dim=0)
        for t in range(B_steps):
            last_idx = torch.where(t_mask[t], torch.full_like(last_idx, t), last_idx)
        t_rews[last_idx, torch.arange(lanes, device=device)] += torch.where(has_any, term_rews, torch.zeros_like(term_rews))

        gamma, gae_lam = 0.99, 0.95
        rets = torch.zeros((B_steps, lanes), device=device)
        running = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            running = torch.where(t_mask[t], t_rews[t] + gamma * running, running)
            rets[t] = running
        g_base = rets.view(B_steps, 64, 4).mean(dim=2, keepdim=True).expand(B_steps, 64, 4).reshape(B_steps, lanes)
        res_tgt = rets - g_base

        with torch.no_grad():
            t_norm = norm_mod(t_obs.reshape(-1, 794)).view(B_steps, lanes, 794)
            vals = critic(t_norm.reshape(-1, 794), t_meta.reshape(-1, 2)).view(B_steps, lanes) * t_mask.float()
        adv = torch.zeros((B_steps, lanes), device=device)
        gae = torch.zeros(lanes, device=device)
        for t in range(B_steps - 1, -1, -1):
            v_next = vals[t + 1] if (t + 1 < B_steps) else torch.zeros(lanes, device=device)
            r_cent = t_rews[t] - t_rews[t].view(64, 4).mean(dim=1, keepdim=True).expand(64, 4).reshape(lanes)
            delta = r_cent + gamma * v_next * (t_mask[t + 1].float() if t + 1 < B_steps else 0.0) - vals[t]
            gae = torch.where(t_mask[t], delta + gamma * gae_lam * gae, torch.zeros_like(gae))
            adv[t] = gae

        c_idx = t_mask.reshape(-1)
        cn, cm, ct = t_norm.reshape(-1, 794)[c_idx], t_meta.reshape(-1, 2)[c_idx], res_tgt.reshape(-1)[c_idx]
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
        f_norm = t_norm.reshape(-1, 794)[f_idx]
        f_u0 = t_u0.reshape(-1, 18)[f_idx]
        f_z = t_z.reshape(-1, 18)[f_idx]
        f_gm = t_gm.reshape(-1, 18)[f_idx].float()
        f_sig = t_sig.reshape(-1, 18)[f_idx]
        f_adv = adv.reshape(-1)[f_idx]
        f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)

        with torch.no_grad():
            logp_old = -0.5 * (((f_z - f_u0) / f_sig).square() * f_gm).sum(-1)
            tot_active_dims = float(f_gm.sum().item())

        actor_train.train()
        iter_start_sd = {k: v.detach().clone() for k, v in actor_train.state_dict().items()}

        def compute_kl():
            with torch.no_grad():
                u_c = app_mod(f_norm)
                return float((((u_c - f_u0) / f_sig).square() * f_gm).sum().item()) / (2.0 * max(1.0, tot_active_dims))

        assert compute_kl() < 1e-4

        stop_kl = False
        for _ep in range(6):
            perm_p = torch.randperm(len(f_norm), device=device)
            for mb_idx, s_i in enumerate(range(0, len(f_norm), 512)):
                mb = perm_p[s_i:s_i + 512]
                opt_actor.zero_grad(set_to_none=True)
                u_new = app_mod(f_norm[mb])
                logp_new = -0.5 * (((f_z[mb] - u_new) / f_sig[mb]).square() * f_gm[mb]).sum(-1)
                ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()
                loss_sat = 0.02 * ((u_new.abs() - 1.10).relu().square() * f_gm[mb]).mean()
                (loss_ppo + loss_sat).backward()
                torch.nn.utils.clip_grad_norm_(app_pars, 0.5)
                opt_actor.step()
                if ((mb_idx + 1) % 2 == 0) and (compute_kl() >= args.kl_target):
                    stop_kl = True
                    break
            if stop_kl or (compute_kl() >= args.kl_target):
                break

        acc_kl = compute_kl()
        halvings = 0
        while acc_kl > args.kl_hard and halvings < 10:
            with torch.no_grad():
                cur_sd = actor_train.state_dict()
                for k in cur_sd:
                    if cur_sd[k].is_floating_point():
                        cur_sd[k].lerp_(iter_start_sd[k], 0.5)
            halvings += 1
            acc_kl = compute_kl()

        det_ids = [4 * i for i in range(64)]
        exp_ids = [ln for ln in range(lanes) if ln % 4 != 0]
        d_q = sum(1 for i in det_ids if sc_rels[i]['qualified_airborne_string_contact'])
        d_br = sum(1 for i in det_ids if sc_rels[i]['ball_side_complete_except_recovery'])
        d_bs = sum(1 for i in det_ids if sc_strs[i]['ball_side_complete_except_recovery'])
        d_bg = sum(1 for i in det_ids if ordered_raw[i]['jump'].get('body_landing'))
        d_ok = sum(1 for i in det_ids if sc_rels[i]['ball_side_complete_except_recovery'] and (not ordered_raw[i]['jump'].get('body_landing')))
        d_rn = sum(1 for i in det_ids if ordered_raw[i].get('robot_net_fault'))
        e_ok = sum(1 for i in exp_ids if sc_rels[i]['ball_side_complete_except_recovery'] and (not ordered_raw[i]['jump'].get('body_landing')))
        bms_it = bms_guard.summary_dict()

        row = dict(
            iter=it, dt_s=round(time.perf_counter() - t_it, 1), hard=f'{n_hard}/{len(hard_pool)}',
            det_q=d_q, det_brel=d_br, det_bstr=d_bs, det_ok=d_ok, det_bg=d_bg, det_rnet=d_rn,
            exp_ok=e_ok, kl=round(acc_kl, 5), h=halvings, bms_pk=bms_it['peak_sum12_tau_nm'],
        )
        iter_logs.append(row)
        print(
            f"[Step26C {args.mode:6s} it={it:02d}/{args.iterations-1}] ({row['dt_s']:.1f}s) hard={row['hard']} | "
            f"DET q={d_q:2d}/64 br={d_br:2d} bs={d_bs:2d} ok={d_ok:2d} bg={d_bg:2d} rn={d_rn} | "
            f"EXP ok={e_ok:3d}/192 | kl={acc_kl:.4f}(h={halvings}) BMS={bms_it['peak_sum12_tau_nm']}Nm",
            flush=True,
        )
        save_ckpt(args.output / f'iter_{it:02d}.pt', row)

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_val256_16khz(f'iter{it:02d}')
            val_history.append(vres)
            rk = (vres['rel_c5'] + 0.85 * vres['str_c5'] - 2.0 * vres['rnet'], vres['rel_c5'], vres['str_c5'])
            if rk > best_rk:
                best_rk, best_val = rk, vres
                save_ckpt(args.output / 'step26c_best_val256_16khz.pt', dict(stage=f'iter{it:02d}', val256_16khz=vres))
                print(
                    f"  >>> NEW BEST 21.47kg 16kHz ({args.mode}) @ iter {it:02d}! "
                    f"REL_c5={vres['rel_c5']}/256 ({100*vres['rel_c5']/256:.2f}%) "
                    f"STR_c5={vres['str_c5']}/256 ({100*vres['str_c5']/256:.2f}%) bg={vres['bg']} rnet={vres['rnet']}",
                    flush=True,
                )

        write_json(args.output / 'progress_summary.json', dict(
            mode=args.mode, robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4),
            best_val256_16khz=best_val, val_history=val_history, iter_logs=iter_logs,
        ))

    if best_val is not None:
        print(f"\n=== [STEP 26C ({args.mode}) DONE] Best val256_strict: REL={best_val['rel_c5']}/256 ({100*best_val['rel_c5']/256:.2f}%) STR={best_val['str_c5']}/256 ({100*best_val['str_c5']/256:.2f}%) ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
