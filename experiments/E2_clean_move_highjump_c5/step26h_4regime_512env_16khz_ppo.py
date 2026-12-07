#!/usr/bin/env python3
"""Step 26H: Single-Process 512-Env Simultaneous 4-Regime Exact 16 kHz (62.5 us) Complete5 PPO
on Calibrated 21.4696 kg USD (`Go2_Piper_measured_calibrated.usda`).

Co-optimizes ALL FOUR causal regimes simultaneously in ONE 512-env 16 kHz process (~10 min/iter):
  - Lanes   0..159 (40 serves x 4): `actor_nom`                (z<=1.820, y<0.080, ft>0.720 -> w_hz==0, w_lf==0)
  - Lanes 160..287 (32 serves x 4): `actor_lf_specialist`      (y>=0.095 or ft<=0.706, z<=1.820 -> w_hz==0, w_lf>0.15)
  - Lanes 288..399 (28 serves x 4): `actor_highz_specialist`   (1.834<=z<=1.848 -> w_hz>0.15, w_ext==0)
  - Lanes 400..511 (28 serves x 4): `actor_ext_highz_specialist` (z>=1.856 -> w_hz>0.50, w_ext>0.15)

Exact decoupled update order (`ext -> hz -> lf -> nom`) + exact elementwise `(jmask_rec, jmask_app, jmask_base)`
guarantees `kl_init == 0.000000` on ALL 12 submodules while polishing 16 kHz thin-string bounce & recovery!
Also saves per-regime peak checkpoints (`best_combined`, `best_nom`, `best_lf`, `best_hz`, `best_ext`) for
zero-loss peak stitching via `step26e_merge_regimes.py`.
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


def case_wide_y(case_dict: dict) -> bool:
    ip = case_dict.get('prediction_only', {}).get('intercept_position_m', [0.0, 0.0, 0.0])
    return abs(float(ip[1])) >= 0.110


def build_block_starts(t_start: int = 195, t_end: int = 430) -> set[int]:
    starts = set()
    t = t_start
    while t < t_end:
        starts.add(t)
        if t < 205:
            t = 205
        elif t < 245:
            t += 10
        elif t < 305:
            t += 5
        else:
            t += 10
    return starts


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-ckpt', type=Path, required=True)
    p.add_argument('--v33d-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt'))
    p.add_argument('--v37-ckpt', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/v37_widey_relax_realphysx_approach_wm/v37_grand_champion.pt'))
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--robot-usd', type=str, default='measured_calibrated')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=16)
    p.add_argument('--train-max-ticks', type=int, default=430)
    p.add_argument('--eval-every', type=int, default=4)
    p.add_argument('--eval-init', action='store_true', help='Run exact 16 kHz VAL512 eval before iter 00')
    p.add_argument('--freeze-base', action='store_true', help='Freeze base modules and train approach+recovery only')
    p.add_argument('--seed', type=int, default=882972)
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

    class TemporalCritic(nn.Module):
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
    p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
    val_rec_p = Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json')

    assert sha256_file(args.v33d_ckpt) == 'a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b'
    assert sha256_file(args.v37_ckpt) == 'db542764bf76cfb9038386f20d21ebf6512efe035a2aade986b322263239944d'
    usd_ov = resolve_robot_usd_override(args.robot_usd)
    assert usd_ov is not None

    # === 1. Strictly Disjoint Eval & Training Serve Pools ===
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

    def draw_nom(need: int, seed_base: int) -> list[dict]:
        n_pa = int(round(need * 0.30))
        n_rt = int(round(need * 0.25))
        n_lo = need - n_pa - n_rt
        pa_l = draw_bucket(
            lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.820
            and float(c['prediction_only']['intercept_position_m'][1]) < 0.080
            and float(c['prediction_only']['flight_time_s']) > 0.720,
            n_pa, seed_base + 11, panels=('A',),
        )
        rt_l = draw_bucket(
            lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.820
            and float(c['prediction_only']['intercept_position_m'][1]) <= -0.095
            and float(c['prediction_only']['flight_time_s']) > 0.720,
            n_rt, seed_base + 23, panels=('B',),
        )
        lo_l = draw_bucket(
            lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.798
            and float(c['prediction_only']['intercept_position_m'][1]) < 0.080
            and float(c['prediction_only']['flight_time_s']) > 0.720,
            n_lo, seed_base + 37, panels=('B', 'A'),
        )
        return pa_l + rt_l + lo_l

    def draw_lf(need: int, seed_base: int) -> list[dict]:
        n_lt = need // 2
        n_fa = need - n_lt
        lt_l = draw_bucket(
            lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.820
            and float(c['prediction_only']['intercept_position_m'][1]) >= 0.095,
            n_lt, seed_base + 41, panels=('B',),
        )
        fa_l = draw_bucket(
            lambda c: float(c['prediction_only']['intercept_position_m'][2]) <= 1.820
            and float(c['prediction_only']['flight_time_s']) <= 0.706,
            n_fa, seed_base + 53, panels=('B', 'A'),
        )
        return lt_l + fa_l

    def draw_hz(need: int, seed_base: int) -> list[dict]:
        return draw_bucket(
            lambda c: 1.834 <= float(c['prediction_only']['intercept_position_m'][2]) <= 1.848,
            need, seed_base + 67, panels=('B', 'A'),
        )

    def draw_ext(need: int, seed_base: int) -> list[dict]:
        return draw_bucket(
            lambda c: float(c['prediction_only']['intercept_position_m'][2]) >= 1.856,
            need, seed_base + 79, panels=('B',),
        )

    # Extra 256 disjoint stress eval serves (64 each regime) evaluated FREE alongside val256_strict!
    ex_nom64 = draw_nom(64, 9810001)
    ex_lf64 = draw_lf(64, 9820001)
    ex_hz64 = draw_hz(64, 9830001)
    ex_ext64 = draw_ext(64, 9840001)
    eval512_cases = val256_cases + ex_nom64 + ex_lf64 + ex_hz64 + ex_ext64
    assert len(eval512_cases) == 512

    hard_pools = {k: {} for k in ('nom', 'lf', 'hz', 'ext')}

    def sample_reg(name: str, need: int, draw_fn, it_idx: int, seed_base: int) -> tuple[list[dict], int]:
        hl = list(hard_pools[name].values())
        n_h = min(max(6, need // 3), len(hl)) if it_idx >= 1 else 0
        if n_h > 0:
            rng_np = np.random.default_rng(args.seed + seed_base + 91237 * (it_idx + 1))
            pick = rng_np.choice(len(hl), size=n_h, replace=False)
            ch = [hl[int(i)] for i in pick]
        else:
            ch = []
        fr = draw_fn(need - n_h, seed_base + 41117 * it_idx)
        return ch + fr, n_h

    # === 2. Build 512-Env Exact 16 kHz Calibrated 21.4696 kg Env ===
    ck_base = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    mc_cfg = copy.deepcopy(ck_base['metadata'].get('causal_highz_dual') or ck_base['metadata'].get('t2_30nm_complete5') or {})
    mc_cfg['schema'] = 'calibrated-2147kg-4regime-16khz-step26h-v1'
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
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    active_usd = apply_robot_usd_override(cfg, usd_ov)
    max_ticks_8s = int(round(cfg.episode_length_s / 0.01)) + 5

    class Quad512Env16kHz(SuperMimicEnvV1, FrozenPanelEnv):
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
            in_flight = self.rally.in_play & (~self.rally.had_contact)
            d_br = (self.shuttle.data.root_pos_w - d.body_link_pos_w[:, self.racket_body_id]).norm(dim=-1)
            r = self.contact_recovery
            low_root = (terminated & (~timed_out) & (~self.terminated_success)
                        & (~self.body_ground_seen) & (~self.rally.robot_net_fault) & (root_z < 0.12))
            self.step_snap = dict(
                roll=roll.detach().clone(), pitch=pitch.detach().clone(), root_z=root_z.detach().clone(),
                lin_v=lin_v.detach().clone(), ang_v=ang_v.detach().clone(),
                jvel_leg=jvel_leg.detach().clone(), jvel_all=jvel_all.detach().clone(),
                n_feet=n_feet.detach().clone(), in_flight=in_flight.detach().clone(), d_br=d_br.detach().clone(),
                strict_s=r.longest_stable.detach().clone(), relaxed_s=r.relaxed_longest.detach().clone(),
                body=self.body_ground_seen.detach().clone(), net=self.rally.robot_net_fault.detach().clone(),
                low_root=low_root.detach().clone(), applied_torque=d.applied_torque.detach().clone(),
            )
            return terminated, timed_out

    env = Quad512Env16kHz(
        cfg, cases=eval512_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(
        f"[Step26H 512-env 4-Regime 16kHz] usd={active_usd} | mass={phys_mass_kg:.4f} kg | "
        f"calf={mc_cfg.get('calf_nm')}Nm kp={mc_cfg.get('push_kp')} freeze_base={args.freeze_base} | Forbidden={len(forb)}",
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

    # === 3. Load 4-Regime CausalHighZGatedDualActor ===
    rec_mode = resolve_contract(ck_base)[0]['recovery_gate']

    def load_act(key_name: str, lr_b: float, lr_a: float, lr_r: float):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck_base.get(key_name, ck_base['actor']), strict=True)
        a.configure_approach_gate(0.25)
        for prm in a.parameters():
            prm.requires_grad_(False)
        bp = list(a.actor.base.parameters())
        ap = list(a.actor.approach.parameters())
        rp = list(a.actor.recovery.parameters())
        for prm in ap + rp:
            prm.requires_grad_(True)
        if not args.freeze_base:
            for prm in bp:
                prm.requires_grad_(True)
        return dict(
            actor=a, bp=bp, ap=ap, rp=rp,
            opt_b=torch.optim.Adam(bp, lr=lr_b, eps=1e-5),
            opt_a=torch.optim.Adam(ap, lr=lr_a, eps=1e-5),
            opt_r=torch.optim.Adam(rp, lr=lr_r, eps=1e-5),
            lr_b0=lr_b, lr_a0=lr_a, lr_r0=lr_r,
            critic=TemporalCritic().to(device),
        )

    regs = {
        'nom': load_act('actor', 8.0e-5, 2.0e-4, 1.3e-4),
        'lf':  load_act('actor_lf_specialist', 1.2e-4, 2.4e-4, 1.5e-4),
        'hz':  load_act('actor_highz_specialist', 1.0e-4, 2.2e-4, 1.4e-4),
        'ext': load_act('actor_ext_highz_specialist', 1.4e-4, 2.6e-4, 1.6e-4),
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

    zs_v = [float(c['prediction_only']['intercept_position_m'][2]) for c in val256_cases]
    ys_v = [float(c['prediction_only']['intercept_position_m'][1]) for c in val256_cases]
    fts_v = [float(c['prediction_only']['flight_time_s']) for c in val256_cases]

    def eval_val512_16khz(tag: str) -> dict:
        t_ev = time.perf_counter()
        for r in regs.values():
            r['actor'].eval()
        rc_live, p_obs_v = reset_clean_from_tick0(eval512_cases)
        cursor_rec = len(env.rally_records)
        first_rec_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)
        peak_z = torch.zeros(lanes, device=device)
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

        def bc(idxs):
            return (
                sum(1 for i in idxs if sr[i]['complete5']),
                sum(1 for i in idxs if ss[i]['complete5']),
                sum(1 for i in idxs if first_rec_v[i]['jump'].get('body_landing')),
            )

        lo_r, lo_s, lo_b = bc([i for i in range(256) if zs_v[i] <= 1.800])
        nm_r, nm_s, nm_b = bc([i for i in range(256) if 1.800 < zs_v[i] <= 1.832])
        md_r, md_s, md_b = bc([i for i in range(256) if 1.832 < zs_v[i] <= 1.860])
        ex_r, ex_s, ex_b = bc([i for i in range(256) if zs_v[i] > 1.860])
        lt_r, lt_s, lt_b = bc([i for i in range(256) if ys_v[i] >= 0.100])
        rt_r, rt_s, _ = bc([i for i in range(256) if ys_v[i] <= -0.100])
        fa_r, fa_s, fa_b = bc([i for i in range(256) if fts_v[i] <= 0.720])
        xnm_r, xnm_s, _ = bc(list(range(256, 320)))
        xlf_r, xlf_s, _ = bc(list(range(320, 384)))
        xhz_r, xhz_s, _ = bc(list(range(384, 448)))
        xex_r, xex_s, _ = bc(list(range(448, 512)))

        res = dict(
            tag=tag, dt_s=round(dt_ev, 1),
            rel_c5=sum(1 for i in range(256) if sr[i]['complete5']),
            str_c5=sum(1 for i in range(256) if ss[i]['complete5']),
            pa_rc5=sum(1 for i in range(256) if val256_cases[i]['panel'] == 'A' and sr[i]['complete5']),
            pb_rc5=sum(1 for i in range(256) if val256_cases[i]['panel'] == 'B' and sr[i]['complete5']),
            pa_sc5=sum(1 for i in range(256) if val256_cases[i]['panel'] == 'A' and ss[i]['complete5']),
            pb_sc5=sum(1 for i in range(256) if val256_cases[i]['panel'] == 'B' and ss[i]['complete5']),
            qstr=sum(1 for i in range(256) if sr[i]['qualified_airborne_string_contact']),
            b_rel=sum(1 for i in range(256) if sr[i]['ball_side_complete_except_recovery']),
            b_str=sum(1 for i in range(256) if ss[i]['ball_side_complete_except_recovery']),
            rec=sum(1 for i in range(256) if sr[i]['recovery_success']),
            srec=sum(1 for i in range(256) if ss[i]['recovery_success']),
            bg=sum(1 for i in range(256) if first_rec_v[i]['jump'].get('body_landing')),
            rnet=sum(1 for i in range(256) if first_rec_v[i].get('robot_net_fault')),
            loob=sum(1 for i in range(256) if sr[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec_v[i]['first_landing_m'][0]) and first_rec_v[i]['first_landing_m'][0] > 4.0),
            woob=sum(1 for i in range(256) if sr[i]['qualified_airborne_string_contact'] and math.isfinite(first_rec_v[i]['first_landing_m'][1]) and abs(first_rec_v[i]['first_landing_m'][1]) > 1.0),
            bnet=sum(1 for i in range(256) if first_rec_v[i].get('shuttle_net_contact') and sr[i]['qualified_airborne_string_contact']),
            z_le1800=f'{lo_r}/123({lo_s},bg={lo_b})',
            z_180_183=f'{nm_r}/67({nm_s},bg={nm_b})',
            mid_hz=f'{md_r}/42({md_s},bg={md_b})',
            ext_hz=f'{ex_r}/24({ex_s},bg={ex_b})',
            left_y=f'{lt_r}/24({lt_s},bg={lt_b})',
            right_y=f'{rt_r}/35({rt_s})',
            fast_ft=f'{fa_r}/74({fa_s},bg={fa_b})',
            ex_scores=dict(nom=f'{xnm_r}/64({xnm_s})', lf=f'{xlf_r}/64({xlf_s})', hz=f'{xhz_r}/64({xhz_s})', ext=f'{xex_r}/64({xex_s})'),
            rk_nom=(lo_r + nm_r) + 0.85 * (lo_s + nm_s) + 0.6 * (xnm_r + 0.85 * xnm_s),
            rk_lf=(lt_r + fa_r) + 0.85 * (lt_s + fa_s) + 0.8 * (xlf_r + 0.85 * xlf_s),
            rk_hz=md_r + 0.85 * md_s + 0.8 * (xhz_r + 0.85 * xhz_s),
            rk_ext=ex_r + 0.85 * ex_s + 0.8 * (xex_r + 0.85 * xex_s),
            med_z=round(float(peak_z[:256].median()), 3),
            bms=bms_v,
        )
        print(
            f"\n[Step26H 4-REGIME VAL256 {tag:8s}] ({dt_ev:.1f}s) "
            f"REL={res['rel_c5']:3d}/256 ({100*res['rel_c5']/256:5.2f}%) [A={res['pa_rc5']} B={res['pb_rc5']}] | "
            f"STR={res['str_c5']:3d}/256 ({100*res['str_c5']/256:5.2f}%) [A={res['pa_sc5']} B={res['pb_sc5']}]\n"
            f"  q={res['qstr']} br={res['b_rel']} bs={res['b_str']} rec={res['rec']} srec={res['srec']} lob={res['loob']} wob={res['woob']} bnet={res['bnet']} rn={res['rnet']} bg={res['bg']} | BMS={bms_v['bms_69soc_safe_count']}/512({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)\n"
            f"  VAL256: z<=1.80={res['z_le1800']} z1.80-1.83={res['z_180_183']} mid_hz={res['mid_hz']} ext_hz={res['ext_hz']} left={res['left_y']} right={res['right_y']} fast={res['fast_ft']}\n"
            f"  EXTRA256: {res['ex_scores']}",
            flush=True,
        )
        return res

    blk_starts = build_block_starts(195, args.train_max_ticks)
    pre180_z_buf, pre180_tgt_buf = [], []
    init_base_anchor_done = False

    iter_logs, val_history = [], []
    best_comb_rk = (-1.0, -1, -1)
    best_per_reg = {k: -1e9 for k in ('nom', 'lf', 'hz', 'ext')}
    best_val = None

    if args.eval_init:
        v0 = eval_val512_16khz('init00')
        val_history.append(v0)
        best_comb_rk = (v0['rel_c5'] + 0.85 * v0['str_c5'] - 2.0 * v0['rnet'], v0['rel_c5'], v0['str_c5'])
        best_val = v0
        save_ckpt(args.output / 'step26h_best_combined.pt', dict(stage='init00', val256_16khz=v0))
        for rk_k, fn_k in (('nom', 'rk_nom'), ('lf', 'rk_lf'), ('hz', 'rk_hz'), ('ext', 'rk_ext')):
            best_per_reg[rk_k] = v0[fn_k]
            save_ckpt(args.output / f'step26h_best_{rk_k}.pt', dict(stage='init00', val256_16khz=v0))
        write_json(args.output / 'progress_summary.json', dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4),
            best_val256_16khz=best_val, val_history=val_history, iter_logs=iter_logs,
        ))

    # Slice map: nom [0:160], lf [160:288], hz [288:400], ext [400:512]
    SLICE_MAP = {'nom': (0, 160), 'lf': (160, 288), 'hz': (288, 400), 'ext': (400, 512)}

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_it = time.perf_counter()
        s_nom, nh_nom = sample_reg('nom', 40, draw_nom, it, 8100000)
        s_lf, nh_lf = sample_reg('lf', 32, draw_lf, it, 8200000)
        s_hz, nh_hz = sample_reg('hz', 28, draw_hz, it, 8300000)
        s_ext, nh_ext = sample_reg('ext', 28, draw_ext, it, 8400000)
        serves128 = s_nom + s_lf + s_hz + s_ext
        cases512 = [c for c in serves128 for _ in range(4)]
        wide_flags512 = [case_wide_y(c) for c in cases512]

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for r in regs.values():
            r['opt_b'].param_groups[0]['lr'] = r['lr_b0'] * lr_mult
            r['opt_a'].param_groups[0]['lr'] = r['lr_a0'] * lr_mult
            r['opt_r'].param_groups[0]['lr'] = r['lr_r0'] * lr_mult

        sig_decay = 1.0 - 0.50 * frac
        sig_base_v = torch.tensor([0.075] * 12 + [0.050] * 6, device=device) * sig_decay
        if args.freeze_base:
            sig_base_v = torch.zeros(18, device=device)
        sig_app_v = torch.tensor([0.058] * 12 + [0.140] * 6, device=device) * sig_decay
        sig_rec_v = torch.tensor([0.072] * 12 + [0.032] * 6, device=device) * sig_decay

        rc_live, p_obs = reset_clean_from_tick0(cases512)
        cursor_rec = len(env.rally_records)
        cursor_cnt = len(env.contact_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_strict_s = torch.zeros(lanes, device=device)
        prev_relaxed_s = torch.zeros(lanes, device=device)
        min_dist = torch.full((lanes,), 9.9, device=device)
        peak_arm_r = torch.zeros(lanes, device=device)

        rng = torch.Generator(device=device).manual_seed(args.seed + 717213 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)

        blk_obs, blk_rg, blk_rel, blk_whz, blk_wext, blk_wlf, blk_gate, blk_meta, blk_mu0, blk_actz, blk_sig, blk_rew, blk_mask = (
            [], [], [], [], [], [], [], [], [], [], [], [], []
        )
        blk_rew_acc = torch.zeros(lanes, device=device)
        blk_open = False
        b_obs_s = b_rg_s = b_rel_s = b_whz_s = b_wext_s = b_wlf_s = b_gate_s = b_meta_s = b_mu_s = b_actz_s = b_sig_s = b_mask_s = None

        for r in regs.values():
            r['actor'].eval()
        with torch.inference_mode():
            for tick in range(0, args.train_max_ticks):
                if stop_request['signal']:
                    break
                if tick < 195:
                    rg0 = recovery_gate(env.rally, p_obs, mode=rec_mode)
                    if (not init_base_anchor_done) and (tick % 3 == 0):
                        norm0 = norm_mod(p_obs[:160:4])
                        pre180_z_buf.append(norm0.cpu())
                        pre180_tgt_buf.append(actor_nom.actor.base(norm0).cpu())
                    act0 = eval_actor._gated_distribution(p_obs, rg0, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                    obs_n, _, _, _ = wrapper.step(act0)
                    p_obs = obs_n['policy'].clone()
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
                    if tick < 205:
                        cur_eps[160:].zero_()

                    alive_now = ep0_active & (~prev_bg) & (~prev_rnet)
                    t_frac = float(tick - 195) / max(1.0, float(args.train_max_ticks - 195))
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
                if tick >= 200:
                    apply_2147_pd_push(rc_live, p_obs, rg, ep0_active)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                sn = env.step_snap
                if tick >= 200:
                    bms_guard.update(sn['applied_torque'], active_mask=ep0_active)
                    arm_r = (sn['applied_torque'][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)
                    peak_arm_r = torch.where(ep0_active, torch.maximum(peak_arm_r, arm_r), peak_arm_r)

                roll = sn['roll']; pitch = sn['pitch']; lin_v = sn['lin_v']
                ang_v = sn['ang_v']; root_z = sn['root_z']; n_feet = sn['n_feet']
                jvel_leg = sn['jvel_leg']; jvel_all = sn['jvel_all']
                in_flight = ep0_active & sn['in_flight']; d_br = sn['d_br']
                min_dist = torch.where(in_flight, torch.minimum(min_dist, d_br), min_dist)

                r_tick = torch.zeros(lanes, device=device)
                pre_m = alive_step & (~is_rec) & (tick >= 200)
                if pre_m.any():
                    r_post = (
                        0.06 * torch.exp(-(roll / math.radians(10.0)).square())
                        - 0.22 * (roll.abs() - math.radians(14.0)).relu() / math.radians(15.0)
                        - 0.20 * (pitch - math.radians(38.0)).relu() / math.radians(15.0)
                    )
                    r_prox = torch.where(in_flight, 0.28 * torch.exp(-(d_br / 0.20).square()), torch.zeros(lanes, device=device))
                    r_tick = torch.where(pre_m, r_post + r_prox, r_tick)

                rec_m = alive_step & is_rec
                if rec_m.any():
                    tilt = torch.maximum(roll.abs(), pitch.abs())
                    lin_xy = lin_v[:, :2].norm(dim=-1)
                    strict_s = sn['strict_s']; relaxed_s = sn['relaxed_s']
                    d_str_s = (strict_s - prev_strict_s).clamp_min(0.0)
                    d_rel_s = (relaxed_s - prev_relaxed_s).clamp_min(0.0)
                    prev_strict_s = torch.maximum(prev_strict_s, strict_s)
                    prev_relaxed_s = torch.maximum(prev_relaxed_s, relaxed_s)
                    gnd_f = (n_feet > 0).float()
                    r_rec = (
                        0.08 * torch.exp(-(tilt / math.radians(16.0)).square())
                        + 0.12 * torch.exp(-(tilt / math.radians(8.5)).square())
                        - 0.30 * (roll.abs() - math.radians(15.0)).relu() / math.radians(15.0)
                        - 0.26 * gnd_f * (pitch - math.radians(24.0)).relu() / math.radians(15.0)
                        + 0.08 * ((root_z - 0.135) / 0.130).clamp(0.0, 1.0)
                        - 0.45 * ((0.145 - root_z).relu() / 0.020).clamp(max=2.0)
                        + 0.05 * (n_feet.float() / 4.0)
                        + 0.05 * torch.exp(-(lin_xy / 0.24).square())
                        + 0.05 * torch.exp(-(ang_v / 0.65).square())
                        + 0.08 * torch.exp(-(jvel_all / 0.65).square())
                        + 0.08 * (jvel_leg <= 0.95).float()
                        - 0.18 * (jvel_leg - 0.85).relu().clamp(max=3.0)
                        + 6.5 * (d_str_s / 0.80)
                        + 3.5 * (d_rel_s / 0.40)
                    )
                    r_tick = torch.where(rec_m, r_rec, r_tick)

                cur_bg = (sn['body'] | sn['low_root']) & ep0_active
                cur_rn = sn['net'] & ep0_active
                new_bg = cur_bg & (~prev_bg)
                new_rn = cur_rn & (~prev_rnet)
                r_tick = r_tick - 38.0 * new_bg.float() - 45.0 * new_rn.float()
                prev_bg |= cur_bg; prev_rnet |= cur_rn
                blk_rew_acc += r_tick * alive_step.float()

                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw; ep0_active[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec) == lanes:
                    break

            if blk_open:
                blk_obs.append(b_obs_s.cpu()); blk_rg.append(b_rg_s.cpu()); blk_rel.append(b_rel_s.cpu())
                blk_whz.append(b_whz_s.cpu()); blk_wext.append(b_wext_s.cpu()); blk_wlf.append(b_wlf_s.cpu())
                blk_gate.append(b_gate_s.cpu()); blk_meta.append(b_meta_s.cpu())
                blk_mu0.append(b_mu_s.cpu()); blk_actz.append(b_actz_s.cpu())
                blk_sig.append(b_sig_s.cpu()); blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())

        if not init_base_anchor_done:
            pre180_z = torch.cat(pre180_z_buf, dim=0)
            pre180_tgt = torch.cat(pre180_tgt_buf, dim=0)
            init_base_anchor_done = True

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
            rc5 = 1.0 if sr['complete5'] else 0.0
            sc5 = 1.0 if ss['complete5'] else 0.0
            rnet = 1.0 if raw.get('robot_net_fault') else 0.0
            bnet = 1.0 if (qstr > 0.5 and raw.get('shuttle_net_contact')) else 0.0
            sm_t = max(-1.5, min(1.0, float(sm_m) / 0.034)) if (sm_m is not None and math.isfinite(sm_m)) else -1.5
            court_p = 0.0
            if qstr > 0.5:
                land = raw.get('first_landing_m')
                if land and math.isfinite(land[0]) and math.isfinite(land[1]):
                    lx, ly = float(land[0]), float(land[1])
                    ly_lim = 0.94 if wide_flags512[ln] else 0.85
                    court_p = (
                        -12.0 * max(0.0, lx - 3.48)
                        - 20.0 * max(0.0, lx - 3.85)
                        - 7.5 * max(0.0, abs(ly) - ly_lim)
                        - 3.5 * max(0.0, 2.25 - lx)
                    )
            dist_p = 0.0 if (qstr > 0.5 or raw.get('frame_hit')) else -16.0 * max(0.0, min(0.45, min_d_cpu[ln] - 0.03))
            arm_p = -0.25 * max(0.0, arm_pk_cpu[ln] - 2.3)
            term_rews[ln] = (
                30.0 * rc5 + 18.0 * sc5 + 22.0 * b_rel + 10.0 * b_str + 11.0 * qstr
                + 4.5 * sm_t + court_p + dist_p + arm_p - 18.0 * bnet - 42.0 * rnet
            )

        for rname, s_list, s0 in (('nom', s_nom, 0), ('lf', s_lf, 160), ('hz', s_hz, 288), ('ext', s_ext, 400)):
            hp = hard_pools[rname]
            for si, c_s in enumerate(s_list):
                ln0 = s0 + 4 * si
                cid = c_s['case_id']
                if sc_rels[ln0]['complete5'] and sc_strs[ln0]['complete5']:
                    hp.pop(cid, None)
                elif (not sc_rels[ln0]['complete5']) and len(hp) < 100:
                    hp[cid] = c_s

        # === 4. Independent Exact-Partition Updates in Exact Order: ext -> hz -> lf -> nom ===
        B_steps = len(blk_obs)
        t_obs_all = torch.stack(blk_obs, 0).to(device); t_rg_all = torch.stack(blk_rg, 0).to(device)
        t_rel_all = torch.stack(blk_rel, 0).to(device); t_whz_all = torch.stack(blk_whz, 0).to(device)
        t_wext_all = torch.stack(blk_wext, 0).to(device); t_wlf_all = torch.stack(blk_wlf, 0).to(device)
        t_gate_all = torch.stack(blk_gate, 0).to(device); t_meta_all = torch.stack(blk_meta, 0).to(device)
        t_mu0_all = torch.stack(blk_mu0, 0).to(device); t_actz_all = torch.stack(blk_actz, 0).to(device)
        t_sig_all = torch.stack(blk_sig, 0).to(device); t_rews_all = torch.stack(blk_rew, 0).to(device)
        t_mask_all = torch.stack(blk_mask, 0).to(device)

        def train_one(rname: str, kl_b: float, kl_a: float, kl_r: float) -> dict[str, float]:
            s0, s1 = SLICE_MAP[rname]
            n_l = s1 - s0
            n_grp = n_l // 4
            r = regs[rname]
            t_obs = t_obs_all[:, s0:s1]; t_rg = t_rg_all[:, s0:s1]; t_rel = t_rel_all[:, s0:s1]
            t_whz = t_whz_all[:, s0:s1]; t_wext = t_wext_all[:, s0:s1]; t_wlf = t_wlf_all[:, s0:s1]
            t_gate = t_gate_all[:, s0:s1]; t_meta = t_meta_all[:, s0:s1]
            t_mu0 = t_mu0_all[:, s0:s1]; t_actz = t_actz_all[:, s0:s1]; t_sig = t_sig_all[:, s0:s1]
            t_rews = t_rews_all[:, s0:s1].clone(); t_mask = t_mask_all[:, s0:s1].clone()

            if rname == 'ext':
                t_mask = t_mask & (t_whz > 0.50) & (t_wext > 0.15)
            elif rname == 'hz':
                t_mask = t_mask & (t_whz > 0.15) & (t_wext < 1e-5)
            elif rname == 'lf':
                t_mask = t_mask & (t_whz < 1e-5) & (t_wlf > 0.15)
            else:
                t_mask = t_mask & (t_whz < 1e-5) & (t_wlf < 1e-5)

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
                vals = r['critic'](t_norm.reshape(-1, 794), t_meta.reshape(-1, 4)).view(B_steps, n_l) * t_mask.float()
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
                        r['opt_c'].zero_grad(set_to_none=True)
                        F.smooth_l1_loss(r['critic'](cn[mb], cm[mb]), ct[mb]).backward()
                        torch.nn.utils.clip_grad_norm_(r['critic'].parameters(), 2.0)
                        r['opt_c'].step()

            exp_mask = t_mask.clone()
            exp_mask[:, 0::4] = False
            t_is_rec = t_rg.squeeze(-1) > 0.5
            jmask_rec = t_is_rec[:, :, None].expand(B_steps, n_l, 18)
            jmask_app = (~t_is_rec[:, :, None]) & (t_gate > 1e-3)
            jmask_base = (~t_is_rec[:, :, None]) & (t_gate <= 1e-3)

            def eval_mu_b(obs_b, rg_b, rel_b, whz_b, wext_b, wlf_b):
                if rname == 'ext':
                    mu_e = actor_ext._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    with torch.no_grad():
                        mu_nm = actor_nom._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                        if bool((wlf_b > 0.0).any()):
                            mu_lf = actor_lf._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                            mu_nm = mu_nm + wlf_b[:, None] * (mu_lf - mu_nm)
                        mu_hz = actor_hz._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    hz_loc = mu_hz + wext_b[:, None] * (mu_e - mu_hz)
                    return mu_nm + whz_b[:, None] * (hz_loc - mu_nm)
                elif rname == 'hz':
                    mu_hz = actor_hz._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    with torch.no_grad():
                        mu_nm = actor_nom._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                        if bool((wlf_b > 0.0).any()):
                            mu_lf = actor_lf._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                            mu_nm = mu_nm + wlf_b[:, None] * (mu_lf - mu_nm)
                    return mu_nm + whz_b[:, None] * (mu_hz - mu_nm)
                elif rname == 'lf':
                    mu_lf = actor_lf._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    with torch.no_grad():
                        mu_nm = actor_nom._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    return mu_nm + wlf_b[:, None] * (mu_lf - mu_nm)
                else:
                    return actor_nom._gated_distribution(obs_b, rg_b, release_time=rel_b).loc

            r['actor'].train()
            kls_out = {}
            mod_list = [
                ('rec', jmask_rec, r['opt_r'], r['rp'], kl_r, 512, 6, False),
                ('app', jmask_app, r['opt_a'], r['ap'], kl_a, 512, 6, False),
            ]
            if not args.freeze_base:
                mod_list.append(('base', jmask_base, r['opt_b'], r['bp'], kl_b, 256, 10, (rname == 'nom')))

            for m_name, jmask_m, opt_m, pars_m, kl_tgt_m, mb_sz, max_ep, use_pre180 in mod_list:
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
                assert kl0 < 1e-3, f"Nonzero initial KL on {rname}.{m_name}: {kl0:.6f}"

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
                        loss_tot = loss_ppo + loss_sat
                        if use_pre180:
                            pi = torch.randint(0, len(pre180_z), (512,))
                            mse_pre = (actor_nom.actor.base(pre180_z[pi].to(device)) - pre180_tgt[pi].to(device)).square().mean()
                            loss_tot = loss_tot + 3.0 * (mse_pre - 0.0004).relu()
                        loss_tot.backward()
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

        # Exact decoupled order: ext -> hz -> lf -> nom!
        kls_ext = train_one('ext', 0.015, 0.024, 0.016)
        kls_hz  = train_one('hz',  0.012, 0.022, 0.015)
        kls_lf  = train_one('lf',  0.014, 0.022, 0.016)
        kls_nom = train_one('nom', 0.010, 0.020, 0.014)

        def ds(rname: str):
            s0, s1 = SLICE_MAP[rname]
            ids = list(range(s0, s1, 4))
            return f"{sum(1 for i in ids if sc_rels[i]['complete5'])}/{len(ids)}({sum(1 for i in ids if sc_strs[i]['complete5'])},q={sum(1 for i in ids if sc_rels[i]['qualified_airborne_string_contact'])},bg={sum(1 for i in ids if ordered_raw[i]['jump'].get('body_landing'))})"

        bms_it = bms_guard.summary_dict()
        row = dict(
            iter=it, dt_s=round(time.perf_counter() - t_it, 1),
            det={k: ds(k) for k in ('nom', 'lf', 'hz', 'ext')},
            kl={'nom': kls_nom, 'lf': kls_lf, 'hz': kls_hz, 'ext': kls_ext},
            bms_pk=bms_it['peak_sum12_tau_nm'], bms_ms=bms_it['max_cont_gt230nm_ms'],
        )
        iter_logs.append(row)
        print(
            f"[Step26H it={it:02d}/{args.iterations-1}] ({row['dt_s']:.1f}s) BMS={row['bms_pk']}Nm({row['bms_ms']}ms)\n"
            f"  DET: nom={row['det']['nom']} lf={row['det']['lf']} hz={row['det']['hz']} ext={row['det']['ext']}\n"
            f"  KL:  nom={kls_nom} lf={kls_lf} hz={kls_hz} ext={kls_ext}",
            flush=True,
        )
        save_ckpt(args.output / f'iter_{it:02d}.pt', row)

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_val512_16khz(f'iter{it:02d}')
            val_history.append(vres)
            rk_comb = (vres['rel_c5'] + 0.85 * vres['str_c5'] - 2.0 * vres['rnet'], vres['rel_c5'], vres['str_c5'])
            if rk_comb > best_comb_rk:
                best_comb_rk, best_val = rk_comb, vres
                save_ckpt(args.output / 'step26h_best_combined.pt', dict(stage=f'iter{it:02d}', val256_16khz=vres))
                print(f"  >>> NEW BEST COMBINED @ iter {it:02d}: REL={vres['rel_c5']}/256 ({100*vres['rel_c5']/256:.2f}%) STR={vres['str_c5']}/256 ({100*vres['str_c5']/256:.2f}%)", flush=True)
            for rk_k, fn_k in (('nom', 'rk_nom'), ('lf', 'rk_lf'), ('hz', 'rk_hz'), ('ext', 'rk_ext')):
                if vres[fn_k] > best_per_reg[rk_k]:
                    best_per_reg[rk_k] = vres[fn_k]
                    save_ckpt(args.output / f'step26h_best_{rk_k}.pt', dict(stage=f'iter{it:02d}', val256_16khz=vres))

        write_json(args.output / 'progress_summary.json', dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4),
            best_val256_16khz=best_val, val_history=val_history, iter_logs=iter_logs,
        ))

    if best_val is not None:
        print(
            f"\n=== [STEP 26H DONE] Best val256: REL={best_val['rel_c5']}/256 ({100*best_val['rel_c5']/256:.2f}%) "
            f"STR={best_val['str_c5']}/256 ({100*best_val['str_c5']/256:.2f}%) ===",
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
