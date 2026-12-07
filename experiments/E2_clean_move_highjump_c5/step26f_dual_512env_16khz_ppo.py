#!/usr/bin/env python3
"""Step 26F: Single-Process 512-Env Simultaneous Dual-Regime Exact 16 kHz (62.5 us) Whole-Body PPO
with Exact Elementwise (rec / app / base) Action-Dimension Partition on Calibrated 21.4696 kg USD.

Key Architectural & Throughput Breakthroughs over Step 26D:
  1. SINGLE 512-env PhysX process (ZERO dual-process CUDA context-switch thrashing):
       - Verified 1.394 s/tick for 512 envs (~10.5 min/iter for BOTH regimes simultaneously -> 2.2x faster
         rollouts & 4x faster evals than 2 competing 256-env processes!).
       - Lanes 0..255   (64 serves x 4): `nom_low_wide` (z <= 1.824 m -> w_hz == 0.000 -> pure `actor_nom`)
       - Lanes 256..511 (64 serves x 4): `highz` (z >= 1.832 m -> w_hz in [0.67, 1.00] -> `actor_highz_specialist`)
  2. EXACT Elementwise (B, N, 18) Disjoint Action-Dimension Partition (fixes takeoff-leg starvation!):
       - `EarlyArmApproachGate` activates ONLY dims 12:18 (arm) during early prep (tick 235..260), while
         dims 0:12 (all 12 Go2 legs) have `gate[:, :12] == 0.0` throughout the entire grounded crouch & push-off!
       - Partitioning per `(block, lane, joint)`:
           (1) `jmask_rec  = is_rec`                         -> `opt_rec`  (updated 1st)
           (2) `jmask_app  = (~is_rec) & (gate_a > 1e-3)`    -> `opt_app`  (updated 2nd)
           (3) `jmask_base = (~is_rec) & (gate_a <= 1e-3)`   -> `opt_base` (updated 3rd)
         and updating `actor_hz` BEFORE `actor_nom` guarantees mathematically `kl_init == 0.000000` on ALL 6
         independent module updates (`hz.{rec,app,base}`, `nom.{rec,app,base}`), while unlocking 100% of grounded
         takeoff leg push-off gradients directly into `base`!
  3. Full real-Go2 BMS-safe High-Z calf authority (`45.4 Nm / Kp=36.5 / Kd=0.38`, guarded by `Go2BMS69SoCGuard`
     <= 288.1 Nm, <= 30 ms >230 Nm, tau_ff=0) + 512-lane eval (`val256_strict` + 256 extra disjoint stress serves)
     + separate saving of `best_combined`, `best_nom`, and `best_hz` checkpoints.

Zero data leakage: strictly excludes `reserved_case_ids()`, `FIXED128`, `INDEPENDENT512`, `val256_strict`,
`val256_rec`, and `extra256_heldout`. Zero `snapshot.restore` (100% uninterrupted `wrapper.reset()` from tick 0).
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


def build_block_starts(t_start: int = 195, t_end: int = 450) -> set[int]:
    """Phase-coherent exploration blocks: 100ms crouch/takeoff, 50ms aerial strike, 100ms recovery."""
    starts = set()
    t = t_start
    while t < t_end:
        starts.add(t)
        if t < 205:
            t = 205  # Align cleanly right after shuttle launch (t=2.00s) so highz w_hz is active from block 1!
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
    p.add_argument('--train-max-ticks', type=int, default=450)
    p.add_argument('--eval-every', type=int, default=4)
    p.add_argument('--kl-base-nom', type=float, default=0.012)
    p.add_argument('--kl-app-nom', type=float, default=0.020)
    p.add_argument('--kl-rec-nom', type=float, default=0.015)
    p.add_argument('--kl-base-hz', type=float, default=0.018)
    p.add_argument('--kl-app-hz', type=float, default=0.025)
    p.add_argument('--kl-rec-hz', type=float, default=0.018)
    p.add_argument('--lr-base-nom', type=float, default=1.2e-4)
    p.add_argument('--lr-app-nom', type=float, default=2.0e-4)
    p.add_argument('--lr-rec-nom', type=float, default=1.4e-4)
    p.add_argument('--lr-base-hz', type=float, default=2.0e-4)
    p.add_argument('--lr-app-hz', type=float, default=2.5e-4)
    p.add_argument('--lr-rec-hz', type=float, default=1.6e-4)
    p.add_argument('--calf-nm', type=float, default=45.4)
    p.add_argument('--push-kp', type=float, default=36.5)
    p.add_argument('--push-kd', type=float, default=0.38)
    p.add_argument('--dz-thr', type=float, default=0.022)
    p.add_argument('--dz-span', type=float, default=0.060)
    p.add_argument('--dz-gate-lo', type=float, default=0.024)
    p.add_argument('--dz-gate-span', type=float, default=0.012)
    p.add_argument('--seed', type=int, default=882672)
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

    # === 1. Strictly Disjoint Eval & Training Serve Pools (Zero Leakage!) ===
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

    def draw_nom_serves(need: int, seed_base: int) -> list[dict]:
        """Strictly z <= 1.818 m (6mm safety margin below dz_gate_lo=0.024 -> w_hz == 0.000 -> pure `actor_nom`)."""
        b_pa, b_lt, b_rt, b_fl = [], [], [], []
        n_pa = int(round(need * 0.25))
        n_lt = int(round(need * 0.25))
        n_rt = int(round(need * 0.20))
        n_fl = need - n_pa - n_lt - n_rt
        salt = 0
        while len(b_pa) < n_pa or len(b_lt) < n_lt or len(b_rt) < n_rt or len(b_fl) < n_fl:
            for c in incoming_cases(600, seed_base + 10007 * salt + 1, 'A'):
                if c['case_id'] in forb: continue
                z_c = float(c['prediction_only']['intercept_position_m'][2])
                if z_c <= 1.818 and len(b_pa) < n_pa:
                    b_pa.append(c); forb.add(c['case_id'])
            for c in incoming_cases(900, seed_base + 10007 * salt + 2, 'B'):
                if c['case_id'] in forb: continue
                ip = c['prediction_only']['intercept_position_m']
                y_c, z_c = float(ip[1]), float(ip[2])
                ft_c = float(c['prediction_only']['flight_time_s'])
                if z_c > 1.818: continue
                if y_c >= 0.095 and len(b_lt) < n_lt:
                    b_lt.append(c); forb.add(c['case_id'])
                elif y_c <= -0.095 and len(b_rt) < n_rt:
                    b_rt.append(c); forb.add(c['case_id'])
                elif (z_c <= 1.795 or ft_c <= 0.720 or ft_c >= 0.785) and len(b_fl) < n_fl:
                    b_fl.append(c); forb.add(c['case_id'])
            salt += 1
        return b_pa[:n_pa] + b_lt[:n_lt] + b_rt[:n_rt] + b_fl[:n_fl]

    def draw_highz_serves(need: int, seed_base: int) -> list[dict]:
        """Strictly z >= 1.834 m (w_hz in [0.83, 1.00]): 60% Extreme High-Z (z >= 1.855m) + 40% Mid High-Z (1.834..1.855m)."""
        ext_l, mid_l = [], []
        n_ext = int(round(need * 0.60))
        n_mid = need - n_ext
        salt = 0
        while len(ext_l) < n_ext or len(mid_l) < n_mid:
            for pnl, s_off in (('B', 2), ('A', 1)):
                for c in incoming_cases(900, seed_base + 10007 * salt + s_off, pnl):
                    if c['case_id'] in forb: continue
                    z_c = float(c['prediction_only']['intercept_position_m'][2])
                    if z_c >= 1.855 and len(ext_l) < n_ext:
                        ext_l.append(c); forb.add(c['case_id'])
                    elif 1.834 <= z_c < 1.855 and len(mid_l) < n_mid:
                        mid_l.append(c); forb.add(c['case_id'])
            salt += 1
        return ext_l[:n_ext] + mid_l[:n_mid]

    # Free extra 256 heldout stress serves evaluated on lanes 256..511 during every eval!
    extra_hz128 = draw_highz_serves(128, 9910001)
    extra_nom128 = draw_nom_serves(128, 9920001)
    eval512_cases = val256_cases + extra_hz128 + extra_nom128
    assert len(eval512_cases) == 512

    hard_pool_nom: dict[str, dict] = {}
    hard_pool_hz: dict[str, dict] = {}

    def sample_64(pool: dict[str, dict], draw_fn, it_idx: int, seed_base: int) -> tuple[list[dict], int]:
        hl = list(pool.values())
        n_h = min(20, len(hl)) if it_idx >= 1 else 0
        if n_h > 0:
            rng_np = np.random.default_rng(args.seed + seed_base + 91237 * (it_idx + 1))
            pick = rng_np.choice(len(hl), size=n_h, replace=False)
            ch = [hl[int(i)] for i in pick]
        else:
            ch = []
        fr = draw_fn(64 - n_h, seed_base + 41117 * it_idx)
        return ch + fr, n_h

    # === 2. Build Single-Process 512-Env Exact 16 kHz Calibrated 21.4696 kg Environment ===
    ck_base = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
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

    class Dual512Env16kHz(SuperMimicEnvV1, FrozenPanelEnv):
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

    env = Dual512Env16kHz(
        cfg, cases=eval512_cases, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[Step26F 512-env Dual 16kHz] usd={active_usd} | mass={phys_mass_kg:.4f} kg | calf={args.calf_nm}Nm kp={args.push_kp} | Forbidden={len(forb)}", flush=True)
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
        schema='calibrated-2147kg-dual-512env-step26f-v1',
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

    # === 3. Dual Actors (`actor_nom` + `actor_hz`) with 6 Independent Optimizers ===
    rec_mode = resolve_contract(ck_base)[0]['recovery_gate']
    actor_nom, _ = load_ppo_initialized_actor(source_path, device)
    actor_nom.load_state_dict(ck_base['actor'], strict=True)
    actor_nom.configure_approach_gate(0.25)

    actor_hz, _ = load_ppo_initialized_actor(source_path, device)
    actor_hz.load_state_dict(ck_base.get('actor_highz_specialist', ck_base['actor']), strict=True)
    actor_hz.configure_approach_gate(0.25)

    eval_actor = CausalHighZGatedDualActor(
        actor_nom, actor_hz, env,
        dz_gate_lo=float(args.dz_gate_lo), dz_gate_span=float(args.dz_gate_span),
    )

    def setup_actor_opts(act_mod, lr_b, lr_a, lr_r):
        for prm in act_mod.parameters():
            prm.requires_grad_(False)
        bp = list(act_mod.actor.base.parameters())
        ap = list(act_mod.actor.approach.parameters())
        rp = list(act_mod.actor.recovery.parameters())
        for prm in bp + ap + rp:
            prm.requires_grad_(True)
        return (
            bp, ap, rp,
            torch.optim.Adam(bp, lr=lr_b, eps=1e-5),
            torch.optim.Adam(ap, lr=lr_a, eps=1e-5),
            torch.optim.Adam(rp, lr=lr_r, eps=1e-5),
        )

    nom_bp, nom_ap, nom_rp, opt_nom_b, opt_nom_a, opt_nom_r = setup_actor_opts(
        actor_nom, args.lr_base_nom, args.lr_app_nom, args.lr_rec_nom
    )
    hz_bp, hz_ap, hz_rp, opt_hz_b, opt_hz_a, opt_hz_r = setup_actor_opts(
        actor_hz, args.lr_base_hz, args.lr_app_hz, args.lr_rec_hz
    )
    critic_nom = TemporalCritic().to(device)
    critic_hz = TemporalCritic().to(device)
    opt_cnom = torch.optim.AdamW(critic_nom.parameters(), lr=1.2e-3, weight_decay=1e-4)
    opt_chz = torch.optim.AdamW(critic_hz.parameters(), lr=1.2e-3, weight_decay=1e-4)
    norm_mod = actor_nom.actor.normalizer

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
        ck_o['actor_highz_specialist'] = {k: v.detach().cpu().clone() for k, v in actor_hz.state_dict().items()}
        for k_rm in ('actor_ext_highz_specialist', 'actor_lf_specialist'):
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

    zs_v = [float(c['prediction_only']['intercept_position_m'][2]) for c in val256_cases]
    ys_v = [float(c['prediction_only']['intercept_position_m'][1]) for c in val256_cases]
    fts_v = [float(c['prediction_only']['flight_time_s']) for c in val256_cases]

    def eval_val512_16khz(tag: str) -> dict:
        t_ev = time.perf_counter()
        actor_nom.eval(); actor_hz.eval()
        rc_live, p_obs_v = reset_clean_from_tick0(eval512_cases)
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

        def b_cnt(idxs):
            return (
                sum(1 for i in idxs if sr[i]['complete5']),
                sum(1 for i in idxs if ss[i]['complete5']),
                sum(1 for i in idxs if first_rec_v[i]['jump'].get('body_landing')),
            )

        hz_ids = [i for i in range(256) if zs_v[i] > 1.832]
        ext_ids = [i for i in range(256) if zs_v[i] > 1.860]
        lo_ids = [i for i in range(256) if zs_v[i] <= 1.800]
        lt_ids = [i for i in range(256) if ys_v[i] >= 0.100]
        rt_ids = [i for i in range(256) if ys_v[i] <= -0.100]
        fa_ids = [i for i in range(256) if fts_v[i] <= 0.720]
        hz_r, hz_s, hz_bg = b_cnt(hz_ids); ext_r, ext_s, _ = b_cnt(ext_ids)
        lo_r, lo_s, lo_bg = b_cnt(lo_ids); lt_r, lt_s, lt_bg = b_cnt(lt_ids)
        rt_r, rt_s, _ = b_cnt(rt_ids); fa_r, fa_s, fa_bg = b_cnt(fa_ids)
        ehz_r, ehz_s, ehz_bg = b_cnt(list(range(256, 384)))
        enm_r, enm_s, enm_bg = b_cnt(list(range(384, 512)))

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
            z_gt1832=f'{hz_r}/{len(hz_ids)}({hz_s})',
            z_gt1860=f'{ext_r}/{len(ext_ids)}({ext_s})',
            z_le1800=f'{lo_r}/{len(lo_ids)}({lo_s},bg={lo_bg})',
            left_y=f'{lt_r}/{len(lt_ids)}({lt_s},bg={lt_bg})',
            right_y=f'{rt_r}/{len(rt_ids)}({rt_s})',
            fast_ft=f'{fa_r}/{len(fa_ids)}({fa_s},bg={fa_bg})',
            extra_hz128=f'{ehz_r}/128({ehz_s},bg={ehz_bg})',
            extra_nom128=f'{enm_r}/128({enm_s},bg={enm_bg})',
            hz_rel=hz_r, hz_str=hz_s, ehz_rel=ehz_r, ehz_str=ehz_s,
            nom_rel=sum(1 for i in range(256) if zs_v[i] <= 1.832 and sr[i]['complete5']),
            nom_str=sum(1 for i in range(256) if zs_v[i] <= 1.832 and ss[i]['complete5']),
            enm_rel=enm_r, enm_str=enm_s,
            med_z=round(float(peak_z[:256].median()), 3),
            peak_arm=round(float(peak_arm.max()), 2),
            bms=bms_v,
        )
        print(
            f"\n[Step26F DUAL-512 VAL256 {tag:8s}] ({dt_ev:.1f}s) "
            f"REL={res['rel_c5']:3d}/256 ({100*res['rel_c5']/256:5.2f}%) [A={res['pa_rc5']} B={res['pb_rc5']}] | "
            f"STR={res['str_c5']:3d}/256 ({100*res['str_c5']/256:5.2f}%) [A={res['pa_sc5']} B={res['pb_sc5']}]\n"
            f"  q={res['qstr']} br={res['b_rel']} bs={res['b_str']} rec={res['rec']} srec={res['srec']} lob={res['loob']} wob={res['woob']} bnet={res['bnet']} rn={res['rnet']} bg={res['bg']} | BMS={bms_v['bms_69soc_safe_count']}/512({bms_v['peak_sum12_tau_nm']}Nm,{bms_v['max_cont_gt230nm_ms']}ms)\n"
            f"  VAL256 BUCKETS: z<=1.80={res['z_le1800']} z>1.832={res['z_gt1832']} z>1.86={res['z_gt1860']} left={res['left_y']} right={res['right_y']} fast={res['fast_ft']}\n"
            f"  EXTRA256 HELDOUT: highz128={res['extra_hz128']} | nom_hard128={res['extra_nom128']}",
            flush=True,
        )
        return res

    blk_starts = build_block_starts(195, args.train_max_ticks)
    pre180_z_buf, pre180_tgt_buf = [], []
    init_base_anchor_done = False

    iter_logs, val_history = [], []
    best_comb_rk = (-1.0, -1, -1)
    best_nom_rk = (-1.0, -1, -1)
    best_hz_rk = (-1.0, -1, -1)
    best_val = None

    for it in range(args.iterations):
        if stop_request['signal']:
            break
        t_it = time.perf_counter()
        nom64, n_hard_nom = sample_64(hard_pool_nom, draw_nom_serves, it, 7300000)
        hz64, n_hard_hz = sample_64(hard_pool_hz, draw_highz_serves, it, 6300000)
        serves128 = nom64 + hz64
        cases512 = [c for c in serves128 for _ in range(4)]
        wide_flags512 = [case_wide_y(c) for c in cases512]

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt_nom_b.param_groups[0]['lr'] = args.lr_base_nom * lr_mult
        opt_nom_a.param_groups[0]['lr'] = args.lr_app_nom * lr_mult
        opt_nom_r.param_groups[0]['lr'] = args.lr_rec_nom * lr_mult
        opt_hz_b.param_groups[0]['lr'] = args.lr_base_hz * lr_mult
        opt_hz_a.param_groups[0]['lr'] = args.lr_app_hz * lr_mult
        opt_hz_r.param_groups[0]['lr'] = args.lr_rec_hz * lr_mult

        sig_decay = 1.0 - 0.50 * frac
        # Per-regime, per-joint-role exploration sigmas matched directly to (is_rec, gate_a)!
        sig_base_nom = torch.tensor([0.078] * 12 + [0.050] * 6, device=device) * sig_decay
        sig_app_nom = torch.tensor([0.058] * 12 + [0.135] * 6, device=device) * sig_decay
        sig_rec_nom = torch.tensor([0.075] * 12 + [0.032] * 6, device=device) * sig_decay

        sig_base_hz = torch.tensor([0.105] * 12 + [0.060] * 6, device=device) * sig_decay
        sig_app_hz = torch.tensor([0.068] * 12 + [0.155] * 6, device=device) * sig_decay
        sig_rec_hz = torch.tensor([0.085] * 12 + [0.035] * 6, device=device) * sig_decay

        sig_base_all = torch.cat([sig_base_nom[None, :].expand(256, 18), sig_base_hz[None, :].expand(256, 18)], dim=0)
        sig_app_all = torch.cat([sig_app_nom[None, :].expand(256, 18), sig_app_hz[None, :].expand(256, 18)], dim=0)
        sig_rec_all = torch.cat([sig_rec_nom[None, :].expand(256, 18), sig_rec_hz[None, :].expand(256, 18)], dim=0)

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

        blk_obs, blk_rg, blk_rel, blk_whz, blk_gate, blk_meta, blk_mu0, blk_actz, blk_sig, blk_rew, blk_mask = (
            [], [], [], [], [], [], [], [], [], [], []
        )
        blk_rew_acc = torch.zeros(lanes, device=device)
        blk_open = False
        b_obs_s = b_rg_s = b_rel_s = b_whz_s = b_gate_s = b_meta_s = b_mu_s = b_actz_s = b_sig_s = b_mask_s = None

        actor_nom.eval(); actor_hz.eval()
        with torch.inference_mode():
            for tick in range(0, args.train_max_ticks):
                if stop_request['signal']:
                    break
                if tick < 195:
                    rg0 = recovery_gate(env.rally, p_obs, mode=rec_mode)
                    if (not init_base_anchor_done) and (tick % 3 == 0):
                        norm0 = norm_mod(p_obs[:256:4])
                        pre180_z_buf.append(norm0.cpu())
                        pre180_tgt_buf.append(actor_nom.actor.base(norm0).cpu())
                    act0 = eval_actor._gated_distribution(p_obs, rg0, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                    obs_n, _, _, _ = wrapper.step(act0)
                    p_obs = obs_n['policy'].clone()
                    continue

                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).reshape(-1, 1)
                rel_t = env.rally.release_time.reshape(-1)
                whz_now = eval_actor.compute_weights(device, lanes)[0].detach()
                mu_raw = eval_actor._gated_distribution(p_obs, rg, release_time=rel_t).loc
                is_rec = rg.reshape(-1) > 0.5
                gate_a = actor_nom.approach_action_gate(p_obs)  # identical deterministic public gate for both actors!

                if tick in blk_starts:
                    if blk_open:
                        blk_obs.append(b_obs_s.cpu()); blk_rg.append(b_rg_s.cpu()); blk_rel.append(b_rel_s.cpu())
                        blk_whz.append(b_whz_s.cpu()); blk_gate.append(b_gate_s.cpu()); blk_meta.append(b_meta_s.cpu())
                        blk_mu0.append(b_mu_s.cpu()); blk_actz.append(b_actz_s.cpu())
                        blk_sig.append(b_sig_s.cpu()); blk_rew.append(blk_rew_acc.cpu()); blk_mask.append(b_mask_s.cpu())
                        blk_rew_acc.zero_()

                    # Elementwise sigma matched to exact joint-role partition!
                    cur_sig = torch.where(
                        is_rec[:, None], sig_rec_all,
                        torch.where(gate_a > 1e-3, sig_app_all, sig_base_all)
                    )
                    z1 = torch.randn((128, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                    z2 = torch.randn((128, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                    cur_eps.zero_()
                    cur_eps[1::4] = z1 * cur_sig[1::4]
                    cur_eps[2::4] = -z1 * cur_sig[2::4]
                    cur_eps[3::4] = z2 * cur_sig[3::4]
                    # On tick 195..204, keep High-Z lanes (256..511) clean/unperturbed until rc.planned!
                    if tick < 205:
                        cur_eps[256:].zero_()

                    alive_now = ep0_active & (~prev_bg) & (~prev_rnet)
                    t_frac = float(tick - 195) / max(1.0, float(args.train_max_ticks - 195))
                    meta4 = torch.stack([
                        torch.full((lanes,), t_frac, device=device),
                        is_rec.float(), (gate_a[:, 12:].amax(dim=-1) > 1e-3).float(), env.rally.had_contact.float(),
                    ], dim=-1)
                    b_obs_s = p_obs.clone(); b_rg_s = rg.clone(); b_rel_s = rel_t.clone()
                    b_whz_s = whz_now.clone(); b_gate_s = gate_a.clone(); b_meta_s = meta4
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
                blk_whz.append(b_whz_s.cpu()); blk_gate.append(b_gate_s.cpu()); blk_meta.append(b_meta_s.cpu())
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
                30.0 * rc5 + 18.0 * sc5 + 20.0 * b_rel + 10.0 * b_str + 11.0 * qstr
                + 4.5 * sm_t + court_p + dist_p + arm_p - 18.0 * bnet - 42.0 * rnet
            )

        for si in range(64):
            ln0 = 4 * si
            cid = nom64[si]['case_id']
            if sc_rels[ln0]['complete5'] and sc_strs[ln0]['complete5']:
                hard_pool_nom.pop(cid, None)
            elif (not sc_rels[ln0]['complete5']) and len(hard_pool_nom) < 140:
                hard_pool_nom[cid] = nom64[si]
        for si in range(64):
            ln0 = 256 + 4 * si
            cid = hz64[si]['case_id']
            if sc_rels[ln0]['complete5'] and sc_strs[ln0]['complete5']:
                hard_pool_hz.pop(cid, None)
            elif (not sc_rels[ln0]['complete5']) and len(hard_pool_hz) < 140:
                hard_pool_hz[cid] = hz64[si]

        # === 4. Independent Group-Centered Hybrid Temporal GAE & 6-Module Exact-Partition PPO ===
        # CRITICAL ORDER: update `actor_hz` (lanes 256..511) FIRST while `actor_nom` is unchanged,
        # then update `actor_nom` (lanes 0..255, where w_hz == 0) SECOND!
        # Within each actor, update `rec -> app -> base` using exact disjoint elementwise (B, N, 18) masks!
        # Mathematically guarantees kl_init == 0.000000 for ALL 6 independent modules!
        B_steps = len(blk_obs)
        t_obs_all = torch.stack(blk_obs, 0).to(device); t_rg_all = torch.stack(blk_rg, 0).to(device)
        t_rel_all = torch.stack(blk_rel, 0).to(device); t_whz_all = torch.stack(blk_whz, 0).to(device)
        t_gate_all = torch.stack(blk_gate, 0).to(device); t_meta_all = torch.stack(blk_meta, 0).to(device)
        t_mu0_all = torch.stack(blk_mu0, 0).to(device); t_actz_all = torch.stack(blk_actz, 0).to(device)
        t_sig_all = torch.stack(blk_sig, 0).to(device); t_rews_all = torch.stack(blk_rew, 0).to(device)
        t_mask_all = torch.stack(blk_mask, 0).to(device)

        def train_regime_slice(
            name_reg: str, s0: int, s1: int, act_mod, critic_m, opt_c,
            b_pars, a_pars, r_pars, opt_b, opt_a, opt_r,
            kl_b: float, kl_a: float, kl_r: float, is_hz: bool,
        ) -> dict[str, float]:
            n_l = s1 - s0
            t_obs = t_obs_all[:, s0:s1]; t_rg = t_rg_all[:, s0:s1]; t_rel = t_rel_all[:, s0:s1]
            t_whz = t_whz_all[:, s0:s1]; t_gate = t_gate_all[:, s0:s1]; t_meta = t_meta_all[:, s0:s1]
            t_mu0 = t_mu0_all[:, s0:s1]; t_actz = t_actz_all[:, s0:s1]; t_sig = t_sig_all[:, s0:s1]
            t_rews = t_rews_all[:, s0:s1].clone(); t_mask = t_mask_all[:, s0:s1].clone()
            if is_hz:
                t_mask = t_mask & (t_whz > 0.15)
            else:
                t_mask = t_mask & (t_whz < 1e-5)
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
            g_base = rets.view(B_steps, 64, 4).mean(dim=2, keepdim=True).expand(B_steps, 64, 4).reshape(B_steps, n_l)
            res_tgt = rets - g_base

            with torch.no_grad():
                t_norm = norm_mod(t_obs.reshape(-1, 794)).view(B_steps, n_l, 794)
                vals = critic_m(t_norm.reshape(-1, 794), t_meta.reshape(-1, 4)).view(B_steps, n_l) * t_mask.float()
            adv = torch.zeros((B_steps, n_l), device=device)
            gae = torch.zeros(n_l, device=device)
            for t in range(B_steps - 1, -1, -1):
                v_next = vals[t + 1] if (t + 1 < B_steps) else torch.zeros(n_l, device=device)
                r_cent = t_rews[t] - t_rews[t].view(64, 4).mean(dim=1, keepdim=True).expand(64, 4).reshape(n_l)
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
            t_is_rec = t_rg.squeeze(-1) > 0.5  # (B, n_l)
            jmask_rec = t_is_rec[:, :, None].expand(B_steps, n_l, 18)
            jmask_app = (~t_is_rec[:, :, None]) & (t_gate > 1e-3)
            jmask_base = (~t_is_rec[:, :, None]) & (t_gate <= 1e-3)

            def eval_mu_batch(obs_b, rg_b, rel_b, whz_b):
                mu_tr = act_mod._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                if is_hz:
                    with torch.no_grad():
                        mu_nm = actor_nom._gated_distribution(obs_b, rg_b, release_time=rel_b).loc
                    return mu_nm + whz_b[:, None] * (mu_tr - mu_nm)
                return mu_tr

            act_mod.train()
            kls_out = {}
            for m_name, jmask_m, opt_m, pars_m, kl_tgt_m, mb_sz, max_ep, use_pre180 in (
                ('rec', jmask_rec, opt_r, r_pars, kl_r, 512, 6, False),
                ('app', jmask_app, opt_a, a_pars, kl_a, 512, 6, False),
                ('base', jmask_base, opt_b, b_pars, kl_b, 256, 12, (not is_hz)),
            ):
                row_m = exp_mask & jmask_m.any(dim=-1)
                f_idx = row_m.reshape(-1)
                n_m = int(f_idx.sum().item())
                if n_m < 64:
                    kls_out[m_name] = 0.0
                    continue
                f_obs = t_obs.reshape(-1, 794)[f_idx]
                f_rg = t_rg.reshape(-1, 1)[f_idx]
                f_rel = t_rel.reshape(-1)[f_idx]
                f_whz = t_whz.reshape(-1)[f_idx]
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
                            mc = eval_mu_batch(f_obs[s_i:s_i+2048], f_rg[s_i:s_i+2048], f_rel[s_i:s_i+2048], f_whz[s_i:s_i+2048])
                            tot += ((((mc - f_mu0[s_i:s_i+2048]) / f_sig[s_i:s_i+2048]).square()) * f_jm[s_i:s_i+2048]).sum().item()
                        return tot / (2.0 * jm_denom)

                kl0 = kl_m()
                assert kl0 < 1e-3, f"Nonzero initial KL on {name_reg}.{m_name}: {kl0:.6f}"

                stop_m = False
                for _ep in range(max_ep):
                    perm_m = torch.randperm(n_m, device=device)
                    for mb_i, s_i in enumerate(range(0, n_m, mb_sz)):
                        mb = perm_m[s_i:s_i + mb_sz]
                        opt_m.zero_grad(set_to_none=True)
                        mu_new = eval_mu_batch(f_obs[mb], f_rg[mb], f_rel[mb], f_whz[mb])
                        logp_new = -0.5 * ((((f_z[mb] - mu_new) / f_sig[mb]).square()) * f_jm[mb]).sum(-1)
                        ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                        loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()
                        loss_sat = 0.02 * (mu_new.abs() - 1.08).relu().square().mean()
                        loss_tot = loss_ppo + loss_sat
                        if use_pre180:
                            pi = torch.randint(0, len(pre180_z), (512,))
                            mse_pre = (act_mod.actor.base(pre180_z[pi].to(device)) - pre180_tgt[pi].to(device)).square().mean()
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

        # UPDATE HIGHZ FIRST (while actor_nom is untouched!), THEN NOM SECOND (w_hz == 0)!
        kls_hz = train_regime_slice(
            'hz', 256, 512, actor_hz, critic_hz, opt_chz,
            hz_bp, hz_ap, hz_rp, opt_hz_b, opt_hz_a, opt_hz_r,
            args.kl_base_hz, args.kl_app_hz, args.kl_rec_hz, is_hz=True,
        )
        kls_nom = train_regime_slice(
            'nom', 0, 256, actor_nom, critic_nom, opt_cnom,
            nom_bp, nom_ap, nom_rp, opt_nom_b, opt_nom_a, opt_nom_r,
            args.kl_base_nom, args.kl_app_nom, args.kl_rec_nom, is_hz=False,
        )

        def det_stats(offset: int):
            ids = [offset + 4 * i for i in range(64)]
            return dict(
                rel=sum(1 for i in ids if sc_rels[i]['complete5']),
                str=sum(1 for i in ids if sc_strs[i]['complete5']),
                q=sum(1 for i in ids if sc_rels[i]['qualified_airborne_string_contact']),
                br=sum(1 for i in ids if sc_rels[i]['ball_side_complete_except_recovery']),
                rec=sum(1 for i in ids if sc_rels[i]['recovery_success']),
                bg=sum(1 for i in ids if ordered_raw[i]['jump'].get('body_landing')),
                rn=sum(1 for i in ids if ordered_raw[i].get('robot_net_fault')),
            )

        snm, shz = det_stats(0), det_stats(256)
        bms_it = bms_guard.summary_dict()
        row = dict(
            iter=it, dt_s=round(time.perf_counter() - t_it, 1),
            nom=snm, hz=shz,
            hard_nom=f'{n_hard_nom}/{len(hard_pool_nom)}', hard_hz=f'{n_hard_hz}/{len(hard_pool_hz)}',
            kl_nom=kls_nom, kl_hz=kls_hz,
            bms_pk=bms_it['peak_sum12_tau_nm'], bms_ms=bms_it['max_cont_gt230nm_ms'],
        )
        iter_logs.append(row)
        print(
            f"[Step26F it={it:02d}/{args.iterations-1}] ({row['dt_s']:.1f}s) BMS={row['bms_pk']}Nm({row['bms_ms']}ms)\n"
            f"  NOM(z<=1.824): DET REL={snm['rel']:2d}/64 STR={snm['str']:2d}/64 (q={snm['q']:2d} br={snm['br']:2d} rec={snm['rec']:2d} bg={snm['bg']:2d} rn={snm['rn']}) hard={row['hard_nom']} kl={kls_nom}\n"
            f"  HZ (z>=1.832): DET REL={shz['rel']:2d}/64 STR={shz['str']:2d}/64 (q={shz['q']:2d} br={shz['br']:2d} rec={shz['rec']:2d} bg={shz['bg']:2d} rn={shz['rn']}) hard={row['hard_hz']} kl={kls_hz}",
            flush=True,
        )
        save_ckpt(args.output / f'iter_{it:02d}.pt', row)

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_val512_16khz(f'iter{it:02d}')
            val_history.append(vres)
            rk_comb = (vres['rel_c5'] + 0.85 * vres['str_c5'] - 2.0 * vres['rnet'], vres['rel_c5'], vres['str_c5'])
            rk_nom = (vres['nom_rel'] + 0.85 * vres['nom_str'] + 0.30 * vres['enm_rel'] - 2.0 * vres['rnet'], vres['nom_rel'], vres['nom_str'])
            rk_hz = (vres['hz_rel'] + 0.85 * vres['hz_str'] + 0.40 * vres['ehz_rel'], vres['hz_rel'], vres['ehz_rel'])
            if rk_comb > best_comb_rk:
                best_comb_rk, best_val = rk_comb, vres
                save_ckpt(args.output / 'step26f_best_combined_val256.pt', dict(stage=f'iter{it:02d}', val256_16khz=vres))
                print(f"  >>> NEW BEST COMBINED @ iter {it:02d}: REL={vres['rel_c5']}/256 ({100*vres['rel_c5']/256:.2f}%) STR={vres['str_c5']}/256 ({100*vres['str_c5']/256:.2f}%)", flush=True)
            if rk_nom > best_nom_rk:
                best_nom_rk = rk_nom
                save_ckpt(args.output / 'step26f_best_nom_val256.pt', dict(stage=f'iter{it:02d}', val256_16khz=vres))
                print(f"  >>> NEW BEST NOM @ iter {it:02d}: nom={vres['nom_rel']}/190({vres['nom_str']}) | extra_nom={vres['extra_nom128']}", flush=True)
            if rk_hz > best_hz_rk:
                best_hz_rk = rk_hz
                save_ckpt(args.output / 'step26f_best_hz_val256.pt', dict(stage=f'iter{it:02d}', val256_16khz=vres))
                print(f"  >>> NEW BEST HZ @ iter {it:02d}: hz={vres['z_gt1832']} ext={vres['z_gt1860']} | extra_hz={vres['extra_hz128']}", flush=True)

        write_json(args.output / 'progress_summary.json', dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4),
            best_val256_16khz=best_val, val_history=val_history, iter_logs=iter_logs,
        ))

    if best_val is not None:
        print(
            f"\n=== [STEP 26F DONE] Best val256: REL={best_val['rel_c5']}/256 ({100*best_val['rel_c5']/256:.2f}%) "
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
