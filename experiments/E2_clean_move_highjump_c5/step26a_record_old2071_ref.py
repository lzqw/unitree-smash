#!/usr/bin/env python3
"""Step 26A-0: Record winning OLD 20.71 kg (`T5` 88.7% REL / 77.7% STR) kinematic teacher trajectories
for SuperMimic Whole-Body Transfer onto the NEW calibrated 21.4696 kg robot model!

Why this works at 2 kHz (dt = 500 us) with 100% physical fidelity:
  - Verified (`task-6087`, `task-6333`, `task-6338`): 2 kHz matches 16 kHz to within 2-3 mm & 0.1-1.0 deg
    on Go2 body + PiPER racket kinematics (`root_pos`, `root_vel`, `roll`, `pitch`, `racket_pos`, `racket_quat`),
    whereas ONLY the 1.5 mm thin-string shuttlecock impact restitution diverges at 2 kHz!
  - By recording dense teacher kinematics `X*(t)` (`root_pos*`, `root_vel*`, `roll*`, `pitch*`, `racket_pos*`,
    `racket_normal*`) from `T5` on 512 strictly-disjoint training serves (+ 256 `val256_strict` serves for
    kinematic tracking validation ONLY), `Step 26A-1` trains `21.470 kg` (`actor.base + actor.approach + actor.recovery`)
    to match the winning 88.7% body + racket trajectory cleanly at 2 kHz, automatically compensating BOTH the
    (-2.3 cm X, +1.5 cm Z, +0.76 kg) CoM shift AND the (-67.0 mm X, +58.7 mm Z) PiPER base mount shift!
  - Zero data leakage: strictly excludes `reserved_case_ids()`, `FIXED128`, `INDEPENDENT512`, `val256_strict`, etc.
"""
from __future__ import annotations

import argparse
import builtins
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def quat_rotate_x(q_wxyz):
    """Rotate unit X axis [1,0,0] by wxyz quaternion q -> (..., 3)."""
    w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
    rx = 1.0 - 2.0 * (y * y + z * z)
    ry = 2.0 * (x * y + w * z)
    rz = 2.0 * (x * z - w * y)
    return q_wxyz.new_empty(q_wxyz.shape[:-1] + (3,)).copy_(
        __import__('torch').stack([rx, ry, rz], dim=-1)
    )


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher-ckpt', type=Path, default=HERE / 'archive_legacy_2071kg_best/t5_best_fixed128_102rel_93str.pt')
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--output', type=Path, default=HERE / 'step26a_teacher_ref_2071kg.pt')
    p.add_argument('--t-start', type=int, default=185)
    p.add_argument('--t-end', type=int, default=445)
    p.add_argument('--seed', type=int, default=882072)
    p.add_argument('--g07-execution-root', type=Path, default=Path('/home/autodrive/LZQW/unitree_smash'))
    p.add_argument('--physics-device', default='cuda:0')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    _ = AppLauncher(args).app

    import numpy as np
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, recovery_gate
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1)

    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        apply_causal_posthit_landing_settle_kd,
        compute_causal_height_adaptive_push,
        compute_directed_oblique_push_and_steer,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )
    from freeze_full_racket_protocol_v4 import incoming_cases
    from train_grpo_physx import reserved_case_ids

    t0 = time.perf_counter()
    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    p27 = Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85')
    val_rec_p = Path('/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json')

    # Strictly disjoint serve pool (zero leakage!)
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

    def draw_disjoint_256(seed_base: int) -> list[dict]:
        pa_l, pb_l = [], []
        salt = 0
        while len(pa_l) < 128 or len(pb_l) < 128:
            if len(pa_l) < 128:
                for c in incoming_cases(600, seed_base + 10007 * salt + 1, 'A'):
                    if c['case_id'] not in forb:
                        pa_l.append(c); forb.add(c['case_id'])
                        if len(pa_l) >= 128:
                            break
            if len(pb_l) < 128:
                for c in incoming_cases(600, seed_base + 10007 * salt + 2, 'B'):
                    if c['case_id'] not in forb:
                        pb_l.append(c); forb.add(c['case_id'])
                        if len(pb_l) >= 128:
                            break
            salt += 1
        return pa_l[:128] + pb_l[:128]

    train_batch1 = draw_disjoint_256(2600001)
    train_batch2 = draw_disjoint_256(2650001)

    ck = torch.load(args.teacher_ckpt, map_location='cpu', weights_only=False)
    source_path = Path(ck['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    run_contract.pop('approach_ball_scoring', None)

    lanes = 256
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4  # 2 kHz (2-3 mm kinematic parity with 16 kHz)
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    # Keep LEGACY 20.71 kg USD (`quadsmash_full_racket_v4_r3.usd`) for exact T5 teacher!

    class TeacherRecEnv(SuperMimicEnvV1, FrozenPanelEnv):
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
            self.t_snap = dict(
                pos=pos.detach().clone(),
                vel=vel.detach().clone(),
                rp=torch.stack([roll, pitch], dim=-1).detach().clone(),
                rkt_p=rkt_p.detach().clone(),
                rkt_q=rkt_q.detach().clone(),
                q18=d.joint_pos[:, self.joint_ids].detach().clone(),
                hit=self.rally.had_contact.detach().clone(),
                bg=self.body_ground_seen.detach().clone(),
            )
            return terminated, timed_out

    env = TeacherRecEnv(
        cfg, cases=train_batch1, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[Step26A-0 Teacher] Legacy mass={mass_kg:.4f} kg | Forbidden={len(forb)}", flush=True)
    assert abs(mass_kg - 20.71) < 0.05

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state['leg_ids'], device, dt_s=0.01)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)

    meta_dir = ck.get('metadata', {}).get('directed_oblique_jump')
    meta_c = meta_dir or ck['metadata'].get('causal_highz_dual') or {}
    rec_mode = resolve_contract(ck)[0]['recovery_gate']

    actor_nom, _ = load_ppo_initialized_actor(source_path, device)
    actor_nom.load_state_dict(ck['actor'], strict=True)
    actor_nom.configure_approach_gate(0.25); actor_nom.eval()
    if 'actor_highz_specialist' in ck:
        actor_hz, _ = load_ppo_initialized_actor(source_path, device)
        actor_hz.load_state_dict(ck['actor_highz_specialist'], strict=True)
        actor_hz.configure_approach_gate(0.25); actor_hz.eval()
        actor_ext = None
        if 'actor_ext_highz_specialist' in ck:
            actor_ext, _ = load_ppo_initialized_actor(source_path, device)
            actor_ext.load_state_dict(ck['actor_ext_highz_specialist'], strict=True)
            actor_ext.configure_approach_gate(0.25); actor_ext.eval()
        actor = CausalHighZGatedDualActor(
            actor_nom, actor_hz, env,
            dz_gate_lo=float(meta_c.get('dz_gate_lo', 0.022)),
            dz_gate_span=float(meta_c.get('dz_gate_span', 0.014)),
            actor_ext_hz=actor_ext,
            dz_ext_lo=float(meta_c.get('dz_ext_lo', 0.050)),
            dz_ext_span=float(meta_c.get('dz_ext_span', 0.010)),
        )
    else:
        actor = actor_nom

    def record_batch(cases256: list[dict], tag: str) -> dict:
        t_b = time.perf_counter()
        T = args.t_end - args.t_start
        pos_buf = torch.zeros((T, lanes, 3), dtype=torch.float16)
        vel_buf = torch.zeros((T, lanes, 3), dtype=torch.float16)
        rp_buf = torch.zeros((T, lanes, 2), dtype=torch.float16)
        rktp_buf = torch.zeros((T, lanes, 3), dtype=torch.float16)
        rktq_buf = torch.zeros((T, lanes, 4), dtype=torch.float16)
        q18_buf = torch.zeros((T, lanes, 18), dtype=torch.float16)
        hit_tick = torch.full((lanes,), -1, dtype=torch.int16)
        bg_ever = torch.zeros(lanes, dtype=torch.bool)
        alive_buf = torch.zeros((T, lanes), dtype=torch.bool)

        with torch.inference_mode():
            env.cases = list(cases256)
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs0, _ = wrapper.reset()
            bms_guard.reset()
            p_obs = obs0['policy'].clone()
            rc = env._sm_residual_controller.reference_controller
            ep0 = torch.ones(lanes, dtype=torch.bool, device=device)
            cur = len(env.rally_records)

            for tick in range(0, args.t_end):
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).reshape(-1, 1)
                act = actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    if meta_dir and meta_dir.get('enabled', True):
                        kp_l, kd_l, cf_l, leg_d, _ = compute_directed_oblique_push_and_steer(rc, p_obs[:, 775], meta_dir, active_mask=ep0)
                        if bool((leg_d != 0.0).any()):
                            act = act.clone()
                            act[:, :12] = (act[:, :12] + leg_d).clamp(-1.0, 1.0)
                    else:
                        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                            rc, p_obs[:, 775], active_mask=ep0,
                            dz_thr_m=float(meta_c.get('dz_thr', 0.025)), dz_span_m=float(meta_c.get('dz_span', 0.095)),
                            base_calf_nm=23.5, max_calf_nm=float(meta_c.get('calf_nm', 35.0)),
                            base_kp=25.0, max_kp=float(meta_c.get('push_kp', 29.2)),
                            base_kd=0.50, min_kd=float(meta_c.get('push_kd', 0.44)),
                        )
                    kd_l = apply_causal_posthit_landing_settle_kd(
                        kd_l, p_obs, p_obs[:, 775], rg, env.rally.release_time, meta_c, active_mask=ep0, rc=rc,
                    )
                    cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                    update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                if tick >= 200:
                    bms_guard.update(env.robot.data.applied_torque, active_mask=ep0)
                sn = env.t_snap
                if args.t_start <= tick < args.t_end:
                    ti = tick - args.t_start
                    ep_cpu = ep0.cpu()
                    alive_buf[ti] = ep_cpu
                    pos_buf[ti] = sn['pos'].cpu().half()
                    vel_buf[ti] = sn['vel'].cpu().half()
                    rp_buf[ti] = sn['rp'].cpu().half()
                    rktp_buf[ti] = sn['rkt_p'].cpu().half()
                    rktq_buf[ti] = sn['rkt_q'].cpu().half()
                    q18_buf[ti] = sn['q18'].cpu().half()
                    newly_hit = ep_cpu & sn['hit'].cpu() & (hit_tick < 0)
                    hit_tick[newly_hit] = tick
                    bg_ever |= (ep_cpu & sn['bg'].cpu())

                for raw in env.rally_records[cur:]:
                    ln = int(raw['env_id'])
                    if raw.get('episode_index', 0) == 0:
                        ep0[ln] = False
                cur = len(env.rally_records)

        clean_mask = (hit_tick >= 245) & (hit_tick <= 315) & (~bg_ever)
        print(f"  [{tag}] ({time.perf_counter()-t_b:.1f}s) hit={(hit_tick>=0).sum().item()}/256 bg={bg_ever.sum().item()}/256 clean_teacher={clean_mask.sum().item()}/256", flush=True)
        return dict(
            cases=cases256,
            pos=pos_buf, vel=vel_buf, rp=rp_buf,
            rkt_p=rktp_buf, rkt_q=rktq_buf, q18=q18_buf,
            alive=alive_buf, hit_tick=hit_tick, bg_ever=bg_ever, clean_mask=clean_mask,
        )

    b1 = record_batch(train_batch1, 'train_b1')
    b2 = record_batch(train_batch2, 'train_b2')
    vb = record_batch(val256_cases, 'val256_strict_kin')

    # Concatenate clean teacher trajectories for training (strictly disjoint from val256/FIXED128!)
    train_cases = b1['cases'] + b2['cases']
    out = dict(
        t_start=args.t_start,
        t_end=args.t_end,
        teacher_ckpt=str(args.teacher_ckpt),
        teacher_mass_kg=round(mass_kg, 4),
        train=dict(
            cases=train_cases,
            pos=torch.cat([b1['pos'], b2['pos']], dim=1),
            vel=torch.cat([b1['vel'], b2['vel']], dim=1),
            rp=torch.cat([b1['rp'], b2['rp']], dim=1),
            rkt_p=torch.cat([b1['rkt_p'], b2['rkt_p']], dim=1),
            rkt_q=torch.cat([b1['rkt_q'], b2['rkt_q']], dim=1),
            q18=torch.cat([b1['q18'], b2['q18']], dim=1),
            alive=torch.cat([b1['alive'], b2['alive']], dim=1),
            hit_tick=torch.cat([b1['hit_tick'], b2['hit_tick']], dim=0),
            bg_ever=torch.cat([b1['bg_ever'], b2['bg_ever']], dim=0),
            clean_mask=torch.cat([b1['clean_mask'], b2['clean_mask']], dim=0),
        ),
        val256_kin=vb,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    n_cl = int(out['train']['clean_mask'].sum().item())
    print(f"\n=== [STEP 26A-0 DONE in {time.perf_counter()-t0:.1f}s] Saved {args.output} | clean_train_teachers={n_cl}/512 ===", flush=True)
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
