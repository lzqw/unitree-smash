#!/usr/bin/env python3
"""Step 26G-0: Record 1,024 Stratified Winning `20.71 kg T5` Specialist Teacher Trajectories at 2 kHz (~2 min)!

Records dense kinematic references (`root_pos`, `root_vel`, `roll/pitch`, `racket_pos`, `racket_quat`, `hit_tick`)
for the 3 exact weak regimes on `21.4696 kg` (strictly zero data leakage!):
  1. `lf_train`:     512 serves (256 Left-Wide `y >= 0.095` + 256 Fast-Ball `ft <= 0.715`, `z <= 1.824`)
  2. `mid_hz_train`: 256 serves (`1.834 <= z < 1.856 m`)
  3. `ext_hz_train`: 256 serves (`z >= 1.856 m`)
"""
from __future__ import annotations

import argparse
import builtins
import inspect
import json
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


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher-ckpt', type=Path, default=HERE / 'archive_legacy_2071kg_best/t5_best_fixed128_102rel_93str.pt')
    p.add_argument('--val-spec', type=Path, default=Path('/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'))
    p.add_argument('--output', type=Path, default=HERE / 'step26g_teacher_specialists_2071kg.pt')
    p.add_argument('--t-start', type=int, default=185)
    p.add_argument('--t-end', type=int, default=445)
    p.add_argument('--seed', type=int, default=882772)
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

    # Strictly disjoint serve pool (zero data leakage!)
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

    # 1) Left-Wide (y >= 0.095, z <= 1.820) + Fast-Ball (ft <= 0.715, z <= 1.820)
    left256 = draw_bucket(
        lambda c: float(c['prediction_only']['intercept_position_m'][1]) >= 0.095
        and float(c['prediction_only']['intercept_position_m'][2]) <= 1.820,
        256, 3100001, panels=('B',),
    )
    fast256 = draw_bucket(
        lambda c: float(c['prediction_only']['flight_time_s']) <= 0.715
        and float(c['prediction_only']['intercept_position_m'][2]) <= 1.820,
        256, 3200001, panels=('B', 'A'),
    )
    # 2) Mid High-Z (1.832 <= z < 1.856) + Extreme High-Z (z >= 1.856)
    mid_hz256 = draw_bucket(
        lambda c: 1.832 <= float(c['prediction_only']['intercept_position_m'][2]) < 1.856,
        256, 3300001, panels=('B', 'A'),
    )
    ext_hz256 = draw_bucket(
        lambda c: float(c['prediction_only']['intercept_position_m'][2]) >= 1.856,
        256, 3400001, panels=('B',),
    )

    ck = torch.load(args.teacher_ckpt, map_location='cpu', weights_only=False)
    source_path = Path(ck['metadata']['init_policy_checkpoint']['path'])
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    run_contract.pop('approach_ball_scoring', None)

    lanes = 512
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4  # 2 kHz (2-3 mm kinematic parity with 16 kHz)
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.seed, cfg.sim.device = args.seed, args.physics_device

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
        cfg, cases=left256 + fast256, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract['contact_flight_recovery'],
        relaxed_protocol=run_contract['relaxed_scoring'],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[Step26G-0 Teacher] Legacy mass={mass_kg:.4f} kg | Forbidden={len(forb)}", flush=True)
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
    actor_hz, _ = load_ppo_initialized_actor(source_path, device)
    actor_hz.load_state_dict(ck['actor_highz_specialist'], strict=True)
    actor_hz.configure_approach_gate(0.25); actor_hz.eval()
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

    def record_512(cases512: list[dict], tag: str) -> dict:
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
            env.cases = list(cases512)
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs, _ = wrapper.reset()
            bms_guard.reset()
            p_obs = obs['policy'].clone()
            rc = env._sm_residual_controller.reference_controller
            cursor = len(env.rally_records)
            ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)

            for tick in range(0, args.t_end + 15):
                rg = recovery_gate(env.rally, p_obs, mode=rec_mode).reshape(-1, 1)
                act = actor._gated_distribution(p_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                if tick >= 200:
                    if meta_dir and meta_dir.get('enabled', True):
                        kp_l, kd_l, cf_l, leg_d, _ = compute_directed_oblique_push_and_steer(
                            rc, p_obs[:, 775], meta_dir, active_mask=ep0_active,
                        )
                        if bool((leg_d != 0.0).any()):
                            act = act.clone()
                            act[:, :12] = (act[:, :12] + leg_d).clamp(-1.0, 1.0)
                    else:
                        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                            rc, p_obs[:, 775], active_mask=ep0_active,
                            dz_thr_m=float(meta_c.get('dz_thr', 0.025)),
                            dz_span_m=float(meta_c.get('dz_span', 0.090)),
                            base_calf_nm=23.5, max_calf_nm=float(meta_c.get('calf_nm', 33.5)),
                            base_kp=25.0, max_kp=float(meta_c.get('push_kp', 28.8)),
                            base_kd=0.50, min_kd=float(meta_c.get('push_kd', 0.44)),
                            push_lo=1.04, push_hi=1.21,
                        )
                    kd_l = apply_causal_posthit_landing_settle_kd(
                        kd_l, p_obs, p_obs[:, 775], rg, env.rally.release_time, meta_c, active_mask=ep0_active, rc=rc,
                    )
                    cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                    update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n['policy'].clone()
                sn = env.t_snap
                if args.t_start <= tick < args.t_end:
                    ti = tick - args.t_start
                    pos_buf[ti] = sn['pos'].to(torch.float16).cpu()
                    vel_buf[ti] = sn['vel'].to(torch.float16).cpu()
                    rp_buf[ti] = sn['rp'].to(torch.float16).cpu()
                    rktp_buf[ti] = sn['rkt_p'].to(torch.float16).cpu()
                    rktq_buf[ti] = sn['rkt_q'].to(torch.float16).cpu()
                    q18_buf[ti] = sn['q18'].to(torch.float16).cpu()
                    alive_buf[ti] = ep0_active.cpu()
                newly_hit = (hit_tick < 0) & sn['hit'].cpu() & ep0_active.cpu()
                hit_tick[newly_hit] = tick
                bg_ever |= (sn['bg'].cpu() & ep0_active.cpu())

                for rec in env.rally_records[cursor:]:
                    ln = int(rec['env_id'])
                    if rec.get('episode_index', 0) == 0:
                        ep0_active[ln] = False
                cursor = len(env.rally_records)

        clean_ok = (hit_tick > 0) & (~bg_ever)
        print(
            f"  [{tag}] ({time.perf_counter()-t_b:.1f}s) hit={(hit_tick>0).sum().item()}/512 | "
            f"bg={bg_ever.sum().item()}/512 | clean_ok={clean_ok.sum().item()}/512 | "
            f"first256_ok={clean_ok[:256].sum().item()}/256 | last256_ok={clean_ok[256:].sum().item()}/256",
            flush=True,
        )
        return dict(
            cases=cases512, pos=pos_buf, vel=vel_buf, rp=rp_buf,
            rkt_p=rktp_buf, rkt_q=rktq_buf, q18=q18_buf,
            hit_tick=hit_tick, clean_ok=clean_ok, alive=alive_buf,
        )

    def slice_dict(d: dict, s0: int, s1: int) -> dict:
        return dict(
            cases=d['cases'][s0:s1],
            pos=d['pos'][:, s0:s1].clone(),
            vel=d['vel'][:, s0:s1].clone(),
            rp=d['rp'][:, s0:s1].clone(),
            rkt_p=d['rkt_p'][:, s0:s1].clone(),
            rkt_q=d['rkt_q'][:, s0:s1].clone(),
            q18=d['q18'][:, s0:s1].clone(),
            hit_tick=d['hit_tick'][s0:s1].clone(),
            clean_ok=d['clean_ok'][s0:s1].clone(),
            alive=d['alive'][:, s0:s1].clone(),
        )

    lf_full = record_512(left256 + fast256, 'left256+fast256')
    hz_full = record_512(mid_hz256 + ext_hz256, 'mid_hz256+ext_hz256')

    payload = dict(
        t_start=args.t_start, t_end=args.t_end,
        teacher_ckpt=str(args.teacher_ckpt.resolve()),
        teacher_mass_kg=round(mass_kg, 4),
        lf=lf_full,
        mid_hz=slice_dict(hz_full, 0, 256),
        ext_hz=slice_dict(hz_full, 256, 512),
    )
    torch.save(payload, args.output)
    print(f"[Step26G-0 DONE] Saved {args.output} in {time.perf_counter()-t0:.1f}s", flush=True)
    os._exit(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
