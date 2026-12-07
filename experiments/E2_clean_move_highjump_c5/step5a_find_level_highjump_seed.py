#!/usr/bin/env python3
"""Step 5A (75-second exact seed finder): Finds the exact dead-level (|pitch| < 8 deg),
high-apex (base_z = 0.75-0.84 m), zero-fall (bg = 0%) standing-start 45.4 Nm high-jump
seed WITH live G07 + frozen V33d Approach arm AND loco_ppo_v2_polish dynamic stepping
recovery, on 4 diverse disjoint TRAIN serves (ZERO FIXED128 leakage!).
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(HERE), str(MOVE_ROOT), str(REC_ROOT), str(REC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import CHAMPION_CHECKPOINT, DEFAULT_G07_EXECUTION_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.control.full_racket_train_evaluation_v4 import training_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import make_task_cfg, resolve_task_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import (
        configure_env_actuators, decode_norm_to_q, encode_q_to_norm, update_leg_pd_gains,
    )

    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(CHAMPION_CHECKPOINT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(trained)[0]["recovery_gate"]
    all_train, _ = training_cases(exec_root, protocol)

    n_cands = 32
    k_serves = 4
    total_lanes = n_cands * k_serves  # 128 lanes
    # 4 diverse disjoint TRAIN serves (indices 4, 28, 52, 76 inside TRAIN[0:96])
    base_serves = [all_train[i] for i in (4, 28, 52, 76)]
    all_cases = [base_serves[j] for _ in range(n_cands) for j in range(k_serves)]

    J_CLOCK_START = 1.90
    T_EP = 260
    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 0.001
    cfg.decimation = cfg.sim.render_interval = 10
    cfg.episode_length_s = 3.20
    cfg.seed = 20261206
    cfg.sim.device = "cuda:0"

    class SeedScanEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, actions):
            self._sm_final_action = actions.detach().clone()
            self.action_delta.copy_((actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(actions)
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._contact_bonus.zero_()
            if self._v4_ready and self.cases is not None:
                j_clock = J_CLOCK_START + self.episode_length_buf.float() * self.step_dt
                ids = torch.where((~self.launch_done) & (j_clock >= 2.00 - 1e-6))[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    env = SeedScanEnv(
        cfg, cases=all_cases, reset_noise=zero_panel_reset_noise(total_lanes, 20261206),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.7, calf_nm=45.4,
        hip_thigh_vel=30.1, calf_vel=15.7, leg_kp=35.0, leg_kd=1.0,
    )
    v33d_actor, _ = load_ppo_initialized_actor(source_path, device)
    v33d_actor.load_state_dict(trained["actor"], strict=True)
    v33d_actor.configure_approach_gate(0.25)
    v33d_actor.eval()

    loco_ckpt = MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt"
    loco_rec = BasicLocomotionPolicy(
        total_lanes, device,
        cfg=BasicLocomotionConfig(
            kp_x=0.8, kd_x=0.4, vx_max_fwd=0.35, vx_max_bwd=0.35,
            kp_y=0.8, kd_y=0.4, vy_max=0.30, kp_yaw=1.2, kd_yaw=0.25, wz_max=0.50,
            deadband_pos_m=0.10, deadband_yaw_rad=0.10, ramp_delay_s=0.0, ramp_duration_s=0.05,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
            arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
        ),
        locomotion_checkpoint=loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    leg_lo, leg_hi = limits[:12, 0] + 0.02, limits[:12, 1] - 0.02
    prejump_arm_np = np.array([-0.980, 1.182, -2.370, -1.739, -0.992, -0.706], dtype=np.float32)
    default_arm_np = default_q[12:].cpu().numpy().astype(np.float32)

    # 8 key jump-balance parameters to scan smoothly:
    # [takeoff_x, t_j2h, push_f_thigh, push_r_thigh, push_f_calf, push_r_calf, rear_lead_s, push_kp]
    NAMES = ["takeoff_x", "t_j2h", "push_f_thigh", "push_r_thigh", "push_f_calf", "push_r_calf", "rear_lead_s", "push_kp"]
    LO = np.array([0.52, 0.56, -0.80, 0.70, -1.15, -1.35, -0.055, 42.0], dtype=np.float32)
    HI = np.array([0.74, 0.68, -0.10, 1.30, -0.84, -0.86, +0.010, 72.0], dtype=np.float32)
    MEAN = np.array([0.60, 0.62, -0.52, 1.04, -0.88, -1.08, -0.030, 58.0], dtype=np.float32)

    def eval_cands(cands_np):
        P_c = torch.tensor(cands_np, dtype=torch.float32, device=device)
        P = P_c[:, None, :].expand(n_cands, k_serves, -1).reshape(total_lanes, -1)
        tx, t_j2h, p_ft, p_rt, p_fc, p_rc, r_lead, p_kp = P.unbind(dim=1)

        rn = zero_panel_reset_noise(total_lanes, 20261206)
        rn["root_xy_m"][:, 0] = tx.cpu().numpy()
        rn["root_xy_m"][:, 1] = -0.02
        rn["joint_position_rad"][:, 12:] = (prejump_arm_np - default_arm_np)[None, :]
        env.reset_noise = rn
        with torch.inference_mode():
            env._sm_residual_controller.reset()
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            env.rally_records.clear()
            env.episode_records.clear()
            loco_rec.reset()
            obs, _ = wrapper.reset()

            t_c0 = torch.full((total_lanes,), 99.0, device=device)
            trig = torch.zeros(total_lanes, dtype=torch.bool, device=device)
            landed_tick = torch.full((total_lanes,), -1, dtype=torch.long, device=device)
            land_xy = torch.zeros((total_lanes, 2), device=device)
            max_z = torch.zeros(total_lanes, device=device)
            signed_p_hit = torch.zeros(total_lanes, device=device)
            abs_p_hit = torch.zeros(total_lanes, device=device)
            bg_ever = torch.zeros(total_lanes, dtype=torch.bool, device=device)
            ev_t = torch.full((total_lanes,), 2.75, device=device)

            for tick in range(T_EP):
                pub = obs["policy"] if hasattr(obs, "keys") else obs
                j_clock = torch.full((total_lanes,), J_CLOCK_START + tick * 0.01, device=device)
                j_obs = pub.clone()
                j_obs[:, 775] = j_clock
                if tick < 10:
                    j_obs[:, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)

                rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
                v33d_res = v33d_actor._gated_distribution(j_obs, rg, release_time=env.rally.release_time + J_CLOCK_START).loc.clamp(-1.0, 1.0)
                arm_res = torch.zeros_like(v33d_res); arm_res[:, 12:] = v33d_res[:, 12:]
                g07_act = env._sm_residual_controller.apply_residual({"policy": j_obs}, arm_res, default_q, limits).detach()

                rc = env._sm_residual_controller.reference_controller
                newly = rc.planned & (~trig)
                if bool(newly.any()):
                    ids = torch.where(newly)[0]
                    ev_t[ids] = rc.event_time[ids]
                    t_c0[ids] = torch.maximum(rc.event_time[ids] - t_j2h[ids], j_clock[ids])
                    trig[ids] = True

                wb = j_obs[:, 3:6]; gb = j_obs[:, 6:9]; qd_leg = j_obs[:, 27:39]
                p_est = torch.atan2(gb[:, 0], -gb[:, 2].clamp(max=-1e-4))
                r_est = torch.atan2(-gb[:, 1], -gb[:, 2].clamp(max=-1e-4))
                p_fb = (0.60 * p_est + 0.09 * wb[:, 1]).clamp(-0.45, 0.45)
                r_fb = (0.42 * r_est + 0.05 * wb[:, 0]).clamp(-0.35, 0.35)

                t_p0_f = t_c0 + 0.21
                t_p0_r = (t_p0_f - r_lead).clamp(min=t_c0 + 0.08)
                t_tk0_f = t_p0_f + 0.145
                t_tk0_r = t_p0_r + 0.145
                t_ca0 = torch.maximum(t_tk0_f, t_tk0_r) + 0.20

                u_cf = ((j_clock - t_c0) / 0.21).clamp(0.0, 1.0); u_cf = u_cf * u_cf * (3.0 - 2.0 * u_cf)
                u_cr = ((j_clock - t_c0) / (t_p0_r - t_c0).clamp_min(0.05)).clamp(0.0, 1.0); u_cr = u_cr * u_cr * (3.0 - 2.0 * u_cr)
                in_cf = trig & (j_clock >= t_c0) & (j_clock < t_p0_f)
                in_pf = trig & (j_clock >= t_p0_f) & (j_clock < t_tk0_f)
                in_tf = trig & (j_clock >= t_tk0_f) & (j_clock < t_ca0)
                in_cr = trig & (j_clock >= t_c0) & (j_clock < t_p0_r)
                in_pr = trig & (j_clock >= t_p0_r) & (j_clock < t_tk0_r)
                in_tr = trig & (j_clock >= t_tk0_r) & (j_clock < t_ca0)
                in_ca = trig & (j_clock >= t_ca0)

                s_ft = default_q[4].expand(total_lanes) + 0.30 * p_fb
                s_rt = default_q[6].expand(total_lanes) - 0.30 * p_fb
                ft = torch.where(in_cf, torch.lerp(s_ft, torch.full((total_lanes,), 1.62, device=device), u_cf), s_ft)
                fc = torch.where(in_cf, torch.lerp(default_q[8].expand(total_lanes), torch.full((total_lanes,), -2.37, device=device), u_cf), default_q[8].expand(total_lanes))
                ft = torch.where(in_pf, p_ft, torch.where(in_tf, torch.full((total_lanes,), 1.25, device=device), ft))
                fc = torch.where(in_pf, p_fc, torch.where(in_tf, torch.full((total_lanes,), -2.50, device=device), fc))

                rt = torch.where(in_cr, torch.lerp(s_rt, torch.full((total_lanes,), 1.55, device=device), u_cr), s_rt)
                rc_ = torch.where(in_cr, torch.lerp(default_q[10].expand(total_lanes), torch.full((total_lanes,), -2.14, device=device), u_cr), default_q[10].expand(total_lanes))
                rt = torch.where(in_pr, p_rt, torch.where(in_tr, torch.full((total_lanes,), 1.02, device=device), rt))
                rc_ = torch.where(in_pr, p_rc, torch.where(in_tr, torch.full((total_lanes,), -2.38, device=device), rc_))

                u_ca = ((j_clock - t_ca0) / 0.08).clamp(0.0, 1.0)
                ft = torch.where(in_ca, torch.lerp(torch.full((total_lanes,), 1.25, device=device), torch.full((total_lanes,), 0.78, device=device), u_ca) + p_fb, ft)
                rt = torch.where(in_ca, torch.lerp(torch.full((total_lanes,), 1.02, device=device), torch.full((total_lanes,), 1.25, device=device), u_ca) - p_fb, rt)
                fc = torch.where(in_ca, torch.lerp(torch.full((total_lanes,), -2.50, device=device), torch.full((total_lanes,), -1.68, device=device), u_ca), fc)
                rc_ = torch.where(in_ca, torch.lerp(torch.full((total_lanes,), -2.38, device=device), torch.full((total_lanes,), -1.78, device=device), u_ca), rc_)

                in_push = in_pf | in_pr
                h_b = torch.where(in_cf | in_push | in_tf, torch.full((total_lanes,), -0.10, device=device), torch.full((total_lanes,), 0.10, device=device))
                h_r = torch.where(in_ca, r_fb, 0.25 * r_est)
                q_leg = torch.stack((h_b+h_r, -h_b+h_r, h_b+h_r, -h_b+h_r, ft, ft, rt, rt, fc, fc, rc_, rc_), dim=-1)
                q_leg = (q_leg + torch.where(in_ca[:, None], -0.075 * qd_leg, torch.zeros_like(qd_leg))).clamp(leg_lo[None], leg_hi[None])

                kp_l = torch.where(in_push, p_kp, torch.where(in_ca, torch.full((total_lanes,), 38.0, device=device), torch.full((total_lanes,), 35.0, device=device)))
                kd_l = torch.where(in_push, torch.full((total_lanes,), 0.35, device=device), torch.where(in_ca, torch.full((total_lanes,), 1.20, device=device), torch.full((total_lanes,), 1.00, device=device)))

                ft_cnt = (j_obs[:, 57:61] > 0.5).sum(dim=1)
                jl = (landed_tick < 0) & env.observed_airborne_seen & (ft_cnt >= 2) & (j_clock >= t_c0 + 0.52)
                if bool(jl.any()):
                    ji = torch.where(jl)[0]
                    landed_tick[ji] = tick
                    land_xy[ji] = (env.robot.data.root_link_pos_w[ji] - env.scene.env_origins[ji])[:, :2]
                    loco_rec.reset(ji)
                in_lrec = (landed_tick >= 0) & ((tick - landed_tick) >= 10)
                if bool(in_lrec.any()):
                    rl = env.robot.data.root_link_pos_w - env.scene.env_origins
                    ry = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                    la, _ = loco_rec.act(public_obs=j_obs, root_xy=rl[:, :2], root_yaw=ry, target_xy=land_xy, target_yaw=torch.zeros(total_lanes, device=device), default_joint_pos=default_q, joint_limits=limits, active_mask=in_lrec)
                    q_leg = torch.where(in_lrec[:, None], decode_norm_to_q(la, limits)[:, :12], q_leg)
                    kp_l = torch.where(in_lrec, torch.full_like(kp_l, 28.0), kp_l)
                    kd_l = torch.where(in_lrec, torch.full_like(kd_l, 0.70), kd_l)

                q_comb = decode_norm_to_q(g07_act, limits)
                q_comb[:, :12] = q_leg
                update_leg_pd_gains(env, act_state, kp_l, kd_l)
                obs, _, _, _ = wrapper.step(encode_q_to_norm(q_comb, limits))

                d = env.robot.data
                max_z = torch.maximum(max_z, d.root_link_pos_w[:, 2])
                p_deg = torch.rad2deg(torch.atan2(d.projected_gravity_b[:, 0], -d.projected_gravity_b[:, 2].clamp(max=-1e-4)))
                at_h = (j_clock - ev_t).abs() < 0.015
                signed_p_hit = torch.where(at_h, p_deg, signed_p_hit)
                abs_p_hit = torch.where((j_clock - ev_t).abs() < 0.05, torch.maximum(abs_p_hit, p_deg.abs()), abs_p_hit)
                bg_ever |= env.body_ground_seen | (d.root_link_pos_w[:, 2] < 0.13) | (d.projected_gravity_b[:, 2] > -0.45)

            r = env.rally
            qstr = (r.legal_initial_contact & r.string_hit & r.airborne_string_hit).float()
            rel_ok = (qstr > 0.5) & r.released & (r.outgoing_velocity[:, 0] > 0) & (r.outgoing_velocity.norm(dim=1) >= 5.0) & (~r.faulted())
            tgt = (rel_ok & r.crossed_net & r.landed_target).float()
            down = (rel_ok & (r.outgoing_velocity[:, 2] <= -1.0)).float()
            safe = (~bg_ever).float() * (env.robot.data.root_link_pos_w[:, 2] > 0.23).float()
            c5 = tgt * safe
            sc = 6.0 * c5 + 4.0 * tgt + 3.0 * qstr + 5.0 * safe + 2.0 * down + 2.5 * (max_z - 0.68).clamp(-0.2, 0.18) - 0.12 * (abs_p_hit - 8.0).clamp_min(0.0) - 4.0 * bg_ever.float() - 5.0 * r.robot_net_fault.float()

        def agg(x): return x.reshape(n_cands, k_serves).mean(dim=1).cpu().numpy()
        return {
            "score": agg(sc), "c5": agg(c5), "tgt": agg(tgt), "qstr": agg(qstr), "safe": agg(safe),
            "z": agg(max_z), "p_abs": agg(abs_p_hit), "p_sgn": agg(signed_p_hit), "rnet": agg(r.robot_net_fault.float()),
        }

    rng = np.random.default_rng(20261206)
    mean = MEAN.copy()
    std = 0.25 * (HI - LO)
    best = None
    t0 = time.perf_counter()
    for it in range(4):
        cands = rng.normal(mean[None], std[None], size=(n_cands, len(LO))).astype(np.float32)
        cands[0] = mean
        if best is not None: cands[1] = best["params"]
        cands = np.clip(cands, LO[None], HI[None])
        res = eval_cands(cands)
        bi = int(np.argmax(res["score"]))
        if best is None or res["score"][bi] > best["score"]:
            best = {k: float(v[bi]) for k, v in res.items()}
            best["params"] = cands[bi].copy()
        elites = cands[np.argsort(res["score"])[-8:]]
        mean = 0.65 * elites.mean(axis=0) + 0.35 * mean
        std = np.maximum(0.65 * elites.std(axis=0) + 0.35 * std, 0.04 * (HI - LO))
        print(
            f"  it={it} ({time.perf_counter()-t0:4.0f}s) | sc={res['score'][bi]:5.2f} c5={res['c5'][bi]*100:4.0f}% tgt={res['tgt'][bi]*100:4.0f}% "
            f"qstr={res['qstr'][bi]*100:4.0f}% safe={res['safe'][bi]*100:4.0f}% z={res['z'][bi]:.3f}m "
            f"p_hit={res['p_sgn'][bi]:+5.1f}° (abs={res['p_abs'][bi]:4.1f}°) rnet={res['rnet'][bi]:.2f}",
            flush=True,
        )

    out = {
        "best": {k: (v.tolist() if isinstance(v, np.ndarray) else round(float(v), 4)) for k, v in best.items()},
        "named": {k: round(float(v), 4) for k, v in zip(NAMES, best["params"])},
    }
    (args.output / "level_seed.json").write_text(json.dumps(out, indent=2))
    print(f"[SAVED] {args.output / 'level_seed.json'}\n  named={out['named']}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
