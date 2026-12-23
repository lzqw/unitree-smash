#!/usr/bin/env python3
"""Exp. 2 Real Exact 16 kHz Spatiotemporal Reachability Envelope Sweep:
Evaluates (Initial Offset d_xy in [0.00, 1.50] m) x (Available Time T_avail via dt_clear sweep)
directly in uninterrupted exact 16 kHz PhysX on the calibrated 21.4696 kg Go2+PiPER platform
for BOTH:
  - `--modality jump_smash` (Ours Step 31V, 7 dt_clear levels x 256 = 1,792 exact 16 kHz episodes)
  - `--modality ground_hit` (eth_normal_hit champion_physx_v2, 5 dt_clear levels x 256 = 1,280 episodes)

Saves per-episode `(d_xy_m, T_avail_s, T_move_s, HR, LRS, DSR, CSSR_rel, T_opp_s, t_int_s,
z_hit_m, theta_out_deg, v_out_mps, d_land_m, bms_safe)` to power Fig. 2B (Spatiotemporal
Reachability Scatter + Empirical >80% / 50% / Kinematic Limit Contours).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
EXP2_DIR = Path("/home/autodrive/LZQW/EXP2")
EXPERIMENTS_DIR = Path("/home/autodrive/LZQW/experiments")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
E2_DIR = EXPERIMENTS_DIR / "E2_clean_move_highjump_c5"
MOVE_ROOT = EXPERIMENTS_DIR / "move_to_takeoff_jumpspike"
for _p in (str(REAL_ROOT), str(EXPERIMENTS_DIR), str(EXP1_DIR), str(E2_DIR), str(MOVE_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

CHAMP_DIR = E2_DIR / "final_2147kg_calibrated_champion"
ACTOR_CKPT = CHAMP_DIR / "step31v_downaim_4regime_champion.pt"
BRIDGE_CKPT = CHAMP_DIR / "step31_running_jump_bridge_v5_champion.pt"
LOCO_CKPT = CHAMP_DIR / "loco_v4_sprint_champion.pt"
ETH_CKPT = EXPERIMENTS_DIR / "eth_normal_hit/runs/champion_physx_v2/champion_physx_v2.pt"
NET_X_M = 1.50
NET_SAFE_MAX_X_M = 1.195


def build_sweep_batch(
    hc_cases: list[dict[str, Any]],
    anchor_xy: tuple[float, float],
    dt_clear_s: float,
    seed: int,
    n_trials: int = 256,
    d_max_m: float = 1.50,
) -> list[dict[str, Any]]:
    """Build 256 stratified legal (d_xy in [0, d_max_m], legal court direction, mirror-paired serve) trials."""
    rng = np.random.default_rng(seed)
    ax, ay = anchor_xy
    # Stratified d_xy across [0.00, d_max_m] with extra resolution at low/mid offsets
    edges = np.linspace(0.0, d_max_m, n_trials + 1)
    d_vals = rng.uniform(edges[:-1], edges[1:])
    d_vals[0:8] = 0.0  # Exact d = 0 anchor points per T_avail band
    rng.shuffle(d_vals)

    # Legal directions (avoiding x > NET_SAFE_MAX_X_M):
    # For small d (d <= 0.39 m), all 8 rays are legal; for larger d, sample across the 5 legal own-half rays (0, 180, 225, 270, 315)
    rays_all = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    rays_back = [0.0, 180.0, 225.0, 270.0, 315.0]
    trials = []
    for i in range(n_trials):
        c_idx = (i * 2 + (i // 64)) % len(hc_cases)  # balanced across Panel A & Panel B mirror pairs
        d = float(d_vals[i])
        max_dx_legal = NET_SAFE_MAX_X_M - ax - 0.015
        if d <= max_dx_legal:
            phi = rays_all[i % len(rays_all)]
        else:
            phi = rays_back[i % len(rays_back)]
        rad = math.radians(phi)
        dx = d * math.sin(rad)
        dy = -d * math.cos(rad)
        sx, sy = ax + dx, ay + dy
        if sx > NET_SAFE_MAX_X_M:
            # Project onto rear-court ray with exact same radius d!
            dx, dy = -d, 0.0
            phi = 270.0
            sx, sy = ax + dx, ay + dy
        ft = float(hc_cases[c_idx]["highclear_meta"]["full_flight_time_s"])
        trials.append({
            "trial_idx": i,
            "dt_clear_s": round(float(dt_clear_s), 3),
            "T_avail_s": round(ft, 4),
            "T_move_s": round(max(0.0, ft - 0.794), 4),
            "case_idx": c_idx,
            "case_id": str(hc_cases[c_idx]["case_id"]),
            "d_xy_m": round(d, 4),
            "spawn_phi_deg": phi,
            "start_xy_m": [round(sx, 5), round(sy, 5)],
            "anchor_xy_m": [round(ax, 5), round(ay, 5)],
        })
    return trials


def main() -> None:
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modality", choices=["jump_smash", "ground_hit"], required=True)
    ap.add_argument("--dt-clears", type=str, default=None, help="Comma-separated dt_clear_s values")
    ap.add_argument("--n-per-band", type=int, default=256)
    ap.add_argument("--d-max-m", type=float, default=1.50)
    ap.add_argument("--aero-length-m", type=float, default=4.1)
    ap.add_argument("--actor-ckpt", type=Path, default=ACTOR_CKPT)
    ap.add_argument("--eth-ckpt", type=Path, default=ETH_CKPT)
    ap.add_argument("--rc-event-residual-s", type=float, default=0.028)
    ap.add_argument("--contact-normal-pitch-rad", type=float, default=-0.010)
    ap.add_argument("--t-ho", type=float, default=0.784)
    ap.add_argument("--aim-x", type=float, default=3.40)
    ap.add_argument("--goal-id", type=int, default=1)
    ap.add_argument("--z-sweet", type=float, default=1.18)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    import torch
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from clean_highjump_controller import Go2BMS69SoCGuard
    from real_shuttle_trajectories import convert_cases_to_real_highclear_batch, causal_predict_intercept_batch_real
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract

    drag_k = 1.0 / float(args.aero_length_m)
    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)
    args.output.mkdir(parents=True, exist_ok=True)

    trained_js = torch.load(args.actor_ckpt, map_location="cpu", weights_only=False)
    b_meta = torch.load(BRIDGE_CKPT, map_location="cpu", weights_only=False)
    bridge_off_x, bridge_off_y = 0.144, 0.0
    ready_x = float(b_meta["anchor_xy_m"][0]) + bridge_off_x
    ready_y = float(b_meta["anchor_xy_m"][1]) + bridge_off_y

    source_path = Path(trained_js["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, cases_raw, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)

    if args.dt_clears:
        dt_clears = [float(x.strip()) for x in args.dt_clears.split(",")]
    elif args.modality == "jump_smash":
        dt_clears = [0.10, 0.35, 0.60, 0.85, 1.05, 1.35, 1.65]
    else:
        dt_clears = [0.10, 0.35, 0.60, 0.85, 1.05]

    batch_size = int(args.n_per_band)
    all_rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    if args.modality == "jump_smash":
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        pass
        from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
        from quadsmash.rl.supermimic_task_contract import make_task_cfg, validate_sweep_contract, zero_panel_reset_noise
        from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
        from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
        from quadsmash.tasks.stand import jump_metrics
        from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
        from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
        from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
        from clean_highjump_controller import (
            CausalHighZGatedDualActor, apply_2147_com_rebalance, apply_causal_posthit_landing_settle_kd,
            apply_causal_shortfall_oblique_jump, apply_robot_usd_override, compute_causal_height_adaptive_push,
            configure_env_actuators, resolve_robot_usd_override, update_leg_pd_and_calf_effort,
        )
        from fast_crouch_bridge_runner import FastCrouchBridgeRunner

        meta_c = trained_js.get("metadata", {}).get("causal_highz_dual") or {}
        relaxed_proto = relaxed_scoring_protocol()
        run_contract = dict(contract, relaxed_scoring=relaxed_proto)
        pe = resolve_contract(trained_js)[0]
        rec_mode = pe["recovery_gate"]

        cfg = make_task_cfg(batch_size, run_contract, protocol, receipt, execution_root=exec_root)
        cfg.sim.dt = 6.25e-5
        cfg.decimation = cfg.sim.render_interval = 160
        cfg.episode_length_s = 6.20
        cfg.seed = 882072
        cfg.sim.device = "cuda:0"
        validate_sweep_contract(cfg, run_contract, None)
        cfg.drag_k_per_m = float(drag_k)
        apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

        class TrueSimLaunchEnv(SuperMimicEnvV1, FrozenPanelEnv):
            def _pre_physics_step(self, final_actions: torch.Tensor):
                self._sm_final_action = final_actions.detach().clone()
                self.action_delta.copy_((final_actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
                self._record_action(final_actions)
                self.action_clip_count += (final_actions.abs() > 1.0).sum(1)
                limits_l = self.robot.data.joint_pos_limits[:, self.joint_ids]
                targets = limits_l[..., 0] + 0.5 * (self.last_action + 1.0) * (limits_l[..., 1] - limits_l[..., 0])
                self.targets.copy_(self.robot.data.default_joint_pos)
                self.targets[:, self.joint_ids] = targets
                self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone()
                self._contact_bonus.zero_()
                if self._v4_ready and self.cases is not None:
                    ids = torch.where(~self.launch_done)[0]
                    if len(ids):
                        self.initialize_rally_launch(ids)

        hc_init = convert_cases_to_real_highclear_batch(cases_raw, dt_clear_s=dt_clears[0], handoff_slice_rem_s=None, drag_k=drag_k, flight_time_mode="add_dt")
        env = TrueSimLaunchEnv(
            cfg, cases=[hc_init[i % len(hc_init)] for i in range(batch_size)],
            reset_noise=zero_panel_reset_noise(batch_size, 882072),
            residual_policy_checkpoint=source, g07_execution_root=exec_root,
            contact_flight_recovery=run_contract["contact_flight_recovery"],
            relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
        )
        wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
        act_state = configure_env_actuators(env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5, hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50)
        bms_guard = Go2BMS69SoCGuard(batch_size, act_state["leg_ids"], device, dt_s=0.01)
        default_q = env._sm_residual_default; limits = env._sm_residual_limits
        full_25 = torch.full((batch_size,), 25.0, device=device)
        full_05 = torch.full((batch_size,), 0.50, device=device)
        full_235 = torch.full((batch_size,), 23.5, device=device)
        full_loco_cf = torch.full((batch_size,), 35.0, device=device)
        full_br_cf = torch.full((batch_size,), 32.0, device=device)

        def load_act(key: str):
            a, _ = load_ppo_initialized_actor(source_path, device)
            a.load_state_dict(trained_js.get(key, trained_js["actor"]), strict=True)
            a.configure_approach_gate(pe["arm_preparation_seconds"]); a.eval()
            return a

        exec_actor = CausalHighZGatedDualActor(
            load_act("actor"), load_act("actor_highz_specialist"), env,
            dz_gate_lo=float(meta_c.get("dz_gate_lo", -0.008)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.014)),
            actor_ext_hz=load_act("actor_ext_highz_specialist"), dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.014)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.014)),
            actor_lf=load_act("actor_lf_specialist"), dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.068)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.022)),
            fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
        )
        fast_bridge = FastCrouchBridgeRunner(BRIDGE_CKPT, batch_size, device)
        lcfg_far = BasicLocomotionConfig(kp_x=4.20, kd_x=0.50, vx_max_fwd=1.65, vx_max_bwd=1.20, kp_y=4.20, kd_y=0.50, vy_max=1.15, ki_xy=1.00, i_max_mps=0.16, i_radius_m=0.10, kp_yaw=3.40, kd_yaw=0.22, wz_max=1.85, deadband_pos_m=0.005, deadband_yaw_rad=0.020, ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0, thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0, arm_prepose_mode="neutral", tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060, settle_ticks=999999, settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False)
        lcfg_near = BasicLocomotionConfig(kp_x=3.20, kd_x=0.22, vx_max_fwd=1.45, vx_max_bwd=1.05, kp_y=3.20, kd_y=0.22, vy_max=0.90, ki_xy=1.80, i_max_mps=0.16, i_radius_m=0.18, kp_yaw=2.80, kd_yaw=0.22, wz_max=0.95, deadband_pos_m=0.005, deadband_yaw_rad=0.020, ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0, thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0, arm_prepose_mode="neutral", tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060, settle_ticks=999999, settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False)
        loco_far = BasicLocomotionPolicy(batch_size, device, cfg=lcfg_far, locomotion_checkpoint=LOCO_CKPT, manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root)
        loco_near = BasicLocomotionPolicy(batch_size, device, cfg=lcfg_near, locomotion_checkpoint=LOCO_CKPT, manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root)
        scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
        scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

        with torch.inference_mode():
            for bi, dtc in enumerate(dt_clears):
                hc_band = convert_cases_to_real_highclear_batch(cases_raw, dt_clear_s=dtc, handoff_slice_rem_s=None, drag_k=drag_k, flight_time_mode="add_dt")
                trials = build_sweep_batch(hc_band, (ready_x, ready_y), dtc, seed=20261212 + bi * 101, n_trials=batch_size, d_max_m=args.d_max_m)
                env.cases = [hc_band[tr["case_idx"]] for tr in trials]
                noise = zero_panel_reset_noise(batch_size, 882072 + bi)
                tgt_xy = torch.tensor([[ready_x - 0.003, ready_y]], device=device).expand(batch_size, 2).clone()
                tgt_yaw = torch.zeros(batch_size, device=device)
                anchor_t = torch.tensor([[ready_x, ready_y]], device=device).expand(batch_size, 2).clone()
                bridge_off_t = torch.tensor([[bridge_off_x, bridge_off_y]], device=device).expand(batch_size, 2).clone()
                for i, tr in enumerate(trials):
                    noise["root_xy_m"][i, 0] = tr["start_xy_m"][0]
                    noise["root_xy_m"][i, 1] = tr["start_xy_m"][1]
                env.reset_noise = noise

                update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
                bms_guard.reset(); loco_far.reset(); loco_near.reset(); fast_bridge.reset()
                env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
                obs, _ = wrapper.reset(); p_obs = obs["policy"]
                rc = env._sm_residual_controller.reference_controller
                rc.physics["quadratic_drag_k_per_m"] = float(drag_k)

                init_rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
                is_near_lane = (init_rloc[:, :2] - anchor_t).norm(dim=-1) < 0.065

                ep0_active = torch.ones(batch_size, dtype=torch.bool, device=device)
                in_jump = torch.zeros(batch_size, dtype=torch.bool, device=device)
                aborted = torch.zeros(batch_size, dtype=torch.bool, device=device)
                early_quiet = torch.zeros(batch_size, dtype=torch.bool, device=device)
                pre_planted = torch.zeros(batch_size, dtype=torch.bool, device=device)
                pred_locked = torch.zeros(batch_size, dtype=torch.bool, device=device)
                jump_start_s = torch.zeros(batch_size, device=device)
                t_hit_pred = torch.full((batch_size,), float("nan"), device=device)

                cursor = len(env.rally_records)
                first_rec: dict[int, dict] = {}
                max_ticks = int(round((dtc + 3.60) / 0.01))
                t_b = time.perf_counter()

                for tick in range(max_ticks):
                    t_now = env.episode_length_buf.float() * env.step_dt
                    rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
                    rvel = env.robot.data.root_com_lin_vel_w[:, :2]
                    spd_xy = rvel.norm(dim=-1)
                    yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                    pos_err = (rloc[:, :2] - anchor_t).norm(dim=-1)

                    need_pred = ep0_active & (~pred_locked) & env.launch_done & (t_now >= 0.04 - 1e-6)
                    if bool(need_pred.any()):
                        pids = torch.where(need_pred)[0]
                        bp_w = (env.shuttle.data.root_pos_w[pids] - env.scene.env_origins[pids]).cpu().numpy()
                        bv_w = env.shuttle.data.root_lin_vel_w[pids].cpu().numpy()
                        val, trem_np, _ = causal_predict_intercept_batch_real(bp_w, bv_w, intercept_x=1.10, drag_k=drag_k)
                        t_now_np = t_now[pids].cpu().numpy()
                        for k_i, lane_i in enumerate(pids.cpu().tolist()):
                            if val[k_i] and math.isfinite(trem_np[k_i]):
                                t_hit_pred[lane_i] = float(t_now_np[k_i] + trem_np[k_i])
                                pred_locked[lane_i] = True

                    tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
                    at_dl = ep0_active & (~in_jump) & (~aborted) & pred_locked & (tau_rem <= float(args.t_ho) + 1e-6)
                    abort_now = at_dl & (pos_err > 0.35)
                    if bool(abort_now.any()):
                        aborted |= abort_now
                    enter_now = at_dl & (~abort_now)
                    if bool(enter_now.any()):
                        eids = torch.where(enter_now)[0]
                        in_jump[eids] = True; jump_start_s[eids] = t_now[eids]
                        fast_bridge.reset(eids)
                        env.observed_airborne[eids] = False; env.observed_airborne_seen[eids] = False; env._observed_air_time[eids] = 0.0
                        had_bg = env.body_ground_seen[eids].clone(); max_bg_f = env.maximum_body_ground_force[eids].clone()
                        jump_metrics.reset(env, eids)
                        env.body_ground_seen[eids] = had_bg; env.maximum_body_ground_force[eids] = max_bg_f
                        env._sm_reset_events(eids); env._sm_body[eids] = had_bg; env._sm_residual_controller.reset(eids)
                        rc.parameters[eids, 37] = (rc.base[37] + float(args.contact_normal_pitch_rad)).clamp(-0.35, 0.35)
                        if float(args.rc_event_residual_s) != 0.0:
                            rc.parameters[eids, 25] = rc.base[25] + float(args.rc_event_residual_s)

                    in_move = ep0_active & (~in_jump)
                    act = torch.zeros((batch_size, 18), device=device, dtype=p_obs.dtype)
                    kp_all = full_25.clone(); kd_all = full_05.clone()
                    cf_all = torch.where(in_move, full_loco_cf, full_235)

                    if bool(in_move.any()):
                        tgt_err = (rloc[:, :2] - tgt_xy).norm(dim=-1)
                        early_quiet |= in_move & (~aborted) & pred_locked & (tgt_err <= 0.005) & (spd_xy <= 0.06) & (yaw_now.abs() <= 0.06)
                        early_quiet &= (tgt_err <= 0.014)
                        if bool(early_quiet.any()):
                            loco_far.int_err_xy[early_quiet] = 0.0
                            loco_near.int_err_xy[early_quiet] = 0.0
                        pre_planted |= in_move & (~aborted) & (~is_near_lane) & pred_locked & (tau_rem <= float(args.t_ho) + 0.14) & (pos_err <= 0.055)
                        hold_cur = (~pred_locked) | aborted | early_quiet | pre_planted
                        eff_tgt_xy = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)
                        m_far, _ = loco_far.act(public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now, target_xy=eff_tgt_xy, target_yaw=tgt_yaw, default_joint_pos=default_q, joint_limits=limits, active_mask=in_move & (~is_near_lane))
                        m_near, _ = loco_near.act(public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now, target_xy=eff_tgt_xy, target_yaw=tgt_yaw, default_joint_pos=default_q, joint_limits=limits, active_mask=in_move & is_near_lane)
                        act = torch.where(in_move[:, None], torch.where(is_near_lane[:, None], m_near, m_far), act)

                    if bool(in_jump.any()):
                        t_since = (t_now - jump_start_s).clamp_min(0.0)
                        jc = t_since + 2.00
                        jobs = p_obs.clone(); jobs[:, 775] = jc; jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
                        rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
                        rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
                        lrt = env.rally.release_time - jump_start_s + 2.00
                        done_br = fast_bridge.update_tempo_from_rc(rc, in_jump & ep0_active)
                        in_fb = in_jump & ep0_active & (~done_br)
                        in_act = in_jump & ep0_active & done_br
                        if bool(in_act.any()):
                            res = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                            kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(rc, jc, active_mask=in_act, dz_thr_m=float(meta_c.get("dz_thr", 0.024)), dz_span_m=float(meta_c.get("dz_span", 0.085)), base_calf_nm=23.5, max_calf_nm=float(meta_c.get("calf_nm", 40.5)), base_kp=25.0, max_kp=float(meta_c.get("push_kp", 31.8)), base_kd=0.50, min_kd=float(meta_c.get("push_kd", 0.44)), push_lo=float(meta_c.get("push_local_lo", 1.04)), push_hi=float(meta_c.get("push_local_hi", 1.21)))
                            kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, meta_c, active_mask=in_act, rc=rc)
                            res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res, kp_l, kd_l, cf_l, meta_c, active_mask=in_act)
                            res, kp_l, kd_l, cf_l = apply_causal_shortfall_oblique_jump(rc, jc, res, kp_l, kd_l, cf_l, root_xy=rloc[:, :2], root_yaw=yaw_now, root_vel_xy_w=rvel, anchor_xy=anchor_t, active_mask=in_act, gain=0.90, deadzone_m=0.035)
                            if kp_l.ndim == 2 and kp_all.ndim == 1: kp_all = kp_all[:, None].expand(batch_size, 12).clone()
                            if kd_l.ndim == 2 and kd_all.ndim == 1: kd_all = kd_all[:, None].expand(batch_size, 12).clone()
                            if cf_l.ndim == 2 and cf_all.ndim == 1: cf_all = cf_all[:, None].expand(batch_size, 4).clone()
                            kp_all = torch.where(in_act[:, None] if kp_all.ndim == 2 else in_act, kp_l if kp_l.ndim == kp_all.ndim else kp_l[:, None], kp_all)
                            kd_all = torch.where(in_act[:, None] if kd_all.ndim == 2 else in_act, kd_l if kd_l.ndim == kd_all.ndim else kd_l[:, None], kd_all)
                            cf_all = torch.where(in_act[:, None] if cf_all.ndim == 2 else in_act, cf_l if cf_l.ndim == cf_all.ndim else cf_l[:, None], cf_all)
                            j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
                        else:
                            _ = env._sm_residual_controller.base.action({"policy": jobs}, default_q, limits)
                            j_act = act.clone()
                        if bool(in_fb.any()):
                            cf_all = torch.where(in_fb[:, None] if cf_all.ndim == 2 else in_fb, full_br_cf[:, None] if cf_all.ndim == 2 else full_br_cf, cf_all)
                            br_act = fast_bridge.step_action(env, default_q, limits, active_mask=in_fb, anchor_offset_xy=bridge_off_t, clamp_pos_err_m=0.35)
                            env._sm_residual_controller.mixer.reset(torch.where(in_fb)[0])
                            j_act = torch.where(in_fb[:, None], br_act, j_act)
                        act = torch.where(in_jump[:, None], j_act, act)

                    cf_all = bms_guard.clamp_calf_for_bms(cf_all, base_calf_nm=23.5)
                    update_leg_pd_and_calf_effort(env, act_state, kp_all, kd_all, cf_all)
                    obs_n, _, _, _ = wrapper.step(act); p_obs = obs_n["policy"]
                    bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)
                    for rec in env.rally_records[cursor:]:
                        ln = int(rec["env_id"])
                        if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                            first_rec[ln] = rec; ep0_active[ln] = False
                    cursor = len(env.rally_records)
                    if len(first_rec) == batch_size:
                        break

                rem = [i for i in range(batch_size) if i not in first_rec]
                if rem:
                    rids = torch.tensor(rem, dtype=torch.long, device=device)
                    env._inside_step = True
                    try:
                        env.reset_time_outs[rids] = True; env._reset_idx(rids)
                    finally:
                        env._inside_step = False
                    for rec in env.rally_records[cursor:]:
                        ln = int(rec["env_id"])
                        if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                            first_rec[ln] = rec

                c_ok = 0
                for i, tr in enumerate(trials):
                    raw = first_rec[i]
                    sr = score_terminal_episode(raw, scoring_rel)
                    ss = score_terminal_episode(raw, scoring_str)
                    pk = float(bms_guard.peak_sum12_nm[i].item())
                    gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                    bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
                    cp = raw.get("contact_point_m") or [float("nan")] * 3
                    vel_o = raw.get("outgoing_velocity_mps") or [float("nan")] * 3
                    land = raw.get("first_landing_m") or [float("nan")] * 2
                    ct = float(raw.get("contact_time_s", float("nan")))
                    xt = float(raw.get("crossing_time_s", float("nan")))
                    lt = float(raw.get("first_landing_time_s", float("nan")))
                    cp_ok = all(math.isfinite(float(x)) for x in cp)
                    vel_ok = all(math.isfinite(float(x)) for x in vel_o) and bool(raw.get("released", False))
                    land_ok = all(math.isfinite(float(x)) for x in land)
                    bg = bool(raw["jump"].get("body_landing", False))
                    rn = bool(raw.get("robot_net_fault", False))
                    bn = bool(raw.get("shuttle_net_contact", False))
                    vh = bool(raw.get("legal_initial_contact", False) and raw.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
                    lx = float(land[0]) if land_ok else float("nan")
                    ly = float(land[1]) if land_ok else float("nan")
                    lrs = bool(vh and raw.get("crossed_net", False) and (not bn) and (not rn) and (not bg) and (not bool(ss.get("rally_fault", False))) and land_ok and (NET_X_M <= lx <= 8.20) and (abs(ly) <= 2.59))
                    th_deg = math.degrees(math.atan2(float(vel_o[2]), math.hypot(float(vel_o[0]), float(vel_o[1])))) if (vh and vel_ok) else float("nan")
                    v_mag = math.sqrt(sum(float(x) ** 2 for x in vel_o)) if (vh and vel_ok) else float("nan")
                    dsr = bool(lrs and math.isfinite(th_deg) and th_deg < 0.0)
                    cssr = bool(sr["complete5"] and bok)
                    t_opp = (lt - xt) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
                    c_ok += int(cssr)
                    all_rows.append({
                        **tr, "modality": "jump_smash",
                        "HR": vh, "LRS": lrs, "DSR": dsr, "CSSR_rel": cssr, "bms_safe": bok,
                        "aborted": bool(aborted[i].item()), "body_landing": bg,
                        "z_hit_m": round(float(cp[2]), 4) if vh else None,
                        "t_int_s": round(ct, 4) if (vh and math.isfinite(ct)) else None,
                        "theta_out_deg": round(th_deg, 2) if math.isfinite(th_deg) else None,
                        "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                        "d_land_m": round(lx - NET_X_M, 3) if lrs else None,
                        "T_opp_s": round(t_opp, 4) if t_opp is not None else None,
                    })
                print(f"  [JS sweep {bi+1}/{len(dt_clears)} dt_clear={dtc:.2f}s] CSSR={c_ok}/{batch_size} ({100*c_ok/batch_size:.1f}%) wall={time.perf_counter()-t_b:.1f}s", flush=True)

    else:
        from eth_normal_hit.config import resolve_robot_usd_path
        from eth_normal_hit.deployment_adapter import MocapNormalHitCommandPlanner
        from eth_normal_hit.eval_eth_normal_hit import load_actor_from_checkpoint
        from eth_normal_hit.models import ACT_DIM
        from eth_normal_hit.shuttle_perception import quat_inverse_rotate, quat_rotate
        from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4, full_racket_cfg

        actor, cfg, _ = load_actor_from_checkpoint(args.eth_ckpt, str(device), use_ema=False)
        cfg.targets.shuttle_physics_mode = "eth_real"
        cfg.targets.eth_aero_length_range_m = (float(args.aero_length_m), float(args.aero_length_m))
        cfg.targets.target_z_range_m = (0.78, 1.30)
        robot_usd = resolve_robot_usd_path(cfg)
        fr_cfg = full_racket_cfg(num_envs=batch_size, physics_dt=6.25e-5)
        fr_cfg.robot.spawn.usd_path = str(robot_usd)
        if cfg.robot.use_badminton_ready_arm_default:
            for i, qv in enumerate(cfg.robot.badminton_ready_arm_rad):
                fr_cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)
        fr_cfg.sim.device = str(device)
        fr_cfg.episode_length_s = 5.00
        fr_cfg.seed = 882072
        fr_cfg.drag_k_per_m = float(drag_k)

        hc_init = convert_cases_to_real_highclear_batch(cases_raw, dt_clear_s=dt_clears[0], handoff_slice_rem_s=None, drag_k=drag_k, flight_time_mode="add_dt")
        env = FullRacketEnvV4(fr_cfg, cases=[hc_init[i % len(hc_init)] for i in range(batch_size)])
        env.court_config["rally_preparation_seconds"] = 0.0
        jids = list(env.joint_ids)
        all_ids = torch.arange(batch_size, dtype=torch.long, device=device)
        eff = env.robot.data.joint_effort_limits.clone(); vel = env.robot.data.joint_vel_limits.clone()
        kp = env.robot.data.joint_stiffness.clone(); kd = env.robot.data.joint_damping.clone()
        eff[:, jids[:8]] = cfg.robot.go2_hip_thigh_effort_nm; eff[:, jids[8:12]] = cfg.robot.go2_calf_effort_nm
        vel[:, jids[:8]] = cfg.robot.go2_hip_thigh_vel_rad_s; vel[:, jids[8:12]] = cfg.robot.go2_calf_vel_rad_s
        kp[:, jids[:12]] = cfg.robot.go2_kp; kd[:, jids[:12]] = cfg.robot.go2_kd
        if cfg.robot.piper_real_caps:
            eff[:, jids[12:]] = torch.tensor(cfg.robot.piper_effort_nm, device=device)[None, :]
            vel[:, jids[12:]] = torch.tensor(cfg.robot.piper_vel_rad_s, device=device)[None, :]
        kp[:, jids[12:]] = cfg.robot.piper_kp; kd[:, jids[12:]] = cfg.robot.piper_kd
        bms_guard = Go2BMS69SoCGuard(batch_size, jids[:12], device, dt_s=0.01)

        with torch.inference_mode():
            env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_ids)
            env.robot.write_joint_velocity_limit_to_sim(vel, env_ids=all_ids)
            env.robot.write_joint_stiffness_to_sim(kp, env_ids=all_ids)
            env.robot.write_joint_damping_to_sim(kd, env_ids=all_ids)
            for act_name in ("legs", "arm"):
                act_obj = env.robot.actuators.get(act_name)
                if act_obj is None: continue
                for attr, src_t in (("effort_limit_sim", eff), ("effort_limit", eff), ("velocity_limit_sim", vel), ("velocity_limit", vel), ("stiffness", kp), ("damping", kd)):
                    buf = getattr(act_obj, attr, None)
                    if buf is not None: buf.copy_(src_t[:, act_obj.joint_indices])

            _, foot_names_ordered = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
            sensor_names = list(env.feet_contact.body_names)
            sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ordered], dtype=torch.long, device=device)
            default_q18 = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
            limits18 = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
            x_axis = torch.tensor([1.0, 0.0, 0.0], device=device).expand(batch_size, -1)
            scales18 = torch.cat((torch.full((12,), cfg.robot.leg_action_scale_rad, device=device), torch.full((6,), cfg.robot.arm_action_scale_rad, device=device)))
            planner = MocapNormalHitCommandPlanner(batch_size, cfg, target_height_z_m=float(args.z_sweet), aim_opponent_xy_m=(float(args.aim_x), 0.0), device=device)

            for bi, dtc in enumerate(dt_clears):
                hc_band = convert_cases_to_real_highclear_batch(cases_raw, dt_clear_s=dtc, handoff_slice_rem_s=None, drag_k=drag_k, flight_time_mode="add_dt")
                trials = build_sweep_batch(hc_band, (ready_x, ready_y), dtc, seed=20261212 + bi * 101, n_trials=batch_size, d_max_m=args.d_max_m)
                env.cases = [hc_band[tr["case_idx"]] for tr in trials]
                env.reset(); bms_guard.reset(); planner.reset()
                planner.set_tactical_goal(goal_id=int(args.goal_id), external_target_landing_xy=(float(args.aim_x), 0.0))
                root = env.robot.data.default_root_state.clone()
                root[:, :3] += env.scene.env_origins
                for i, tr in enumerate(trials):
                    root[i, 0] = env.scene.env_origins[i, 0] + tr["start_xy_m"][0]
                    root[i, 1] = env.scene.env_origins[i, 1] + tr["start_xy_m"][1]
                env.robot.write_root_state_to_sim(root, env_ids=all_ids)
                env.sim.forward()
                planner.set_ready_pos_xy((ready_x, ready_y))
                prev_act18 = torch.zeros((batch_size, ACT_DIM), device=device)
                max_steps = int(round((dtc + 2.85) / 0.01))
                t_b = time.perf_counter()

                for step in range(max_steps):
                    now_s = env.episode_length_buf.float() * env.step_dt
                    d = env.robot.data
                    base_pos_c = d.root_pos_w - env.scene.env_origins
                    base_q = d.root_link_quat_w
                    omega_w = d.root_com_ang_vel_w
                    base_vel_w = d.root_com_lin_vel_w - torch.linalg.cross(omega_w, quat_rotate(base_q, d.body_com_pos_b[:, 0]))
                    v_b = quat_inverse_rotate(base_q, base_vel_w); w_b = quat_inverse_rotate(base_q, omega_w)
                    fwd_w = quat_rotate(base_q, x_axis)
                    h_xy = fwd_w[:, :2] / fwd_w[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    ee_pos_c = d.body_link_pos_w[:, env.racket_body_id] - env.scene.env_origins
                    ee_q = d.body_link_quat_w[:, env.racket_body_id]
                    ee_n_c = quat_rotate(ee_q, x_axis); ee_v_c = d.body_link_lin_vel_w[:, env.racket_body_id]
                    rkt_p_b = quat_inverse_rotate(base_q, ee_pos_c - base_pos_c)
                    rkt_n_b = quat_inverse_rotate(base_q, ee_n_c); rkt_v_b = quat_inverse_rotate(base_q, ee_v_c)
                    foot_c = (env.feet_contact.data.net_forces_w.norm(dim=-1)[:, sensor_foot_perm] > 1.0).float()
                    ball_pos_c = env.shuttle.data.root_pos_w - env.scene.env_origins
                    ball_vis = env.ball_observation_enabled & (~env.rally.had_contact)
                    plan = planner.step(dt_s=0.01, now_s=now_s, ball_pos_court=ball_pos_c, ball_present=ball_vis, ball_vel_court=None, base_pos_court=base_pos_c, base_vel_xy=base_vel_w[:, :2], add_noise=False)
                    m_pres_f = plan["mocap_present"].float().unsqueeze(-1)
                    ball_p_b = quat_inverse_rotate(base_q, plan["mocap_pos_court"] - base_pos_c) * m_pres_f
                    ball_v_b = quat_inverse_rotate(base_q, plan["mocap_vel_court"]) * m_pres_f
                    vis_f = plan["has_cmd"].float().unsqueeze(-1)
                    rel_p = quat_inverse_rotate(base_q, plan["cmd_pos_court"] - ee_pos_c) * vis_f
                    cmd_n = quat_inverse_rotate(base_q, plan["cmd_normal_court"]) * vis_f
                    cmd_v = quat_inverse_rotate(base_q, plan["cmd_vel_court"]) * vis_f
                    t_rem = plan["time_to_hit_s"].clamp(-0.6, 2.5).unsqueeze(-1) * vis_f
                    actor_obs = torch.cat((v_b, w_b, d.projected_gravity_b, h_xy, base_pos_c[:, :2], d.joint_pos[:, env.joint_ids] - default_q18.unsqueeze(0), d.joint_vel[:, env.joint_ids], prev_act18, foot_c, rkt_p_b, rkt_n_b, rkt_v_b, ball_p_b, ball_v_b, m_pres_f, (ball_p_b - rkt_p_b) * m_pres_f, (ball_v_b - rkt_v_b) * m_pres_f, rel_p, cmd_n, cmd_v, t_rem, vis_f), dim=-1)
                    raw = actor.mean_action(actor_obs).clamp(-cfg.robot.action_clip, cfg.robot.action_clip)
                    prev_act18.copy_(raw)
                    q_tgt = (default_q18.unsqueeze(0) + scales18.unsqueeze(0) * raw).clamp(limits18[:, 0], limits18[:, 1])
                    norm_act = 2.0 * (q_tgt - limits18[:, 0]) / (limits18[:, 1] - limits18[:, 0]).clamp_min(1e-6) - 1.0
                    env.step(norm_act.clamp(-1.0, 1.0))
                    bms_guard.update(env.robot.data.applied_torque, active_mask=env.rally.in_play)
                    if step >= int(round((dtc + 1.15) / 0.01)) and bool((env.launch_done & (~env.rally.in_play)).all()):
                        break

                cursor = len(env.rally_records)
                env._inside_step = True
                try:
                    env.reset_time_outs[:] = True; env._reset_idx(all_ids)
                finally:
                    env._inside_step = False
                recs = {int(r["env_id"]): r for r in env.rally_records[cursor:]}

                l_ok = 0
                for i, tr in enumerate(trials):
                    r = recs[i]
                    cp = r.get("contact_point_m") or [float("nan")] * 3
                    vel_o = r.get("outgoing_velocity_mps") or [float("nan")] * 3
                    land = r.get("first_landing_m") or [float("nan")] * 2
                    ct = float(r.get("contact_time_s", float("nan")))
                    xt = float(r.get("crossing_time_s", float("nan")))
                    lt = float(r.get("first_landing_time_s", float("nan")))
                    cp_ok = all(math.isfinite(float(x)) for x in cp)
                    vel_ok = all(math.isfinite(float(x)) for x in vel_o) and bool(r.get("released", False))
                    land_ok = all(math.isfinite(float(x)) for x in land)
                    bg = bool(r.get("jump", {}).get("body_landing", False))
                    rn = bool(r.get("robot_net_fault", False))
                    bn = bool(r.get("shuttle_net_contact", False))
                    vh = bool(r.get("legal_initial_contact", False) and r.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
                    lx = float(land[0]) if land_ok else float("nan")
                    ly = float(land[1]) if land_ok else float("nan")
                    lrs = bool(vh and r.get("crossed_net", False) and (not bn) and (not rn) and (not bg) and land_ok and (NET_X_M <= lx <= 8.20) and (abs(ly) <= 2.59))
                    th_deg = math.degrees(math.atan2(float(vel_o[2]), math.hypot(float(vel_o[0]), float(vel_o[1])))) if (vh and vel_ok) else float("nan")
                    v_mag = math.sqrt(sum(float(x) ** 2 for x in vel_o)) if (vh and vel_ok) else float("nan")
                    dsr = bool(lrs and math.isfinite(th_deg) and th_deg < 0.0)
                    t_opp = (lt - xt) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
                    pk = float(bms_guard.peak_sum12_nm[i].item())
                    gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                    bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
                    l_ok += int(lrs)
                    all_rows.append({
                        **tr, "modality": "ground_hit",
                        "HR": vh, "LRS": lrs, "DSR": dsr, "CSSR_rel": False, "bms_safe": bok,
                        "aborted": False, "body_landing": bg,
                        "z_hit_m": round(float(cp[2]), 4) if vh else None,
                        "t_int_s": round(ct, 4) if (vh and math.isfinite(ct)) else None,
                        "theta_out_deg": round(th_deg, 2) if math.isfinite(th_deg) else None,
                        "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                        "d_land_m": round(lx - NET_X_M, 3) if lrs else None,
                        "T_opp_s": round(t_opp, 4) if t_opp is not None else None,
                    })
                print(f"  [GH sweep {bi+1}/{len(dt_clears)} dt_clear={dtc:.2f}s] LRS={l_ok}/{batch_size} ({100*l_ok/batch_size:.1f}%) wall={time.perf_counter()-t_b:.1f}s", flush=True)

    out_path = args.output / f"spatiotemporal_sweep_{args.modality}.json"
    out_obj = {
        "schema": "exp2-spatiotemporal-real-shuttle-v1",
        "aero_length_m": float(args.aero_length_m),
        "drag_k_per_m": float(drag_k),
        "modality": args.modality,
        "dt_clears_s": dt_clears,
        "n_per_band": batch_size,
        "d_max_m": float(args.d_max_m),
        "n_total": len(all_rows),
        "bms_safe_count": sum(1 for r in all_rows if r["bms_safe"]),
        "wall_s": round(time.perf_counter() - t_start, 1),
        "episodes": all_rows,
    }
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"[DONE sweep {args.modality}] n={len(all_rows)} bms={out_obj['bms_safe_count']}/{len(all_rows)} wall={out_obj['wall_s']}s -> {out_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
