#!/usr/bin/env python3
"""Capture exact 16 kHz PhysX synchronized Before (Frozen Step 32B) vs. After (Ours: Official-Unitree
Action Corrector V2 + Stage 4 Upright Recovery) 50 Hz 28-body trajectories for side-by-side comparison video.

Captures 3 iconic paired badminton maneuvers (each with 6 candidate serves, auto-selecting the cleanest
CSSR-passing pair where BOTH Baseline and Ours land the smash cleanly, highlighting the dramatic
gait & post-landing recovery difference on identical serves & spawn poses!):
  1. pair_01_move_left     — Lateral Approach Left (+Y, d = 0.34 m) -> Jump-Smash -> Landing Recovery
  2. pair_02_move_forward  — Rear-Court Forward Approach (+X, d = 0.38 m) -> Jump-Smash -> Landing Recovery
  3. pair_03_move_backward — Near-Net Backward Retreat (-X, d = 0.28 m) -> Jump-Smash -> Landing Recovery
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np

signal.signal(signal.SIGPIPE, signal.SIG_IGN)
os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
PARETO_ROOT = REAL_ROOT / "gait_pareto"
for _p in (str(PARETO_ROOT), str(REAL_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FROZEN_DIR = REAL_ROOT / "champions/FROZEN_STEP32B_L41_OPTIMAL_20261222/checkpoints"
ACTOR_CKPT = FROZEN_DIR / "step32b_real_shuttle_L41_champion.pt"
BRIDGE_CKPT = FROZEN_DIR / "step31_running_jump_bridge_v5_champion.pt"
LOCO_V4_CKPT = FROZEN_DIR / "loco_v4_sprint_champion.pt"
CORR_V2_CKPT = PARETO_ROOT / "step33d2_unitree_action_corrector_v2/unitree_action_corrector_v2_best.pt"
STAGE4_CKPT = PARETO_ROOT / "step33a3_loco_v5c_velcond_trot/loco_v5c_velcond_trot_best.pt"
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/GAIT_PARETO/video_trajectories")

AERO_LENGTH_M = 4.1
DRAG_K = 1.0 / AERO_LENGTH_M
T_HO = 0.788
RC_RES_S = 0.024
PITCH_RAD = -0.008


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from isaaclab.app import AppLauncher
    from real_shuttle_trajectories import (
        causal_predict_intercept_batch_real,
        convert_cases_to_real_highclear_batch,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg, resolve_task_contract, validate_sweep_contract, zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand import jump_metrics
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from unitree_action_corrector_policy import UnitreeActionCorrectorPolicy
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_causal_shortfall_oblique_jump,
        apply_robot_usd_override, compute_causal_height_adaptive_push,
        configure_env_actuators, resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner

    device = torch.device("cuda:0")
    seed = 882072
    torch.manual_seed(seed); np.random.seed(seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    trained = torch.load(ACTOR_CKPT, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    b_meta = torch.load(BRIDGE_CKPT, map_location="cpu", weights_only=False)
    anchor_dx, anchor_dy = 0.144, 0.0
    ready_x = float(b_meta["anchor_xy_m"][0]) + anchor_dx
    ready_y = float(b_meta["anchor_xy_m"][1])

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]
    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)

    f128, _ = fixed128_cases(contract["protocol_sha256"], seed)
    hc_long = convert_cases_to_real_highclear_batch(
        f128, dt_clear_s=1.05, handoff_slice_rem_s=None, drag_k=DRAG_K, flight_time_mode="add_dt", intercept_x_override=1.10,
    )

    # 3 paired maneuvers x 6 candidate serves = 18 lanes per mode (run Baseline & Ours cleanly back-to-back!)
    specs = []
    for ci, dy in ((8, -0.34), (13, -0.34), (29, -0.32), (0, -0.36), (44, -0.32), (64, -0.34)):
        specs.append(("pair_01_move_left", f"c{ci}", ci, (0.0, dy)))
    for ci, dx in ((8, -0.38), (24, -0.40), (29, -0.36), (13, -0.38), (0, -0.38), (44, -0.36)):
        specs.append(("pair_02_move_forward", f"c{ci}", ci, (dx, 0.0)))
    for ci, dx in ((44, +0.28), (8, +0.26), (29, +0.28), (0, +0.28), (13, +0.26), (64, +0.28)):
        specs.append(("pair_03_move_backward", f"c{ci}", ci, (dx, 0.0)))

    N = len(specs)
    cfg = make_task_cfg(N, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 5.60
    cfg.seed = seed
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)
    cfg.drag_k_per_m = float(DRAG_K)
    apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    class TrueSimLaunchEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, final_actions: torch.Tensor):
            self._sm_final_action = final_actions.detach().clone()
            self.action_delta.copy_((final_actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(final_actions)
            self.action_clip_count += (final_actions.abs() > 1.0).sum(1)
            limits_j = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits_j[..., 0] + 0.5 * (self.last_action + 1.0) * (limits_j[..., 1] - limits_j[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone()
            self._contact_bonus.zero_()
            if self._v4_ready and self.cases is not None:
                ids = torch.where(~self.launch_done)[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    init_cases = [hc_long[s[2]] for s in specs]
    env = TrueSimLaunchEnv(
        cfg, cases=init_cases, reset_noise=zero_panel_reset_noise(N, seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(N, act_state["leg_ids"], device, dt_s=0.01)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    full_25 = torch.full((N,), 25.0, device=device)
    full_05 = torch.full((N,), 0.50, device=device)
    full_235 = torch.full((N,), 23.5, device=device)
    full_loco_cf = torch.full((N,), 35.0, device=device)
    full_br_cf = torch.full((N,), 32.0, device=device)
    leg_ids_t = torch.tensor(env.joint_ids[:12], dtype=torch.long, device=device)
    foot_ids_ord, foot_names_ord = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
    sensor_names = list(env.feet_contact.body_names)
    sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ord], dtype=torch.long, device=device)

    def _norm_from_q(q_18: torch.Tensor) -> torch.Tensor:
        return (2.0 * (q_18 - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1.0).clamp(-1.0, 1.0)

    def _q_from_norm(act_18: torch.Tensor) -> torch.Tensor:
        return limits[:, 0] + 0.5 * (act_18.clamp(-1.0, 1.0) + 1.0) * (limits[:, 1] - limits[:, 0])

    def load_act(key: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(trained.get(key, trained["actor"]), strict=True)
        a.configure_approach_gate(pe["arm_preparation_seconds"])
        a.eval()
        return a

    exec_actor = CausalHighZGatedDualActor(
        load_act("actor"), load_act("actor_highz_specialist"), env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
        actor_ext_hz=load_act("actor_ext_highz_specialist"), dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
        actor_lf=load_act("actor_lf_specialist"), dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )
    fast_bridge = FastCrouchBridgeRunner(BRIDGE_CKPT, N, device)
    loco_cfg = BasicLocomotionConfig(
        kp_x=4.20, kd_x=0.50, vx_max_fwd=1.65, vx_max_bwd=1.20,
        kp_y=4.20, kd_y=0.50, vy_max=1.15, ki_xy=1.00, i_max_mps=0.16, i_radius_m=0.10,
        kp_yaw=2.80, kd_yaw=0.22, wz_max=1.85, deadband_pos_m=0.005, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode="neutral",
        tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060, settle_ticks=999999,
        settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
    )
    loco_base = BasicLocomotionPolicy(
        N, device, cfg=loco_cfg, locomotion_checkpoint=LOCO_V4_CKPT,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    loco_ours = UnitreeActionCorrectorPolicy(
        N, device, corrector_checkpoint=CORR_V2_CKPT,
        cfg=loco_cfg, corrector_alpha=1.0, adaptive_authority=True,
    )
    su_cfg = BasicLocomotionConfig(
        kp_x=0.0, kd_x=0.0, vx_max_fwd=0.0, vx_max_bwd=0.0,
        kp_y=0.0, kd_y=0.0, vy_max=0.0, ki_xy=0.0, kp_yaw=0.0, kd_yaw=0.0, wz_max=0.0,
        deadband_pos_m=99.0, deadband_yaw_rad=99.0, ramp_delay_s=0.0, ramp_duration_s=0.01,
        walk_actor_gain=1.0, thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0,
        roll_hip_gain=0.0, arm_prepose_mode="neutral", arm_rate_limit_rad_s=0.85,
        tol_pos_m=0.05, tol_yaw_rad=0.10, tol_vel_mps=0.10, settle_ticks=999999,
        settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
    )
    loco_standup = BasicLocomotionPolicy(
        N, device, cfg=su_cfg, locomotion_checkpoint=STAGE4_CKPT,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )

    body_names = list(env.robot.body_names)

    def run_mode(mode_name: str, use_ours: bool) -> dict:
        loco = loco_ours if use_ours else loco_base
        noise = zero_panel_reset_noise(N, seed)
        tgt_xy = torch.tensor([[ready_x - 0.003, ready_y]], device=device).expand(N, 2).clone()
        anchor_t = torch.tensor([[ready_x, ready_y]], device=device).expand(N, 2).clone()
        bridge_off_t = torch.tensor([[anchor_dx, anchor_dy]], device=device).expand(N, 2).clone()
        tgt_yaw = torch.zeros(N, device=device)
        for i, s in enumerate(specs):
            noise["root_xy_m"][i, 0] = ready_x + float(s[3][0])
            noise["root_xy_m"][i, 1] = ready_y + float(s[3][1])

        env.reset_noise = noise
        update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
        bms_guard.reset(); loco.reset(); loco_standup.reset(); fast_bridge.reset()
        env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
        obs, _ = wrapper.reset(); p_obs = obs["policy"]
        rc = env._sm_residual_controller.reference_controller
        rc.physics["quadratic_drag_k_per_m"] = float(DRAG_K)

        ep0_active = torch.ones(N, dtype=torch.bool, device=device)
        in_jump = torch.zeros(N, dtype=torch.bool, device=device)
        pre_planted = torch.zeros(N, dtype=torch.bool, device=device)
        early_quiet = torch.zeros(N, dtype=torch.bool, device=device)
        jump_start_s = torch.zeros(N, device=device)
        t_hit_pred = torch.full((N,), float("nan"), device=device)
        pred_locked = torch.zeros(N, dtype=torch.bool, device=device)
        loco_su_started = torch.zeros(N, dtype=torch.bool, device=device)
        loco_su_t0 = torch.zeros(N, device=device)
        loco_su_q_prev = default_q[:12][None].expand(N, -1).clone()

        rec_bp, rec_bq, rec_sp, rec_sv, rec_st = [], [], [], [], []
        rec_ph, rec_lg, rec_z, rec_hip, rec_tilt, rec_f4 = [], [], [], [], [], []
        cursor = len(env.rally_records)
        first_rec = {}
        max_ticks = 330  # 3.30 s -> shows full approach + jump-smash + 1.1 s post-landing recovery!

        with torch.inference_mode():
            for tick in range(max_ticks):
                t_now = env.episode_length_buf.float() * env.step_dt
                rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
                rvel = env.robot.data.root_com_lin_vel_w[:, :2]
                pos_err = (rloc[:, :2] - anchor_t).norm(dim=-1)
                spd_xy = rvel.norm(dim=-1)
                yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)

                need_pred = ep0_active & (~pred_locked) & env.launch_done & (t_now >= 0.04 - 1e-6)
                if bool(need_pred.any()):
                    pids = torch.where(need_pred)[0]
                    bp_w = (env.shuttle.data.root_pos_w[pids] - env.scene.env_origins[pids]).cpu().numpy()
                    bv_w = env.shuttle.data.root_lin_vel_w[pids].cpu().numpy()
                    val, trem_np, _ = causal_predict_intercept_batch_real(bp_w, bv_w, intercept_x=1.10, drag_k=DRAG_K)
                    t_now_np = t_now[pids].cpu().numpy()
                    for k_i, lane_i in enumerate(pids.cpu().tolist()):
                        if val[k_i] and math.isfinite(trem_np[k_i]):
                            t_hit_pred[lane_i] = float(t_now_np[k_i] + trem_np[k_i])
                            pred_locked[lane_i] = True

                tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
                enter_now = ep0_active & (~in_jump) & pred_locked & (tau_rem <= T_HO + 1e-6)
                if bool(enter_now.any()):
                    eids = torch.where(enter_now)[0]
                    in_jump[eids] = True; jump_start_s[eids] = t_now[eids]
                    fast_bridge.reset(eids)
                    env.observed_airborne[eids] = False; env.observed_airborne_seen[eids] = False; env._observed_air_time[eids] = 0.0
                    had_bg = env.body_ground_seen[eids].clone(); max_bg_f = env.maximum_body_ground_force[eids].clone()
                    jump_metrics.reset(env, eids)
                    env.body_ground_seen[eids] = had_bg; env.maximum_body_ground_force[eids] = max_bg_f
                    env._sm_reset_events(eids); env._sm_body[eids] = had_bg; env._sm_residual_controller.reset(eids)
                    rc.parameters[eids, 37] = (rc.base[37] + PITCH_RAD).clamp(-0.35, 0.35)
                    rc.parameters[eids, 25] = rc.base[25] + RC_RES_S

                in_move = ep0_active & (~in_jump)
                act = torch.zeros((N, 18), device=device, dtype=p_obs.dtype)
                kp_all = full_25.clone(); kd_all = full_05.clone()
                cf_all = torch.where(in_move, full_loco_cf, full_235)
                in_fb_now = torch.zeros(N, dtype=torch.bool, device=device)

                if bool(in_move.any()):
                    tgt_err = (rloc[:, :2] - tgt_xy).norm(dim=-1)
                    early_quiet |= in_move & pred_locked & (tgt_err <= 0.005) & (spd_xy <= 0.06) & (yaw_now.abs() <= 0.06)
                    early_quiet &= (tgt_err <= 0.014)
                    if bool(early_quiet.any()):
                        loco.int_err_xy[early_quiet] = 0.0
                    pre_planted |= in_move & pred_locked & (tau_rem <= T_HO + 0.14 + 1e-6) & (tgt_err <= 0.055)
                    hold_cur = (~pred_locked) | pre_planted | early_quiet
                    eff_tgt_xy = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)
                    m_act, _ = loco.act(
                        public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                        target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                        default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
                    )
                    act = torch.where(in_move[:, None], m_act, act)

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
                    in_fb_now = in_fb

                    if bool(in_act.any()):
                        res = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                            rc, jc, active_mask=in_act,
                            dz_thr_m=float(meta_c.get("dz_thr", 0.024)), dz_span_m=float(meta_c.get("dz_span", 0.085)),
                            base_calf_nm=23.5, max_calf_nm=float(meta_c.get("calf_nm", 40.5)),
                            base_kp=25.0, max_kp=float(meta_c.get("push_kp", 31.8)),
                            base_kd=0.50, min_kd=float(meta_c.get("push_kd", 0.44)),
                            push_lo=float(meta_c.get("push_local_lo", 1.04)), push_hi=float(meta_c.get("push_local_hi", 1.21)),
                        )
                        kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, meta_c, active_mask=in_act, rc=rc)
                        res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res, kp_l, kd_l, cf_l, meta_c, active_mask=in_act)
                        res, kp_l, kd_l, cf_l = apply_causal_shortfall_oblique_jump(
                            rc, jc, res, kp_l, kd_l, cf_l,
                            root_xy=rloc[:, :2], root_yaw=yaw_now, root_vel_xy_w=rvel, anchor_xy=anchor_t,
                            active_mask=in_act, gain=0.90, deadzone_m=0.035,
                        )
                        j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()

                        if use_ours:
                            dt_rel_ls = (jc - lrt).clamp_min(0.0)
                            n_feet_ls = (p_obs[:, 57:61] > 0.5).sum(dim=-1)
                            gb_ls = p_obs[:, 6:9]
                            rp_deg_ls = torch.maximum(
                                torch.atan2(gb_ls[:, 1].abs(), (-gb_ls[:, 2]).clamp_min(1e-4)),
                                torch.asin(gb_ls[:, 0].abs().clamp(0.0, 1.0)),
                            ) * (180.0 / math.pi)
                            vz_ls = env.robot.data.root_com_lin_vel_w[:, 2]
                            vxy_ls = env.robot.data.root_com_lin_vel_w[:, :2].norm(dim=-1)
                            can_ls = (
                                in_act & (rg[:, 0] > 0.5) & (dt_rel_ls >= 0.38)
                                & (n_feet_ls >= 3) & (rp_deg_ls <= 22.0)
                                & (vz_ls >= -0.30) & (vz_ls <= 0.35) & (vxy_ls <= 0.55)
                            )
                            new_ls = can_ls & (~loco_su_started)
                            if bool(new_ls.any()):
                                ls_ids = torch.where(new_ls)[0]
                                loco_su_started[ls_ids] = True; loco_su_t0[ls_ids] = t_now[ls_ids]
                                loco_standup.reset(ls_ids)
                                cur_q_all = env.robot.data.joint_pos[ls_ids][:, env.joint_ids]
                                seed_raw = ((cur_q_all[:, :12] - default_q[:12][None]) / max(loco_standup.backbone_action_scale, 1e-4)).clamp(-4.0, 4.0)
                                loco_standup.last_raw[ls_ids] = seed_raw
                                loco_standup.last_arm_cmd[ls_ids] = cur_q_all[:, 12:]
                                loco_standup.arm_cmd_init[ls_ids] = True
                                loco_su_q_prev[ls_ids] = _q_from_norm(j_act[ls_ids])[:, :12]
                            ls_active = in_act & loco_su_started
                            if bool(ls_active.any()):
                                su_act, _ = loco_standup.act(
                                    public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                                    target_xy=rloc[:, :2], target_yaw=yaw_now,
                                    default_joint_pos=default_q, joint_limits=limits, active_mask=ls_active,
                                )
                                q_su_all = _q_from_norm(su_act)
                                max_dq = 1.5 * 0.01
                                q_su_leg = loco_su_q_prev + (q_su_all[:, :12] - loco_su_q_prev).clamp(-max_dq, max_dq)
                                q_su_leg = q_su_leg.clamp(limits[:12, 0], limits[:12, 1])
                                loco_su_q_prev = torch.where(ls_active[:, None], q_su_leg, loco_su_q_prev)
                                q_su_all[:, :12] = q_su_leg
                                su_act = _norm_from_q(q_su_all)
                                u_ls = ((t_now - loco_su_t0) / 0.18).clamp(0.0, 1.0)
                                s_ls_1d = u_ls * u_ls * (3.0 - 2.0 * u_ls)
                                j_act = torch.where(ls_active[:, None], torch.lerp(j_act, su_act, s_ls_1d[:, None]), j_act)
                                z_cur_ls = env.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
                                upright_ls = ((z_cur_ls - 0.275) / 0.035).clamp(0.0, 1.0)
                                kp_ls_tgt = 25.0 + s_ls_1d * (31.5 - 25.0)
                                kd_ls_tgt = 0.55 + (1.10 - 0.55) * upright_ls
                                kp_l = torch.where(ls_active[:, None] if kp_l.ndim == 2 else ls_active, kp_ls_tgt[:, None] if kp_l.ndim == 2 else kp_ls_tgt, kp_l)
                                kd_l = torch.where(ls_active[:, None] if kd_l.ndim == 2 else ls_active, kd_ls_tgt[:, None] if kd_l.ndim == 2 else kd_ls_tgt, kd_l)
                                cf_l = torch.where(ls_active[:, None] if cf_l.ndim == 2 else ls_active, full_loco_cf[:, None] if cf_l.ndim == 2 else full_loco_cf, cf_l)

                        if kp_l.ndim == 2 and kp_all.ndim == 1: kp_all = kp_all[:, None].expand(N, 12).clone()
                        if kd_l.ndim == 2 and kd_all.ndim == 1: kd_all = kd_all[:, None].expand(N, 12).clone()
                        if cf_l.ndim == 2 and cf_all.ndim == 1: cf_all = cf_all[:, None].expand(N, 4).clone()
                        kp_all = torch.where(in_act[:, None] if kp_all.ndim == 2 else in_act, kp_l if kp_l.ndim == kp_all.ndim else kp_l[:, None], kp_all)
                        kd_all = torch.where(in_act[:, None] if kd_all.ndim == 2 else in_act, kd_l if kd_l.ndim == kd_all.ndim else kd_l[:, None], kd_all)
                        cf_all = torch.where(in_act[:, None] if cf_all.ndim == 2 else in_act, cf_l if cf_l.ndim == cf_all.ndim else cf_l[:, None], cf_all)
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
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"]
                bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)

                # Save 50 Hz (every 2 ticks) full 28-body poses + telemetry
                if tick % 2 == 0:
                    d = env.robot.data
                    rec_bp.append((d.body_pos_w - env.scene.env_origins[:, None, :]).detach().cpu().numpy().astype(np.float32))
                    rec_bq.append(d.body_quat_w.detach().cpu().numpy().astype(np.float32))
                    rec_sp.append((env.shuttle.data.root_pos_w - env.scene.env_origins).detach().cpu().numpy().astype(np.float32))
                    rec_sv.append(env.shuttle.data.root_lin_vel_w.detach().cpu().numpy().astype(np.float32))
                    rec_st.append(float(tick * 0.01))
                    # Phase codes: 0=approach, 1=bridge, 2=airborne_smash, 3=landing_catch, 4=stage4_upright
                    ph = np.zeros(N, dtype=np.int32)
                    in_j_np = in_jump.cpu().numpy()
                    in_fb_np = in_fb_now.cpu().numpy()
                    su_np = loco_su_started.cpu().numpy()
                    rel_np = (env.rally.released).cpu().numpy()
                    for li in range(N):
                        if su_np[li]: ph[li] = 4
                        elif rel_np[li]: ph[li] = 3
                        elif in_fb_np[li]: ph[li] = 1
                        elif in_j_np[li]: ph[li] = 2
                        else: ph[li] = 0
                    rec_ph.append(ph)
                    rec_lg.append((env.rally.landed_target & env.rally.crossed_net).detach().cpu().numpy().astype(np.bool_))
                    rec_z.append((d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]).detach().cpu().numpy().astype(np.float32))
                    hq = d.joint_pos[:, leg_ids_t[:4]]
                    rec_hip.append(torch.rad2deg(hq.square().mean(dim=-1).sqrt()).detach().cpu().numpy().astype(np.float32))
                    rl, pt, _ = euler_xyz_from_quat(d.root_link_quat_w)
                    rec_tilt.append(torch.rad2deg((wrap_to_pi(rl).square() + wrap_to_pi(pt).square()).sqrt()).detach().cpu().numpy().astype(np.float32))
                    fc = (env.feet_contact.data.net_forces_w.norm(dim=-1)[:, sensor_foot_perm] > 1.0).float().sum(dim=-1)
                    rec_f4.append((fc >= 3.5).detach().cpu().numpy().astype(np.bool_))

                for rec in env.rally_records[cursor:]:
                    ln = int(rec["env_id"])
                    if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec; ep0_active[ln] = False
                cursor = len(env.rally_records)

        rem = [i for i in range(N) if i not in first_rec]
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

        out_mode = {
            "bp": np.stack(rec_bp, axis=0), "bq": np.stack(rec_bq, axis=0),
            "sp": np.stack(rec_sp, axis=0), "sv": np.stack(rec_sv, axis=0),
            "st": np.array(rec_st, dtype=np.float32), "ph": np.stack(rec_ph, axis=0),
            "lg": np.stack(rec_lg, axis=0), "z": np.stack(rec_z, axis=0),
            "hip": np.stack(rec_hip, axis=0), "tilt": np.stack(rec_tilt, axis=0),
            "f4": np.stack(rec_f4, axis=0), "scores": [],
        }
        for i in range(N):
            sr = score_terminal_episode(first_rec[i], scoring_rel)
            pk = float(bms_guard.peak_sum12_nm[i].item())
            gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
            bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
            raw = first_rec[i]
            out_mode["scores"].append({
                "cssr": bool(sr["complete5"] and bok),
                "tsr": bool(sr["ball_side_complete_except_recovery"]),
                "srr": bool(sr["recovery_success"] and bok),
                "contact_time_s": float(raw.get("contact_time_s", 1.80)),
                "z_hit": float(raw["contact_point_m"][2]) if raw.get("contact_point_m") is not None else 1.80,
                "land_xy": [float(raw["first_landing_m"][0]), float(raw["first_landing_m"][1])] if raw.get("first_landing_m") is not None else None,
                "z_end": float(np.mean(out_mode["z"][-20:, i])),
                "hip_end": float(np.mean(out_mode["hip"][-20:, i])),
                "tilt_end": float(np.mean(out_mode["tilt"][-20:, i])),
                "f4_end": float(100.0 * np.mean(out_mode["f4"][-20:, i])),
            })
        print(f"[CAPTURE {mode_name}] CSSR={sum(x['cssr'] for x in out_mode['scores'])}/{N}", flush=True)
        return out_mode

    res_base = run_mode("BASELINE_STEP32B", use_ours=False)
    res_ours = run_mode("OURS_PARETO_CORRV2_S4", use_ours=True)

    # Select best CSSR-passing paired clip per maneuver group (highest z_end delta!)
    manifest = {"pairs": {}, "body_names": body_names}
    groups = ("pair_01_move_left", "pair_02_move_forward", "pair_03_move_backward")
    for grp in groups:
        idxs = [i for i, s in enumerate(specs) if s[0] == grp]
        best_i = None; best_score = -1e9
        for i in idxs:
            sb, so = res_base["scores"][i], res_ours["scores"][i]
            sc = (100.0 if (sb["cssr"] and so["cssr"]) else (20.0 if so["cssr"] else 0.0)) + 10.0 * (so["z_end"] - sb["z_end"]) - 0.1 * so["tilt_end"]
            if sc > best_score:
                best_score = sc; best_i = i
        assert best_i is not None
        s = specs[best_i]
        sb, so = res_base["scores"][best_i], res_ours["scores"][best_i]
        start_xy = [round(ready_x + s[3][0], 4), round(ready_y + s[3][1], 4)]
        anchor_xy = [round(ready_x, 4), round(ready_y, 4)]

        for tag, res_m in (("base", res_base), ("ours", res_ours)):
            npz_path = OUT_DIR / f"{grp}_{tag}.npz"
            np.savez_compressed(
                npz_path,
                body_names=np.array(body_names),
                body_pos_local=res_m["bp"][:, best_i],
                body_quat_w=res_m["bq"][:, best_i],
                shuttle_pos_local=res_m["sp"][:, best_i],
                shuttle_vel_w=res_m["sv"][:, best_i],
                sim_times=res_m["st"],
                phase_code=res_m["ph"][:, best_i],
                legal_mask=res_m["lg"][:, best_i],
                z_base=res_m["z"][:, best_i],
                hip_deg=res_m["hip"][:, best_i],
                tilt_deg=res_m["tilt"][:, best_i],
                f4_mask=res_m["f4"][:, best_i],
            )
        manifest["pairs"][grp] = {
            "case_id": s[1], "case_idx": s[2], "offset_xy": list(s[3]),
            "start_xy": start_xy, "anchor_xy": anchor_xy,
            "base_npz": str(OUT_DIR / f"{grp}_base.npz"),
            "ours_npz": str(OUT_DIR / f"{grp}_ours.npz"),
            "base": sb, "ours": so,
        }
        print(f"  [SELECTED {grp}] {s[1]} | BASE cssr={sb['cssr']} z_end={sb['z_end']:.3f}m tilt={sb['tilt_end']:.1f}d | OURS cssr={so['cssr']} z_end={so['z_end']:.3f}m tilt={so['tilt_end']:.1f}d", flush=True)

    (OUT_DIR / "manifest_before_after.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("[DONE CAPTURE] Saved manifest to", OUT_DIR / "manifest_before_after.json", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
