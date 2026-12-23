#!/usr/bin/env python3
"""Vectorized 512-env (8 pitch configs x 64 val128 serves) EXACT 16 kHz calibration sweep for Ours Jump-Smash."""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
FROZEN_E1 = REAL_ROOT / "champions/FROZEN_STEP32B_L41_OPTIMAL_20261222/eval_train"
for _p in (str(SCRIPTS_DIR), str(REAL_ROOT), str(FROZEN_E1), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

NET_X_M = 1.50
DEFAULT_ACTOR = REAL_ROOT / "champions/step32b_real_shuttle_L41_champion.pt"
DEFAULT_BRIDGE = HERE / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt"
DEFAULT_LOCO = HERE / "final_2147kg_calibrated_champion/loco_v4_sprint_champion.pt"


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from real_shuttle_trajectories import (
        REAL_SHUTTLE_AERO_LENGTH_M,
        causal_predict_intercept_batch_real,
        convert_cases_to_real_highclear_batch,
    )
    from eval_jumpsmash_common_target import classify_episode_outcome, summarize_episodes

    ap = argparse.ArgumentParser()
    ap.add_argument("--actor-ckpt", type=Path, default=DEFAULT_ACTOR)
    ap.add_argument("--bridge-ckpt", type=Path, default=DEFAULT_BRIDGE)
    ap.add_argument("--loco-ckpt", type=Path, default=DEFAULT_LOCO)
    ap.add_argument("--val-spec", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json"))
    ap.add_argument("--aero-length-m", type=float, default=REAL_SHUTTLE_AERO_LENGTH_M)
    ap.add_argument("--dt-clear", type=float, default=1.05)
    ap.add_argument("--pitches", type=str, default="0.04,-0.008,-0.08,-0.15,-0.22,-0.30,-0.38,-0.46")
    ap.add_argument("--n-serves", type=int, default=64)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    drag_k = 1.0 / float(args.aero_length_m)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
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
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_causal_shortfall_oblique_jump,
        apply_robot_usd_override, compute_causal_height_adaptive_push,
        configure_env_actuators, resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner

    device = torch.device("cuda:0")
    torch.manual_seed(882072)
    np.random.seed(882072)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    trained = torch.load(args.actor_ckpt, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    b_meta = torch.load(args.bridge_ckpt, map_location="cpu", weights_only=False)
    base_ax = float(b_meta["anchor_xy_m"][0])
    base_ay = float(b_meta["anchor_xy_m"][1])
    ready_x = base_ax + 0.144
    ready_y = base_ay

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    val256_all = json.loads(args.val_spec.read_text())["cases"]
    half = args.n_serves // 2
    f_raw = [c for c in val256_all if c["panel"] == "A"][:half] + [c for c in val256_all if c["panel"] == "B"][:half]
    hc = convert_cases_to_real_highclear_batch(
        f_raw, dt_clear_s=args.dt_clear, handoff_slice_rem_s=None,
        drag_k=drag_k, flight_time_mode="add_dt", intercept_x_override=1.10,
    )

    pitches = [float(x.strip()) for x in args.pitches.split(",")]
    K = len(pitches)
    N = K * len(hc)
    print(f"[Parallel Jump-Smash Sweep 16kHz L=4.1m] K={K} x {len(hc)} = {N} envs, pitches={pitches}", flush=True)

    cfg = make_task_cfg(N, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 5.60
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

    all_cases = [hc[i % len(hc)] for i in range(N)]
    env = TrueSimLaunchEnv(
        cfg, cases=all_cases, reset_noise=zero_panel_reset_noise(N, 882072),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    rc_init = env._sm_residual_controller.reference_controller
    rc_init.physics["quadratic_drag_k_per_m"] = float(drag_k)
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
    fast_bridge = FastCrouchBridgeRunner(args.bridge_ckpt, N, device)
    near_cfg = BasicLocomotionConfig(
        kp_x=3.20, kd_x=0.22, vx_max_fwd=1.45, vx_max_bwd=1.05,
        kp_y=3.20, kd_y=0.22, vy_max=0.90, ki_xy=1.80, i_max_mps=0.16, i_radius_m=0.18,
        kp_yaw=2.80, kd_yaw=0.22, wz_max=0.95, deadband_pos_m=0.005, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode="neutral", tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060,
        settle_ticks=999999, settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
    )
    loco_near = BasicLocomotionPolicy(
        N, device, cfg=near_cfg, locomotion_checkpoint=args.loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    pitch_vec = torch.zeros(N, device=device)
    for k_i, pv in enumerate(pitches):
        pitch_vec[k_i * len(hc) : (k_i + 1) * len(hc)] = pv

    with torch.inference_mode():
        noise = zero_panel_reset_noise(N, 882072)
        noise["root_xy_m"][:, 0] = ready_x
        noise["root_xy_m"][:, 1] = ready_y
        env.cases = all_cases
        env.reset_noise = noise
        update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
        bms_guard.reset(); loco_near.reset(); fast_bridge.reset()
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        obs, _ = wrapper.reset()
        p_obs = obs["policy"]
        rc = env._sm_residual_controller.reference_controller
        rc.physics["quadratic_drag_k_per_m"] = float(drag_k)

        anchor_t = torch.tensor([[ready_x, ready_y]], device=device).expand(N, 2).clone()
        bridge_off_t = torch.tensor([[0.144, 0.0]], device=device).expand(N, 2).clone()
        tgt_xy = torch.tensor([[ready_x - 0.003, ready_y]], device=device).expand(N, 2).clone()
        tgt_yaw = torch.zeros(N, device=device)
        ep0_active = torch.ones(N, dtype=torch.bool, device=device)
        in_jump = torch.zeros(N, dtype=torch.bool, device=device)
        early_quiet = torch.zeros(N, dtype=torch.bool, device=device)
        jump_start_s = torch.zeros(N, device=device)
        t_hit_pred = torch.full((N,), float("nan"), device=device)
        pred_locked = torch.zeros(N, dtype=torch.bool, device=device)
        ball_pos_hist: list[np.ndarray] = []
        ball_vel_hist: list[np.ndarray] = []
        cursor = len(env.rally_records)
        first_rec: dict[int, dict] = {}
        t0 = time.perf_counter()

        for tick in range(440):
            t_now = env.episode_length_buf.float() * env.step_dt
            rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
            rvel = env.robot.data.root_com_lin_vel_w[:, :2]
            pos_err = (rloc[:, :2] - anchor_t).norm(dim=-1)
            spd_xy = rvel.norm(dim=-1)

            bp_now = (env.shuttle.data.root_pos_w - env.scene.env_origins).cpu().numpy()
            bv_now = env.shuttle.data.root_lin_vel_w.cpu().numpy()
            ball_pos_hist.append(bp_now)
            ball_vel_hist.append(bv_now)

            need_pred = ep0_active & (~pred_locked) & env.launch_done & (t_now >= 0.04 - 1e-6)
            if bool(need_pred.any()) and len(ball_pos_hist) > 1:
                pids = torch.where(need_pred)[0]
                pids_l = pids.cpu().tolist()
                val, trem_np, _ = causal_predict_intercept_batch_real(
                    ball_pos_hist[-2][pids_l], ball_vel_hist[-2][pids_l], intercept_x=1.10, drag_k=drag_k,
                )
                t_now_np = t_now[pids].cpu().numpy()
                for k_i, lane_i in enumerate(pids_l):
                    if val[k_i] and math.isfinite(trem_np[k_i]):
                        t_hit_pred[lane_i] = float(t_now_np[k_i] - 0.01 + trem_np[k_i])
                        pred_locked[lane_i] = True

            tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
            yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
            enter_now = ep0_active & (~in_jump) & pred_locked & (tau_rem <= 0.788 + 1e-6)
            if bool(enter_now.any()):
                eids = torch.where(enter_now)[0]
                in_jump[eids] = True
                jump_start_s[eids] = t_now[eids]
                fast_bridge.reset(eids)
                env.observed_airborne[eids] = False
                env.observed_airborne_seen[eids] = False
                env._observed_air_time[eids] = 0.0
                had_bg = env.body_ground_seen[eids].clone()
                max_bg_f = env.maximum_body_ground_force[eids].clone()
                jump_metrics.reset(env, eids)
                env.body_ground_seen[eids] = had_bg
                env.maximum_body_ground_force[eids] = max_bg_f
                env._sm_reset_events(eids)
                env._sm_body[eids] = had_bg
                env._sm_residual_controller.reset(eids)
                rc.parameters[eids, 37] = (rc.base[37] + pitch_vec[eids]).clamp(-0.55, 0.35)
                rc.parameters[eids, 25] = rc.base[25] + 0.024

            in_move = ep0_active & (~in_jump)
            act = torch.zeros((N, 18), device=device, dtype=p_obs.dtype)
            kp_all = full_25.clone()
            kd_all = full_05.clone()
            cf_all = torch.where(in_move, full_loco_cf, full_235)
            if bool(in_move.any()):
                tgt_err = (rloc[:, :2] - tgt_xy).norm(dim=-1)
                early_quiet |= in_move & pred_locked & (tgt_err <= 0.005) & (spd_xy <= 0.06) & (yaw_now.abs() <= 0.06)
                early_quiet &= (tgt_err <= 0.014)
                if bool(early_quiet.any()):
                    loco_near.int_err_xy[early_quiet] = 0.0
                hold_cur = (~pred_locked) | early_quiet
                eff_tgt_xy = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)
                m_act, _ = loco_near.act(
                    public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                    target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                    default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
                )
                act = torch.where(in_move[:, None], m_act, act)

            if bool(in_jump.any()):
                t_since = (t_now - jump_start_s).clamp_min(0.0)
                jc = t_since + 2.00
                jobs = p_obs.clone()
                jobs[:, 775] = jc
                jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
                rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
                rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
                lrt = env.rally.release_time - jump_start_s + 2.00
                done_br = fast_bridge.update_tempo_from_rc(rc, in_jump & ep0_active)
                in_fb = in_jump & ep0_active & (~done_br)
                in_act = in_jump & ep0_active & done_br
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
                    if kp_l.ndim == 2 and kp_all.ndim == 1: kp_all = kp_all[:, None].expand(N, 12).clone()
                    if kd_l.ndim == 2 and kd_all.ndim == 1: kd_all = kd_all[:, None].expand(N, 12).clone()
                    if cf_l.ndim == 2 and cf_all.ndim == 1: cf_all = cf_all[:, None].expand(N, 4).clone()
                    kp_all = torch.where(in_act[:, None] if kp_all.ndim == 2 else in_act, kp_l if kp_l.ndim == kp_all.ndim else kp_l[:, None], kp_all)
                    kd_all = torch.where(in_act[:, None] if kd_all.ndim == 2 else in_act, kd_l if kd_l.ndim == kd_all.ndim else kd_l[:, None], kd_all)
                    cf_all = torch.where(in_act[:, None] if cf_all.ndim == 2 else in_act, cf_l if cf_l.ndim == cf_all.ndim else cf_l[:, None], cf_all)
                    j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
                else:
                    _ = env._sm_residual_controller.base.action({"policy": jobs}, default_q, limits)
                    j_act = act.clone()
                if bool(in_fb.any()):
                    if cf_all.ndim == 2: cf_all = torch.where(in_fb[:, None], full_br_cf[:, None], cf_all)
                    else: cf_all = torch.where(in_fb, full_br_cf, cf_all)
                    br_act = fast_bridge.step_action(env, default_q, limits, active_mask=in_fb, anchor_offset_xy=bridge_off_t, clamp_pos_err_m=0.35)
                    env._sm_residual_controller.mixer.reset(torch.where(in_fb)[0])
                    j_act = torch.where(in_fb[:, None], br_act, j_act)
                act = torch.where(in_jump[:, None], j_act, act)

            cf_all = bms_guard.clamp_calf_for_bms(cf_all, base_calf_nm=23.5)
            update_leg_pd_and_calf_effort(env, act_state, kp_all, kd_all, cf_all)
            obs_n, _, _, _ = wrapper.step(act)
            p_obs = obs_n["policy"]
            bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)

            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec
                    ep0_active[ln] = False
            cursor = len(env.rally_records)
            if len(first_rec) == N:
                break

        rem = [i for i in range(N) if i not in first_rec]
        if rem:
            rids = torch.tensor(rem, dtype=torch.long, device=device)
            env._inside_step = True
            try:
                env.reset_time_outs[rids] = True
                env._reset_idx(rids)
            finally:
                env._inside_step = False
            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec

    wall_s = round(time.perf_counter() - t0, 1)
    summary_all: list[dict[str, Any]] = []
    episodes_by_cfg: dict[str, list[dict[str, Any]]] = {}
    for k_i, pv in enumerate(pitches):
        tag = f"js_pitch_{pv:+.3f}"
        eps: list[dict[str, Any]] = []
        for s_i in range(len(hc)):
            lane = k_i * len(hc) + s_i
            raw = first_rec[lane]
            ss = score_terminal_episode(raw, scoring_str)
            pk = float(bms_guard.peak_sum12_nm[lane].item())
            gt = float(bms_guard.max_gt230_s[lane].item()) * 1000.0
            bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
            ahr = bool(ss["qualified_airborne_string_contact"])
            land = raw.get("first_landing_m") or [float("nan"), float("nan")]
            v_out = raw.get("outgoing_velocity_mps") or [float("nan"), float("nan"), float("nan")]
            c_pos = raw.get("contact_point_m") or [float("nan"), float("nan"), float("nan")]
            rt = float(raw.get("release_time_s", float("nan")))
            xt = float(raw.get("crossing_time_s", float("nan")))
            lt = float(raw.get("first_landing_time_s", float("nan")))
            released = bool(raw.get("released", False))
            cp_ok = all(math.isfinite(float(x)) for x in c_pos)
            vel_ok = all(math.isfinite(float(x)) for x in v_out) and released
            land_ok = all(math.isfinite(float(x)) for x in land)
            bg = bool(raw["jump"].get("body_landing", False))
            rnet = bool(raw.get("robot_net_fault", False))
            bnet = bool(raw.get("shuttle_net_contact", False))
            fault_any = bool(ss.get("rally_fault", False))
            vh = bool(raw.get("legal_initial_contact", False) and raw.get("string_hit", False) and cp_ok and float(c_pos[0]) < NET_X_M)
            lx = float(land[0]) if land_ok else float("nan")
            ly = float(land[1]) if land_ok else float("nan")
            lrs, in_tgt, outcome = classify_episode_outcome(
                valid_hit=vh, released=released, crossed_net=bool(raw.get("crossed_net", False)),
                shuttle_net_contact=bnet, robot_net_fault=rnet, body_landing=bg, bms_safe=bok,
                fault_any=fault_any, land_ok=land_ok, lx=lx, ly=ly, box=None,
            )
            v_mag = math.sqrt(sum(float(x) ** 2 for x in v_out)) if (vh and vel_ok) else float("nan")
            th_deg = math.degrees(math.atan2(float(v_out[2]), math.hypot(float(v_out[0]), float(v_out[1])))) if (vh and vel_ok) else float("nan")
            t_fl = round(1000.0 * (lt - rt), 2) if (lrs and math.isfinite(lt) and math.isfinite(rt) and lt >= rt) else None
            t_net = round(1000.0 * (lt - xt), 2) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
            eps.append({
                "serve_idx": s_i, "case_id": hc[s_i]["case_id"], "panel": hc[s_i]["panel"],
                "pitch_rad": pv,
                "AHR": ahr, "HR": vh, "LRS": lrs, "in_target": in_tgt, "outcome": outcome, "bms_safe": bok,
                "z_hit_m": round(float(c_pos[2]), 4) if vh else None,
                "theta_out_deg": round(th_deg, 2) if math.isfinite(th_deg) else None,
                "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                "first_landing_m": [round(lx, 3), round(ly, 3)] if land_ok else None,
                "d_land_m": round(lx - NET_X_M, 3) if lrs else None,
                "T_flight_ms": t_fl, "T_net_ms": t_net,
            })
        s = summarize_episodes(eps, box=None)
        s["pitch_rad"] = pv
        summary_all.append(s)
        episodes_by_cfg[tag] = eps
        print(
            f"  [pitch={pv:+.3f}] AHR={s['AHR_pct']:5.1f}% LRS={s['LRS_pct']:5.1f}% "
            f"x={s['x_land_m']['mean']}±{s['x_land_m']['std']} (d={s['d_land_m']['mean']}) "
            f"y={s['y_land_m']['mean']}±{s['y_land_m']['std']} "
            f"th={s['theta_out_deg']['mean']} v={s['v_out_mps']['mean']} "
            f"T_fl={s['T_flight_ms']['mean']}±{s['T_flight_ms']['std']}ms",
            flush=True,
        )

    (args.output / "parallel_summary.json").write_text(json.dumps({"wall_s": wall_s, "configs": summary_all}, indent=2) + "\n")
    (args.output / "parallel_episodes.json").write_text(json.dumps(episodes_by_cfg) + "\n")
    print(f"[DONE Parallel Jump-Smash Sweep] wall={wall_s}s saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
