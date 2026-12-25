#!/usr/bin/env python3
"""Vectorized 512-env (8 configs x 64 mirror-paired RealMatchVal128 serves) EXACT 16 kHz Jump-Smash calibration sweep."""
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

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

SCRIPTS_DIR = Path(__file__).resolve().parent
REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
RMS_ROOT = REAL_ROOT / "real_match_smash"
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
FROZEN_E1 = REAL_ROOT / "champions/FROZEN_STEP32B_L41_OPTIMAL_20261222/eval_train"
for _p in (
    str(SCRIPTS_DIR), str(RMS_ROOT), str(REAL_ROOT), str(REAL_ROOT / "exp1"),
    str(REAL_ROOT / "exp1_correct_v2"), str(REAL_ROOT / "gait_pareto"),
    str(FROZEN_E1), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

NET_X_M = 1.50
DEFAULT_ACTOR = RMS_ROOT / "step32d_real_match_16khz/step32d_real_match_best.pt"
DEFAULT_BRIDGE = HERE / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt"
DEFAULT_LOCO = HERE / "final_2147kg_calibrated_champion/loco_v4_sprint_champion.pt"
DEFAULT_CORR = REAL_ROOT / "champions/step33_pareto_breakthrough/checkpoints/unitree_action_corrector_v2_best.pt"
DEFAULT_STANDUP = REAL_ROOT / "champions/step33_pareto_breakthrough/checkpoints/loco_v5c_velcond_trot_best.pt"


def pick_balanced_val64(cases: list[dict[str, Any]], n_serves: int = 64) -> list[dict[str, Any]]:
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_arch.setdefault(c.get("archetype", "default"), []).append(c)
    per_arch = n_serves // max(1, len(by_arch))
    out: list[dict[str, Any]] = []
    for k in sorted(by_arch):
        out.extend(by_arch[k][:per_arch])
    return out[:n_serves]


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from real_match_trajectories import online_causal_joint_plan_batch
    from eval_rms_jumpsmash_common_target import classify_episode_outcome, summarize_episodes

    ap = argparse.ArgumentParser()
    ap.add_argument("--val-spec", type=Path, default=Path("/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/real_match_val128_spec.json"))
    ap.add_argument("--configs-json", type=Path, required=True)
    ap.add_argument("--n-serves", type=int, default=64)
    ap.add_argument("--aero-length-m", type=float, default=4.1)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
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

    drag_k = 1.0 / float(args.aero_length_m)
    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    all_val = json.loads(args.val_spec.read_text())["cases"]
    val64 = pick_balanced_val64(all_val, int(args.n_serves))
    cfgs = json.loads(args.configs_json.read_text())
    K = len(cfgs)
    M = len(val64)
    N = K * M
    print(f"[Parallel RMS Jump-Smash Sweep 16kHz L=4.1m] K={K} x {M} = {N} envs", flush=True)

    trained = torch.load(DEFAULT_ACTOR, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    if not source_path.is_absolute():
        source_path = exec_root / source_path
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    br_ck = torch.load(DEFAULT_BRIDGE, map_location="cpu", weights_only=False)
    base_ax, base_ay = float(br_ck["anchor_xy_m"][0]), float(br_ck["anchor_xy_m"][1])
    mean_hit_x = float(np.mean([c["prediction_only"]["intercept_position_m"][0] for c in val64]))
    ready_y = base_ay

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

    all_cases = [val64[i % M] for i in range(N)]
    env = TrueSimLaunchEnv(
        cfg, cases=all_cases, reset_noise=zero_panel_reset_noise(N, 882072),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    rc = env._sm_residual_controller.reference_controller
    rc.physics["quadratic_drag_k_per_m"] = float(drag_k)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.1, calf_vel=15.7, leg_kp=25.0, leg_kd=0.50,
        piper_real_caps=True,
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
    fast_bridge = FastCrouchBridgeRunner(DEFAULT_BRIDGE, N, device)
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
        N, device, cfg=near_cfg, locomotion_checkpoint=DEFAULT_LOCO,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    with torch.inference_mode():
        noise = zero_panel_reset_noise(N, 882072)
        tgt_xy = torch.zeros((N, 2), device=device)
        tgt_yaw = torch.zeros(N, device=device)
        anchor_t = torch.zeros((N, 2), device=device)
        bridge_off_t = torch.zeros((N, 2), device=device)
        lane_pitch_t = torch.zeros(N, device=device)
        lane_pitch_shift = torch.zeros(N, device=device)
        lane_fixed_pitch = torch.full((N,), float("nan"), device=device)
        lane_use_jyaw = torch.zeros(N, dtype=torch.bool, device=device)
        lane_yaw_bias = torch.zeros(N, device=device)
        goal_pos_rel = torch.tensor([[mean_hit_x, 0.0, 1.80]], device=device).expand(N, 3).clone()

        for k_i, rc_cfg in enumerate(cfgs):
            ps = float(rc_cfg.get("pitch_shift_rad", 0.0))
            fp = rc_cfg.get("fixed_pitch_override", None)
            ujy = bool(rc_cfg.get("use_joint_yaw", False))
            yb = float(rc_cfg.get("yaw_bias_rad", 0.0))
            for m_i in range(M):
                idx = k_i * M + m_i
                c_i = val64[m_i]
                jp = c_i["real_match_meta"]["joint_plan"]
                xh_i, yh_i = float(jp["p_hit_star_m"][0]), float(jp["p_hit_star_m"][1])
                ax_i, ay_i = float(jp["takeoff_anchor_xy_m"][0]), float(jp["takeoff_anchor_xy_m"][1])
                goal_pos_rel[idx, 0] = xh_i; goal_pos_rel[idx, 1] = yh_i
                anchor_t[idx, 0] = ax_i; anchor_t[idx, 1] = ay_i
                bridge_off_t[idx, 0] = ax_i - base_ax; bridge_off_t[idx, 1] = ay_i - ready_y
                noise["root_xy_m"][idx, 0] = ax_i; noise["root_xy_m"][idx, 1] = ay_i
                tgt_xy[idx, 0] = ax_i + 0.010; tgt_xy[idx, 1] = ay_i
                lane_pitch_shift[idx] = ps
                if fp is not None:
                    lane_fixed_pitch[idx] = float(fp)
                    lane_pitch_t[idx] = float(fp)
                else:
                    lane_pitch_t[idx] = float(jp["takeoff_entry_state"]["recommended_pitch_bias_rad"]) + ps
                lane_use_jyaw[idx] = ujy
                lane_yaw_bias[idx] = yb
                tgt_yaw[idx] = (float(jp["takeoff_entry_state"]["recommended_yaw_rad"]) if ujy else 0.0) + yb

        env.reset_noise = noise
        update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
        bms_guard.reset(); loco_near.reset(); fast_bridge.reset()
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        wrapper.reset()
        env.goal_position_w.copy_(env.scene.env_origins + goal_pos_rel)
        p_obs = env._get_observations()["policy"]
        rc.physics["quadratic_drag_k_per_m"] = float(drag_k)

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

        for tick in range(260):
            t_now = env.episode_length_buf.float() * env.step_dt
            rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
            rvel = env.robot.data.root_com_lin_vel_w[:, :2]
            pos_err = (rloc[:, :2] - anchor_t).norm(dim=-1)
            spd_xy = rvel.norm(dim=-1)
            bp_now = (env.shuttle.data.root_pos_w - env.scene.env_origins).cpu().numpy()
            bv_now = env.shuttle.data.root_lin_vel_w.cpu().numpy()
            ball_pos_hist.append(bp_now); ball_vel_hist.append(bv_now)

            need_pred = ep0_active & (~pred_locked) & env.launch_done & (t_now >= 0.04 - 1e-6)
            if bool(need_pred.any()) and len(ball_pos_hist) > 1:
                pids = torch.where(need_pred)[0]
                pids_l = pids.cpu().tolist()
                jres = online_causal_joint_plan_batch(
                    ball_pos_hist[-2][pids_l], ball_vel_hist[-2][pids_l],
                    rloc[pids, :2].cpu().numpy(), t_now[pids].cpu().numpy() - 0.01,
                    t_ho_min_s=0.708, base_pitch_rad=-0.075, drag_k=drag_k,
                )
                for k_j, li in enumerate(pids_l):
                    if jres["valid"][k_j] and math.isfinite(jres["t_rem_s"][k_j]):
                        xh_i, yh_i = float(jres["p_hit_star_m"][k_j, 0]), float(jres["p_hit_star_m"][k_j, 1])
                        ax_i, ay_i = float(jres["anchor_xy_m"][k_j, 0]), float(jres["anchor_xy_m"][k_j, 1])
                        goal_pos_rel[li, 0] = xh_i; goal_pos_rel[li, 1] = yh_i
                        env.goal_position_w[li] = env.scene.env_origins[li] + goal_pos_rel[li]
                        anchor_t[li, 0] = ax_i; anchor_t[li, 1] = ay_i
                        bridge_off_t[li, 0] = ax_i - base_ax; bridge_off_t[li, 1] = ay_i - ready_y
                        if not math.isfinite(float(lane_fixed_pitch[li].item())):
                            lane_pitch_t[li] = float(jres["pitch_bias_rad"][k_j]) + float(lane_pitch_shift[li].item())
                        if bool(lane_use_jyaw[li].item()):
                            tgt_yaw[li] = float(jres["yaw_rad"][k_j]) + float(lane_yaw_bias[li].item())
                        t_hit_pred[li] = float(t_now[li].item() - 0.01 + jres["t_rem_s"][k_j])
                        pred_locked[li] = True
                        tgt_xy[li, 0] = ax_i + 0.010; tgt_xy[li, 1] = ay_i
                env.policy_history.reset(pids)
                p_obs = env._get_observations()["policy"]
                pos_err = (rloc[:, :2] - anchor_t).norm(dim=-1)

            tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
            yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
            enter_now = ep0_active & (~in_jump) & pred_locked & (tau_rem <= 0.788 + 1e-6)
            if bool(enter_now.any()):
                eids = torch.where(enter_now)[0]
                in_jump[eids] = True
                jump_start_s[eids] = t_now[eids]
                fast_bridge.reset(eids)
                env.observed_airborne[eids] = False; env.observed_airborne_seen[eids] = False; env._observed_air_time[eids] = 0.0
                had_bg = env.body_ground_seen[eids].clone(); max_bg_f = env.maximum_body_ground_force[eids].clone()
                jump_metrics.reset(env, eids)
                env.body_ground_seen[eids] = had_bg; env.maximum_body_ground_force[eids] = max_bg_f
                env._sm_reset_events(eids); env._sm_body[eids] = had_bg
                env._sm_residual_controller.reset(eids)
                rc.parameters[eids, 37] = (rc.base[37] + lane_pitch_t[eids]).clamp(-0.45, 0.35)
                rc.parameters[eids, 25] = rc.base[25] + 0.024

            in_move = ep0_active & (~in_jump)
            act = torch.zeros((N, 18), device=device, dtype=p_obs.dtype)
            kp_all = full_25.clone(); kd_all = full_05.clone()
            cf_all = torch.where(in_move, full_loco_cf, full_235)
            if bool(in_move.any()):
                tgt_err = (rloc[:, :2] - tgt_xy).norm(dim=-1)
                early_quiet |= in_move & pred_locked & (tgt_err <= 0.005) & (spd_xy <= 0.06) & ((yaw_now - tgt_yaw).abs() <= 0.06)
                early_quiet &= (tgt_err <= 0.014) & ((yaw_now - tgt_yaw).abs() <= 0.09)
                if bool(early_quiet.any()):
                    loco_near.int_err_xy[early_quiet] = 0.0
                eff_tgt_xy = torch.where((~pred_locked | early_quiet)[:, None], rloc[:, :2], tgt_xy)
                a_n, _ = loco_near.act(
                    public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                    target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                    default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
                )
                act = torch.where(in_move[:, None], a_n, act)

            if bool(in_jump.any()):
                jc = (t_now - jump_start_s).clamp_min(0.0) + 2.00
                jobs = p_obs.clone(); jobs[:, 775] = jc; jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
                rg = torch.where(in_jump[:, None], recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1), torch.zeros((N, 1), device=device))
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
                    j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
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
            for rec in env.rally_records[cursor:]:
                eid = int(rec["env_id"])
                if eid not in first_rec:
                    first_rec[eid] = rec; ep0_active[eid] = False
            cursor = len(env.rally_records)
            if tick >= 195 and not bool((ep0_active & env.rally.in_play).any()):
                if tick >= 230:
                    break

        if len(first_rec) < N:
            env._inside_step = True
            try:
                env.reset_time_outs[:] = True
                env._reset_idx(torch.arange(N, device=device))
            finally:
                env._inside_step = False
            for rec in env.rally_records[cursor:]:
                eid = int(rec["env_id"])
                if eid not in first_rec:
                    first_rec[eid] = rec

        wall_s = round(time.perf_counter() - t0, 1)
        summaries = []
        all_eps_by_tag = {}
        for k_i, rc_cfg in enumerate(cfgs):
            tag = str(rc_cfg["tag"])
            eps = []
            for m_i in range(M):
                i = k_i * M + m_i
                raw = first_rec[i]
                ss = score_terminal_episode(raw, scoring_str)
                pk = float(bms_guard.peak_sum12_nm[i].item())
                gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
                cp = raw.get("contact_point_m", raw.get("contact_point")) or [float("nan")] * 3
                vel_o = raw.get("outgoing_velocity_mps") or [float("nan")] * 3
                land = raw.get("first_landing_m", raw.get("first_landing_xy")) or [float("nan")] * 2
                rt = float(raw.get("release_time_s", float("nan")))
                xt = float(raw.get("crossing_time_s", float("nan")))
                lt = float(raw.get("first_landing_time_s", float("nan")))
                released = bool(raw.get("released", False))
                cp_ok = len(cp) == 3 and all(math.isfinite(float(x)) for x in cp)
                vel_ok = len(vel_o) == 3 and all(math.isfinite(float(x)) for x in vel_o) and released
                land_ok = len(land) >= 2 and all(math.isfinite(float(x)) for x in land[:2])
                bg = bool(raw["jump"].get("body_landing", False))
                rnet = bool(raw.get("robot_net_fault", False))
                bnet = bool(raw.get("shuttle_net_contact", False))
                vh = bool(raw.get("legal_initial_contact", False) and raw.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
                lx = float(land[0]) if land_ok else float("nan")
                ly = float(land[1]) if land_ok else float("nan")
                lrs, in_tgt, outcome = classify_episode_outcome(
                    valid_hit=vh, released=released, crossed_net=bool(raw.get("crossed_net", False)),
                    shuttle_net_contact=bnet, robot_net_fault=rnet, body_landing=bg, bms_safe=bok,
                    fault_any=bool(ss.get("rally_fault", False)), land_ok=land_ok, lx=lx, ly=ly, box=None,
                )
                v_mag = math.sqrt(sum(float(x) ** 2 for x in vel_o)) if (vh and vel_ok) else float("nan")
                th_deg = math.degrees(math.atan2(float(vel_o[2]), math.hypot(float(vel_o[0]), float(vel_o[1])))) if (vh and vel_ok) else float("nan")
                eps.append({
                    "case_idx": m_i, "case_id": val64[m_i]["case_id"], "archetype": val64[m_i].get("archetype"),
                    "AHR": bool(ss["qualified_airborne_string_contact"]), "HR": vh, "LRS": lrs,
                    "DSR": bool(lrs and math.isfinite(th_deg) and th_deg < 0.0), "in_target": in_tgt,
                    "outcome": outcome, "bms_safe": bok,
                    "z_hit_m": round(float(cp[2]), 4) if (vh and cp_ok) else None,
                    "d_net_hit_m": round(NET_X_M - float(cp[0]), 4) if (vh and cp_ok) else None,
                    "T_pre_ms": round(1000.0 * rt, 2) if (released and math.isfinite(rt)) else None,
                    "theta_out_deg": round(th_deg, 2) if math.isfinite(th_deg) else None,
                    "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                    "first_landing_m": [round(lx, 3), round(ly, 3)] if land_ok else None,
                    "d_land_m": round(lx - NET_X_M, 3) if lrs else None,
                    "T_flight_ms": round(1000.0 * (lt - rt), 2) if (lrs and math.isfinite(lt) and math.isfinite(rt) and lt >= rt) else None,
                    "T_total_ms": round(1000.0 * lt, 2) if (lrs and math.isfinite(lt)) else None,
                    "T_net_ms": round(1000.0 * (lt - xt), 2) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None,
                })
            s = summarize_episodes(eps, box=None)
            s.update(rc_cfg)
            summaries.append(s)
            all_eps_by_tag[tag] = eps
            print(
                f"  [{tag:16s}] AHR={s['AHR_pct']:5.1f}% LRS={s['LRS_pct']:5.1f}% DSR={s['DSR_pct']:5.1f}% | "
                f"d={s['d_land_m']['mean']}±{s['d_land_m']['std']}m (x={s['x_land_m']['mean']}) y={s['y_land_m']['mean']}±{s['y_land_m']['std']}m | "
                f"th={s['theta_out_deg']['mean']}deg v={s['v_out_mps']['mean']}m/s T_fl={s['T_flight_ms']['mean']}ms T_tot={s['T_total_ms']['mean']}ms",
                flush=True,
            )

        (args.output / "parallel_summary.json").write_text(json.dumps({"wall_s": wall_s, "configs": summaries}, indent=2) + "\n")
        (args.output / "parallel_episodes.json").write_text(json.dumps(all_eps_by_tag))
        print(f"DONE parallel Jump-Smash sweep in {wall_s}s", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
