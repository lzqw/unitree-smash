#!/usr/bin/env python3
"""4-env exact-16 kHz verification of Drift-Compensated Lateral Oblique Control
on LEFT(-Y) vs RGHT(+Y) at r=0.65m and r=0.85m (same val serve)."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import torch

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for _p in (str(REAL_ROOT / "exp1_correct"), str(REAL_ROOT / "gait_pareto"), str(REAL_ROOT / "exp1"), str(REAL_ROOT), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def apply_drift_aware_oblique_jump(
    rc, j_clock, res_act, kp_l, kd_l, cf_l,
    root_xy, root_yaw, root_vel_xy_w, anchor_xy,
    *, active_mask=None, gain=0.90, deadzone_m=0.035, span_m=0.16,
    vel_lead_x=0.22, vel_lead_y=0.36, neg_y_scale=0.0,
    fwd_thigh_res=0.14, rear_thigh_res=0.11, lat_hip_res=0.16,
    calf_diff_nm=5.5, lat_calf_diff_nm=5.0, max_calf_nm=42.0,
    push_lo=1.035, push_hi=1.185,
):
    """Causal oblique takeoff vectoring accounting for Step 32B's intrinsic -0.15 m/s (-Y)
    right-handed smash drift:
      - Zero perturbation in Zone A (|need_x|, |need_y| <= deadzone).
      - Uses vel_lead_y = 0.36 s so high-speed -Y run-ins from left_court actively counter-brake
        excessive rightward drift instead of double-pushing into a +10°..+25° rightward roll fall.
      - Scales negative eff_y (extra -Y push) by `neg_y_scale` (default 0.0) because Step 32B's
        natural -Y drift already covers ~6 cm of rightward reach."""
    if gain <= 1e-6:
        return res_act, kp_l, kd_l, cf_l
    from clean_highjump_controller import _sin2_bell
    n = j_clock.shape[0]; device = j_clock.device; dtype = j_clock.dtype
    ev_t = torch.where(rc.planned, rc.event_time, torch.full((n,), 2.75, device=device, dtype=dtype))
    lt = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
    bell = _sin2_bell(lt, push_lo, push_hi)
    if active_mask is not None:
        bell = bell * active_mask.to(dtype=dtype)
    if not bool((bell > 1e-5).any()):
        return res_act, kp_l, kd_l, cf_l

    d_x_w = (anchor_xy[:, 0] - root_xy[:, 0]) - float(vel_lead_x) * root_vel_xy_w[:, 0]
    d_y_w = (anchor_xy[:, 1] - root_xy[:, 1]) - float(vel_lead_y) * root_vel_xy_w[:, 1]
    cy, sy = torch.cos(root_yaw), torch.sin(root_yaw)
    need_x = cy * d_x_w + sy * d_y_w
    need_y = -sy * d_x_w + cy * d_y_w

    mag_x = ((need_x.abs() - float(deadzone_m)) / max(float(span_m), 1e-4)).clamp(0.0, 1.0)
    mag_y = ((need_y.abs() - float(deadzone_m)) / max(float(span_m), 1e-4)).clamp(0.0, 1.0)
    w_x = torch.sign(need_x) * mag_x * float(gain)
    w_y_raw = torch.sign(need_y) * mag_y * float(gain)
    w_y = torch.where(w_y_raw < 0.0, w_y_raw * float(neg_y_scale), w_y_raw)

    eff_x = (w_x * bell).clamp(-0.90, 0.90)
    eff_y = (w_y * bell).clamp(-0.90, 0.90)
    if not bool(((eff_x.abs() > 1e-5) | (eff_y.abs() > 1e-5)).any()):
        return res_act, kp_l, kd_l, cf_l

    res_act = res_act.clone()
    res_act[:, 4:6] = (res_act[:, 4:6] - float(fwd_thigh_res) * eff_x[:, None]).clamp(-1.0, 1.0)
    res_act[:, 6:8] = (res_act[:, 6:8] - float(rear_thigh_res) * eff_x[:, None]).clamp(-1.0, 1.0)
    res_act[:, 0:4] = (res_act[:, 0:4] - float(lat_hip_res) * eff_y[:, None]).clamp(-1.0, 1.0)

    cf4 = cf_l.clone() if cf_l.ndim == 2 else cf_l[:, None].expand(n, 4).clone()
    d_rear = float(calf_diff_nm) * eff_x.clamp_min(0.0)
    d_front = float(calf_diff_nm) * (-eff_x).clamp_min(0.0)
    d_right = float(lat_calf_diff_nm) * eff_y.clamp_min(0.0)
    d_left = float(lat_calf_diff_nm) * (-eff_y).clamp_min(0.0)
    cf4[:, 0] = (cf4[:, 0] + d_front + d_left).clamp(23.5, float(max_calf_nm))
    cf4[:, 1] = (cf4[:, 1] + d_front + d_right).clamp(23.5, float(max_calf_nm))
    cf4[:, 2] = (cf4[:, 2] + d_rear + d_left).clamp(23.5, float(max_calf_nm))
    cf4[:, 3] = (cf4[:, 3] + d_rear + d_right).clamp(23.5, float(max_calf_nm))
    return res_act, kp_l, kd_l, cf4


def main():
    from isaaclab.app import AppLauncher
    ap = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args(["--headless"])
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from real_shuttle_trajectories import causal_predict_intercept_batch_real, convert_cases_to_real_highclear_batch
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import make_task_cfg, resolve_task_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand import jump_metrics
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from basic_locomotion_policy import BasicLocomotionConfig, yaw_from_quat_wxyz
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_robot_usd_override,
        compute_causal_height_adaptive_push, configure_env_actuators,
        resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner
    from unitree_action_corrector_v2_clean import UnitreeActionCorrectorPolicyClean

    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)
    actor_ckpt = REAL_ROOT / "champions/step32b_real_shuttle_L41_champion.pt"
    bridge_ckpt = HERE / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt"
    corr_ckpt = REAL_ROOT / "champions/step33_pareto_breakthrough/checkpoints/unitree_action_corrector_v2_best.pt"

    trained = torch.load(actor_ckpt, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    if not source_path.is_absolute():
        source_path = exec_root / source_path
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    pe = resolve_contract(trained)[0]; rec_mode = pe["recovery_gate"]

    val256 = json.loads(Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json").read_text())["cases"]
    c0 = [c for c in val256 if c["panel"] == "A"][0]
    serve = convert_cases_to_real_highclear_batch([c0], dt_clear_s=1.05, handoff_slice_rem_s=None, drag_k=1.0 / 4.1, flight_time_mode="add_dt", intercept_x_override=1.10)[0]

    n = 4  # 0: L 0.65, 1: R 0.65, 2: L 0.80, 3: R 0.80
    cfg = make_task_cfg(n, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5; cfg.decimation = cfg.sim.render_interval = 160; cfg.episode_length_s = 5.60; cfg.sim.device = "cuda:0"; cfg.drag_k_per_m = 1.0 / 4.1
    apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    class TrueSimLaunchEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, final_actions: torch.Tensor):
            self._sm_final_action = final_actions.detach().clone(); self._record_action(final_actions)
            lim = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = lim[..., 0] + 0.5 * (self.last_action + 1.0) * (lim[..., 1] - lim[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos); self.targets[:, self.joint_ids] = targets
            self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone(); self._contact_bonus.zero_()
            if self._v4_ready and self.cases is not None:
                ids = torch.where(~self.launch_done)[0]
                if len(ids): self.initialize_rally_launch(ids)

    env = TrueSimLaunchEnv(cfg, cases=[serve]*n, reset_noise=zero_panel_reset_noise(n, 882072), residual_policy_checkpoint=source, g07_execution_root=exec_root, contact_flight_recovery=run_contract["contact_flight_recovery"], relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    act_state = configure_env_actuators(env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5, hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50)
    bms_guard = Go2BMS69SoCGuard(n, env.joint_ids[:12], device, dt_s=0.01)
    default_q = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
    limits = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()

    def load_act(key):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(trained.get(key, trained["actor"]), strict=True); a.configure_approach_gate(pe["arm_preparation_seconds"]); a.eval(); return a

    exec_actor = CausalHighZGatedDualActor(
        load_act("actor"), load_act("actor_highz_specialist"), env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
        actor_ext_hz=load_act("actor_ext_highz_specialist"), dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
        actor_lf=load_act("actor_lf_specialist"), dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )
    fast_bridge = FastCrouchBridgeRunner(bridge_ckpt, n, device)
    br_ck = torch.load(bridge_ckpt, map_location="cpu", weights_only=False)
    ready_x, ready_y = float(br_ck["anchor_xy_m"][0]) + 0.144, float(br_ck["anchor_xy_m"][1])
    loco_cfg = BasicLocomotionConfig(kp_x=4.20, kd_x=0.50, vx_max_fwd=1.65, vx_max_bwd=1.20, kp_y=4.20, kd_y=0.50, vy_max=1.15, ki_xy=1.00, i_max_mps=0.16, i_radius_m=0.10, kp_yaw=2.80, kd_yaw=0.22, wz_max=1.85, deadband_pos_m=0.005, deadband_yaw_rad=0.020, ramp_delay_s=0.0, ramp_duration_s=0.06, walk_actor_gain=1.0, arm_prepose_mode="neutral", settle_ticks=999999)
    loco = UnitreeActionCorrectorPolicyClean(n, device, corrector_checkpoint=corr_ckpt, cfg=loco_cfg, stand_mode="curr", slat_lo=0.46, slat_hi=0.86, slat_yield=0.82)

    noise = zero_panel_reset_noise(n, 882072)
    for i, dy in enumerate([+0.65, -0.65, +0.80, -0.80]):
        noise["root_xy_m"][i, 0] = ready_x; noise["root_xy_m"][i, 1] = ready_y + dy
    env.reset_noise = noise
    full_25 = torch.full((n,), 25.0, device=device); full_05 = torch.full((n,), 0.50, device=device)
    full_235 = torch.full((n,), 23.5, device=device); full_35 = torch.full((n,), 35.0, device=device); full_32 = torch.full((n,), 32.0, device=device)
    update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
    bms_guard.reset(); loco.reset(); fast_bridge.reset()
    env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
    obs, _ = wrapper.reset(); p_obs = obs["policy"]
    rc = env._sm_residual_controller.reference_controller; rc.physics["quadratic_drag_k_per_m"] = 1.0 / 4.1
    anchor_t = torch.tensor([[ready_x, ready_y]], device=device).expand(n, 2).clone()
    bridge_off_t = torch.tensor([[0.144, 0.0]], device=device).expand(n, 2).clone()
    in_jump = torch.zeros(n, dtype=torch.bool, device=device); pred_locked = torch.zeros(n, dtype=torch.bool, device=device)
    t_hit_pred = torch.full((n,), float("nan"), device=device); jump_start_s = torch.zeros(n, device=device)

    for tick in range(250):
        t_now = env.episode_length_buf.float() * env.step_dt
        rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
        rvel = env.robot.data.root_com_lin_vel_w
        yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
        if (not bool(pred_locked.all())) and bool(env.launch_done.all()) and float(t_now[0]) >= 0.04 - 1e-6:
            bp_w = (env.shuttle.data.root_pos_w - env.scene.env_origins).cpu().numpy()
            bv_w = env.shuttle.data.root_lin_vel_w.cpu().numpy()
            _, trem_np, _ = causal_predict_intercept_batch_real(bp_w, bv_w, intercept_x=1.10, drag_k=1.0 / 4.1)
            for i in range(n):
                t_hit_pred[i] = float(t_now[i].item() + trem_np[i]); pred_locked[i] = True
        tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
        enter = (~in_jump) & pred_locked & (tau_rem <= 0.788 + 1e-6)
        if bool(enter.any()):
            eids = torch.where(enter)[0]; in_jump[eids] = True; jump_start_s[eids] = t_now[eids]
            fast_bridge.reset(eids); env.observed_airborne[eids] = False; env.observed_airborne_seen[eids] = False; env._observed_air_time[eids] = 0.0
            jump_metrics.reset(env, eids); env._sm_reset_events(eids); env._sm_residual_controller.reset(eids)
            rc.parameters[eids, 37] = rc.base[37] - 0.008; rc.parameters[eids, 25] = rc.base[25] + 0.024

        act = torch.zeros((n, 18), device=device); kp_all = full_25.clone(); kd_all = full_05.clone(); cf_all = torch.where(~in_jump, full_35, full_235)
        if bool((~in_jump).any()):
            m_act, _ = loco.act(public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now, target_xy=anchor_t, target_yaw=torch.zeros(n, device=device), default_joint_pos=default_q, joint_limits=limits, active_mask=~in_jump)
            act = torch.where((~in_jump)[:, None], m_act, act)
        if bool(in_jump.any()):
            jc = (t_now - jump_start_s).clamp_min(0.0) + 2.00
            jobs = p_obs.clone(); jobs[:, 775] = jc; jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
            rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
            lrt = env.rally.release_time - jump_start_s + 2.00
            done_br = fast_bridge.update_tempo_from_rc(rc, in_jump)
            in_fb = in_jump & (~done_br); in_act = in_jump & done_br
            if bool(in_act.any()):
                res = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(rc, jc, active_mask=in_act, dz_thr_m=float(meta_c.get("dz_thr", 0.024)), dz_span_m=float(meta_c.get("dz_span", 0.085)), base_calf_nm=23.5, max_calf_nm=float(meta_c.get("calf_nm", 40.5)), base_kp=25.0, max_kp=float(meta_c.get("push_kp", 31.8)), base_kd=0.50, min_kd=float(meta_c.get("push_kd", 0.44)), push_lo=float(meta_c.get("push_local_lo", 1.04)), push_hi=float(meta_c.get("push_local_hi", 1.21)))
                kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, meta_c, active_mask=in_act, rc=rc)
                res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res, kp_l, kd_l, cf_l, meta_c, active_mask=in_act)
                res, kp_l, kd_l, cf_l = apply_drift_aware_oblique_jump(rc, jc, res, kp_l, kd_l, cf_l, root_xy=rloc[:, :2], root_yaw=yaw_now, root_vel_xy_w=rvel[:, :2], anchor_xy=anchor_t, active_mask=in_act, gain=0.90, deadzone_m=0.035, vel_lead_y=0.36, neg_y_scale=0.0)
                j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
                kp_all = kp_l; kd_all = kd_l; cf_all = cf_l; act = torch.where(in_act[:, None], j_act, act)
            if bool(in_fb.any()):
                br_act = fast_bridge.step_action(env, default_q, limits, active_mask=in_fb, anchor_offset_xy=bridge_off_t, clamp_pos_err_m=0.35)
                env._sm_residual_controller.mixer.reset(torch.where(in_fb)[0])
                act = torch.where(in_fb[:, None], br_act, act); cf_all = torch.where(in_fb, full_32, cf_all)

        cf_all = bms_guard.clamp_calf_for_bms(cf_all, base_calf_nm=23.5)
        update_leg_pd_and_calf_effort(env, act_state, kp_all, kd_all, cf_all)
        obs_n, _, _, _ = wrapper.step(act); p_obs = obs_n["policy"]
        bms_guard.update(env.robot.data.applied_torque)

        if tick in (130, 150, 180, 210, 240):
            rloc2 = env.robot.data.root_link_pos_w - env.scene.env_origins
            rv2 = env.robot.data.root_com_lin_vel_w
            r0, _, _ = euler_xyz_from_quat(env.robot.data.root_link_quat_w)
            r0 = torch.rad2deg(wrap_to_pi(r0))
            parts = []
            for i, lbl in enumerate(("L65", "R65", "L80", "R80")):
                parts.append(f"{lbl}:dy={float(rloc2[i,1]-ready_y):+.3f},vy={float(rv2[i,1]):+.2f},r={float(r0[i]):+4.1f}d,rel={int(env.rally.released[i])},bg={int(env.body_ground_seen[i])}")
            print(f"t={tick*0.01:4.2f}s | " + " | ".join(parts), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
