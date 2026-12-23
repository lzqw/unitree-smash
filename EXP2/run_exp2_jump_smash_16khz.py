#!/usr/bin/env python3
"""Exp. 2 Unified Exact 16 kHz Jump-Smash Evaluator (Ours, Step 31V champion) on the
EXACT SAME 640 held-out Zone-HighClear128 trials (128 d=0 + 512 Zone A/B/C1/C2) as Exp. 1 v3
and Ground Hit (eth_normal_hit).

Records the exact identical Exp. 2 tactical metric schema:
  HR, LRS, z_hit, t_int (contact_time_s), theta_out, v_out, d_land (lx - 1.50),
  T_opp (first_landing_time_s - crossing_time_s), t_post_hit, DSR (LRS & theta_out < 0),
  CSSR_rel, BMS safety, and falls directly from uninterrupted exact 16 kHz PhysX.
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

EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
EXP2_DIR = Path("/home/autodrive/LZQW/EXP2")
EXPERIMENTS_DIR = Path("/home/autodrive/LZQW/experiments")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
E2_DIR = EXPERIMENTS_DIR / "E2_clean_move_highjump_c5"
MOVE_ROOT = EXPERIMENTS_DIR / "move_to_takeoff_jumpspike"
for _p in (str(EXP1_DIR), str(E2_DIR), str(MOVE_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

CHAMP_DIR = E2_DIR / "final_2147kg_calibrated_champion"
ACTOR_CKPT = CHAMP_DIR / "step31v_downaim_4regime_champion.pt"
BRIDGE_CKPT = CHAMP_DIR / "step31_running_jump_bridge_v5_champion.pt"
LOCO_CKPT = CHAMP_DIR / "loco_v4_sprint_champion.pt"
NET_X_M = 1.50


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return [round(100.0 * max(0.0, c - h), 2), round(100.0 * min(1.0, c + h), 2)]


def summarize_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def rate(key: str) -> dict[str, Any]:
        k = sum(1 for r in rows if r[key])
        return {"k": k, "n": n, "pct": round(100.0 * k / n, 2), "ci95": wilson_ci_pct(k, n)}

    def stat(vals: list[float], nd: int = 3) -> dict[str, Any]:
        arr = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
        if not arr:
            return {"n": 0, "mean": None, "std": None, "median": None}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "n": int(len(a)),
            "mean": round(float(a.mean()), nd),
            "std": round(float(a.std(ddof=0)), nd),
            "median": round(float(np.median(a)), nd),
        }

    hit_rows = [r for r in rows if r["HR"]]
    lrs_rows = [r for r in rows if r["LRS"]]
    return {
        "n": n,
        "HR": rate("HR"),
        "AHR": rate("AHR"),
        "LRS": rate("LRS"),
        "DSR": rate("DSR"),
        "DSR_steep10": rate("DSR_steep10"),
        "CSSR_rel": rate("CSSR_rel"),
        "CSSR_str": rate("CSSR_str"),
        "bms_safe": rate("bms_safe"),
        "z_hit_m": stat([r["z_hit_m"] for r in hit_rows], 4),
        "t_int_s": stat([r["t_int_s"] for r in hit_rows], 4),
        "theta_out_deg": stat([r["theta_out_deg"] for r in hit_rows], 2),
        "v_out_mps": stat([r["v_out_mps"] for r in hit_rows], 3),
        "d_land_m": stat([r["d_land_m"] for r in lrs_rows], 3),
        "T_opp_s": stat([r["T_opp_s"] for r in lrs_rows], 4),
        "t_post_hit_s": stat([r["t_post_hit_s"] for r in lrs_rows], 4),
        "body_falls": sum(1 for r in rows if r["body_landing"]),
        "robot_net_faults": sum(1 for r in rows if r["robot_net_fault"]),
        "shuttle_net_hits": sum(1 for r in rows if r["HR"] and r["shuttle_net_contact"]),
        "peak_sum12_tau_nm_max": round(max(float(r["peak_sum12_tau_nm"]) for r in rows), 1),
    }


def main() -> None:
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", type=str, default="ours_jump_smash_step31v")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from highclear_trajectories import causal_predict_intercept_batch, convert_cases_to_highclear_batch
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
    torch.manual_seed(882072); np.random.seed(882072)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    trained = torch.load(ACTOR_CKPT, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    b_meta = torch.load(BRIDGE_CKPT, map_location="cpu", weights_only=False)
    bridge_off_x = 0.144
    bridge_off_y = 0.0
    base_ax = float(b_meta["anchor_xy_m"][0])
    base_ay = float(b_meta["anchor_xy_m"][1])
    ready_x = base_ax + bridge_off_x
    ready_y = base_ay + bridge_off_y

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, cases_raw, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    hc128 = convert_cases_to_highclear_batch(cases_raw, dt_clear_s=1.05, handoff_slice_rem_s=None, flight_time_mode="add_dt")
    d0_ref = json.loads((EXP1_DIR / "results_sim_highclear_v3/M0_d0_anchor/episodes.json").read_text())["episodes"]
    z_ref = json.loads((EXP1_DIR / "results_sim_highclear_v3/M_ours_sim/episodes.json").read_text())["episodes"]
    all_trials = []
    for e in d0_ref + z_ref:
        all_trials.append({
            "trial_global_idx": int(e["trial_global_idx"]),
            "zone_key": str(e["zone_key"]),
            "zone_label": str(e["zone_label"]),
            "case_idx": int(e["case_idx"]),
            "case_id": str(e["case_id"]),
            "panel": str(e["panel"]),
            "spawn_dir": str(e["spawn_dir"]),
            "spawn_phi_deg": float(e["spawn_phi_deg"]),
            "d_xy_m": float(e["d_xy_m"]),
            "delta_xy_m": [float(e["delta_xy_m"][0]), float(e["delta_xy_m"][1])],
            "start_xy_m": [float(e["start_xy_m"][0]), float(e["start_xy_m"][1])],
            "anchor_xy_m": [float(e["anchor_xy_m"][0]), float(e["anchor_xy_m"][1])],
            "flight_time_s": float(e["flight_time_s"]),
        })

    batch_size = int(args.batch_size)
    cfg = make_task_cfg(batch_size, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 5.60
    cfg.seed = 882072
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)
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

    env = TrueSimLaunchEnv(
        cfg, cases=[hc128[i % len(hc128)] for i in range(batch_size)],
        reset_noise=zero_panel_reset_noise(batch_size, 882072),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    bms_guard = Go2BMS69SoCGuard(batch_size, act_state["leg_ids"], device, dt_s=0.01)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    full_25 = torch.full((batch_size,), 25.0, device=device)
    full_05 = torch.full((batch_size,), 0.50, device=device)
    full_235 = torch.full((batch_size,), 23.5, device=device)
    full_loco_cf = torch.full((batch_size,), 35.0, device=device)
    full_br_cf = torch.full((batch_size,), 32.0, device=device)

    def load_act(key: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(trained.get(key, trained["actor"]), strict=True)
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

    lcfg_far = BasicLocomotionConfig(
        kp_x=4.20, kd_x=0.50, vx_max_fwd=1.65, vx_max_bwd=1.20,
        kp_y=4.20, kd_y=0.50, vy_max=1.15, ki_xy=1.00, i_max_mps=0.16, i_radius_m=0.10,
        kp_yaw=3.40, kd_yaw=0.22, wz_max=1.85, deadband_pos_m=0.005, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0,
        roll_hip_gain=0.0, arm_prepose_mode="neutral", tol_pos_m=0.020, tol_yaw_rad=0.045,
        tol_vel_mps=0.060, settle_ticks=999999, settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
    )
    lcfg_near = BasicLocomotionConfig(
        kp_x=3.20, kd_x=0.22, vx_max_fwd=1.45, vx_max_bwd=1.05,
        kp_y=3.20, kd_y=0.22, vy_max=0.90, ki_xy=1.80, i_max_mps=0.16, i_radius_m=0.18,
        kp_yaw=2.80, kd_yaw=0.22, wz_max=0.95, deadband_pos_m=0.005, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0,
        roll_hip_gain=0.0, arm_prepose_mode="neutral", tol_pos_m=0.020, tol_yaw_rad=0.045,
        tol_vel_mps=0.060, settle_ticks=999999, settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
    )
    loco_far = BasicLocomotionPolicy(batch_size, device, cfg=lcfg_far, locomotion_checkpoint=LOCO_CKPT,
                                     manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root)
    loco_near = BasicLocomotionPolicy(batch_size, device, cfg=lcfg_near, locomotion_checkpoint=LOCO_CKPT,
                                      manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root)

    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    results_ep: list[dict[str, Any]] = []
    n_batches = (len(all_trials) + batch_size - 1) // batch_size
    t_start = time.perf_counter()

    with torch.inference_mode():
        for bi in range(n_batches):
            batch = all_trials[bi * batch_size : (bi + 1) * batch_size]
            n_real = len(batch)
            b_cases = [hc128[tr["case_idx"]] for tr in batch]
            if n_real < batch_size:
                b_cases = b_cases + [b_cases[-1]] * (batch_size - n_real)

            env.cases = b_cases
            noise = zero_panel_reset_noise(batch_size, 882072 + bi)
            tgt_xy = torch.zeros((batch_size, 2), device=device)
            tgt_yaw = torch.zeros(batch_size, device=device)
            anchor_t = torch.tensor([[ready_x, ready_y]], device=device).expand(batch_size, 2).clone()
            bridge_off_t = torch.tensor([[bridge_off_x, bridge_off_y]], device=device).expand(batch_size, 2).clone()
            for i in range(batch_size):
                tr = batch[i] if i < n_real else batch[-1]
                noise["root_xy_m"][i, 0] = tr["start_xy_m"][0]
                noise["root_xy_m"][i, 1] = tr["start_xy_m"][1]
                tgt_xy[i, 0] = ready_x - 0.003
                tgt_xy[i, 1] = ready_y
            env.reset_noise = noise

            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            bms_guard.reset(); loco_far.reset(); loco_near.reset(); fast_bridge.reset()
            env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
            obs, _ = wrapper.reset(); p_obs = obs["policy"]
            rc = env._sm_residual_controller.reference_controller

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
            t_b = time.perf_counter()

            for tick in range(460):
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
                    val, trem_np, _ = causal_predict_intercept_batch(bp_w, bv_w, intercept_x=1.10)
                    t_now_np = t_now[pids].cpu().numpy()
                    for k_i, lane_i in enumerate(pids.cpu().tolist()):
                        if val[k_i] and math.isfinite(trem_np[k_i]):
                            t_hit_pred[lane_i] = float(t_now_np[k_i] + trem_np[k_i])
                            pred_locked[lane_i] = True

                tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
                at_dl = ep0_active & (~in_jump) & (~aborted) & pred_locked & (tau_rem <= 0.794 + 1e-6)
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
                    rc.parameters[eids, 37] = (rc.base[37] + 0.020).clamp(-0.12, 0.30)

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
                    pre_planted |= in_move & (~aborted) & (~is_near_lane) & pred_locked & (tau_rem <= 0.794 + 0.14) & (pos_err <= 0.055)
                    hold_cur = (~pred_locked) | aborted | early_quiet | pre_planted
                    eff_tgt_xy = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)
                    m_far, _ = loco_far.act(public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                                            target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                                            default_joint_pos=default_q, joint_limits=limits, active_mask=in_move & (~is_near_lane))
                    m_near, _ = loco_near.act(public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                                              target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                                              default_joint_pos=default_q, joint_limits=limits, active_mask=in_move & is_near_lane)
                    m_act = torch.where(is_near_lane[:, None], m_near, m_far)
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
                if all(i in first_rec for i in range(n_real)):
                    break

            rem = [i for i in range(n_real) if i not in first_rec]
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

            b_dsr = 0
            for i in range(n_real):
                tr = batch[i]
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
                fault_any = bool(ss.get("rally_fault", False))
                vh = bool(raw.get("legal_initial_contact", False) and raw.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
                ahr = bool(ss["qualified_airborne_string_contact"])
                lx = float(land[0]) if land_ok else float("nan")
                ly = float(land[1]) if land_ok else float("nan")
                in_singles = land_ok and (NET_X_M <= lx <= 8.20) and (abs(ly) <= 2.59)
                lrs = bool(vh and raw.get("crossed_net", False) and (not bn) and (not rn) and (not bg) and (not fault_any) and in_singles)
                v_mag = math.sqrt(sum(float(x) ** 2 for x in vel_o)) if (vh and vel_ok) else float("nan")
                th_deg = math.degrees(math.atan2(float(vel_o[2]), math.hypot(float(vel_o[0]), float(vel_o[1])))) if (vh and vel_ok) else float("nan")
                dsr = bool(lrs and math.isfinite(th_deg) and th_deg < 0.0)
                dsr10 = bool(lrs and math.isfinite(th_deg) and th_deg <= -10.0)
                t_opp = (lt - xt) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
                t_post = (lt - ct) if (lrs and math.isfinite(lt) and math.isfinite(ct) and lt >= ct) else None
                d_land = (lx - NET_X_M) if lrs else None
                b_dsr += int(dsr)
                results_ep.append({
                    **tr,
                    "method": args.tag,
                    "HR": vh,
                    "AHR": ahr,
                    "LRS": lrs,
                    "DSR": dsr,
                    "DSR_steep10": dsr10,
                    "CSSR_rel": bool(sr["complete5"] and bok),
                    "CSSR_str": bool(ss["complete5"] and bok),
                    "bms_safe": bok,
                    "peak_sum12_tau_nm": round(pk, 1),
                    "max_cont_gt230nm_ms": round(gt, 1),
                    "body_landing": bg,
                    "robot_net_fault": rn,
                    "shuttle_net_contact": bn,
                    "contact_point_m": [round(float(x), 4) for x in cp] if cp_ok else None,
                    "z_hit_m": round(float(cp[2]), 4) if vh else None,
                    "t_int_s": round(ct, 4) if (vh and math.isfinite(ct)) else None,
                    "crossing_time_s": round(xt, 4) if math.isfinite(xt) else None,
                    "first_landing_time_s": round(lt, 4) if math.isfinite(lt) else None,
                    "theta_out_deg": round(th_deg, 2) if math.isfinite(th_deg) else None,
                    "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                    "first_landing_m": [round(lx, 3), round(ly, 3)] if land_ok else None,
                    "d_land_m": round(d_land, 3) if d_land is not None else None,
                    "T_opp_s": round(t_opp, 4) if t_opp is not None else None,
                    "t_post_hit_s": round(t_post, 4) if t_post is not None else None,
                })
            print(f"  [batch {bi+1}/{n_batches}] n={n_real} DSR={b_dsr}/{n_real} ({100*b_dsr/n_real:.1f}%) wall={time.perf_counter()-t_b:.1f}s", flush=True)

    by_zone = {}
    for zk in ("d0_anchor", "zone_a_micro", "zone_b_approach", "zone_c1_extend", "zone_c2_outer"):
        by_zone[zk] = summarize_block([r for r in results_ep if r["zone_key"] == zk])
    abc1 = [r for r in results_ep if r["zone_key"] in ("zone_a_micro", "zone_b_approach", "zone_c1_extend")]
    ab = [r for r in results_ep if r["zone_key"] in ("zone_a_micro", "zone_b_approach")]
    summary = {
        "schema": "exp2-tactical-comparison-v1",
        "tag": args.tag,
        "modality": "jump_smash",
        "actor_ckpt": str(ACTOR_CKPT),
        "bridge_ckpt": str(BRIDGE_CKPT),
        "loco_ckpt": str(LOCO_CKPT),
        "contact_normal_pitch_rad": 0.020,
        "physics_dt_s": 6.25e-5,
        "physx_mass_kg": round(mass_kg, 4),
        "wall_s": round(time.perf_counter() - t_start, 1),
        "by_zone": by_zone,
        "overall_ab_256": summarize_block(ab),
        "overall_abc1_384": summarize_block(abc1),
        "overall_all_640": summarize_block(results_ep),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"summary": summary, "episodes": results_ep}, indent=2) + "\n")
    print(f"\n[DONE {args.tag}] wall={summary['wall_s']}s | ABC1 LRS={summary['overall_abc1_384']['LRS']['pct']}% DSR={summary['overall_abc1_384']['DSR']['pct']}% CSSR={summary['overall_abc1_384']['CSSR_rel']['pct']}% BMS={summary['overall_all_640']['bms_safe']['pct']}%", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
