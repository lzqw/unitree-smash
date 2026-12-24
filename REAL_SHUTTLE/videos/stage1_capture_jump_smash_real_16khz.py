#!/usr/bin/env python3
"""Stage 1A: Capture exact 16 kHz PhysX Real Feathered Shuttlecock (L = 4.1 m, k = 0.243902 m^-1)
trajectories for ALL 8 Jump-Smash maneuvers using locked Step 32B champion:
  1. 01_inplace_d0             — In-Place Vertical Jump-Smash (d = 0.00 m)
  2. 02_move_left_jump         — Move Left (+Y) -> Jump-Smash
  3. 03_move_right_jump        — Move Right (-Y) -> Jump-Smash
  4. 04_oblique_left_direct    — Direct Oblique Left Jump-Smash (Zero Walk, +Y leap)
  5. 05_oblique_right_direct   — Direct Oblique Right Jump-Smash (Zero Walk, -Y leap)
  6. 06_move_forward_jump      — Rear-Court Forward Approach (+X) -> Jump-Smash
  7. 07_oblique_forward_direct — Direct Oblique Forward Jump-Smash (Zero Walk, +X leap)
  8. 08_move_backward_retreat  — Near-Net Backward Retreat (-X) -> Jump-Smash

Saves 50 Hz 28-body poses + exact shuttlecock position & velocity into
`/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos/trajectories_jump_smash/`
plus `manifest_jump_smash.json` (including full launch states for exact Exp. 2 paired Ground-Hit!).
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

import numpy as np

signal.signal(signal.SIGPIPE, signal.SIG_IGN)
os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
for _p in (str(REAL_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ACTOR_CKPT = REAL_ROOT / "champions/step32b_real_shuttle_L41_champion.pt"
CHAMP_DIR = HERE / "final_2147kg_calibrated_champion"
BRIDGE_CKPT = CHAMP_DIR / "step31_running_jump_bridge_v5_champion.pt"
LOCO_CKPT = CHAMP_DIR / "loco_v4_sprint_champion.pt"
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos/trajectories_jump_smash")

AERO_LENGTH_M = 4.1
DRAG_K = 1.0 / AERO_LENGTH_M
T_HO = 0.788
RC_RES_S = 0.024
PITCH_RAD = -0.008
NET_X_M = 1.50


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
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_causal_shortfall_oblique_jump,
        apply_robot_usd_override, compute_causal_height_adaptive_push,
        configure_env_actuators, resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner

    device = torch.device("cuda:0")
    seed = 882072
    torch.manual_seed(seed)
    np.random.seed(seed)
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
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    f128, _ = fixed128_cases(contract["protocol_sha256"], seed)
    hc_long = convert_cases_to_real_highclear_batch(
        f128, dt_clear_s=1.05, handoff_slice_rem_s=None, drag_k=DRAG_K, flight_time_mode="add_dt", intercept_x_override=1.10,
    )
    # Fast serve (dt_clear = 0.35 s, T_flight ~ 1.05 s): clean real-shuttle arc + zero-walk direct oblique leap!
    hc_fast = convert_cases_to_real_highclear_batch(
        f128, dt_clear_s=0.35, handoff_slice_rem_s=None, drag_k=DRAG_K, flight_time_mode="add_dt", intercept_x_override=1.10,
    )

    # 8 maneuver groups x 8 candidates = 64 parallel exact 16 kHz lanes
    specs = []
    # 1. In-Place Vertical Jump-Smash (d = 0.00 m)
    for ci in (0, 8, 13, 24, 29, 44, 64, 82):
        specs.append(("01_inplace_d0", f"c{ci}", "long", ci, (0.0, 0.0), 0.90, False))
    # 2. Move Left (+Y) -> Jump-Smash (spawn y < 0 moving LEFT)
    for ci, dy in ((13, -0.40), (8, -0.36), (29, -0.44), (82, -0.38), (0, -0.42), (44, -0.35), (64, -0.40), (24, -0.38)):
        specs.append(("02_move_left_jump", f"c{ci}", "long", ci, (0.0, dy), 0.90, False))
    # 3. Move Right (-Y) -> Jump-Smash (spawn y > 0 moving RIGHT)
    for ci, dy in ((82, +0.40), (29, +0.36), (8, +0.44), (47, +0.38), (0, +0.42), (44, +0.35), (64, +0.40), (13, +0.38)):
        specs.append(("03_move_right_jump", f"c{ci}", "long", ci, (0.0, dy), 0.90, False))
    # 4. Direct Oblique Left Jump-Smash (zero walk, leap diagonally LEFT +Y)
    for ci, dy in ((8, -0.14), (13, -0.16), (29, -0.13), (44, -0.15), (0, -0.12), (24, -0.15), (64, -0.13), (82, -0.14)):
        specs.append(("04_oblique_left_direct", f"c{ci}", "fast", ci, (0.0, dy), 1.00, True))
    # 5. Direct Oblique Right Jump-Smash (zero walk, leap diagonally RIGHT -Y)
    for ci, dy in ((8, +0.12), (13, +0.13), (29, +0.11), (44, +0.14), (0, +0.12), (24, +0.11), (64, +0.13), (82, +0.12)):
        specs.append(("05_oblique_right_direct", f"c{ci}", "fast", ci, (0.0, dy), 1.00, True))
    # 6. Move Forward (+X) -> Jump-Smash (rear-court spawn x < anchor moving FORWARD)
    for ci, dx in ((8, -0.46), (24, -0.50), (29, -0.42), (13, -0.48), (0, -0.45), (44, -0.52), (64, -0.44), (82, -0.48)):
        specs.append(("06_move_forward_jump", f"c{ci}", "long", ci, (dx, 0.0), 0.90, False))
    # 7. Direct Oblique Forward Jump-Smash (zero walk, leap diagonally FORWARD +X)
    for ci, dx in ((8, -0.15), (29, -0.17), (13, -0.14), (44, -0.16), (0, -0.13), (24, -0.15), (64, -0.14), (82, -0.16)):
        specs.append(("07_oblique_forward_direct", f"c{ci}", "fast", ci, (dx, 0.0), 1.00, True))
    # 8. Near-Net Backward Retreat (-X) -> Jump-Smash (near-net spawn x > anchor retreating BACKWARD)
    for ci, dx in ((44, +0.28), (8, +0.26), (29, +0.30), (83, +0.25), (0, +0.28), (13, +0.26), (64, +0.29), (24, +0.27)):
        specs.append(("08_move_backward_retreat", f"c{ci}", "long", ci, (dx, 0.0), 0.90, False))

    N = len(specs)
    print(f"[CAPTURE-JS-REAL] Launching {N} exact 16 kHz PhysX lanes (L={AERO_LENGTH_M} m, k={DRAG_K:.6f} m^-1)...", flush=True)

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

    init_cases = [hc_long[s[3]] if s[2] == "long" else hc_fast[s[3]] for s in specs]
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

    def load_act(key: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(trained.get(key, trained["actor"]), strict=True)
        a.configure_approach_gate(pe["arm_preparation_seconds"])
        a.eval()
        return a

    exec_actor = CausalHighZGatedDualActor(
        load_act("actor"), load_act("actor_highz_specialist"), env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", -0.008)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.014)),
        actor_ext_hz=load_act("actor_ext_highz_specialist"), dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.014)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.014)),
        actor_lf=load_act("actor_lf_specialist"), dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.068)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.022)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )
    fast_bridge = FastCrouchBridgeRunner(BRIDGE_CKPT, N, device)
    loco_cfg = BasicLocomotionConfig(
        kp_x=4.20, kd_x=0.50, vx_max_fwd=1.65, vx_max_bwd=1.20,
        kp_y=4.20, kd_y=0.50, vy_max=1.15, ki_xy=1.00, i_max_mps=0.16, i_radius_m=0.10,
        kp_yaw=3.40, kd_yaw=0.22, wz_max=1.85, deadband_pos_m=0.005, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode="neutral",
        tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060, settle_ticks=999999,
        settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
    )
    loco = BasicLocomotionPolicy(
        N, device, cfg=loco_cfg, locomotion_checkpoint=LOCO_CKPT,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )

    noise = zero_panel_reset_noise(N, seed)
    tgt_xy = torch.tensor([[ready_x - 0.003, ready_y]], device=device).expand(N, 2).clone()
    anchor_t = torch.tensor([[ready_x, ready_y]], device=device).expand(N, 2).clone()
    bridge_off_t = torch.tensor([[anchor_dx, anchor_dy]], device=device).expand(N, 2).clone()
    tgt_yaw = torch.zeros(N, device=device)
    is_direct_ob = torch.tensor([bool(s[6]) for s in specs], dtype=torch.bool, device=device)
    for i, s in enumerate(specs):
        noise["root_xy_m"][i, 0] = ready_x + float(s[4][0])
        noise["root_xy_m"][i, 1] = ready_y + float(s[4][1])

    env.reset_noise = noise
    update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
    bms_guard.reset(); loco.reset(); fast_bridge.reset()
    env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
    obs, _ = wrapper.reset(); p_obs = obs["policy"]
    rc = env._sm_residual_controller.reference_controller
    rc.physics["quadratic_drag_k_per_m"] = float(DRAG_K)

    ep0_active = torch.ones(N, dtype=torch.bool, device=device)
    in_jump = torch.zeros(N, dtype=torch.bool, device=device)
    pre_planted = torch.zeros(N, dtype=torch.bool, device=device)
    early_quiet = torch.zeros(N, dtype=torch.bool, device=device)
    jump_start_s = torch.zeros(N, device=device)
    ho_pos_err = torch.full((N,), float("nan"), device=device)
    t_hit_pred = torch.full((N,), float("nan"), device=device)
    pred_locked = torch.zeros(N, dtype=torch.bool, device=device)

    body_names = list(env.robot.body_names)
    rec_body_pos, rec_body_quat, rec_shuttle_pos, rec_shuttle_vel = [], [], [], []
    rec_sim_times, rec_phase, rec_contact, rec_legal = [], [], [], []
    cursor = len(env.rally_records)
    first_rec = {}
    max_ticks = 360
    t0 = time.perf_counter()
    v_audit_prev = None
    drag_audit_done = False

    with torch.inference_mode():
        for tick in range(max_ticks):
            t_now = env.episode_length_buf.float() * env.step_dt
            rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
            rvel = env.robot.data.root_com_lin_vel_w[:, :2]
            pos_err = (rloc[:, :2] - anchor_t).norm(dim=-1)
            spd_xy = rvel.norm(dim=-1)
            yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)

            # Empirical PhysX drag audit on tick 1 -> tick 2
            if tick == 1:
                v_audit_prev = env.shuttle.data.root_lin_vel_w.detach().cpu().numpy().copy()
            elif tick == 2 and (not drag_audit_done) and v_audit_prev is not None:
                v_cur = env.shuttle.data.root_lin_vel_w.detach().cpu().numpy()
                dv_dt = (v_cur - v_audit_prev) / 0.01
                a_drag = dv_dt - np.array([[0.0, 0.0, -9.81]])
                v_mid = 0.5 * (v_cur + v_audit_prev)
                sp_mid = np.linalg.norm(v_mid, axis=-1)
                k_est = float(np.median(np.linalg.norm(a_drag, axis=-1) / np.maximum(sp_mid * sp_mid, 1e-6)))
                print(f"  [PHYSICS AUDIT] Jump-Smash PhysX drag k_meas={k_est:.5f} m^-1 (target={DRAG_K:.5f}, L={1.0/k_est:.2f} m)", flush=True)
                drag_audit_done = True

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
                in_jump[eids] = True; jump_start_s[eids] = t_now[eids]; ho_pos_err[eids] = pos_err[eids]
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
            in_fb = torch.zeros(N, dtype=torch.bool, device=device)
            in_act = torch.zeros(N, dtype=torch.bool, device=device)

            if bool(in_move.any()):
                tgt_err = (rloc[:, :2] - tgt_xy).norm(dim=-1)
                enter_q = in_move & pred_locked & (tgt_err <= 0.005) & (spd_xy <= 0.06) & (yaw_now.abs() <= 0.06)
                early_quiet |= enter_q
                early_quiet &= (tgt_err <= 0.014)
                if bool(early_quiet.any()):
                    loco.int_err_xy[early_quiet] = 0.0
                pre_planted |= in_move & pred_locked & (tau_rem <= T_HO + 0.14 + 1e-6) & (pos_err <= 0.055)
                hold_cur = (~pred_locked) | pre_planted | early_quiet | is_direct_ob
                eff_tgt = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)
                m_act, _ = loco.act(
                    public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                    target_xy=eff_tgt, target_yaw=tgt_yaw,
                    default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
                )
                act = torch.where(in_move[:, None], m_act, act)

            if bool(in_jump.any()):
                t_since = (t_now - jump_start_s).clamp_min(0.0); jc = t_since + 2.00
                jobs = p_obs.clone(); jobs[:, 775] = jc; jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
                rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
                rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
                lrt = env.rally.release_time - jump_start_s + 2.00
                done_br = fast_bridge.update_tempo_from_rc(rc, in_jump & ep0_active)
                in_fb = in_jump & ep0_active & (~done_br); in_act = in_jump & ep0_active & done_br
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
                        active_mask=in_act, gain=0.95, deadzone_m=0.035,
                    )
                    if kp_l.ndim == 2 and kp_all.ndim == 1: kp_all = kp_all[:, None].expand(N, 12).clone()
                    if kd_l.ndim == 2 and kd_all.ndim == 1: kd_all = kd_all[:, None].expand(N, 12).clone()
                    if cf_l.ndim == 2 and cf_all.ndim == 1: cf_all = cf_all[:, None].expand(N, 4).clone()
                    kp_all = torch.where(in_act[:, None] if kp_all.ndim == 2 else in_act, kp_l if kp_l.ndim == kp_all.ndim else kp_l[:, None], kp_all)
                    kd_all = torch.where(in_act[:, None] if kd_all.ndim == 2 else in_act, kd_l if kd_l.ndim == kd_all.ndim else kd_l[:, None], kd_all)
                    cf_all = torch.where(in_act[:, None] if cf_all.ndim == 2 else in_act, cf_l if cf_l.ndim == cf_all.ndim else cf_l[:, None], cf_all)
                    j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
                else:
                    _ = env._sm_residual_controller.base.action({"policy": jobs}, default_q, limits); j_act = act.clone()
                if bool(in_fb.any()):
                    cf_all = torch.where(in_fb[:, None], full_br_cf[:, None], cf_all) if cf_all.ndim == 2 else torch.where(in_fb, full_br_cf, cf_all)
                    br_act = fast_bridge.step_action(env, default_q, limits, active_mask=in_fb, anchor_offset_xy=bridge_off_t, clamp_pos_err_m=0.35)
                    env._sm_residual_controller.mixer.reset(torch.where(in_fb)[0])
                    j_act = torch.where(in_fb[:, None], br_act, j_act)
                act = torch.where(in_jump[:, None], j_act, act)

            # Record at 50 Hz (every 2 control ticks = 0.02 s) BEFORE step resets completed lanes
            if tick % 2 == 0:
                bp_l = (env.robot.data.body_pos_w - env.scene.env_origins[:, None, :]).cpu().numpy().astype(np.float32)
                bq_w = env.robot.data.body_quat_w.cpu().numpy().astype(np.float32)
                sp_l = (env.shuttle.data.root_pos_w - env.scene.env_origins).cpu().numpy().astype(np.float32)
                sv_w = env.shuttle.data.root_lin_vel_w.cpu().numpy().astype(np.float32)
                had_c = env.rally.had_contact.cpu().numpy().astype(bool)
                ph = np.zeros(N, dtype=np.int32)
                in_move_np = in_move.cpu().numpy()
                pre_np = (pre_planted | early_quiet).cpu().numpy()
                fb_np = in_fb.cpu().numpy()
                act_np = in_act.cpu().numpy()
                dir_ob_np = is_direct_ob.cpu().numpy()
                for i in range(N):
                    if not ep0_active[i].item():
                        ph[i] = 4
                    elif in_move_np[i]:
                        ph[i] = 1 if (pre_np[i] or dir_ob_np[i]) else 0
                    elif fb_np[i]:
                        ph[i] = 2
                    elif act_np[i]:
                        if had_c[i]:
                            ph[i] = 4
                        elif dir_ob_np[i]:
                            ph[i] = 6
                        else:
                            ph[i] = 3
                rec_body_pos.append(bp_l)
                rec_body_quat.append(bq_w)
                rec_shuttle_pos.append(sp_l)
                rec_shuttle_vel.append(sv_w)
                rec_sim_times.append(float(tick * 0.01))
                rec_phase.append(ph)
                rec_contact.append(had_c)
                rec_legal.append((~ep0_active).cpu().numpy().astype(bool))

            cf_all = bms_guard.clamp_calf_for_bms(cf_all, base_calf_nm=23.5)
            update_leg_pd_and_calf_effort(env, act_state, kp_all, kd_all, cf_all)
            obs_n, _, _, _ = wrapper.step(act); p_obs = obs_n["policy"]
            bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)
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

    bp_all = np.stack(rec_body_pos, axis=0)
    bq_all = np.stack(rec_body_quat, axis=0)
    sp_all = np.stack(rec_shuttle_pos, axis=0)
    sv_all = np.stack(rec_shuttle_vel, axis=0)
    st_arr = np.asarray(rec_sim_times, dtype=np.float32)
    ph_all = np.stack(rec_phase, axis=0)
    ct_all = np.stack(rec_contact, axis=0)
    bms = bms_guard.summary_dict()

    selected = {}
    print(f"\n=== [CAPTURE-JS-REAL SUMMARY] wall={time.perf_counter()-t0:.1f}s | BMS={bms['bms_69soc_safe_count']}/{N} ({bms['peak_sum12_tau_nm']}Nm) ===")
    for i, s in enumerate(specs):
        slot_key, cname, bkind, ci, dxy, obg, is_dir = s
        raw = first_rec[i]
        sr = score_terminal_episode(raw, scoring_rel)
        ss = score_terminal_episode(raw, scoring_str)
        bg = bool(raw["jump"].get("body_landing"))
        rn = bool(raw.get("robot_net_fault"))
        snet = bool(raw.get("shuttle_net_contact"))
        c_pos = raw.get("contact_point_m") or [0.0, 0.0, 0.0]
        v_out = raw.get("outgoing_velocity_mps") or [0.0, 0.0, 0.0]
        land = raw.get("first_landing_m") or [float("nan"), float("nan")]
        v_spd = float(np.linalg.norm(v_out)) if all(math.isfinite(x) for x in v_out) else 0.0
        zh = float(c_pos[2]) if len(c_pos) == 3 and math.isfinite(c_pos[2]) else 0.0
        theta_deg = float(math.degrees(math.atan2(v_out[2], max(math.hypot(v_out[0], v_out[1]), 1e-6)))) if all(math.isfinite(x) for x in v_out) else 0.0
        ct_s = float(raw.get("contact_time_s", float("nan")))
        xt_s = float(raw.get("crossing_time_s", float("nan")))
        lt_s = float(raw.get("first_landing_time_s", float("nan")))
        t_opp = (lt_s - xt_s) if (math.isfinite(lt_s) and math.isfinite(xt_s) and lt_s > xt_s) else None
        d_land = (float(land[0]) - NET_X_M) if (len(land) >= 2 and math.isfinite(land[0])) else None
        ok_str = bool(ss["complete5"] and (not bg) and (not rn) and (not snet) and (theta_deg < -5.0))
        ok_rel = bool(sr["complete5"] and (not bg) and (not rn) and (not snet) and (theta_deg < -5.0))
        c_frames = np.where(ct_all[:, i])[0]
        c_time = float(st_arr[c_frames[0]]) if len(c_frames) else (ct_s if math.isfinite(ct_s) else 1.75)

        base_idx = body_names.index("base")
        j_frames = np.where((ph_all[:, i] == 3) | (ph_all[:, i] == 6))[0]
        air_disp_xy = [0.0, 0.0]
        if len(j_frames) >= 2:
            p0_j = bp_all[j_frames[0], i, base_idx, :2]
            p1_j = bp_all[min(len(st_arr) - 1, j_frames[-1] + 8), i, base_idx, :2]
            air_disp_xy = [round(float(p1_j[0] - p0_j[0]), 3), round(float(p1_j[1] - p0_j[1]), 3)]

        score_rank = (
            (10.0 if ok_str else (5.0 if ok_rel else 0.0))
            + 0.15 * v_spd
            + 0.04 * max(0.0, -theta_deg)
            + 1.5 * (abs(air_disp_xy[0]) + abs(air_disp_xy[1]))
            + (0.5 * math.hypot(dxy[0], dxy[1]) if is_dir else 0.0)
        )
        hc_meta = init_cases[i]["highclear_meta"]
        print(f"  lane={i:2d} {slot_key:26s} {cname:4s} dxy=({dxy[0]:+.2f},{dxy[1]:+.2f}) STR={ok_str} REL={ok_rel} bg={bg} rn={rn} z={zh:.2f}m th={theta_deg:+5.1f}deg v={v_spd:.1f}m/s Topp={t_opp if t_opp else 0:.3f}s land=({land[0]:.2f},{land[1]:+.2f}) air={air_disp_xy}", flush=True)
        if (slot_key not in selected) or (score_rank > selected[slot_key]["_rank"]):
            selected[slot_key] = dict(
                _rank=score_rank, lane=i, slot_key=slot_key, case_idx=ci,
                bank_kind=bkind, dt_clear_s=float(hc_meta["dt_clear_s"]),
                flight_time_s=round(float(hc_meta["full_flight_time_s"]), 4),
                launch_position_m=hc_meta["full_launch_position_m"],
                launch_velocity_mps=hc_meta["full_launch_velocity_mps"],
                start_xy=[round(ready_x + float(dxy[0]), 4), round(ready_y + float(dxy[1]), 4)],
                anchor_xy=[round(ready_x, 4), round(ready_y, 4)],
                delta_xy=[round(float(dxy[0]), 4), round(float(dxy[1]), 4)],
                direct_oblique=bool(is_dir),
                strict_success=ok_str, relaxed_success=ok_rel,
                body_landing=bg, robot_net_fault=rn,
                contact_time_s=round(c_time, 3),
                t_int_s=round(ct_s, 4) if math.isfinite(ct_s) else round(c_time, 4),
                z_hit_m=round(zh, 3),
                theta_out_deg=round(theta_deg, 1),
                v_out_mps=round(v_spd, 2),
                d_land_m=round(d_land, 3) if d_land is not None else None,
                T_opp_s=round(t_opp, 4) if t_opp is not None else None,
                land_xy=[round(float(land[0]), 3), round(float(land[1]), 3)] if all(math.isfinite(x) for x in land[:2]) else None,
                air_disp_xy=air_disp_xy,
                ho_pos_err_m=round(float(ho_pos_err[i].item()), 4) if math.isfinite(float(ho_pos_err[i].item())) else 0.0,
            )

    manifest = {
        "shuttle_physics": {"mode": "eth_real_feathered", "mass_kg": 0.0052, "aero_length_m": AERO_LENGTH_M, "drag_k_per_m": DRAG_K},
        "actor_ckpt": str(ACTOR_CKPT),
        "bms": bms,
        "clips": {},
    }
    for slot_key, info in sorted(selected.items()):
        i = info["lane"]
        t_end = min(float(st_arr[-1]), info["contact_time_s"] + 1.35)
        n_keep = max(90, int(np.searchsorted(st_arr, t_end)) + 1)
        n_keep = min(n_keep, len(st_arr))
        sp_c = sp_all[:n_keep, i].copy()
        sv_c = sv_all[:n_keep, i].copy()
        lg_c = np.zeros(n_keep, dtype=bool)
        land_fi = None
        for k in range(1, n_keep):
            if ct_all[k, i] and sp_c[k, 2] < 0.08 and sp_c[k, 0] > 1.6:
                land_fi = k; break
            if k > 20 and float(np.linalg.norm(sp_c[k] - sp_c[k - 1])) > 1.5:
                land_fi = k - 1; break
        if land_fi is not None:
            for k in range(land_fi, n_keep):
                sp_c[k] = sp_c[land_fi]
                sv_c[k] = sv_c[max(0, land_fi - 1)]
                if info["relaxed_success"]:
                    lg_c[k] = True
        npz_path = OUT_DIR / f"{slot_key}.npz"
        np.savez_compressed(
            npz_path,
            body_pos_local=bp_all[:n_keep, i],
            body_quat_w=bq_all[:n_keep, i],
            shuttle_pos_local=sp_c,
            shuttle_vel_w=sv_c,
            sim_times=st_arr[:n_keep],
            body_names=np.asarray(body_names),
            phase_code=ph_all[:n_keep, i],
            contact_mask=ct_all[:n_keep, i],
            legal_mask=lg_c,
        )
        info_out = {k: v for k, v in info.items() if k != "_rank"}
        info_out["npz"] = str(npz_path)
        info_out["n_frames"] = int(n_keep)
        manifest["clips"][slot_key] = info_out

    (OUT_DIR / "manifest_jump_smash.json").write_text(json.dumps(manifest, indent=2) + "\n")
    ok_all = sum(1 for c in manifest["clips"].values() if c["strict_success"])
    print(f"\n[STAGE1A DONE] Saved {len(manifest['clips'])} clips ({ok_all}/8 STRICT OK) to {OUT_DIR}/manifest_jump_smash.json", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
