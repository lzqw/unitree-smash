#!/usr/bin/env python3
"""Fast 4-Way Vectorized 512-Lane Exact 16 kHz Calibration Sweep for Real Feathered Shuttlecock Jump-Smash.

Tests 4 (rc_event_residual_s, contact_normal_pitch_rad, bridge_off_x, t_handoff) configurations
SIMULTANEOUSLY on all 128 val128 serves (lanes 0..127, 128..255, 256..383, 384..511) in ONE single
16 kHz PhysX pass (~10 min total -> 4x throughput!). Zero leakage onto held-out FIXED128!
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

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
for _p in (str(REAL_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from real_shuttle_trajectories import (
        REAL_SHUTTLE_AERO_LENGTH_M,
        causal_predict_intercept_batch_real,
        convert_cases_to_real_highclear_batch,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--actor-ckpt", type=Path, default=HERE / "final_2147kg_calibrated_champion/step31v_downaim_4regime_champion.pt")
    ap.add_argument("--bridge-ckpt", type=Path, default=HERE / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt")
    ap.add_argument("--loco-ckpt", type=Path, default=HERE / "final_2147kg_calibrated_champion/loco_v4_sprint_champion.pt")
    ap.add_argument("--val-spec", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json"))
    ap.add_argument("--aero-length-m", type=float, default=REAL_SHUTTLE_AERO_LENGTH_M)
    ap.add_argument("--dt-clear", type=float, default=1.05)
    ap.add_argument(
        "--combos-json", type=str, required=True,
        help='JSON list of 4 dicts: [{"name":..., "rc_res":..., "pitch":..., "off_x":..., "t_ho":...}, ...]',
    )
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    combos = json.loads(args.combos_json)
    assert len(combos) == 4, "Need exactly 4 combos for 512-lane (4 x 128) vectorized sweep"
    drag_k = 1.0 / float(args.aero_length_m)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    import torch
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
        apply_causal_posthit_landing_settle_kd, apply_robot_usd_override,
        compute_causal_height_adaptive_push, configure_env_actuators,
        resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner

    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(args.actor_ckpt, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    b_meta = torch.load(args.bridge_ckpt, map_location="cpu", weights_only=False)
    base_ax, base_ay = float(b_meta["anchor_xy_m"][0]), float(b_meta["anchor_xy_m"][1])
    print(f"[Bridge meta] t_min={b_meta.get('t_min')} t_ref={b_meta.get('t_ref')} t_max={b_meta.get('t_max')} anchor=({base_ax:.4f},{base_ay:.4f})", flush=True)

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    val256_all = json.loads(args.val_spec.read_text())["cases"]
    f128 = [c for c in val256_all if c["panel"] == "A"][:64] + [c for c in val256_all if c["panel"] == "B"][:64]
    hc128 = convert_cases_to_real_highclear_batch(f128, dt_clear_s=float(args.dt_clear), drag_k=drag_k)

    lanes = 512
    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 5.40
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
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone()
            self._contact_bonus.zero_()
            if self._v4_ready and self.cases is not None:
                ids = torch.where(~self.launch_done)[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    env = TrueSimLaunchEnv(
        cfg, cases=hc128 * 4, reset_noise=zero_panel_reset_noise(lanes, 882072),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    rc = env._sm_residual_controller.reference_controller
    rc.physics["quadratic_drag_k_per_m"] = float(drag_k)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_235 = torch.full((lanes,), 23.5, device=device)
    full_loco_cf = torch.full((lanes,), 35.0, device=device)
    full_br_cf = torch.full((lanes,), 32.0, device=device)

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
    fast_bridge = FastCrouchBridgeRunner(args.bridge_ckpt, lanes, device)
    loco_cfg = BasicLocomotionConfig(
        kp_x=3.20, kd_x=0.22, vx_max_fwd=1.45, vx_max_bwd=1.05,
        kp_y=3.20, kd_y=0.22, vy_max=0.90, ki_xy=1.80, i_max_mps=0.16, i_radius_m=0.18,
        kp_yaw=2.80, kd_yaw=0.22, wz_max=0.95, deadband_pos_m=0.005, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        arm_prepose_mode="neutral", settle_ticks=999999, settle_leg_blend_alpha=0.0,
    )
    loco = BasicLocomotionPolicy(
        lanes, device, cfg=loco_cfg, locomotion_checkpoint=args.loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )

    noise = zero_panel_reset_noise(lanes, 882072)
    bridge_off_t = torch.zeros((lanes, 2), device=device)
    anchor_t = torch.zeros((lanes, 2), device=device)
    tgt_xy = torch.zeros((lanes, 2), device=device)
    tgt_yaw = torch.zeros(lanes, device=device)
    pitch_t = torch.zeros(lanes, device=device)
    rc_res_t = torch.zeros(lanes, device=device)
    t_ho_t = torch.zeros(lanes, device=device)

    for ci_idx, cb in enumerate(combos):
        s0, s1 = ci_idx * 128, (ci_idx + 1) * 128
        ox = float(cb["off_x"])
        oy = float(cb.get("off_y", 0.0))
        rx, ry = base_ax + ox, base_ay + oy
        noise["root_xy_m"][s0:s1, 0] = rx
        noise["root_xy_m"][s0:s1, 1] = ry
        bridge_off_t[s0:s1, 0] = ox
        bridge_off_t[s0:s1, 1] = oy
        anchor_t[s0:s1, 0] = rx
        anchor_t[s0:s1, 1] = ry
        tgt_xy[s0:s1, 0] = rx - 0.003
        tgt_xy[s0:s1, 1] = ry
        pitch_t[s0:s1] = float(cb["pitch"])
        rc_res_t[s0:s1] = float(cb["rc_res"])
        t_ho_t[s0:s1] = float(cb["t_ho"])

    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    t0 = time.perf_counter()
    with torch.inference_mode():
        env.reset_noise = noise
        update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
        bms_guard.reset(); loco.reset(); fast_bridge.reset()
        env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
        obs, _ = wrapper.reset(); p_obs = obs["policy"]
        rc.physics["quadratic_drag_k_per_m"] = float(drag_k)

        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        in_jump = torch.zeros(lanes, dtype=torch.bool, device=device)
        early_quiet = torch.zeros(lanes, dtype=torch.bool, device=device)
        jump_start_s = torch.zeros(lanes, device=device)
        t_hit_pred = torch.full((lanes,), float("nan"), device=device)
        pred_locked = torch.zeros(lanes, dtype=torch.bool, device=device)
        cursor = len(env.rally_records)
        first_rec: dict[int, dict] = {}

        for tick in range(440):
            t_now = env.episode_length_buf.float() * env.step_dt
            rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
            rvel = env.robot.data.root_com_lin_vel_w[:, :2]
            spd_xy = rvel.norm(dim=-1)
            yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)

            need_pred = ep0_active & (~pred_locked) & env.launch_done & (t_now >= 0.04 - 1e-6)
            if bool(need_pred.any()):
                pids = torch.where(need_pred)[0]
                bp_w = (env.shuttle.data.root_pos_w[pids] - env.scene.env_origins[pids]).cpu().numpy()
                bv_w = env.shuttle.data.root_lin_vel_w[pids].cpu().numpy()
                val, trem_np, _ = causal_predict_intercept_batch_real(bp_w, bv_w, intercept_x=1.10, drag_k=drag_k)
                tn = t_now[pids].cpu().numpy()
                for ki, li in enumerate(pids.cpu().tolist()):
                    if val[ki] and math.isfinite(trem_np[ki]):
                        t_hit_pred[li] = float(tn[ki] + trem_np[ki])
                        pred_locked[li] = True

            tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
            enter_now = ep0_active & (~in_jump) & pred_locked & (tau_rem <= t_ho_t + 1e-6)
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
                rc.parameters[eids, 37] = (rc.base[37] + pitch_t[eids]).clamp(-0.35, 0.35)
                rc.parameters[eids, 25] = rc.base[25] + rc_res_t[eids]

            in_move = ep0_active & (~in_jump)
            act = torch.zeros((lanes, 18), device=device, dtype=p_obs.dtype)
            kp_all = full_25.clone(); kd_all = full_05.clone(); cf_all = torch.where(in_move, full_loco_cf, full_235)
            if bool(in_move.any()):
                tgt_err = (rloc[:, :2] - tgt_xy).norm(dim=-1)
                early_quiet |= in_move & pred_locked & (tgt_err <= 0.005) & (spd_xy <= 0.06) & (yaw_now.abs() <= 0.06)
                early_quiet &= (tgt_err <= 0.014)
                if bool(early_quiet.any()):
                    loco.int_err_xy[early_quiet] = 0.0
                hold_cur = (~pred_locked) | early_quiet
                eff_tgt = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)
                m_act, _ = loco.act(
                    public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                    target_xy=eff_tgt, target_yaw=tgt_yaw, default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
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
                    if kp_l.ndim == 2 and kp_all.ndim == 1: kp_all = kp_all[:, None].expand(lanes, 12).clone()
                    if kd_l.ndim == 2 and kd_all.ndim == 1: kd_all = kd_all[:, None].expand(lanes, 12).clone()
                    if cf_l.ndim == 2 and cf_all.ndim == 1: cf_all = cf_all[:, None].expand(lanes, 4).clone()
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
            if len(first_rec) == lanes:
                break

        rem = [i for i in range(lanes) if i not in first_rec]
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

    wall = time.perf_counter() - t0
    out_summ = []
    print(f"\n=== 4-WAY REAL-SHUTTLE JUMP-SMASH SWEEP DONE (wall={wall:.1f}s) ===", flush=True)
    for ci_idx, cb in enumerate(combos):
        s0, s1 = ci_idx * 128, (ci_idx + 1) * 128
        ahr = cssr = cssr_s = lrs = dsr = fhit = sn = bg = rn = long_o = short_o = 0
        zs, ths, vs, lxs, dts = [], [], [], [], []
        for i in range(s0, s1):
            raw = first_rec[i]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            pk = float(bms_guard.peak_sum12_nm[i].item())
            gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
            bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
            h = bool(ss["qualified_airborne_string_contact"])
            ahr += int(h)
            fhit += int((not h) and bool(raw.get("frame_hit", False)))
            cssr += int(bool(sr["complete5"] and bok))
            cssr_s += int(bool(ss["complete5"] and bok))
            bg += int(bool(raw["jump"].get("body_landing", False)))
            rn += int(bool(raw.get("robot_net_fault", False)))
            sn += int(h and bool(raw.get("shuttle_net_contact", False)))
            land = raw.get("first_landing_m") or [float("nan"), float("nan")]
            vo = raw.get("outgoing_velocity_mps") or [float("nan")] * 3
            cp = raw.get("contact_point_m") or [float("nan")] * 3
            ct = float(raw.get("contact_time_s", float("nan")))
            if h and all(math.isfinite(float(x)) for x in cp):
                zs.append(float(cp[2]))
                if math.isfinite(ct):
                    dts.append((ct - float(hc128[i - s0]["prediction_only"]["flight_time_s"])) * 1000.0)
            if h and all(math.isfinite(float(x)) for x in vo):
                vs.append(math.sqrt(sum(float(x) ** 2 for x in vo)))
                ths.append(math.degrees(math.atan2(float(vo[2]), math.hypot(float(vo[0]), float(vo[1])))))
            if h and (not raw.get("shuttle_net_contact", False)) and math.isfinite(float(land[0])):
                lx = float(land[0]); lxs.append(lx)
                if lx > 4.0: long_o += 1
                if lx < 2.0: short_o += 1
            in_sc = math.isfinite(float(land[0])) and (1.5 <= float(land[0]) <= 8.2) and (abs(float(land[1])) <= 2.59)
            ok_lrs = h and raw.get("crossed_net", False) and (not raw.get("shuttle_net_contact", False)) and (not raw.get("robot_net_fault", False)) and (not raw["jump"].get("body_landing", False)) and in_sc
            lrs += int(ok_lrs)
            if ok_lrs and all(math.isfinite(float(x)) for x in vo) and float(vo[2]) < 0.0:
                dsr += 1
        row = dict(
            **cb, AHR_pct=round(100*ahr/128, 2), CSSR_rel_pct=round(100*cssr/128, 2), CSSR_str_pct=round(100*cssr_s/128, 2),
            LRS_pct=round(100*lrs/128, 2), DSR_pct=round(100*dsr/128, 2),
            frame_hits=fhit, sn=sn, long=long_o, short=short_o, bg=bg, rn=rn,
            z_mean=round(float(np.mean(zs)), 4) if zs else None,
            dt_ms=round(float(np.mean(dts)), 1) if dts else None,
            th_deg=round(float(np.mean(ths)), 2) if ths else None,
            v_out=round(float(np.mean(vs)), 2) if vs else None,
            x_land=round(float(np.mean(lxs)), 3) if lxs else None,
        )
        out_summ.append(row)
        print(
            f"  [{cb['name']:22s}] AHR={row['AHR_pct']:5.2f}% CSSR={row['CSSR_rel_pct']:5.2f}% (str={row['CSSR_str_pct']:5.2f}%) "
            f"LRS={row['LRS_pct']:5.2f}% DSR={row['DSR_pct']:5.2f}% | fhit={fhit:2d} sn={sn:2d} long={long_o:2d} sh={short_o:2d} bg={bg} rn={rn} | "
            f"dt={row['dt_ms']}ms z={row['z_mean']}m th={row['th_deg']}deg v={row['v_out']} xland={row['x_land']}m",
            flush=True,
        )
    (args.output / "sweep_summary.json").write_text(json.dumps({"wall_s": round(wall, 1), "results": out_summ}, indent=2) + "\n")
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
