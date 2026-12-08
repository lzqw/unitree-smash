#!/usr/bin/env python3
"""Exp. 1B: Exogenous Fixed-Launch-Time `Distance x Available Time` (d x T_avail) Heatmap Evaluator (16 kHz).

Directly resolves Reviewer Gap 1:
  - Ball launch time `t_launch = max(0.0, T_avail - flight_time_s)` is FIXED EXOGENOUSLY in advance
    and NEVER waits for the robot to become ready!
  - Same canonical FIXED128 serves (16 stratified: 8 PA + 8 PB) and same direction across every
    `(d, T_avail)` cell; late/unreachable trials remain in the denominator!
  - Compares:
      * `M5_bridge_exogenous`     : Old loco_v3 + 2.00 s RunInBridge v4 + Step 28 under fixed exogenous launch
      * `M6_simultaneous_step29`  : New loco_v3 -> Zero-Wait Step 29 Simultaneous Lunge+Jump (NO 2.00 s bridge!)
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
from typing import Any

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

EXP1_DIR = Path(__file__).resolve().parent
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
for _p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

D_GRID = [0.00, 0.15, 0.30, 0.60, 0.90, 1.20]
T_AVAIL_GRID = [0.75, 1.10, 1.50, 2.00, 2.85, 4.80]
LOCO_V3 = HERE / "final_2147kg_calibrated_champion/loco_ppo_v3_sim2real.pt"
BRIDGE_V4 = HERE / "final_2147kg_calibrated_champion/run_in_bridge_v4_2147kg.pt"
STEP28_CKPT = HERE / "final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt"


def pick_stratified16(f128_cases: list[dict]) -> list[tuple[int, dict]]:
    """Pick 16 deterministic stratified FIXED128 cases (8 Panel A + 8 Panel B across z_hit quantiles)."""
    pa = [(i, c) for i, c in enumerate(f128_cases) if c["panel"] == "A"]
    pb = [(i, c) for i, c in enumerate(f128_cases) if c["panel"] == "B"]
    pa.sort(key=lambda x: float(x[1]["prediction_only"]["intercept_position_m"][2]))
    pb.sort(key=lambda x: float(x[1]["prediction_only"]["intercept_position_m"][2]))
    idx8 = [3, 11, 19, 27, 35, 43, 51, 59]
    return [pa[k] for k in idx8] + [pb[k] for k in idx8]


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True, choices=["M5_bridge_exogenous", "M6_simultaneous_step29"])
    ap.add_argument("--bridge-ckpt", type=Path, default=None, help="FastCrouchBridge checkpoint (required for M6; optional anchor sync for M5)")
    ap.add_argument("--base-ckpt", type=Path, default=STEP28_CKPT, help="Jump-smash actor checkpoint (Step 28 for M5, Step 29D champion for M6)")
    ap.add_argument("--direction", default="fwd", choices=["fwd", "left"])
    ap.add_argument("--physics-dt", type=float, default=6.25e-5)
    ap.add_argument("--max-ticks-override", type=int, default=0, help="If >0, cap ticks per batch (for quick multi-batch smoke test)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=882072)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    if args.method == "M6_simultaneous_step29":
        assert args.bridge_ckpt is not None and args.bridge_ckpt.is_file(), "--bridge-ckpt required for M6"
        assert args.base_ckpt is not None and args.base_ckpt.is_file(), "--base-ckpt required for M6"

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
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
    from move_and_jumpspike_env import TwoStageMoveAndJumpSpikeController, make_clock_aligned_jump_obs, PHASE_MOVE, PHASE_JUMP_SPIKE
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_robot_usd_override,
        compute_causal_height_adaptive_push, configure_env_actuators,
        resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    trained = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    if args.bridge_ckpt is not None and args.bridge_ckpt.is_file():
        b_meta = torch.load(args.bridge_ckpt, map_location="cpu", weights_only=False)
        ready_x, ready_y = float(b_meta["anchor_xy_m"][0]), float(b_meta["anchor_xy_m"][1])
    else:
        ready_x, ready_y = 0.63509, 0.00818

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    f128_cases, _ = fixed128_cases(contract["protocol_sha256"], args.seed)
    s16 = pick_stratified16(f128_cases)

    # Build 36 cells x 16 serves = 576 trials, evaluated in 2 clean batches of 288 lanes.
    # BOTH methods share the EXACT SAME physical start position relative to the actual takeoff
    # point `p_takeoff* = (ready_x, ready_y)` right beneath the shuttle intercept `(1.10, 0.00, 1.82)`:
    #   fwd : start = (ready_x - d, ready_y)   |   left : start = (ready_x, ready_y - d)
    all_trials: list[dict[str, Any]] = []
    for di, d_m in enumerate(D_GRID):
        for ti, t_av in enumerate(T_AVAIL_GRID):
            for ci, c in s16:
                ft = float(c["prediction_only"]["flight_time_s"])
                t_launch = max(0.0, float(t_av) - ft)
                if args.direction == "fwd":
                    sx, sy = ready_x - d_m, ready_y
                else:
                    sx, sy = ready_x, ready_y - d_m
                ix, iy = float(c["prediction_only"]["intercept_position_m"][0]), float(c["prediction_only"]["intercept_position_m"][1])
                d_strike = math.hypot(sx - ix, sy - iy)
                all_trials.append({
                    "cell_di": di, "cell_ti": ti, "d_m": d_m, "T_avail_s": t_av,
                    "case_idx": ci, "case_id": c["case_id"], "panel": c["panel"],
                    "flight_time_s": round(ft, 4), "t_launch_s": round(t_launch, 4),
                    "start_xy_m": [round(sx, 5), round(sy, 5)],
                    "takeoff_anchor_xy_m": [round(ready_x, 5), round(ready_y, 5)],
                    "dist_to_strike_0_m": round(d_strike, 4),
                })

    # Sort by T_avail_s so Batch 0 (T_avail <= 1.50 s, 288 trials) finishes in <= 4.20 s
    # and Batch 1 (T_avail in {2.00, 2.85, 4.80} s, 288 trials) finishes in <= 7.60 s (~2x speedup, identical physics!)
    all_trials.sort(key=lambda t: (t["cell_ti"], t["cell_di"], t["case_idx"]))

    batch_size = 288
    assert len(all_trials) == 2 * batch_size

    cfg = make_task_cfg(batch_size, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 7.60
    cfg.seed = args.seed
    cfg.sim.device = "cuda:0"
    if abs(cfg.sim.dt - 6.25e-5) < 1e-9:
        validate_sweep_contract(cfg, run_contract, None)
    apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    class ExogenousClockEnv(SuperMimicEnvV1, FrozenPanelEnv):
        """Launches shuttle at fixed per-lane exogenous wall-clock `self.exo_launch_s` (NEVER waits!)."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.exo_launch_s = torch.zeros(self.num_envs, device=self.device)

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
                clock = self.episode_length_buf.float() * self.step_dt
                ids = torch.where((~self.launch_done) & (clock >= self.exo_launch_s - 1e-6))[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    env = ExogenousClockEnv(
        cfg, cases=[f128_cases[t["case_idx"]] for t in all_trials[:batch_size]],
        reset_noise=zero_panel_reset_noise(batch_size, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(batch_size, act_state["leg_ids"], device, dt_s=0.01)
    rc = env._sm_residual_controller.reference_controller
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    full_25 = torch.full((batch_size,), 25.0, device=device)
    full_05 = torch.full((batch_size,), 0.50, device=device)
    full_235 = torch.full((batch_size,), 23.5, device=device)

    def load_act(key: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(trained[key], strict=True)
        a.configure_approach_gate(pe["arm_preparation_seconds"]); a.eval()
        return a

    exec_actor = CausalHighZGatedDualActor(
        load_act("actor"), load_act("actor_highz_specialist"), env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
        actor_ext_hz=load_act("actor_ext_highz_specialist"), dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
        actor_lf=load_act("actor_lf_specialist"), dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )

    fast_bridge = None
    T_H = 0
    if args.method == "M6_simultaneous_step29":
        fast_bridge = FastCrouchBridgeRunner(args.bridge_ckpt, batch_size, device)
        T_H = fast_bridge.t_handoff_idx

    loco_cfg = BasicLocomotionConfig(
        kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
        kp_y=2.40, kd_y=0.25, vy_max=0.46, kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
        deadband_pos_m=0.015, deadband_yaw_rad=0.020, ramp_delay_s=0.04, ramp_duration_s=0.18,
        walk_actor_gain=1.0, thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0,
        calf_offset_rad=0.0, roll_hip_gain=0.0, arm_prepose_mode="neutral",
        tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.12, settle_ticks=12,
        settle_leg_blend_alpha=0.0, move_timeout_s=10.0,
        use_crouch_run_in=False, run_in_stage_tol_pos_m=0.038,
        run_in_stage_tol_yaw_rad=0.060, run_in_stage_tol_vel_mps=0.12, run_in_stage_ticks=6,
    )
    loco = BasicLocomotionPolicy(
        batch_size, device, cfg=loco_cfg,
        locomotion_checkpoint=LOCO_V3,
        run_in_bridge_checkpoint=(BRIDGE_V4 if args.method == "M5_bridge_exogenous" else None),
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
        execution_root=exec_root,
    )
    shadow_ctrl = None
    if args.method == "M5_bridge_exogenous":
        shadow_ctrl = TwoStageMoveAndJumpSpikeController(
            locomotion_policy=loco, frozen_actor=exec_actor, frozen_guard=None,
            recovery_gate_mode=rec_mode, shadow_warmup_walk=True,
        )

    t0 = time.perf_counter()
    results_ep: list[dict[str, Any]] = []

    with torch.inference_mode():
        for bi in range(2):
            batch = all_trials[bi * batch_size : (bi + 1) * batch_size]
            max_t_av = max(float(t["T_avail_s"]) for t in batch)
            batch_max_ticks = int(args.max_ticks_override) if args.max_ticks_override > 0 else int(round((max_t_av + 2.80) * 100.0))
            env.cases = [f128_cases[t["case_idx"]] for t in batch]
            noise = zero_panel_reset_noise(batch_size, args.seed + bi)
            tgt_xy = torch.zeros((batch_size, 2), device=device)
            exo_t = torch.zeros(batch_size, device=device)
            for i, t in enumerate(batch):
                noise["root_xy_m"][i, 0] = t["start_xy_m"][0]
                noise["root_xy_m"][i, 1] = t["start_xy_m"][1]
                tgt_xy[i, 0] = 0.595 if args.method == "M5_bridge_exogenous" else t["takeoff_anchor_xy_m"][0]
                tgt_xy[i, 1] = 0.013 if args.method == "M5_bridge_exogenous" else t["takeoff_anchor_xy_m"][1]
                exo_t[i] = float(t["t_launch_s"])
            env.reset_noise = noise
            env.exo_launch_s.copy_(exo_t)
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            bms_guard.reset()
            loco.reset()
            if shadow_ctrl is not None:
                shadow_ctrl.reset()
            if fast_bridge is not None:
                fast_bridge.reset()
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs, _ = wrapper.reset()
            p_obs = obs["policy"]
            rc = env._sm_residual_controller.reference_controller

            ep0_active = torch.ones(batch_size, dtype=torch.bool, device=device)
            in_jump = torch.zeros(batch_size, dtype=torch.bool, device=device)
            jump_start_s = torch.zeros(batch_size, device=device)
            dist_at_launch = torch.full((batch_size,), float("nan"), device=device)
            bridge_idx_at_launch = torch.full((batch_size,), -1, dtype=torch.long, device=device)
            had_bg_before_launch = torch.zeros(batch_size, dtype=torch.bool, device=device)
            bridge_ready_at_launch = torch.zeros(batch_size, dtype=torch.bool, device=device)
            tgt_yaw = torch.zeros(batch_size, device=device)
            cursor = len(env.rally_records)
            first_rec: dict[int, dict] = {}

            for tick in range(batch_max_ticks):
                t_now = env.episode_length_buf.float() * env.step_dt
                root_loc = env.robot.data.root_link_pos_w - env.scene.env_origins

                # Exogenous trigger: the INSTANT `t_now >= exo_launch_s`, ball is live & jump phase MUST start!
                enter_now = ep0_active & (~in_jump) & (t_now >= exo_t - 1e-6)
                if bool(enter_now.any()):
                    eids = torch.where(enter_now)[0]
                    in_jump[eids] = True
                    jump_start_s[eids] = t_now[eids]
                    dist_at_launch[eids] = (root_loc[eids, :2] - torch.tensor([ready_x, ready_y], device=device)).norm(dim=-1)
                    if args.method == "M5_bridge_exogenous":
                        bridge_idx_at_launch[eids] = torch.where(loco.subphase[eids] == 1, loco.bridge_idx[eids], torch.full_like(eids, -1))
                    had_bg_before_launch[eids] = env.body_ground_seen[eids]
                    if fast_bridge is not None:
                        fast_bridge.reset(eids)
                    # Mirror MoveAndJumpSpikeEnv.trigger_handoff exactly: clear pre-launch trot micro-flight latches
                    # while strictly preserving honest pre-launch body_ground_seen!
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
                    if shadow_ctrl is not None:
                        env._sm_residual_controller.reference_controller.teacher.walk.last_raw[eids] = shadow_ctrl._shadow_walk_raw[eids]

                # Fair optimal bridge scheduling for M5:
                # If robot reaches staging point early (more than 2.00 s before exogenous launch),
                # hold cleanly upright at the staging point until `t_now == exo_t - 2.06`, then
                # launch the 2.00 s RunInBridge so it completes right at `t_now == exo_t`!
                in_move = ep0_active & (~in_jump)
                act = torch.zeros((batch_size, 18), device=device, dtype=p_obs.dtype)
                if bool(in_move.any()):
                    if shadow_ctrl is not None:
                        shadow_ctrl._update_shadow_walk_observer(env, p_obs, in_move)
                    if args.method == "M5_bridge_exogenous" and loco.run_in_bridge is not None:
                        wait_for_bridge = in_move & (loco.subphase == 0) & (t_now < (exo_t - 2.06))
                        loco.stage_counter = torch.where(wait_for_bridge, torch.zeros_like(loco.stage_counter), loco.stage_counter)
                    prev_arm_cmd = torch.where(
                        loco.arm_cmd_init[:, None], loco.last_arm_cmd,
                        default_q[12:][None, :].expand(batch_size, -1),
                    ).clone()
                    m_act, m_info = loco.act(
                        public_obs=p_obs, root_xy=root_loc[:, :2],
                        root_yaw=yaw_from_quat_wxyz(env.robot.data.root_link_quat_w),
                        target_xy=tgt_xy, target_yaw=tgt_yaw,
                        default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
                    )
                    if args.method == "M5_bridge_exogenous" and loco.run_in_bridge is not None:
                        in_br = in_move & (loco.subphase == 1)
                        if bool(in_br.any()):
                            b_idx_used = (loco.bridge_idx - 1).clamp(0, 200)
                            idx_cmd = ((b_idx_used // 2) * 2 + 2).clamp(max=200)
                            des_arm = loco.bridge_ref_arm_q[idx_cmd]
                            mstep = loco.cfg.arm_rate_limit_rad_s * loco.dt_s
                            b_arm = (prev_arm_cmd + (des_arm - prev_arm_cmd).clamp(-mstep, mstep)).clamp(limits[12:, 0], limits[12:, 1])
                            loco.last_arm_cmd = torch.where(in_br[:, None], b_arm.detach(), loco.last_arm_cmd)
                            b_n = (2.0 * (b_arm - limits[12:, 0]) / (limits[12:, 1] - limits[12:, 0]) - 1.0).clamp(-1.0, 1.0)
                            m_act = m_act.clone()
                            m_act[:, 12:] = torch.where(in_br[:, None], b_n, m_act[:, 12:])
                        bridge_ready_at_launch |= (in_move & m_info["settled_ready"])
                    act = torch.where(in_move[:, None], m_act, act)

                if bool(in_jump.any()):
                    t_since = (t_now - jump_start_s).clamp_min(0.0)
                    jc = t_since + 2.00
                    pm = torch.where(in_jump, torch.full((batch_size,), PHASE_JUMP_SPIKE, dtype=torch.long, device=device), torch.full((batch_size,), PHASE_MOVE, dtype=torch.long, device=device))
                    jobs = make_clock_aligned_jump_obs(p_obs, jc, pm, goal_time_s=env.goal_time_s)
                    pre_j = in_jump & (~env.launch_done) & (~env.observed_airborne)
                    if bool(pre_j.any()):
                        jobs[pre_j, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device, dtype=jobs.dtype)
                    rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
                    rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
                    lrt = env.rally.release_time - jump_start_s + 2.00

                    if args.method == "M6_simultaneous_step29":
                        done_br = fast_bridge.update_tempo_from_rc(rc, in_jump & ep0_active)
                        in_fast_br = in_jump & ep0_active & (~done_br)
                        in_s29 = in_jump & ep0_active & done_br
                        res_s29 = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                            rc, jc, active_mask=in_s29,
                            dz_thr_m=float(meta_c.get("dz_thr", 0.024)), dz_span_m=float(meta_c.get("dz_span", 0.085)),
                            base_calf_nm=23.5, max_calf_nm=float(meta_c.get("calf_nm", 40.5)),
                            base_kp=25.0, max_kp=float(meta_c.get("push_kp", 31.8)),
                            base_kd=0.50, min_kd=float(meta_c.get("push_kd", 0.44)),
                            push_lo=float(meta_c.get("push_local_lo", 1.04)), push_hi=float(meta_c.get("push_local_hi", 1.21)),
                        )
                        kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, meta_c, active_mask=in_s29, rc=rc)
                        res_s29, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res_s29, kp_l, kd_l, cf_l, meta_c, active_mask=in_s29)
                        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                        j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res_s29, default_q, limits).detach()
                        if bool(in_fast_br.any()):
                            br_act = fast_bridge.step_action(env, default_q, limits, active_mask=in_fast_br, clamp_pos_err_m=0.18)
                            env._sm_residual_controller.mixer.reset(torch.where(in_fast_br)[0])
                            j_act = torch.where(in_fast_br[:, None], br_act, j_act)
                    else:
                        res_s28 = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                            rc, jc, active_mask=in_jump & ep0_active,
                            dz_thr_m=float(meta_c.get("dz_thr", 0.024)), dz_span_m=float(meta_c.get("dz_span", 0.085)),
                            base_calf_nm=23.5, max_calf_nm=float(meta_c.get("calf_nm", 40.5)),
                            base_kp=25.0, max_kp=float(meta_c.get("push_kp", 31.8)),
                            base_kd=0.50, min_kd=float(meta_c.get("push_kd", 0.44)),
                            push_lo=float(meta_c.get("push_local_lo", 1.04)), push_hi=float(meta_c.get("push_local_hi", 1.21)),
                        )
                        kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, meta_c, active_mask=in_jump & ep0_active, rc=rc)
                        res_s28, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res_s28, kp_l, kd_l, cf_l, meta_c, active_mask=in_jump & ep0_active)
                        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                        j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res_s28, default_q, limits).detach()
                    act = torch.where(in_jump[:, None], j_act, act)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"]
                bms_guard.update(env.robot.data.applied_torque, active_mask=in_jump & ep0_active)

                for rec in env.rally_records[cursor:]:
                    ln = int(rec["env_id"])
                    if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec; ep0_active[ln] = False
                cursor = len(env.rally_records)
                if len(first_rec) == batch_size:
                    break

            # Flush any remaining active episodes at timeout
            rem = [i for i in range(batch_size) if i not in first_rec]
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

            for i, tr in enumerate(batch):
                raw = first_rec[i]
                t_l = float(tr["t_launch_s"])
                sc_rel = dict(protocol, _root=str(exec_root), preparation_seconds=max(0.0, t_l - 0.02), relaxed_scoring=run_contract["relaxed_scoring"])
                sc_str = dict(protocol, _root=str(exec_root), preparation_seconds=max(0.0, t_l - 0.02), relaxed_scoring=None)
                sr = score_terminal_episode(raw, sc_rel)
                ss = score_terminal_episode(raw, sc_str)
                pk = float(bms_guard.peak_sum12_nm[i].item())
                gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
                results_ep.append({
                    **tr,
                    "AHR": bool(sr["qualified_airborne_string_contact"]),
                    "CSSR_rel": bool(sr["complete5"] and bok),
                    "CSSR_str": bool(ss["complete5"] and bok),
                    "bms_safe": bok,
                    "body_landing": bool(raw["jump"].get("body_landing", False)),
                    "robot_net_fault": bool(raw.get("robot_net_fault", False)),
                    "dist_at_launch_m": round(float(dist_at_launch[i].item()), 4) if math.isfinite(float(dist_at_launch[i].item())) else None,
                    "bridge_idx_at_launch": int(bridge_idx_at_launch[i].item()),
                    "had_bg_before_launch": bool(had_bg_before_launch[i].item()),
                })
            print(f"  [{args.method} batch {bi+1}/2 (max_ticks={batch_max_ticks}) done in {time.perf_counter()-t0:.1f}s]", flush=True)

    # Aggregate 6x6 heatmap matrices
    mat_rel = np.zeros((len(D_GRID), len(T_AVAIL_GRID)))
    mat_str = np.zeros((len(D_GRID), len(T_AVAIL_GRID)))
    mat_ahr = np.zeros((len(D_GRID), len(T_AVAIL_GRID)))
    mat_dist = np.zeros((len(D_GRID), len(T_AVAIL_GRID)))
    for di in range(len(D_GRID)):
        for ti in range(len(T_AVAIL_GRID)):
            sub = [r for r in results_ep if r["cell_di"] == di and r["cell_ti"] == ti]
            mat_rel[di, ti] = round(100.0 * sum(r["CSSR_rel"] for r in sub) / len(sub), 2)
            mat_str[di, ti] = round(100.0 * sum(r["CSSR_str"] for r in sub) / len(sub), 2)
            mat_ahr[di, ti] = round(100.0 * sum(r["AHR"] for r in sub) / len(sub), 2)
            ds = [r["dist_at_launch_m"] for r in sub if r["dist_at_launch_m"] is not None]
            mat_dist[di, ti] = round(float(np.mean(ds)), 3) if ds else 9.99

    out_summary = {
        "schema": "exp1b-exogenous-heatmap-v1",
        "method": args.method,
        "direction": args.direction,
        "physics_dt_s": cfg.sim.dt,
        "wall_s": round(time.perf_counter() - t0, 1),
        "n_per_cell": 16,
        "d_grid_m": D_GRID,
        "T_avail_grid_s": T_AVAIL_GRID,
        "CSSR_rel_pct": mat_rel.tolist(),
        "CSSR_str_pct": mat_str.tolist(),
        "AHR_pct": mat_ahr.tolist(),
        "mean_dist_at_launch_m": mat_dist.tolist(),
    }
    (args.output / "heatmap_summary.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    (args.output / "heatmap_episodes.json").write_text(json.dumps({"episodes": results_ep}, indent=2) + "\n")

    print(f"\n=== [{args.method} ({args.direction}) EXOGENOUS HEATMAP CSSR_rel %] ===")
    hdr = "d \\ T_av | " + " | ".join(f"{t:5.2f}s" for t in T_AVAIL_GRID)
    print(hdr)
    print("-" * len(hdr))
    for di, d_m in enumerate(D_GRID):
        row = " | ".join(f"{mat_rel[di, ti]:5.1f}%" for ti in range(len(T_AVAIL_GRID)))
        print(f" {d_m:5.2f} m | {row}")
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
