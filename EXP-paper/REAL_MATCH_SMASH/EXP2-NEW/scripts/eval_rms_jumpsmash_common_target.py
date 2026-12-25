#!/usr/bin/env python3
"""RealMatchSmash128 EXP2-NEW: Unified 16 kHz Jump-Smash Evaluator (Step 32D + Online Joint Plan + Real HW Caps).

Evaluates Ours — Jump-Smash (`step32d_real_match_best.pt` + `Running-Jump Bridge v5` + `loco_v4_sprint`
+ `Action Corrector V2` + `Stage-4 loco_v5c standup` + `100% Causal Online Joint Planner`) on
RealMatchVal128 / RealMatchSmash128 under exact shared physics:
  - 16 kHz PhysX (`dt = 6.25e-5 s`, `control_dt = 0.01 s`)
  - Real BWF feathered shuttlecock (`m = 5.2 g`, `L = 4.1 m`, `k = 0.24390244 m^-1`)
  - Calibrated 21.485 kg Go2 EDU + AgileX PiPER + AXFORCE80 64-string racket, 1.524 m net at x = 1.50 m
  - Strict `--real-hw-caps` (Go2 ht_vel=30.1, calf_vel=15.7; PiPER real torque/vel caps; 69% SoC BMS; d_abort=0.16 m)
  - Identical 10 ms (1-step @ 100 Hz) streaming latency + 40 ms initial acquisition lock
  - Exact release-to-landing timing `T_flight = t_first_landing - t_release`, `T_pre = t_release`,
    `T_total = t_first_landing`, `T_net = t_first_landing - t_net_cross`, and optional 100 Hz 3D trajectories.
"""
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

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
RMS_ROOT = REAL_ROOT / "real_match_smash"
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
FROZEN_E1 = REAL_ROOT / "champions/FROZEN_STEP32B_L41_OPTIMAL_20261222/eval_train"
for _p in (
    str(RMS_ROOT),
    str(REAL_ROOT),
    str(REAL_ROOT / "exp1"),
    str(REAL_ROOT / "exp1_correct_v2"),
    str(REAL_ROOT / "gait_pareto"),
    str(FROZEN_E1),
    str(REC_ROOT / "scripts"),
    str(REC_ROOT),
    str(MOVE_ROOT),
    str(HERE),
    str(EXP1_DIR),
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


def classify_episode_outcome(
    *,
    valid_hit: bool,
    released: bool,
    crossed_net: bool,
    shuttle_net_contact: bool,
    robot_net_fault: bool,
    body_landing: bool,
    bms_safe: bool,
    fault_any: bool,
    land_ok: bool,
    lx: float,
    ly: float,
    box: dict[str, float] | None,
) -> tuple[bool, bool, str]:
    if not valid_hit:
        return False, False, "no_hit"
    if robot_net_fault or body_landing or (not bms_safe):
        return False, False, "robot_safety_fault"
    if (not released) or shuttle_net_contact or (not crossed_net) or fault_any:
        return False, False, "net_or_short_fault"
    in_singles = land_ok and (NET_X_M <= lx <= 8.20) and (abs(ly) <= 2.59)
    if not in_singles:
        return False, False, "out_of_court"
    if box is None:
        return True, True, "legal_return"
    in_tgt = (box["x_min"] <= lx <= box["x_max"]) and (box["y_min"] <= ly <= box["y_max"])
    return True, bool(in_tgt), ("in_target" if in_tgt else "legal_outside_target")


def summarize_episodes(eps: list[dict[str, Any]], box: dict[str, float] | None = None) -> dict[str, Any]:
    n = len(eps)

    def stat(vals: list[float], nd: int = 3) -> dict[str, Any]:
        a = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
        if not a:
            return {"n": 0, "mean": None, "std": None, "median": None}
        arr = np.asarray(a, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "mean": round(float(arr.mean()), nd),
            "std": round(float(arr.std(ddof=0)), nd),
            "median": round(float(np.median(arr)), nd),
        }

    counts: dict[str, int] = {}
    for e in eps:
        oc = e["outcome"]
        counts[oc] = counts.get(oc, 0) + 1

    lrs_eps = [e for e in eps if e["LRS"]]
    tgt_eps = [e for e in eps if e["in_target"]]
    hit_eps = [e for e in eps if e["HR"]]
    eval_set = tgt_eps if box is not None else lrs_eps
    return {
        "n": n,
        "HR_n": len(hit_eps),
        "HR_pct": round(100.0 * len(hit_eps) / max(1, n), 2),
        "AHR_n": sum(1 for e in eps if e["AHR"]),
        "AHR_pct": round(100.0 * sum(1 for e in eps if e["AHR"]) / max(1, n), 2),
        "LRS_n": len(lrs_eps),
        "LRS_pct": round(100.0 * len(lrs_eps) / max(1, n), 2),
        "DSR_n": sum(1 for e in eps if e["DSR"]),
        "DSR_pct": round(100.0 * sum(1 for e in eps if e["DSR"]) / max(1, n), 2),
        "in_target_n": len(tgt_eps),
        "in_target_pct": round(100.0 * len(tgt_eps) / max(1, n), 2),
        "bms_safe_n": sum(1 for e in eps if e["bms_safe"]),
        "outcome_counts": counts,
        "eval_subset_label": "in_target" if box is not None else "LRS",
        "z_hit_m": stat([e["z_hit_m"] for e in eval_set], 4),
        "d_net_hit_m": stat([e["d_net_hit_m"] for e in eval_set], 4),
        "T_pre_ms": stat([e["T_pre_ms"] for e in eval_set], 2),
        "theta_out_deg": stat([e["theta_out_deg"] for e in eval_set], 2),
        "v_out_mps": stat([e["v_out_mps"] for e in eval_set], 3),
        "T_flight_ms": stat([e["T_flight_ms"] for e in eval_set], 2),
        "T_total_ms": stat([e["T_total_ms"] for e in eval_set], 2),
        "T_net_ms": stat([e["T_net_ms"] for e in eval_set], 2),
        "x_land_m": stat([e["first_landing_m"][0] for e in eval_set if e["first_landing_m"]], 3),
        "y_land_m": stat([e["first_landing_m"][1] for e in eval_set if e["first_landing_m"]], 3),
        "d_land_m": stat([e["d_land_m"] for e in eval_set], 3),
        "LRS_x_land_m": stat([e["first_landing_m"][0] for e in lrs_eps if e["first_landing_m"]], 3),
        "LRS_y_land_m": stat([e["first_landing_m"][1] for e in lrs_eps if e["first_landing_m"]], 3),
        "LRS_d_land_m": stat([e["d_land_m"] for e in lrs_eps], 3),
        "LRS_T_flight_ms": stat([e["T_flight_ms"] for e in lrs_eps], 2),
    }


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from real_match_trajectories import online_causal_joint_plan_batch
    from run_exp1_real_shuttle import build_zone_main_trials

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", type=str, default="rms_jumpsmash_eval")
    ap.add_argument("--serve-spec", type=Path, required=True)
    ap.add_argument("--mode", choices=["d0_anchor", "zone_abc1"], default="d0_anchor")
    ap.add_argument("--zone-bounds", type=str, default="0.08,0.20,0.30,0.65")
    ap.add_argument("--aero-length-m", type=float, default=4.1)
    ap.add_argument("--seed", type=int, default=882072)
    ap.add_argument("--actor-ckpt", type=Path, default=DEFAULT_ACTOR)
    ap.add_argument("--bridge-ckpt", type=Path, default=DEFAULT_BRIDGE)
    ap.add_argument("--loco-ckpt", type=Path, default=DEFAULT_LOCO)
    ap.add_argument("--action-corrector-ckpt", type=Path, default=DEFAULT_CORR)
    ap.add_argument("--posthit-loco-ckpt", type=Path, default=DEFAULT_STANDUP)
    ap.add_argument("--contact-normal-pitch-rad", type=float, default=-0.075)
    ap.add_argument("--pitch-shift-rad", type=float, default=0.0)
    ap.add_argument("--fixed-pitch-override", type=float, default=None)
    ap.add_argument("--use-joint-yaw", action="store_true")
    ap.add_argument("--yaw-bias-rad", type=float, default=0.0)
    ap.add_argument("--rc-event-residual-s", type=float, default=0.024)
    ap.add_argument("--t-handoff-nom", type=float, default=0.788)
    ap.add_argument("--t-handoff-min", type=float, default=0.708)
    ap.add_argument("--d-abort-m", type=float, default=0.16)
    ap.add_argument("--bwd-brake-vx", type=float, default=-0.24)
    ap.add_argument("--obs-delay-s", type=float, default=0.04)
    ap.add_argument("--mocap-latency-steps", type=int, default=1)
    ap.add_argument("--target-box", type=str, default=None)
    ap.add_argument("--sweep-json", type=Path, default=None)
    ap.add_argument("--save-traj", action="store_true")
    ap.add_argument("--batch-size", type=int, default=384)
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
    from unitree_action_corrector_v2_clean import UnitreeActionCorrectorPolicyClean

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    trained = torch.load(args.actor_ckpt.resolve(), map_location="cpu", weights_only=False)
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

    serve_bank = json.loads(args.serve_spec.read_text())["cases"]
    mean_hit_x = float(np.mean([c["prediction_only"]["intercept_position_m"][0] for c in serve_bank]))
    print(f"  [RMS SPEC] Loaded {len(serve_bank)} cases from {args.serve_spec.name} (mean x*={mean_hit_x:.4f} m, d_net={1.50-mean_hit_x:.4f} m)", flush=True)

    br_ck = torch.load(args.bridge_ckpt.resolve(), map_location="cpu", weights_only=False)
    base_ax, base_ay = float(br_ck["anchor_xy_m"][0]), float(br_ck["anchor_xy_m"][1])
    hit_x_shift = mean_hit_x - 1.10
    anchor_dx, anchor_dy = 0.144 + hit_x_shift, 0.0
    ready_x, ready_y = base_ax + anchor_dx, base_ay

    zone_bounds = tuple(float(x.strip()) for x in args.zone_bounds.split(","))
    if args.mode == "d0_anchor":
        sim_trials = [{
            "trial_global_idx": ci, "zone_key": "d0_anchor", "zone_label": "Anchor (d = 0 m)",
            "case_idx": ci, "case_id": c["case_id"], "panel": c["panel"],
            "archetype": c.get("archetype"),
            "spawn_dir": "center", "spawn_phi_deg": 0.0, "d_xy_m": 0.0,
            "delta_xy_m": [0.0, 0.0], "start_xy_m": [round(ready_x, 5), round(ready_y, 5)],
            "anchor_xy_m": [round(ready_x, 5), round(ready_y, 5)],
            "net_projected": False, "net_blocked": False,
            "flight_time_s": round(float(c["prediction_only"]["flight_time_s"]), 4),
        } for ci, c in enumerate(serve_bank)]
    else:
        sim_trials = build_zone_main_trials(serve_bank, (ready_x, ready_y), include_c2=False, zone_bounds=zone_bounds)
        for tr in sim_trials:
            tr["archetype"] = serve_bank[tr["case_idx"]].get("archetype")

    if args.sweep_json is not None:
        run_configs = json.loads(args.sweep_json.read_text())
    else:
        tbox = None
        if args.target_box:
            xs = [float(v) for v in args.target_box.split(",")]
            tbox = {"x_min": xs[0], "x_max": xs[1], "y_min": xs[2], "y_max": xs[3]}
        run_configs = [{
            "tag": args.tag,
            "pitch_shift_rad": float(args.pitch_shift_rad),
            "fixed_pitch_override": args.fixed_pitch_override,
            "use_joint_yaw": bool(args.use_joint_yaw),
            "yaw_bias_rad": float(args.yaw_bias_rad),
            "rc_event_residual_s": float(args.rc_event_residual_s),
            "target_box": tbox,
        }]

    batch_size = min(int(args.batch_size), len(sim_trials))
    n_batches = (len(sim_trials) + batch_size - 1) // batch_size

    cfg = make_task_cfg(batch_size, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 5.60
    cfg.seed = args.seed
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

    init_cases = [serve_bank[sim_trials[i % len(sim_trials)]["case_idx"]] for i in range(batch_size)]
    env = TrueSimLaunchEnv(
        cfg, cases=init_cases, reset_noise=zero_panel_reset_noise(batch_size, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    rc_init = env._sm_residual_controller.reference_controller
    rc_init.physics["quadratic_drag_k_per_m"] = float(drag_k)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())

    # Strict --real-hw-caps (identical to run_rms_full_suite.sh & Grounded eth_normal_hit!)
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.1, calf_vel=15.7, leg_kp=25.0, leg_kd=0.50,
        piper_real_caps=True,
    )
    bms_guard = Go2BMS69SoCGuard(batch_size, act_state["leg_ids"], device, dt_s=0.01)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    full_25 = torch.full((batch_size,), 25.0, device=device)
    full_05 = torch.full((batch_size,), 0.50, device=device)
    full_235 = torch.full((batch_size,), 23.5, device=device)
    full_loco_cf = torch.full((batch_size,), 35.0, device=device)
    full_br_cf = torch.full((batch_size,), 32.0, device=device)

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
    fast_bridge = FastCrouchBridgeRunner(args.bridge_ckpt, batch_size, device)

    loco_cfg = BasicLocomotionConfig(
        kp_x=4.20, kd_x=0.50, vx_max_fwd=1.65, vx_max_bwd=1.20,
        kp_y=4.20, kd_y=0.50, vy_max=1.15, ki_xy=1.00, i_max_mps=0.16, i_radius_m=0.10,
        kp_yaw=2.80, kd_yaw=0.22, wz_max=1.85, deadband_pos_m=0.005, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode="neutral", tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060,
        settle_ticks=999999, settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
    )
    loco = UnitreeActionCorrectorPolicyClean(
        batch_size, device, corrector_checkpoint=args.action_corrector_ckpt,
        cfg=loco_cfg, corrector_alpha=1.0, stand_mode="curr",
        slat_lo=0.46, slat_hi=0.86, slat_yield=0.82,
        v_urg_lo=0.56, v_urg_hi=0.82, surg_yield=1.00,
    )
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
        batch_size, device, cfg=near_cfg, locomotion_checkpoint=args.loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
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
        batch_size, device, cfg=su_cfg, locomotion_checkpoint=args.posthit_loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )

    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    drag_verified = False
    sweep_summaries: list[dict[str, Any]] = []
    lat_steps = max(0, int(args.mocap_latency_steps))

    with torch.inference_mode():
        for ci_cfg, rcfg in enumerate(run_configs):
            tag = str(rcfg["tag"])
            pitch_shift = float(rcfg.get("pitch_shift_rad", args.pitch_shift_rad))
            fixed_pitch = rcfg.get("fixed_pitch_override", args.fixed_pitch_override)
            use_jyaw = bool(rcfg.get("use_joint_yaw", args.use_joint_yaw))
            yaw_bias = float(rcfg.get("yaw_bias_rad", args.yaw_bias_rad))
            rc_res_s = float(rcfg.get("rc_event_residual_s", args.rc_event_residual_s))
            tbox = rcfg.get("target_box", None)

            results_ep: list[dict[str, Any]] = []
            traj_store: dict[int, list[list[float]]] = {}
            t_cfg0 = time.perf_counter()

            for bi in range(n_batches):
                b_start = bi * batch_size
                batch = sim_trials[b_start : b_start + batch_size]
                n_real = len(batch)
                padded = batch + [batch[-1]] * (batch_size - n_real)

                env.cases = [serve_bank[tr["case_idx"]] for tr in padded]
                noise = zero_panel_reset_noise(batch_size, args.seed + bi)
                tgt_xy = torch.zeros((batch_size, 2), device=device)
                tgt_yaw = torch.full((batch_size,), yaw_bias, device=device)
                ready_t = torch.tensor([[ready_x, ready_y]], device=device).expand(batch_size, 2).clone()
                anchor_t = ready_t.clone()
                bridge_off_t = torch.tensor([[anchor_dx, anchor_dy]], device=device).expand(batch_size, 2).clone()
                lane_pitch_t = torch.full((batch_size,), float(args.contact_normal_pitch_rad) + pitch_shift, device=device)
                goal_pos_rel = torch.tensor([[mean_hit_x, 0.0, 1.80]], device=device).expand(batch_size, 3).clone()

                for i, tr in enumerate(padded):
                    c_i = serve_bank[tr["case_idx"]]
                    jp = c_i["real_match_meta"]["joint_plan"]
                    xh_i = float(jp["p_hit_star_m"][0])
                    yh_i = float(jp["p_hit_star_m"][1])
                    ax_i = float(jp["takeoff_anchor_xy_m"][0])
                    ay_i = float(jp["takeoff_anchor_xy_m"][1])
                    goal_pos_rel[i, 0] = xh_i
                    goal_pos_rel[i, 1] = yh_i
                    anchor_t[i, 0] = ax_i
                    anchor_t[i, 1] = ay_i
                    bridge_off_t[i, 0] = ax_i - base_ax
                    bridge_off_t[i, 1] = ay_i - ready_y
                    # World start_xy_m is FIXED relative to this serve's nominal anchor (identical across panels & Grounded!)
                    noise["root_xy_m"][i, 0] = ax_i + float(tr["delta_xy_m"][0])
                    noise["root_xy_m"][i, 1] = ay_i + float(tr["delta_xy_m"][1])
                    tgt_xy[i, 0] = ax_i
                    tgt_xy[i, 1] = ay_i
                    if use_jyaw and jp.get("takeoff_entry_state", {}).get("recommended_yaw_rad") is not None:
                        tgt_yaw[i] = float(jp["takeoff_entry_state"]["recommended_yaw_rad"]) + yaw_bias
                    if fixed_pitch is not None:
                        lane_pitch_t[i] = float(fixed_pitch)
                    elif jp.get("takeoff_entry_state", {}).get("recommended_pitch_bias_rad") is not None:
                        lane_pitch_t[i] = float(jp["takeoff_entry_state"]["recommended_pitch_bias_rad"]) + pitch_shift

                env.reset_noise = noise
                update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
                bms_guard.reset(); loco.reset(); loco_near.reset(); loco_standup.reset(); fast_bridge.reset()
                env._episode_has_stepped.zero_()
                env.episode_index.fill_(-1)
                obs, _ = wrapper.reset()
                env.goal_position_w.copy_(env.scene.env_origins + goal_pos_rel)
                p_obs = env._get_observations()["policy"]
                rc = env._sm_residual_controller.reference_controller
                rc.physics["quadratic_drag_k_per_m"] = float(drag_k)

                ep0_active = torch.ones(batch_size, dtype=torch.bool, device=device)
                in_jump = torch.zeros(batch_size, dtype=torch.bool, device=device)
                aborted = torch.zeros(batch_size, dtype=torch.bool, device=device)
                pre_planted = torch.zeros(batch_size, dtype=torch.bool, device=device)
                early_quiet = torch.zeros(batch_size, dtype=torch.bool, device=device)
                bwd_braking = torch.zeros(batch_size, dtype=torch.bool, device=device)
                loco_su_started = torch.zeros(batch_size, dtype=torch.bool, device=device)
                loco_su_t0 = torch.zeros(batch_size, device=device)
                loco_su_q_prev = default_q[:12][None].expand(batch_size, -1).clone()

                init_rloc0 = env.robot.data.root_link_pos_w - env.scene.env_origins
                is_near_mode = (init_rloc0[:, :2] - anchor_t).norm(dim=-1) < 0.065
                jump_start_s = torch.zeros(batch_size, device=device)
                t_hit_pred = torch.full((batch_size,), float("nan"), device=device)
                t_ho_nom_eff = torch.full((batch_size,), float(args.t_handoff_nom), device=device)
                t_ho_min_eff = torch.full((batch_size,), float(args.t_handoff_min), device=device)
                pred_locked = torch.zeros(batch_size, dtype=torch.bool, device=device)

                ball_pos_hist: list[np.ndarray] = []
                ball_vel_hist: list[np.ndarray] = []
                b_trajs: list[list[list[float]]] = [[] for _ in range(n_real)] if args.save_traj else []

                cursor = len(env.rally_records)
                first_rec: dict[int, dict] = {}
                v_check_prev = None

                for tick in range(420):
                    t_now = env.episode_length_buf.float() * env.step_dt
                    rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
                    rvel = env.robot.data.root_com_lin_vel_w[:, :2]
                    pos_err = (rloc[:, :2] - anchor_t).norm(dim=-1)
                    spd_xy = rvel.norm(dim=-1)

                    bp_now = (env.shuttle.data.root_pos_w - env.scene.env_origins).cpu().numpy()
                    bv_now = env.shuttle.data.root_lin_vel_w.cpu().numpy()
                    ball_pos_hist.append(bp_now)
                    ball_vel_hist.append(bv_now)

                    if args.save_traj:
                        rel_mask = ep0_active[:n_real] & env.rally.released[:n_real] & (~env.rally.ground_seen[:n_real])
                        if bool(rel_mask.any()):
                            t_np = (env.ball_clock[:n_real] - env.rally.release_time[:n_real]).cpu().numpy()
                            for i_r in torch.where(rel_mask)[0].cpu().tolist():
                                if math.isfinite(float(t_np[i_r])) and t_np[i_r] >= -0.005:
                                    b_trajs[i_r].append([
                                        round(float(max(0.0, t_np[i_r])), 4),
                                        round(float(bp_now[i_r, 0]), 4),
                                        round(float(bp_now[i_r, 1]), 4),
                                        round(float(bp_now[i_r, 2]), 4),
                                    ])

                    if (not drag_verified) and bool(env.launch_done[0]):
                        if v_check_prev is None:
                            v_check_prev = bv_now[0].copy()
                        else:
                            a_meas = (bv_now[0] - v_check_prev) / 0.01
                            v_mid = 0.5 * (bv_now[0] + v_check_prev)
                            a_drag = a_meas - np.array([0.0, 0.0, -9.81])
                            k_meas = float(-np.dot(a_drag, v_mid) / max(np.linalg.norm(v_mid) ** 3, 1e-6))
                            print(f"  [PHYSICS AUDIT] RMS Jump-Smash PhysX drag k_meas={k_meas:.5f} m^-1 (target={drag_k:.5f}, L={1.0/k_meas:.2f} m)", flush=True)
                            assert abs(k_meas - drag_k) / drag_k < 0.06
                            drag_verified = True

                    # 100% Causal Online Joint Planner with identical 1-step (10 ms) streaming latency + 40 ms lock
                    need_pred = ep0_active & (~pred_locked) & env.launch_done & (t_now >= args.obs_delay_s - 1e-6)
                    if bool(need_pred.any()) and len(ball_pos_hist) > lat_steps:
                        pids = torch.where(need_pred)[0]
                        pids_l = pids.cpu().tolist()
                        src_idx = -1 - lat_steps
                        bp_del = ball_pos_hist[src_idx][pids_l]
                        bv_del = ball_vel_hist[src_idx][pids_l]
                        rxy_np = rloc[pids, :2].cpu().numpy()
                        t_now_np = t_now[pids].cpu().numpy()
                        lat_s = float(lat_steps) * 0.01
                        jres = online_causal_joint_plan_batch(
                            bp_del, bv_del, rxy_np, t_now_np - lat_s,
                            t_ho_min_s=float(args.t_handoff_min),
                            base_pitch_rad=float(args.contact_normal_pitch_rad),
                            drag_k=drag_k,
                        )
                        val = jres["valid"]
                        trem_np = jres["t_rem_s"]
                        hit_pos = jres["p_hit_star_m"]
                        for k_i, lane_i in enumerate(pids_l):
                            if val[k_i] and math.isfinite(trem_np[k_i]):
                                xh_i = float(hit_pos[k_i, 0])
                                yh_i = float(hit_pos[k_i, 1])
                                ax_i = float(jres["anchor_xy_m"][k_i, 0])
                                ay_i = float(jres["anchor_xy_m"][k_i, 1])
                                goal_pos_rel[lane_i, 0] = xh_i
                                goal_pos_rel[lane_i, 1] = yh_i
                                env.goal_position_w[lane_i] = env.scene.env_origins[lane_i] + goal_pos_rel[lane_i]
                                anchor_t[lane_i, 0] = ax_i
                                anchor_t[lane_i, 1] = ay_i
                                bridge_off_t[lane_i, 0] = ax_i - base_ax
                                bridge_off_t[lane_i, 1] = ay_i - ready_y
                                if fixed_pitch is None:
                                    lane_pitch_t[lane_i] = float(jres["pitch_bias_rad"][k_i]) + pitch_shift
                                if use_jyaw:
                                    tgt_yaw[lane_i] = float(jres["yaw_rad"][k_i]) + yaw_bias
                                t_hit_pred[lane_i] = float(t_now_np[k_i] - lat_s + trem_np[k_i])
                                pred_locked[lane_i] = True
                                cur_pe = float((rloc[lane_i, :2] - anchor_t[lane_i]).norm().item())
                                is_near_mode[lane_i] = bool(cur_pe < 0.065)
                                tgt_xy[lane_i, 0] = ax_i + (0.010 if is_near_mode[lane_i] else 0.000)
                                tgt_xy[lane_i, 1] = ay_i
                        env.policy_history.reset(pids)
                        p_obs = env._get_observations()["policy"]
                        pos_err = (rloc[:, :2] - anchor_t).norm(dim=-1)

                    tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
                    yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                    can_trigger = ep0_active & (~in_jump) & (~aborted) & pred_locked
                    bwd_too_fast = torch.zeros_like(can_trigger)
                    if float(args.bwd_brake_vx) < -1e-4:
                        need_brake = (
                            can_trigger & (tau_rem <= t_ho_nom_eff + 1e-6) & (tau_rem > t_ho_min_eff + 0.015)
                            & (pos_err <= float(args.d_abort_m)) & (rvel[:, 0] < float(args.bwd_brake_vx))
                        )
                        bwd_braking |= need_brake
                        bwd_braking &= can_trigger & (tau_rem > t_ho_min_eff + 0.015) & (rvel[:, 0] < float(args.bwd_brake_vx) + 0.08)
                        bwd_too_fast = bwd_braking
                    early_fire = (
                        can_trigger & (~bwd_too_fast) & (tau_rem <= t_ho_nom_eff + 1e-6)
                        & (tau_rem > t_ho_nom_eff - 0.015) & (pos_err <= float(args.d_abort_m))
                    )
                    late_catch_fire = (
                        can_trigger & (~early_fire) & (~bwd_too_fast) & (tau_rem <= t_ho_nom_eff - 0.015)
                        & (tau_rem > t_ho_min_eff + 1e-6) & (pos_err <= float(args.d_abort_m))
                    )
                    deadline_fire = can_trigger & (~early_fire) & (~late_catch_fire) & (tau_rem <= t_ho_min_eff + 1e-6)
                    abort_now = deadline_fire & (pos_err > float(args.d_abort_m))
                    if bool(abort_now.any()):
                        aborted[torch.where(abort_now)[0]] = True

                    enter_now = early_fire | late_catch_fire | (deadline_fire & (~abort_now))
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
                        rc.parameters[eids, 37] = (rc.base[37] + lane_pitch_t[eids]).clamp(-0.45, 0.35)
                        if rc_res_s != 0.0 and rc.parameters.shape[1] >= 26:
                            rc.parameters[eids, 25] = rc.base[25] + rc_res_s

                    in_move = ep0_active & (~in_jump)
                    act = torch.zeros((batch_size, 18), device=device, dtype=p_obs.dtype)
                    kp_all = full_25.clone()
                    kd_all = full_05.clone()
                    cf_all = torch.where(in_move, full_loco_cf, full_235)
                    if bool(in_move.any()):
                        tgt_err = (rloc[:, :2] - tgt_xy).norm(dim=-1)
                        enter_q = in_move & pred_locked & (~aborted) & (tgt_err <= 0.005) & (spd_xy <= 0.06) & (yaw_now.abs() <= 0.06)
                        early_quiet |= enter_q
                        early_quiet &= (tgt_err <= 0.014)
                        if bool(early_quiet.any()):
                            loco.int_err_xy[early_quiet] = 0.0
                            loco_near.int_err_xy[early_quiet] = 0.0
                        pre_planted |= in_move & pred_locked & (~aborted) & (~is_near_mode) & (tau_rem <= t_ho_nom_eff + 0.14 + 1e-6) & (tgt_err <= 0.055)
                        hold_cur = (~pred_locked) | aborted | pre_planted | early_quiet | bwd_braking
                        eff_tgt_xy = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)
                        rem_move_s = torch.where(pred_locked, (tau_rem - t_ho_nom_eff).clamp_min(0.08), torch.full_like(t_now, 1.0))
                        m_near = in_move & is_near_mode
                        m_far = in_move & (~is_near_mode)
                        m_act = torch.zeros_like(act)
                        if bool(m_near.any()):
                            a_n, _ = loco_near.act(
                                public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                                target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                                default_joint_pos=default_q, joint_limits=limits, active_mask=m_near,
                            )
                            m_act = torch.where(m_near[:, None], a_n, m_act)
                        if bool(m_far.any()):
                            a_f, _ = loco.act(
                                public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                                target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                                default_joint_pos=default_q, joint_limits=limits, active_mask=m_far,
                                rem_move_s=rem_move_s,
                            )
                            m_act = torch.where(m_far[:, None], a_f, m_act)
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
                            j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()

                            # Stage-4 closed-loop upright standup (identical to run_rms_full_suite.sh)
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
                                loco_su_started[ls_ids] = True
                                loco_su_t0[ls_ids] = t_now[ls_ids]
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
                                q_su_leg = loco_su_q_prev + (q_su_all[:, :12] - loco_su_q_prev).clamp(-0.015, 0.015)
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

                            if kp_l.ndim == 2 and kp_all.ndim == 1:
                                kp_all = kp_all[:, None].expand(batch_size, 12).clone()
                            if kd_l.ndim == 2 and kd_all.ndim == 1:
                                kd_all = kd_all[:, None].expand(batch_size, 12).clone()
                            if cf_l.ndim == 2 and cf_all.ndim == 1:
                                cf_all = cf_all[:, None].expand(batch_size, 4).clone()
                            kp_all = torch.where(in_act[:, None] if kp_all.ndim == 2 else in_act, kp_l if kp_l.ndim == kp_all.ndim else kp_l[:, None], kp_all)
                            kd_all = torch.where(in_act[:, None] if kd_all.ndim == 2 else in_act, kd_l if kd_l.ndim == kd_all.ndim else kd_l[:, None], kd_all)
                            cf_all = torch.where(in_act[:, None] if cf_all.ndim == 2 else in_act, cf_l if cf_l.ndim == cf_all.ndim else cf_l[:, None], cf_all)
                        else:
                            _ = env._sm_residual_controller.base.action({"policy": jobs}, default_q, limits)
                            j_act = act.clone()

                        if bool(in_fb.any()):
                            if cf_all.ndim == 2:
                                cf_all = torch.where(in_fb[:, None], full_br_cf[:, None], cf_all)
                            else:
                                cf_all = torch.where(in_fb, full_br_cf, cf_all)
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
                            first_rec[eid] = rec
                            ep0_active[eid] = False
                    cursor = len(env.rally_records)

                    if tick >= 190 and not bool(ep0_active[:n_real].any()):
                        break
                    if tick >= 210:
                        rem_in = ep0_active[:n_real] & env.rally.in_play[:n_real]
                        if not bool(rem_in.any()):
                            # Allow 45 ticks after ground/stop for clean landing & recovery settle
                            if tick >= 265:
                                break

                if len(first_rec) < batch_size:
                    env._inside_step = True
                    try:
                        env.reset_time_outs[:] = True
                        env._reset_idx(torch.arange(batch_size, device=device))
                    finally:
                        env._inside_step = False
                    for rec in env.rally_records[cursor:]:
                        eid = int(rec["env_id"])
                        if eid not in first_rec:
                            first_rec[eid] = rec

                for i in range(n_real):
                    tr = batch[i]
                    raw = first_rec[i]
                    ss = score_terminal_episode(raw, scoring_str)
                    pk = float(bms_guard.peak_sum12_nm[i].item())
                    gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                    bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)

                    cp = raw.get("contact_point_m", raw.get("contact_point")) or [float("nan")] * 3
                    vel_o = raw.get("outgoing_velocity_mps") or [float("nan")] * 3
                    land = raw.get("first_landing_m", raw.get("first_landing_xy")) or [float("nan")] * 2
                    ct = float(raw.get("contact_time_s", float("nan")))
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
                        fault_any=bool(ss.get("rally_fault", False)), land_ok=land_ok, lx=lx, ly=ly, box=tbox,
                    )
                    v_mag = math.sqrt(sum(float(x) ** 2 for x in vel_o)) if (vh and vel_ok) else float("nan")
                    th_deg = math.degrees(math.atan2(float(vel_o[2]), math.hypot(float(vel_o[0]), float(vel_o[1])))) if (vh and vel_ok) else float("nan")
                    dsr = bool(lrs and math.isfinite(th_deg) and th_deg < 0.0)
                    t_pre_ms = round(1000.0 * rt, 2) if (released and math.isfinite(rt)) else None
                    t_flight_ms = round(1000.0 * (lt - rt), 2) if (lrs and math.isfinite(lt) and math.isfinite(rt) and lt >= rt) else None
                    t_total_ms = round(1000.0 * lt, 2) if (lrs and math.isfinite(lt)) else None
                    t_net_ms = round(1000.0 * (lt - xt), 2) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
                    d_land = round(lx - NET_X_M, 3) if lrs else None
                    d_net_hit = round(NET_X_M - float(cp[0]), 4) if (vh and cp_ok) else None

                    if args.save_traj and lrs and cp_ok and land_ok:
                        pts = [[0.0, round(float(cp[0]), 4), round(float(cp[1]), 4), round(float(cp[2]), 4)]]
                        pts.extend(b_trajs[i])
                        if t_flight_ms is not None:
                            pts.append([round(t_flight_ms / 1000.0, 4), round(lx, 4), round(ly, 4), 0.0])
                        traj_store[int(tr["trial_global_idx"])] = pts

                    results_ep.append({
                        **tr,
                        "start_xy_m": [round(float(noise["root_xy_m"][i, 0]), 5), round(float(noise["root_xy_m"][i, 1]), 5)],
                        "anchor_xy_m": [round(float(anchor_t[i, 0].item()), 5), round(float(anchor_t[i, 1].item()), 5)],
                        "method": "Ours — Jump-Smash",
                        "tag": tag,
                        "AHR": bool(ss["qualified_airborne_string_contact"]),
                        "HR": vh, "released": released, "LRS": lrs, "DSR": dsr, "in_target": in_tgt,
                        "outcome": outcome, "bms_safe": bok,
                        "peak_sum12_tau_nm": round(pk, 1), "max_cont_gt230nm_ms": round(gt, 1),
                        "body_landing": bg, "robot_net_fault": rnet, "shuttle_net_contact": bnet,
                        "contact_point_m": [round(float(x), 4) for x in cp] if cp_ok else None,
                        "z_hit_m": round(float(cp[2]), 4) if (vh and cp_ok) else None,
                        "d_net_hit_m": d_net_hit,
                        "contact_time_s": round(ct, 5) if (vh and math.isfinite(ct)) else None,
                        "release_time_s": round(rt, 5) if (released and math.isfinite(rt)) else None,
                        "crossing_time_s": round(xt, 5) if math.isfinite(xt) else None,
                        "first_landing_time_s": round(lt, 5) if math.isfinite(lt) else None,
                        "T_pre_ms": t_pre_ms,
                        "theta_out_deg": round(th_deg, 2) if math.isfinite(th_deg) else None,
                        "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                        "first_landing_m": [round(lx, 3), round(ly, 3)] if land_ok else None,
                        "d_land_m": d_land,
                        "T_flight_ms": t_flight_ms,
                        "T_total_ms": t_total_ms,
                        "T_net_ms": t_net_ms,
                        "planned_pitch_rad": round(float(lane_pitch_t[i].item()), 4),
                    })

            summ = summarize_episodes(results_ep, box=tbox)
            summ.update({
                "tag": tag, "method": "Ours — Jump-Smash",
                "serve_spec": str(args.serve_spec), "mode": args.mode,
                "actor_ckpt": str(args.actor_ckpt),
                "pitch_shift_rad": pitch_shift, "fixed_pitch_override": fixed_pitch,
                "use_joint_yaw": use_jyaw, "yaw_bias_rad": yaw_bias,
                "rc_event_residual_s": rc_res_s, "target_box": tbox,
                "aero_length_m": float(args.aero_length_m), "drag_k_per_m": drag_k,
                "physics_dt_s": 6.25e-5, "physx_mass_kg": round(phys_mass_kg, 4),
                "real_hw_caps": True, "d_abort_m": float(args.d_abort_m),
                "mocap_latency_steps": lat_steps, "obs_delay_s": float(args.obs_delay_s),
                "wall_s": round(time.perf_counter() - t_cfg0, 1),
            })
            sweep_summaries.append(summ)

            cfg_dir = args.output / tag if args.sweep_json is not None else args.output
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
            (cfg_dir / "episodes.json").write_text(json.dumps({"summary": summ, "episodes": results_ep}, indent=2) + "\n")
            if args.save_traj:
                (cfg_dir / "trajectories_3d.json").write_text(json.dumps(traj_store))

            print(
                f"  [{ci_cfg+1}/{len(run_configs)} {tag}] wall={summ['wall_s']}s | "
                f"AHR={summ['AHR_pct']}% LRS={summ['LRS_pct']}% DSR={summ['DSR_pct']}% in_tgt={summ['in_target_n']}/{summ['n']} ({summ['in_target_pct']}%) | "
                f"x={summ['x_land_m']['mean']} d={summ['d_land_m']['mean']} y={summ['y_land_m']['mean']} | "
                f"T_pre={summ['T_pre_ms']['mean']}ms th={summ['theta_out_deg']['mean']}deg v={summ['v_out_mps']['mean']}m/s "
                f"T_fl={summ['T_flight_ms']['mean']}ms T_tot={summ['T_total_ms']['mean']}ms | BMS={summ['bms_safe_n']}/{summ['n']}",
                flush=True,
            )

    if args.sweep_json is not None:
        (args.output / "sweep_summary.json").write_text(json.dumps(sweep_summaries, indent=2) + "\n")
    os._exit(0)


if __name__ == "__main__":
    main()
