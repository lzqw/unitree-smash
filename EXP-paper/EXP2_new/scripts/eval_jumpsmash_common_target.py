#!/usr/bin/env python3
"""Exp. 2 New: Unified 16 kHz Ours Jump-Smash Evaluator for Common-Target Benchmark (L = 4.1 m).

Evaluates Ours — Jump-Smash (`step32b_real_shuttle_L41_champion.pt` + `Running-Jump Bridge v5` + `loco_v4_sprint`)
on the EXACT SAME:
  - real feathered shuttlecock serves (`L = 4.1 m`, `k = 0.243902 m^-1`, `m = 5.2 g`)
  - world-frame initial robot poses (`start_xy_m`, identical `ready_x = base_ax + 0.144`, `ready_y = base_ay`)
  - causal observation latency (`10 ms` 1-step streaming delay + `40 ms` acquisition lock)
  - 16 kHz PhysX racket/shuttle dynamics (`dt = 6.25e-5 s`), calibrated 21.485 kg Go2+PiPER, 1.524 m net at x = 1.50 m
  - Go2 69% SoC BMS safety guard and robot/net/fall fault rules

Measures exact release-to-first-landing time `T_flight = t_first_landing - t_release`, airborne-at-hit audit,
complete failure taxonomy, and optional 100 Hz 3D trajectories.
Supports single-config mode or `--sweep-json` multi-config sweep in one Isaac Lab session.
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
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
FROZEN_E1 = REAL_ROOT / "champions/FROZEN_STEP32B_L41_OPTIMAL_20261222/eval_train"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(SCRIPTS_DIR), str(REAL_ROOT), str(FROZEN_E1), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

NET_X_M = 1.50
DEFAULT_ACTOR = REAL_ROOT / "champions/step32b_real_shuttle_L41_champion.pt"
DEFAULT_BRIDGE = HERE / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt"
DEFAULT_LOCO = HERE / "final_2147kg_calibrated_champion/loco_v4_sprint_champion.pt"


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
        "in_target_n": len(tgt_eps),
        "in_target_pct": round(100.0 * len(tgt_eps) / max(1, n), 2),
        "bms_safe_n": sum(1 for e in eps if e["bms_safe"]),
        "outcome_counts": counts,
        "eval_subset_label": "in_target" if box is not None else "LRS",
        "z_hit_m": stat([e["z_hit_m"] for e in eval_set], 4),
        "theta_out_deg": stat([e["theta_out_deg"] for e in eval_set], 2),
        "v_out_mps": stat([e["v_out_mps"] for e in eval_set], 3),
        "T_flight_ms": stat([e["T_flight_ms"] for e in eval_set], 2),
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
    from real_shuttle_trajectories import (
        REAL_SHUTTLE_AERO_LENGTH_M,
        causal_predict_intercept_batch_real,
        convert_cases_to_real_highclear_batch,
    )
    from run_exp1_real_shuttle import build_zone_main_trials

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", type=str, default="jumpsmash_eval")
    ap.add_argument("--aero-length-m", type=float, default=REAL_SHUTTLE_AERO_LENGTH_M)
    ap.add_argument("--serve-set", choices=["val128", "fixed128"], default="val128")
    ap.add_argument("--mode", choices=["d0_anchor", "zone_abc1"], default="d0_anchor")
    ap.add_argument("--val-spec", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json"))
    ap.add_argument("--dt-clear", type=float, default=1.05)
    ap.add_argument("--intercept-x", type=float, default=1.10)
    ap.add_argument("--zone-bounds", type=str, default="0.06,0.34,0.50,1.20")
    ap.add_argument("--seed", type=int, default=882072)
    ap.add_argument("--actor-ckpt", type=Path, default=DEFAULT_ACTOR)
    ap.add_argument("--bridge-ckpt", type=Path, default=DEFAULT_BRIDGE)
    ap.add_argument("--loco-ckpt", type=Path, default=DEFAULT_LOCO)
    ap.add_argument("--contact-normal-pitch-rad", type=float, default=-0.008)
    ap.add_argument("--rc-event-residual-s", type=float, default=0.024)
    ap.add_argument("--bridge-off-x", type=float, default=0.144)
    ap.add_argument("--bridge-off-y", type=float, default=0.0)
    ap.add_argument("--t-handoff-nom", type=float, default=0.788)
    ap.add_argument("--t-handoff-min", type=float, default=0.788)
    ap.add_argument("--obs-delay-s", type=float, default=0.04)
    ap.add_argument("--mocap-latency-steps", type=int, default=1, help="1-step (10 ms) delayed shuttle state, matching Grounded Hit")
    ap.add_argument("--target-box", type=str, default=None, help="Optional x_min,x_max,y_min,y_max target box")
    ap.add_argument("--sweep-json", type=Path, default=None)
    ap.add_argument("--save-traj", action="store_true")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    drag_k = 1.0 / float(args.aero_length_m)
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
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_causal_shortfall_oblique_jump,
        apply_robot_usd_override, compute_causal_height_adaptive_push,
        configure_env_actuators, resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    trained = torch.load(args.actor_ckpt, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    b_meta = torch.load(args.bridge_ckpt, map_location="cpu", weights_only=False)
    base_ax = float(b_meta["anchor_xy_m"][0])
    base_ay = float(b_meta["anchor_xy_m"][1])
    # Canonical world spawn anchor is FIXED to (base_ax + 0.144, base_ay) so world start_xy_m is
    # 100% IDENTICAL across both target regions and Grounded Whole-Body Hit!
    canon_ready_x = base_ax + 0.144
    canon_ready_y = base_ay

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    if args.serve_set == "val128":
        val256_all = json.loads(args.val_spec.read_text())["cases"]
        f128 = [c for c in val256_all if c["panel"] == "A"][:64] + [c for c in val256_all if c["panel"] == "B"][:64]
    else:
        f128, _ = fixed128_cases(contract["protocol_sha256"], args.seed)
    hc128 = convert_cases_to_real_highclear_batch(
        f128, dt_clear_s=args.dt_clear, handoff_slice_rem_s=None,
        drag_k=drag_k, flight_time_mode="add_dt", intercept_x_override=float(args.intercept_x),
    )

    zone_bounds = tuple(float(x.strip()) for x in args.zone_bounds.split(","))
    if args.mode == "d0_anchor":
        sim_trials = [
            {
                "trial_global_idx": ci, "zone_key": "d0_anchor", "zone_label": "Anchor (d=0)",
                "case_idx": ci, "case_id": hc128[ci]["case_id"], "panel": hc128[ci]["panel"],
                "spawn_dir": "center", "spawn_phi_deg": 0.0, "d_xy_m": 0.0,
                "delta_xy_m": [0.0, 0.0], "start_xy_m": [round(canon_ready_x, 5), round(canon_ready_y, 5)],
                "anchor_xy_m": [round(canon_ready_x, 5), round(canon_ready_y, 5)],
                "flight_time_s": round(float(hc128[ci]["prediction_only"]["flight_time_s"]), 4),
            }
            for ci in range(len(hc128))
        ]
    else:
        sim_trials = build_zone_main_trials(hc128, (canon_ready_x, canon_ready_y), include_c2=False, zone_bounds=zone_bounds)

    if args.sweep_json is not None:
        run_configs = json.loads(args.sweep_json.read_text())
    else:
        tbox = None
        if args.target_box:
            xs = [float(v) for v in args.target_box.split(",")]
            tbox = {"x_min": xs[0], "x_max": xs[1], "y_min": xs[2], "y_max": xs[3]}
        run_configs = [{
            "tag": args.tag,
            "contact_normal_pitch_rad": float(args.contact_normal_pitch_rad),
            "rc_event_residual_s": float(args.rc_event_residual_s),
            "bridge_off_x": float(args.bridge_off_x),
            "bridge_off_y": float(args.bridge_off_y),
            "t_handoff_nom": float(args.t_handoff_nom),
            "t_handoff_min": float(args.t_handoff_min),
            "target_box": tbox,
        }]

    batch_size = min(int(args.batch_size), len(sim_trials))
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

    init_cases = [hc128[sim_trials[i % len(sim_trials)]["case_idx"]] for i in range(batch_size)]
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

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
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
    loco = BasicLocomotionPolicy(
        batch_size, device, cfg=loco_cfg, locomotion_checkpoint=args.loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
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

    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    drag_verified = False
    sweep_summaries: list[dict[str, Any]] = []
    lat_steps = max(0, int(args.mocap_latency_steps))
    n_batches = (len(sim_trials) + batch_size - 1) // batch_size

    with torch.inference_mode():
        for ci_cfg, rcfg in enumerate(run_configs):
            tag = str(rcfg["tag"])
            pitch_rad = float(rcfg.get("contact_normal_pitch_rad", args.contact_normal_pitch_rad))
            rc_res_s = float(rcfg.get("rc_event_residual_s", args.rc_event_residual_s))
            br_off_x = float(rcfg.get("bridge_off_x", args.bridge_off_x))
            br_off_y = float(rcfg.get("bridge_off_y", args.bridge_off_y))
            t_ho_nom = float(rcfg.get("t_handoff_nom", args.t_handoff_nom))
            t_ho_min = float(rcfg.get("t_handoff_min", args.t_handoff_min))
            tbox = rcfg.get("target_box", None)

            # Target takeoff anchor for this target region (world start_xy_m stays identical!)
            aim_anchor_x = base_ax + br_off_x
            aim_anchor_y = base_ay + br_off_y

            results_ep: list[dict[str, Any]] = []
            traj_store: dict[int, list[list[float]]] = {}
            t_cfg0 = time.perf_counter()

            for bi in range(n_batches):
                b_start = bi * batch_size
                batch = sim_trials[b_start : b_start + batch_size]
                n_real = len(batch)
                padded = batch + [batch[-1]] * (batch_size - n_real)

                env.cases = [hc128[tr["case_idx"]] for tr in padded]
                noise = zero_panel_reset_noise(batch_size, args.seed + bi)
                tgt_xy = torch.zeros((batch_size, 2), device=device)
                tgt_yaw = torch.zeros(batch_size, device=device)
                anchor_t = torch.tensor([[aim_anchor_x, aim_anchor_y]], device=device).expand(batch_size, 2).clone()
                bridge_off_t = torch.tensor([[br_off_x, br_off_y]], device=device).expand(batch_size, 2).clone()
                for i, tr in enumerate(padded):
                    noise["root_xy_m"][i, 0] = tr["start_xy_m"][0]
                    noise["root_xy_m"][i, 1] = tr["start_xy_m"][1]
                    tgt_xy[i, 0] = aim_anchor_x - 0.003
                    tgt_xy[i, 1] = aim_anchor_y

                env.reset_noise = noise
                update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
                bms_guard.reset(); loco.reset(); loco_near.reset(); fast_bridge.reset()
                env._episode_has_stepped.zero_()
                env.episode_index.fill_(-1)
                obs, _ = wrapper.reset()
                p_obs = obs["policy"]
                rc = env._sm_residual_controller.reference_controller
                rc.physics["quadratic_drag_k_per_m"] = float(drag_k)

                ep0_active = torch.ones(batch_size, dtype=torch.bool, device=device)
                in_jump = torch.zeros(batch_size, dtype=torch.bool, device=device)
                aborted = torch.zeros(batch_size, dtype=torch.bool, device=device)
                pre_planted = torch.zeros(batch_size, dtype=torch.bool, device=device)
                early_quiet = torch.zeros(batch_size, dtype=torch.bool, device=device)
                init_rloc0 = env.robot.data.root_link_pos_w - env.scene.env_origins
                is_near_mode = (init_rloc0[:, :2] - anchor_t).norm(dim=-1) < 0.065
                jump_start_s = torch.zeros(batch_size, device=device)
                t_hit_pred = torch.full((batch_size,), float("nan"), device=device)
                t_ho_nom_eff = torch.full((batch_size,), t_ho_nom, device=device)
                t_ho_min_eff = torch.full((batch_size,), t_ho_min, device=device)
                pred_locked = torch.zeros(batch_size, dtype=torch.bool, device=device)

                # Identical causal 1-step (10 ms) shuttle observation buffer
                ball_pos_hist: list[np.ndarray] = []
                ball_vel_hist: list[np.ndarray] = []
                b_trajs: list[list[list[float]]] = [[] for _ in range(n_real)] if args.save_traj else []

                cursor = len(env.rally_records)
                first_rec: dict[int, dict] = {}
                v_check_prev = None

                for tick in range(460):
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
                            print(f"  [PHYSICS AUDIT] Jump-Smash PhysX drag k_meas={k_meas:.5f} m^-1 (target={drag_k:.5f}, L={1.0/k_meas:.2f} m)", flush=True)
                            assert abs(k_meas - drag_k) / drag_k < 0.06
                            drag_verified = True

                    need_pred = ep0_active & (~pred_locked) & env.launch_done & (t_now >= args.obs_delay_s - 1e-6)
                    if bool(need_pred.any()) and len(ball_pos_hist) > lat_steps:
                        pids = torch.where(need_pred)[0]
                        pids_l = pids.cpu().tolist()
                        src_idx = -1 - lat_steps
                        bp_del = ball_pos_hist[src_idx][pids_l]
                        bv_del = ball_vel_hist[src_idx][pids_l]
                        val, trem_np, _ = causal_predict_intercept_batch_real(
                            bp_del, bv_del, intercept_x=float(args.intercept_x), drag_k=drag_k,
                        )
                        t_now_np = t_now[pids].cpu().numpy()
                        lat_s = float(lat_steps) * 0.01
                        for k_i, lane_i in enumerate(pids_l):
                            if val[k_i] and math.isfinite(trem_np[k_i]):
                                t_hit_pred[lane_i] = float(t_now_np[k_i] - lat_s + trem_np[k_i])
                                pred_locked[lane_i] = True
                                is_near_mode[lane_i] = bool(float(pos_err[lane_i].item()) < 0.065)

                    tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
                    yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                    can_trigger = ep0_active & (~in_jump) & (~aborted) & pred_locked
                    settled_near = (pos_err < 0.05) & (spd_xy < 0.14) & (yaw_now.abs() < 0.10)
                    early_fire = can_trigger & settled_near & (tau_rem <= t_ho_nom_eff + 1e-6)
                    deadline_fire = can_trigger & (~early_fire) & (tau_rem <= t_ho_min_eff + 1e-6)
                    abort_now = deadline_fire & (pos_err > 0.35)
                    if bool(abort_now.any()):
                        aborted[torch.where(abort_now)[0]] = True

                    enter_now = early_fire | (deadline_fire & (~abort_now))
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
                        if pitch_rad != 0.0:
                            rc.parameters[eids, 37] = (rc.base[37] + pitch_rad).clamp(-0.55, 0.35)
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
                        hold_cur = (~pred_locked) | aborted | pre_planted | early_quiet
                        eff_tgt_xy = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)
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
                            if kp_l.ndim == 2 and kp_all.ndim == 1:
                                kp_all = kp_all[:, None].expand(batch_size, 12).clone()
                            if kd_l.ndim == 2 and kd_all.ndim == 1:
                                kd_all = kd_all[:, None].expand(batch_size, 12).clone()
                            if cf_l.ndim == 2 and cf_all.ndim == 1:
                                cf_all = cf_all[:, None].expand(batch_size, 4).clone()
                            kp_all = torch.where(in_act[:, None] if kp_all.ndim == 2 else in_act, kp_l if kp_l.ndim == kp_all.ndim else kp_l[:, None], kp_all)
                            kd_all = torch.where(in_act[:, None] if kd_all.ndim == 2 else in_act, kd_l if kd_l.ndim == kd_all.ndim else kd_l[:, None], kd_all)
                            cf_all = torch.where(in_act[:, None] if cf_all.ndim == 2 else in_act, cf_l if cf_l.ndim == cf_all.ndim else cf_l[:, None], cf_all)
                            j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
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
                        ln = int(rec["env_id"])
                        if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                            first_rec[ln] = rec
                            ep0_active[ln] = False
                    cursor = len(env.rally_records)
                    if len(first_rec) == batch_size:
                        break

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

                for i in range(n_real):
                    tr = batch[i]
                    raw = first_rec[i]
                    ss = score_terminal_episode(raw, scoring_str)
                    pk = float(bms_guard.peak_sum12_nm[i].item())
                    gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                    bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
                    ahr = bool(ss["qualified_airborne_string_contact"])
                    land = raw.get("first_landing_m") or [float("nan"), float("nan")]
                    v_out = raw.get("outgoing_velocity_mps") or [float("nan"), float("nan"), float("nan")]
                    c_pos = raw.get("contact_point_m") or [float("nan"), float("nan"), float("nan")]
                    ct = float(raw.get("contact_time_s", float("nan")))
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
                        fault_any=fault_any, land_ok=land_ok, lx=lx, ly=ly, box=tbox,
                    )
                    v_mag = math.sqrt(sum(float(x) ** 2 for x in v_out)) if (vh and vel_ok) else float("nan")
                    th_deg = math.degrees(math.atan2(float(v_out[2]), math.hypot(float(v_out[0]), float(v_out[1])))) if (vh and vel_ok) else float("nan")
                    t_flight_ms = round(1000.0 * (lt - rt), 2) if (lrs and math.isfinite(lt) and math.isfinite(rt) and lt >= rt) else None
                    t_net_ms = round(1000.0 * (lt - xt), 2) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
                    d_land = round(lx - NET_X_M, 3) if lrs else None

                    if args.save_traj and lrs and cp_ok and land_ok:
                        pts = [[0.0, round(float(c_pos[0]), 4), round(float(c_pos[1]), 4), round(float(c_pos[2]), 4)]]
                        pts.extend(b_trajs[i])
                        if t_flight_ms is not None:
                            pts.append([round(t_flight_ms / 1000.0, 4), round(lx, 4), round(ly, 4), 0.0])
                        traj_store[int(tr["trial_global_idx"])] = pts

                    results_ep.append({
                        **tr,
                        "method": "Ours — Jump-Smash",
                        "tag": tag,
                        "AHR": ahr, "HR": vh, "released": released, "LRS": lrs, "in_target": in_tgt,
                        "outcome": outcome, "bms_safe": bok,
                        "peak_sum12_tau_nm": round(pk, 1), "max_cont_gt230nm_ms": round(gt, 1),
                        "body_landing": bg, "robot_net_fault": rnet, "shuttle_net_contact": bnet,
                        "contact_point_m": [round(float(x), 4) for x in c_pos] if cp_ok else None,
                        "z_hit_m": round(float(c_pos[2]), 4) if vh else None,
                        "contact_time_s": round(ct, 5) if (vh and math.isfinite(ct)) else None,
                        "release_time_s": round(rt, 5) if (released and math.isfinite(rt)) else None,
                        "crossing_time_s": round(xt, 5) if math.isfinite(xt) else None,
                        "first_landing_time_s": round(lt, 5) if math.isfinite(lt) else None,
                        "theta_out_deg": round(th_deg, 2) if math.isfinite(th_deg) else None,
                        "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                        "first_landing_m": [round(lx, 3), round(ly, 3)] if land_ok else None,
                        "d_land_m": d_land,
                        "T_flight_ms": t_flight_ms,
                        "T_net_ms": t_net_ms,
                    })

            summ = summarize_episodes(results_ep, box=tbox)
            summ["config"] = {
                "tag": tag, "actor_ckpt": str(args.actor_ckpt), "serve_set": args.serve_set, "mode": args.mode,
                "contact_normal_pitch_rad": pitch_rad, "rc_event_residual_s": rc_res_s,
                "bridge_off_x": br_off_x, "bridge_off_y": br_off_y,
                "t_handoff_nom": t_ho_nom, "t_handoff_min": t_ho_min,
                "obs_delay_s": float(args.obs_delay_s), "mocap_latency_steps": int(lat_steps),
                "aero_length_m": float(args.aero_length_m), "physx_mass_kg": round(phys_mass_kg, 4),
                "target_box": tbox, "wall_s": round(time.perf_counter() - t_cfg0, 1),
            }
            sweep_summaries.append(summ)
            print(
                f"[{ci_cfg+1}/{len(run_configs)} {tag}] AHR={summ['AHR_pct']:.1f}% LRS={summ['LRS_pct']:.1f}% "
                f"InTgt={summ['in_target_n']}/{summ['n']} ({summ['in_target_pct']:.1f}%) "
                f"x={summ['LRS_x_land_m']['mean']}±{summ['LRS_x_land_m']['std']} (d={summ['LRS_d_land_m']['mean']}) "
                f"y={summ['LRS_y_land_m']['mean']}±{summ['LRS_y_land_m']['std']} "
                f"th={summ['theta_out_deg']['mean']} v={summ['v_out_mps']['mean']} "
                f"T_fl={summ['T_flight_ms']['mean']}±{summ['T_flight_ms']['std']}ms "
                f"wall={summ['config']['wall_s']}s",
                flush=True,
            )

            out_sub = args.output / tag if len(run_configs) > 1 else args.output
            out_sub.mkdir(parents=True, exist_ok=True)
            (out_sub / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
            (out_sub / "episodes.json").write_text(json.dumps({"summary": summ, "episodes": results_ep}, indent=2) + "\n")
            if args.save_traj:
                (out_sub / "trajectories_3d.json").write_text(json.dumps(traj_store) + "\n")

        if len(run_configs) > 1:
            (args.output / "sweep_summary.json").write_text(json.dumps(sweep_summaries, indent=2) + "\n")
    print(f"[DONE] Saved Ours Jump-Smash results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
