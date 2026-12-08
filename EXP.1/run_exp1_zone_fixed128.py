#!/usr/bin/env python3
"""Exp. 1 Unified Exact 16 kHz (62.5 us) Dual-Track Evaluator on Zone-FIXED128.

Evaluates each method on the exact frozen Zone-FIXED128 manifest (3 zones x 128 serves = 384 trials)
or the Zero-Offset Anchors (M0_anchors: 128 native d=0 + 128 standard 0.60m run-in d=0), computing
BOTH Track A (Cross-Modal Tactical: LRS, z_hit, theta_out, v_out, T_opp) and Track B (Jump-Smash
Control Funnel: AHR, TSR_str/rel, SRR_str/rel, CSSR_str/rel, BMS safety), plus temporal & spatial
telemetry (T_0A, T_0B, T_jump, handoff error, max_body_x, apex Z, torque).

Zero snapshot.restore; 100% uninterrupted wrapper.reset() from tick 0; calibrated 21.4696 kg USD.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

EXP1_DIR = Path(__file__).resolve().parent
E2_ROOT = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(E2_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

PIPER_MAX_NM = [30.0, 32.0, 25.0, 12.0, 12.0, 8.0]

CHAMPION_STEP28 = E2_ROOT / "final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt"
PRIOR_STEP26J = E2_ROOT / "final_2147kg_calibrated_champion/step26j_2147kg_champion_4regime.pt"
LOCO_V3 = E2_ROOT / "final_2147kg_calibrated_champion/loco_ppo_v3_sim2real.pt"
BRIDGE_V4 = E2_ROOT / "final_2147kg_calibrated_champion/run_in_bridge_v4_2147kg.pt"


def log_line(msg: str) -> None:
    try:
        print(msg, flush=True)
    except BrokenPipeError:
        pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci_pct(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def rate(key: str) -> dict[str, Any]:
        k = sum(1 for r in rows if r[key])
        lo, hi = wilson_ci_pct(k, n)
        return {"k": k, "n": n, "pct": round(100.0 * k / n, 2), "ci95": [lo, hi]}

    def stats(vals: list[float]) -> dict[str, Any]:
        arr = [v for v in vals if v is not None and math.isfinite(v)]
        if not arr:
            return {"n": 0, "mean": None, "std": None, "median": None, "p95": None}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "n": int(len(a)),
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "median": round(float(np.median(a)), 4),
            "p95": round(float(np.percentile(a, 95)), 4),
        }

    return {
        "n": n,
        "track_b": {
            "AHR": rate("AHR"),
            "TSR_str": rate("TSR_str"),
            "TSR_rel": rate("TSR_rel"),
            "SRR_str": rate("SRR_str"),
            "SRR_rel": rate("SRR_rel"),
            "CSSR_str": rate("CSSR_str"),
            "CSSR_rel": rate("CSSR_rel"),
            "no_body_fall": rate("no_body_fall"),
            "bms_safe": rate("bms_safe"),
            "robot_net_faults": sum(1 for r in rows if r["robot_net_fault"]),
            "body_falls": sum(1 for r in rows if r["body_landing"]),
            "shuttle_net_hits": sum(1 for r in rows if r["shuttle_net_contact"]),
            "loob": sum(1 for r in rows if r["loob"]),
            "woob": sum(1 for r in rows if r["woob"]),
            "frame_hits": sum(1 for r in rows if r["frame_only_hit"]),
            "numerical_failures": sum(int(r["numerical_failures"]) for r in rows),
        },
        "track_a": {
            "LRS": rate("LRS"),
            "valid_hit": rate("valid_hit"),
            "z_hit_m": stats([r["z_hit_m"] for r in rows if r["valid_hit"]]),
            "theta_out_deg": stats([r["theta_out_deg"] for r in rows if r["valid_hit"]]),
            "v_out_mps": stats([r["v_out_mps"] for r in rows if r["valid_hit"]]),
            "T_opp_s": stats([r["T_opp_s"] for r in rows if r["LRS"]]),
        },
        "move_and_hw": {
            "move_arrived": rate("move_arrived"),
            "move_falls": sum(1 for r in rows if r["move_fall"]),
            "move_timed_out": sum(1 for r in rows if r["move_timed_out"]),
            "d_xy_m": stats([r["d_xy_m"] for r in rows]),
            "T_0A_s": stats([r["T_0A_s"] for r in rows]),
            "T_0B_s": stats([r["T_0B_s"] for r in rows]),
            "T_pre_total_s": stats([r["T_pre_total_s"] for r in rows]),
            "T_jump_s": stats([r["T_jump_s"] for r in rows if r["valid_hit"]]),
            "handoff_pos_err_cm": stats([r["handoff_pos_err_cm"] for r in rows]),
            "handoff_vel_mps": stats([r["handoff_vel_mps"] for r in rows]),
            "peak_base_z_m": stats([r["peak_base_z_m"] for r in rows]),
            "peak_racket_z_m": stats([r["peak_racket_z_m"] for r in rows]),
            "peak_sum12_tau_nm": stats([r["peak_sum12_tau_nm"] for r in rows]),
            "max_cont_gt230nm_ms": round(max(r["max_cont_gt230nm_ms"] for r in rows), 1),
            "max_body_x_move_m": round(max(r["max_body_x_move_m"] for r in rows), 4),
        },
    }


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import CHAMPION_CHECKPOINT, DEFAULT_G07_EXECUTION_ROOT, FrozenJumpSpikeGuard

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "M0_anchors",
            "M1_static_jump",
            "M2_vendor_walk_bridge",
            "M3_walk_stop_jump",
            "M3b_walk_stop_t0",
            "M4_prior_26j_bridge",
            "M5_ours_full",
        ],
    )
    parser.add_argument("--manifest", type=Path, default=EXP1_DIR / "zone_fixed128_manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physics-dt", type=float, default=6.25e-5, help="Exact 16 kHz = 6.25e-5")
    parser.add_argument("--move-timeout-s", type=float, default=10.0)
    parser.add_argument("--episode-length-s", type=float, default=18.5)
    parser.add_argument("--bridge-anchor-x", type=float, default=-0.030)
    parser.add_argument("--sym-pi", action="store_true", help="Enable anti-windup PI symmetric staging gate (eliminates directional handoff bias)")
    parser.add_argument("--ki-xy", type=float, default=1.8)
    parser.add_argument("--stage-tol-pos", type=float, default=0.020)
    parser.add_argument("--stage-tol-vel", type=float, default=0.060)
    parser.add_argument("--stage-ticks", type=int, default=10)
    parser.add_argument("--slice-start", type=int, default=0, help="Optional trial slice start index")
    parser.add_argument("--slice-end", type=int, default=0, help="Optional trial slice end index (0=all)")
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--smoke-n", type=int, default=0, help="If >0, run only first N trials per zone for fast smoke test")
    parser.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg,
        resolve_task_contract,
        validate_sweep_contract,
        zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)

    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd,
        apply_robot_usd_override,
        compute_causal_height_adaptive_push,
        configure_env_actuators,
        resolve_robot_usd_override,
        update_leg_pd_and_calf_effort,
    )
    from move_and_jumpspike_env import (
        PHASE_JUMP_SPIKE,
        PHASE_MOVE,
        TwoStageMoveAndJumpSpikeController,
        build_move_and_jumpspike_env_class,
        make_clock_aligned_jump_obs,
    )
    from takeoff_planner import OptimalTakeoffPlanner, TakeoffPlan

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    # Resolve method configuration
    method_specs = {
        "M0_anchors": {
            "label": "Zero-Offset Anchors (d=0: Native + 0.60m Bridge)",
            "policy_ckpt": CHAMPION_STEP28,
            "loco_ckpt": LOCO_V3,
            "bridge_ckpt": BRIDGE_V4,
            "vendor_loco": False,
            "use_bridge": True,
            "arm_slew_fix": True,
        },
        "M1_static_jump": {
            "label": "No-Move Jump (Static Takeoff from Offset)",
            "policy_ckpt": CHAMPION_STEP28,
            "loco_ckpt": LOCO_V3,
            "bridge_ckpt": None,
            "vendor_loco": False,
            "use_bridge": False,
            "arm_slew_fix": True,
        },
        "M2_vendor_walk_bridge": {
            "label": "Bare-Go2 Walk (15kg Vendor) + Bridge + Jump",
            "policy_ckpt": CHAMPION_STEP28,
            "loco_ckpt": None,
            "bridge_ckpt": BRIDGE_V4,
            "vendor_loco": True,
            "use_bridge": True,
            "arm_slew_fix": True,
        },
        "M3_walk_stop_jump": {
            "label": "Decoupled Walk-Stop-Jump (loco_v3 Direct t=2s, No Bridge)",
            "policy_ckpt": CHAMPION_STEP28,
            "loco_ckpt": LOCO_V3,
            "bridge_ckpt": None,
            "vendor_loco": False,
            "use_bridge": False,
            "arm_slew_fix": True,
            "origin_t0_handoff": False,
        },
        "M3b_walk_stop_t0": {
            "label": "Decoupled Walk-Stop-to-Ready (loco_v3 -> (0,0) t=0s, No Bridge)",
            "policy_ckpt": CHAMPION_STEP28,
            "loco_ckpt": LOCO_V3,
            "bridge_ckpt": None,
            "vendor_loco": False,
            "use_bridge": False,
            "arm_slew_fix": True,
            "origin_t0_handoff": True,
        },
        "M4_prior_26j_bridge": {
            "label": "Unadapted Handoff (loco_v3 + Bridge v4 + Step 26J)",
            "policy_ckpt": PRIOR_STEP26J,
            "loco_ckpt": LOCO_V3,
            "bridge_ckpt": BRIDGE_V4,
            "vendor_loco": False,
            "use_bridge": True,
            "arm_slew_fix": True,
        },
        "M5_ours_full": {
            "label": "Ours (loco_v3 + Bridge v4 + Step 28)",
            "policy_ckpt": CHAMPION_STEP28,
            "loco_ckpt": LOCO_V3,
            "bridge_ckpt": BRIDGE_V4,
            "vendor_loco": False,
            "use_bridge": True,
            "arm_slew_fix": True,
        },
    }
    mspec = method_specs[args.method]
    policy_ckpt = Path(mspec["policy_ckpt"])

    trained = torch.load(policy_ckpt, map_location="cpu", weights_only=False)
    meta_c = (
        trained.get("metadata", {}).get("causal_highz_dual")
        or trained.get("metadata", {}).get("t2_30nm_complete5")
        or {}
    )
    hw_unlocked = bool(meta_c.get("hw_unlocked", True))
    dz_thr = float(meta_c.get("dz_thr", 0.024))
    dz_span = float(meta_c.get("dz_span", 0.085))
    hip_thigh_nm = float(meta_c.get("hip_thigh_nm", 23.5))
    hip_thigh_vel = float(meta_c.get("hip_thigh_vel", 30.0))
    base_calf_nm = float(meta_c.get("base_calf_nm", 23.5))
    calf_nm = float(meta_c.get("calf_nm", 40.5))
    calf_vel = float(meta_c.get("calf_vel", 30.0))
    push_kp = float(meta_c.get("push_kp", 31.8))
    push_kd = float(meta_c.get("push_kd", 0.44))
    push_lo = float(meta_c.get("push_local_lo", 1.04))
    push_hi = float(meta_c.get("push_local_hi", 1.21))
    anchor_x = float(args.bridge_anchor_x)

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_protocol_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract["relaxed_scoring"])
    scoring_protocol_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    policy_execution = resolve_contract(trained)[0]
    rec_mode = policy_execution["recovery_gate"]

    f128_cases, f128_identity = fixed128_cases(contract["protocol_sha256"], args.seed)
    assert len(f128_cases) == 128

    manifest = json.loads(args.manifest.read_text())
    manifest_sha = sha256_file(args.manifest)
    assert manifest["canonical_bank"]["panel_sha256"] == f128_identity["panel_sha256"]

    planner = OptimalTakeoffPlanner(
        t_handoff_init_s=2.00,
        align_yaw_to_zero=True,
        physics_config_path=exec_root / "configs/shuttle_physics_v2.json",
    )

    def make_plan(native: bool, apply_anchor: bool = True) -> TakeoffPlan:
        t_hi = 0.0 if native else 2.00
        p = planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=t_hi)
        ax = anchor_x if (apply_anchor and not native) else 0.0
        return TakeoffPlan(
            delta_x_m=p.delta_x_m,
            delta_y_m=p.delta_y_m,
            virtual_goal_xyz_m=p.virtual_goal_xyz_m,
            optimal_takeoff_xy_m=p.optimal_takeoff_xy_m,
            move_target_xy_m=(p.move_target_xy_m[0] + ax, p.move_target_xy_m[1]),
            move_target_yaw_rad=p.move_target_yaw_rad,
            t_handoff_init_s=t_hi,
            predicted_intercept_xyz_m=p.predicted_intercept_xyz_m,
            predicted_flight_time_s=p.predicted_flight_time_s,
        )

    plan_nat = make_plan(True, apply_anchor=False)
    plan_mov = make_plan(False, apply_anchor=True)

    # Assemble trial list, cases, plans, reset noise, and per-lane native mask
    trials: list[dict[str, Any]] = []
    if args.method == "M0_anchors":
        nc = args.smoke_n if args.smoke_n > 0 else 128
        for mode_k, mode_lbl, is_nat in (
            ("anchor_native_d0", "Anchor: Native Takeoff (d=0 m)", True),
            ("anchor_bridge_060m", "Anchor: Standard 0.60m Run-In Bridge (d=0 m)", False),
        ):
            for ci in range(nc):
                c = f128_cases[ci]
                ip = c["prediction_only"]["intercept_position_m"]
                trials.append({
                    "trial_global_idx": len(trials),
                    "zone_key": mode_k,
                    "zone_label": mode_lbl,
                    "case_idx": ci,
                    "case_id": c["case_id"],
                    "panel": c["panel"],
                    "direction": "zero",
                    "d_xy_m": 0.0,
                    "d_ball_ready_m": round(abs(float(ip[1])), 6),
                    "start_xy_m": [0.0, 0.0],
                    "start_yaw_rad": 0.0,
                    "net_safe_circle_projected": False,
                    "intercept_xyz_m": [round(float(ip[0]), 4), round(float(ip[1]), 4), round(float(ip[2]), 4)],
                    "flight_time_s": round(float(c["prediction_only"]["flight_time_s"]), 4),
                    "is_native_lane": is_nat,
                })
    else:
        raw_trials = manifest["trials"]
        if args.slice_end > 0:
            raw_trials = raw_trials[args.slice_start : args.slice_end]
        elif args.slice_start > 0:
            raw_trials = raw_trials[args.slice_start :]
        if args.smoke_n > 0:
            picked = []
            for zk in ("zone_a_micro", "zone_b_approach", "zone_c1_extend"):
                zt = [t for t in raw_trials if t["zone_key"] == zk][: args.smoke_n]
                picked.extend(zt)
            raw_trials = picked
        is_static = (args.method == "M1_static_jump")
        for t in raw_trials:
            tr = dict(t)
            tr["is_native_lane"] = is_static
            trials.append(tr)

    total_lanes = len(trials)
    all_cases = [f128_cases[t["case_idx"]] for t in trials]
    native_mask_np = np.array([t["is_native_lane"] for t in trials], dtype=bool)
    all_plans = [
        plan_nat if (t["is_native_lane"] or mspec.get("origin_t0_handoff", False)) else plan_mov
        for t in trials
    ]
    all_noise = zero_panel_reset_noise(total_lanes, args.seed)
    for i, t in enumerate(trials):
        all_noise["root_xy_m"][i, 0] = float(t["start_xy_m"][0])
        all_noise["root_xy_m"][i, 1] = float(t["start_xy_m"][1])
        all_noise["root_yaw_rad"][i] = float(t["start_yaw_rad"])

    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 8.10 if all(native_mask_np) else float(args.episode_length_s)
    cfg.seed = int(args.seed)
    cfg.sim.device = args.physics_device
    if abs(cfg.sim.dt - 6.25e-5) < 1e-9:
        validate_sweep_contract(cfg, run_contract, None)
    usd_ov = resolve_robot_usd_override("measured_calibrated")
    active_usd = apply_robot_usd_override(cfg, usd_ov)
    max_ticks = int(round(cfg.episode_length_s / 0.01)) + 10

    MoveEnvBase = build_move_and_jumpspike_env_class()

    class Exp1ZoneEnv(MoveEnvBase):
        def _reset_idx(self, ids: torch.Tensor):
            super()._reset_idx(ids)
            if not getattr(self, "_fsm_ready", False) or ids.numel() == 0 or not hasattr(self, "native_lane"):
                return
            nat = ids[self.native_lane[ids]]
            if nat.numel():
                root_local = self.robot.data.root_link_pos_w[nat] - self.scene.env_origins[nat]
                self.phase_mode[nat] = PHASE_JUMP_SPIKE
                self.handoff_step[nat] = 0
                self.move_arrived[nat] = True
                self.move_timed_out[nat] = False
                self.move_fall[nat] = False
                self.move_duration_s[nat] = 0.0
                self.handoff_pos_err_m[nat] = 0.0
                self.handoff_yaw_err_deg[nat] = 0.0
                self.handoff_vel_mps[nat] = 0.0
                self.handoff_root_xy[nat] = root_local[:, :2]
                self.handoff_root_z[nat] = root_local[:, 2]

    env = Exp1ZoneEnv(
        cfg,
        cases=all_cases,
        reset_noise=all_noise,
        takeoff_plans=all_plans,
        skip_move_phase=False,
        jump_episode_length_s=8.0,
        goal_anchor_on_handoff=False,
        reset_history_on_handoff=bool(mspec.get("origin_t0_handoff", False)),
        residual_policy_checkpoint=source,
        g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    env.native_lane = torch.as_tensor(native_mask_np, dtype=torch.bool, device=env.device)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    assert abs(phys_mass_kg - 21.47) < 0.05

    act_state = configure_env_actuators(
        env, hw_unlocked=hw_unlocked, hip_thigh_nm=hip_thigh_nm, calf_nm=base_calf_nm,
        hip_thigh_vel=hip_thigh_vel, calf_vel=calf_vel, leg_kp=25.0, leg_kd=0.50,
    )
    ht_idx = torch.tensor(act_state["hip_thigh_ids"], device=device)
    cf_idx = torch.tensor(act_state["calf_ids"], device=device)
    arm_ids = env.joint_ids[12:]
    piper_lim_t = torch.tensor(PIPER_MAX_NM, device=device)
    rc = env._sm_residual_controller.reference_controller

    # Load 4-regime jump-spike policy
    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained["actor"], strict=True)
    if policy_execution.get("arm_preparation_seconds") is not None:
        actor.configure_approach_gate(policy_execution["arm_preparation_seconds"])
    actor.eval()
    frozen_guard = FrozenJumpSpikeGuard(actor, policy_ckpt)
    frozen_guard.verify(raise_on_mutation=True)

    exec_actor = actor
    if "actor_highz_specialist" in trained:
        actor_hz, _ = load_ppo_initialized_actor(source_path, device)
        actor_hz.load_state_dict(trained["actor_highz_specialist"], strict=True)
        actor_hz.configure_approach_gate(policy_execution["arm_preparation_seconds"])
        actor_hz.eval()
        actor_ext = None
        if "actor_ext_highz_specialist" in trained:
            actor_ext, _ = load_ppo_initialized_actor(source_path, device)
            actor_ext.load_state_dict(trained["actor_ext_highz_specialist"], strict=True)
            actor_ext.configure_approach_gate(policy_execution["arm_preparation_seconds"])
            actor_ext.eval()
        actor_lf = None
        if "actor_lf_specialist" in trained:
            actor_lf, _ = load_ppo_initialized_actor(source_path, device)
            actor_lf.load_state_dict(trained["actor_lf_specialist"], strict=True)
            actor_lf.configure_approach_gate(policy_execution["arm_preparation_seconds"])
            actor_lf.eval()
        exec_actor = CausalHighZGatedDualActor(
            actor, actor_hz, env,
            dz_gate_lo=float(meta_c.get("dz_gate_lo", dz_thr)),
            dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
            actor_ext_hz=actor_ext,
            dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)),
            dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
            actor_lf=actor_lf,
            dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)),
            dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
            fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)),
            fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
        )

    # Configure locomotion policy per method (fair calibrated gains for vendor vs loco_v3)
    if mspec["vendor_loco"]:
        loco_cfg = BasicLocomotionConfig(
            kp_x=1.60, kd_x=0.25, vx_max_fwd=0.55, vx_max_bwd=0.42,
            kp_y=1.60, kd_y=0.25, vy_max=0.38, kp_yaw=1.80, kd_yaw=0.15, wz_max=0.70,
            deadband_pos_m=0.020, deadband_yaw_rad=0.025, ramp_delay_s=0.05, ramp_duration_s=0.22,
            walk_actor_gain=0.94, thigh_offset_rad=-0.05, front_rear_thigh_bias_rad=0.0,
            calf_offset_rad=0.05, roll_hip_gain=0.0, arm_prepose_mode="neutral",
            tol_pos_m=0.035, tol_yaw_rad=0.060, tol_vel_mps=0.14, settle_ticks=12,
            settle_leg_blend_alpha=0.25, move_timeout_s=float(args.move_timeout_s),
            use_crouch_run_in=False, run_in_stage_tol_pos_m=0.042,
            run_in_stage_tol_yaw_rad=0.070, run_in_stage_tol_vel_mps=0.14, run_in_stage_ticks=6,
        )
    elif args.sym_pi:
        loco_cfg = BasicLocomotionConfig(
            kp_x=2.60, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
            kp_y=2.60, kd_y=0.25, vy_max=0.46, ki_xy=float(args.ki_xy), i_max_mps=0.18, i_radius_m=0.20,
            kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
            deadband_pos_m=0.004, deadband_yaw_rad=0.010, ramp_delay_s=0.04, ramp_duration_s=0.18,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0,
            calf_offset_rad=0.0, roll_hip_gain=0.0, arm_prepose_mode="neutral",
            tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.12, settle_ticks=12,
            settle_leg_blend_alpha=0.0, move_timeout_s=float(args.move_timeout_s),
            use_crouch_run_in=False, run_in_stage_tol_pos_m=float(args.stage_tol_pos),
            run_in_stage_tol_yaw_rad=0.030, run_in_stage_tol_vel_mps=float(args.stage_tol_vel),
            run_in_stage_ticks=int(args.stage_ticks),
        )
    else:
        loco_cfg = BasicLocomotionConfig(
            kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
            kp_y=2.40, kd_y=0.25, vy_max=0.46, kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
            deadband_pos_m=0.015, deadband_yaw_rad=0.020, ramp_delay_s=0.04, ramp_duration_s=0.18,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0,
            calf_offset_rad=0.0, roll_hip_gain=0.0, arm_prepose_mode="neutral",
            tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.12, settle_ticks=12,
            settle_leg_blend_alpha=0.0, move_timeout_s=float(args.move_timeout_s),
            use_crouch_run_in=False, run_in_stage_tol_pos_m=0.038,
            run_in_stage_tol_yaw_rad=0.060, run_in_stage_tol_vel_mps=0.12, run_in_stage_ticks=6,
        )

    loco = BasicLocomotionPolicy(
        total_lanes, device, cfg=loco_cfg,
        locomotion_checkpoint=mspec["loco_ckpt"],
        run_in_bridge_checkpoint=mspec["bridge_ckpt"],
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
        execution_root=exec_root,
    )
    env._on_reset_callback = loco.reset

    ctrl = TwoStageMoveAndJumpSpikeController(
        locomotion_policy=loco, frozen_actor=exec_actor, frozen_guard=frozen_guard,
        recovery_gate_mode=rec_mode, shadow_warmup_walk=bool(mspec["use_bridge"]),
    )

    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    ctrl.reset()
    t0 = time.perf_counter()
    obs, _ = wrapper.reset()

    ep0_active = torch.ones(total_lanes, dtype=torch.bool, device=device)
    peak_ht_tau = torch.zeros(total_lanes, device=device)
    peak_calf_tau = torch.zeros(total_lanes, device=device)
    peak_arm_ratio = torch.zeros(total_lanes, device=device)
    peak_base_z = torch.zeros(total_lanes, device=device)
    peak_racket_z = torch.zeros(total_lanes, device=device)
    max_body_x_move = torch.full((total_lanes,), -9.9, device=device)
    t_enter_0b = torch.full((total_lanes,), -1.0, device=device)
    ho_root_xy_ep0 = torch.full((total_lanes, 2), float("nan"), device=device)
    bms_guard = Go2BMS69SoCGuard(total_lanes, act_state["leg_ids"], device, dt_s=0.01)

    cursor = len(env.rally_records)
    first_rec: dict[int, dict[str, Any]] = {}

    log_line(
        f"[EXP1 {args.method}] {mspec['label']} | dt={cfg.sim.dt} | lanes={total_lanes} | "
        f"mass={phys_mass_kg:.4f}kg | timeout={args.move_timeout_s}s | ep_len={cfg.episode_length_s}s"
    )

    with torch.inference_mode():
        p_obs = obs["policy"]
        for tick in range(max_ticks):
            default_q = env._sm_residual_default
            limits = env._sm_residual_limits
            in_move = env.phase_mode == PHASE_MOVE

            if bool((in_move & ep0_active).any()):
                bx = (env.robot.data.body_link_pos_w[:, :, 0] - env.scene.env_origins[:, :1]).max(dim=-1).values
                m_mv = in_move & ep0_active
                max_body_x_move = torch.where(m_mv, torch.maximum(max_body_x_move, bx), max_body_x_move)

            move_action = torch.zeros((total_lanes, 18), device=device, dtype=p_obs.dtype)
            if bool(in_move.any()):
                ctrl._update_shadow_walk_observer(env, p_obs, in_move)
                root_local = env.robot.data.root_link_pos_w - env.scene.env_origins
                prev_arm_cmd = torch.where(
                    loco.arm_cmd_init[:, None], loco.last_arm_cmd,
                    default_q[12:][None, :].expand(total_lanes, -1),
                ).clone()
                move_action, move_info = loco.act(
                    public_obs=p_obs, root_xy=root_local[:, :2],
                    root_yaw=yaw_from_quat_wxyz(env.robot.data.root_link_quat_w),
                    target_xy=env._plan_move_target_xy, target_yaw=env._plan_move_target_yaw,
                    default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
                )
                if loco.run_in_bridge is not None and mspec["arm_slew_fix"]:
                    in_br = in_move & (loco.subphase == 1)
                    if bool(in_br.any()):
                        entered_now = in_br & ep0_active & (t_enter_0b < 0.0)
                        if bool(entered_now.any()):
                            t_enter_0b = torch.where(entered_now, torch.full_like(t_enter_0b, tick * 0.01), t_enter_0b)
                        b_idx_used = (loco.bridge_idx - 1).clamp(0, 200)
                        idx_cmd = ((b_idx_used // 2) * 2 + 2).clamp(max=200)
                        des_arm = loco.bridge_ref_arm_q[idx_cmd]
                        mstep = loco.cfg.arm_rate_limit_rad_s * loco.dt_s
                        b_arm = (prev_arm_cmd + (des_arm - prev_arm_cmd).clamp(-mstep, mstep)).clamp(limits[12:, 0], limits[12:, 1])
                        loco.last_arm_cmd = torch.where(in_br[:, None], b_arm.detach(), loco.last_arm_cmd)
                        b_n = (2.0 * (b_arm - limits[12:, 0]) / (limits[12:, 1] - limits[12:, 0]) - 1.0).clamp(-1.0, 1.0)
                        move_action = move_action.clone()
                        move_action[:, 12:] = torch.where(in_br[:, None], b_n, move_action[:, 12:])

                walk_tick = rc.teacher.walk.tick
                handoff_mask = in_move & ((move_info["settled_ready"] & ((walk_tick % 2) == 0)) | move_info["timed_out"])
                if bool(handoff_mask.any()):
                    hids = torch.where(handoff_mask)[0]
                    h_ep0 = hids[ep0_active[hids]]
                    if h_ep0.numel():
                        ho_root_xy_ep0[h_ep0] = (env.robot.data.root_link_pos_w[h_ep0, :2] - env.scene.env_origins[h_ep0, :2])
                    env.trigger_handoff(
                        hids, arrived=move_info["settled_ready"][hids],
                        timed_out=move_info["timed_out"][hids] & ~move_info["settled_ready"][hids],
                        pos_err_m=move_info["pos_err_m"][hids], yaw_err_rad=move_info["yaw_err_rad"][hids],
                        horiz_speed_mps=move_info["horiz_speed_mps"][hids],
                    )
                    if mspec["use_bridge"] and loco.run_in_bridge is not None:
                        rc.teacher.walk.last_raw[hids] = ctrl._shadow_walk_raw[hids]
                    if getattr(env, "reset_history_on_handoff", False):
                        fresh_obs = env._get_observations()["policy"]
                        p_obs = p_obs.clone()
                        p_obs[hids] = fresh_obs[hids]

            in_jump = env.phase_mode == PHASE_JUMP_SPIKE
            if bool(in_jump.any()):
                jc = env.current_jump_clock_s()
                jobs = make_clock_aligned_jump_obs(p_obs, jc, env.phase_mode, goal_time_s=env.goal_time_s)
                # Keep native lanes bit-exact to step10d; only override pre-launch phase on MOVE lanes
                pre = in_jump & (~env.native_lane) & (~env.launch_done) & (~env.observed_airborne)
                if bool(pre.any()):
                    jobs[pre, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device, dtype=jobs.dtype)
                rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
                rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
                clock_offset = torch.where(
                    in_jump, env.handoff_step.float() * env.step_dt - env._plan_t_handoff_init,
                    torch.zeros_like(env._plan_t_handoff_init),
                )
                lrt = env.rally.release_time - clock_offset
                res = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                res = torch.where(in_jump[:, None], res, torch.zeros_like(res))

                if hw_unlocked:
                    push_active = in_jump & (jc >= 2.00 - 1e-5)
                    kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                        rc, jc, active_mask=push_active,
                        dz_thr_m=dz_thr, dz_span_m=dz_span,
                        base_calf_nm=base_calf_nm, max_calf_nm=calf_nm,
                        base_kp=25.0, max_kp=push_kp, base_kd=0.50, min_kd=push_kd,
                        push_lo=push_lo, push_hi=push_hi,
                    )
                    kd_l = apply_causal_posthit_landing_settle_kd(
                        kd_l, jobs, jc, rg, lrt, meta_c, active_mask=push_active, rc=rc,
                    )
                    res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(
                        rc, jc, res, kp_l, kd_l, cf_l, meta_c, active_mask=push_active,
                    )
                    cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=base_calf_nm)
                    update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

                jump_action = env._sm_residual_controller.apply_residual(
                    {"policy": jobs}, res, default_q, limits
                ).detach()
                act = torch.where(in_jump[:, None], jump_action, move_action)
            else:
                act = move_action

            obs_n, _, _, _ = wrapper.step(act)
            p_obs = obs_n["policy"]

            m0 = ep0_active & (env.phase_mode == PHASE_JUMP_SPIKE) & (env.current_jump_clock_s() >= 2.00 - 1e-5)
            if bool(m0.any()):
                d = env.robot.data
                tau = d.applied_torque
                bms_guard.update(tau, active_mask=m0)
                peak_ht_tau = torch.where(m0, torch.maximum(peak_ht_tau, tau[:, ht_idx].abs().amax(dim=1)), peak_ht_tau)
                peak_calf_tau = torch.where(m0, torch.maximum(peak_calf_tau, tau[:, cf_idx].abs().amax(dim=1)), peak_calf_tau)
                peak_arm_ratio = torch.where(m0, torch.maximum(peak_arm_ratio, (tau[:, arm_ids].abs() / piper_lim_t[None, :]).amax(dim=1)), peak_arm_ratio)
                root_loc = d.root_link_pos_w - env.scene.env_origins
                peak_base_z = torch.where(m0, torch.maximum(peak_base_z, root_loc[:, 2]), peak_base_z)
                peak_racket_z = torch.where(m0, torch.maximum(peak_racket_z, d.body_link_pos_w[:, env.racket_body_id, 2]), peak_racket_z)

            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec
                    ep0_active[ln] = False
            cursor = len(env.rally_records)

            if (tick + 1) % 150 == 0:
                n_jump = int((env.phase_mode == PHASE_JUMP_SPIKE).sum().item())
                n_arr = int(env.move_arrived.sum().item())
                n_bg = int((env.body_ground_seen & ep0_active).sum().item())
                log_line(
                    f"  .. tick={tick+1:4d}/{max_ticks} ({time.perf_counter()-t0:6.1f}s) "
                    f"done={len(first_rec):3d}/{total_lanes} jump={n_jump:3d} arr={n_arr:3d} bg_live={n_bg:2d}"
                )
            if len(first_rec) == total_lanes:
                break

    dt_wall = time.perf_counter() - t0
    if len(first_rec) != total_lanes:
        raise RuntimeError(f"Only {len(first_rec)}/{total_lanes} lanes finished within {max_ticks} ticks")

    # Extract complete Track A + Track B + Temporal + Hardware metrics per episode
    ep_rows: list[dict[str, Any]] = []
    for i, tr in enumerate(trials):
        raw = first_rec[i]
        sr = score_terminal_episode(raw, scoring_protocol_rel)
        ss = score_terminal_episode(raw, scoring_protocol_str)

        pk_sum12 = float(bms_guard.peak_sum12_nm[i].item())
        gt230_ms = float(bms_guard.max_gt230_s[i].item()) * 1000.0
        bms_ok = (gt230_ms <= 40.0 + 1e-4) and (pk_sum12 <= 288.1)

        cp = raw.get("contact_point_m") or [float("nan")] * 3
        vel = raw.get("outgoing_velocity_mps") or [float("nan")] * 3
        land = raw.get("first_landing_m") or [float("nan")] * 2
        c_t = float(raw.get("contact_time_s", float("nan")))
        x_t = float(raw.get("crossing_time_s", float("nan")))
        l_t = float(raw.get("first_landing_time_s", float("nan")))

        cp_ok = all(math.isfinite(float(v)) for v in cp)
        vel_ok = all(math.isfinite(float(v)) for v in vel) and bool(raw.get("released", False))
        land_ok = all(math.isfinite(float(v)) for v in land)
        lx, ly = (float(land[0]), float(land[1])) if land_ok else (float("nan"), float("nan"))

        bg = bool(raw["jump"].get("body_landing", False))
        rnet = bool(raw.get("robot_net_fault", False))
        bnet = bool(raw.get("shuttle_net_contact", False))
        fault_any = bool(ss.get("rally_fault", False))

        # Track A (Cross-Modal Tactical, NO airborne requirement!)
        valid_hit = bool(raw.get("legal_initial_contact", False) and raw.get("string_hit", False) and cp_ok and float(cp[0]) < 1.50)
        z_hit = float(cp[2]) if valid_hit else None
        v_out = math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2) if (valid_hit and vel_ok) else None
        theta_out = math.degrees(math.atan2(vel[2], math.hypot(vel[0], vel[1]))) if (valid_hit and vel_ok) else None
        in_singles = land_ok and (1.50 <= lx <= 8.20) and (abs(ly) <= 2.59)
        lrs = bool(valid_hit and raw.get("crossed_net", False) and (not bnet) and (not rnet) and (not bg) and (not fault_any) and in_singles)
        t_opp = (l_t - x_t) if (lrs and math.isfinite(l_t) and math.isfinite(x_t) and (l_t - x_t) >= 0.0) else None

        # Track B (Jump-Smash Control Funnel)
        ahr = bool(ss["qualified_airborne_string_contact"])
        tsr_str = bool(ss["ball_side_complete_except_recovery"])
        tsr_rel = bool(sr["ball_side_complete_except_recovery"])
        srr_str = bool(ss["recovery_success"] and bms_ok)
        srr_rel = bool(sr["recovery_success"] and bms_ok)
        cssr_str = bool(ss["complete5"] and bms_ok)
        cssr_rel = bool(sr["complete5"] and bms_ok)
        loob = bool(ahr and (not bnet) and land_ok and lx > 4.0)
        woob = bool(ahr and (not bnet) and land_ok and abs(ly) > 1.0)
        frame_only = bool(raw.get("frame_hit", False) and not ahr)

        # Temporal breakdown
        ms = raw.get("move_stage") or {}
        t_pre = float(ms.get("move_duration_s", 0.0)) if not tr["is_native_lane"] else 0.0
        t0a_raw = float(t_enter_0b[i].item())
        if tr["is_native_lane"]:
            t_0a, t_0b = 0.0, 0.0
            launch_t_global = 2.00
        elif mspec["use_bridge"]:
            t_0a = t0a_raw if t0a_raw >= 0.0 else t_pre
            t_0b = max(0.0, t_pre - t_0a)
            launch_t_global = t_pre
        elif mspec.get("origin_t0_handoff", False):
            t_0a = t_pre
            t_0b = 2.00
            t_pre = t_0a + t_0b
            launch_t_global = t_pre
        else:
            t_0a, t_0b = t_pre, 0.0
            launch_t_global = t_pre
        t_jump_act = (c_t - launch_t_global) if (valid_hit and math.isfinite(c_t) and (c_t - launch_t_global) > 0.0) else None

        ho_err_m = float(ms.get("handoff_pos_err_m", 0.0))
        ho_vel = float(ms.get("handoff_vel_mps", 0.0))
        ho_yaw = float(ms.get("handoff_yaw_err_deg", 0.0))

        ep_rows.append({
            "trial_global_idx": tr["trial_global_idx"],
            "zone_key": tr["zone_key"],
            "zone_label": tr["zone_label"],
            "case_idx": tr["case_idx"],
            "case_id": tr["case_id"],
            "panel": tr["panel"],
            "direction": tr["direction"],
            "direction_deg": tr.get("direction_deg", None),
            "d_xy_m": tr["d_xy_m"],
            "d_ball_ready_m": tr["d_ball_ready_m"],
            "start_xy_m": tr["start_xy_m"],
            "net_safe_circle_projected": tr["net_safe_circle_projected"],
            "AHR": ahr,
            "TSR_str": tsr_str,
            "TSR_rel": tsr_rel,
            "SRR_str": srr_str,
            "SRR_rel": srr_rel,
            "CSSR_str": cssr_str,
            "CSSR_rel": cssr_rel,
            "no_body_fall": (not bg),
            "body_landing": bg,
            "robot_net_fault": rnet,
            "shuttle_net_contact": bnet and ahr,
            "loob": loob,
            "woob": woob,
            "frame_only_hit": frame_only,
            "numerical_failures": int(raw.get("numerical_failures", 0)),
            "LRS": lrs,
            "valid_hit": valid_hit,
            "z_hit_m": round(z_hit, 4) if z_hit is not None else None,
            "theta_out_deg": round(theta_out, 2) if theta_out is not None else None,
            "v_out_mps": round(v_out, 3) if v_out is not None else None,
            "T_opp_s": round(t_opp, 4) if t_opp is not None else None,
            "first_landing_m": [round(lx, 3), round(ly, 3)] if land_ok else None,
            "move_arrived": bool(ms.get("move_arrived", True)),
            "move_timed_out": bool(ms.get("move_timed_out", False)),
            "move_fall": bool(ms.get("move_fall", False)),
            "T_0A_s": round(t_0a, 3),
            "T_0B_s": round(t_0b, 3),
            "T_pre_total_s": round(t_pre, 3),
            "T_jump_s": round(t_jump_act, 4) if t_jump_act is not None else None,
            "handoff_pos_err_cm": round(ho_err_m * 100.0, 2) if math.isfinite(ho_err_m) else None,
            "handoff_root_xy_m": [round(float(ho_root_xy_ep0[i, 0].item()), 4), round(float(ho_root_xy_ep0[i, 1].item()), 4)] if torch.isfinite(ho_root_xy_ep0[i]).all() else None,
            "handoff_yaw_err_deg": round(ho_yaw, 2) if math.isfinite(ho_yaw) else None,
            "handoff_vel_mps": round(ho_vel, 3) if math.isfinite(ho_vel) else None,
            "max_body_x_move_m": round(float(max_body_x_move[i].item()), 4) if float(max_body_x_move[i].item()) > -5.0 else 0.0,
            "peak_base_z_m": round(float(peak_base_z[i].item()), 4),
            "peak_racket_z_m": round(float(peak_racket_z[i].item()), 4),
            "peak_sum12_tau_nm": round(pk_sum12, 1),
            "max_cont_gt230nm_ms": round(gt230_ms, 1),
            "bms_safe": bms_ok,
        })

    # Aggregate by zone, direction, panel, and overall
    all_dir_keys = list(dict.fromkeys(r["direction"] for r in ep_rows))
    zone_keys = list(dict.fromkeys(r["zone_key"] for r in ep_rows))
    by_zone = {}
    for zk in zone_keys:
        zrows = [r for r in ep_rows if r["zone_key"] == zk]
        by_zone[zk] = {
            "overall": summarize_subset(zrows),
            "by_panel": {pnl: summarize_subset([r for r in zrows if r["panel"] == pnl]) for pnl in ("A", "B")},
            "by_direction": {
                dn: summarize_subset([r for r in zrows if r["direction"] == dn])
                for dn in all_dir_keys
                if any(r["direction"] == dn for r in zrows)
            },
        }

    overall_all = summarize_subset(ep_rows)
    by_dir_all = {
        dn: summarize_subset([r for r in ep_rows if r["direction"] == dn])
        for dn in all_dir_keys
        if any(r["direction"] == dn for r in ep_rows)
    }

    audit = frozen_guard.verify(raise_on_mutation=True)
    audit_dict = audit.to_dict() if hasattr(audit, "to_dict") else dict(audit.__dict__)
    summary = {
        "schema": "exp1-zone-fixed128-result-v1",
        "method": args.method,
        "method_label": mspec["label"],
        "policy_ckpt": str(policy_ckpt.resolve()),
        "policy_sha256": sha256_file(policy_ckpt),
        "locomotion_ckpt": str(mspec["loco_ckpt"]) if mspec["loco_ckpt"] is not None else "vendor_go2_flat_baryn20251217",
        "bridge_ckpt": str(mspec["bridge_ckpt"]) if mspec["bridge_ckpt"] is not None else None,
        "bridge_anchor_x_m": anchor_x,
        "manifest_path": str(args.manifest.resolve()),
        "manifest_sha256": manifest_sha,
        "robot_usd": active_usd,
        "robot_mass_kg": round(phys_mass_kg, 4),
        "physics_dt_s": cfg.sim.dt,
        "wall_s": round(dt_wall, 1),
        "total_trials": total_lanes,
        "v33d_disk_sha256": sha256_file(CHAMPION_CHECKPOINT),
        "frozen_weight_audit": audit_dict,
        "overall": overall_all,
        "by_zone": by_zone,
        "by_direction_all_zones": by_dir_all,
    }

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"method": args.method, "episodes": ep_rows}, indent=2) + "\n")

    log_line(f"\n=== [EXP1 {args.method} DONE in {dt_wall:.1f}s] ===")
    for zk in zone_keys:
        o = by_zone[zk]["overall"]
        tb, ta, mh = o["track_b"], o["track_a"], o["move_and_hw"]
        log_line(
            f"  {zk:20s} (N={o['n']:3d}) | AHR={tb['AHR']['pct']:5.2f}% TSR_s={tb['TSR_str']['pct']:5.2f}% "
            f"SRR_s={tb['SRR_str']['pct']:5.2f}% | CSSR_str={tb['CSSR_str']['k']:3d}/{o['n']}({tb['CSSR_str']['pct']:5.2f}%) "
            f"CSSR_rel={tb['CSSR_rel']['k']:3d}/{o['n']}({tb['CSSR_rel']['pct']:5.2f}%) | "
            f"LRS={ta['LRS']['pct']:5.2f}% z={ta['z_hit_m']['mean']}m th={ta['theta_out_deg']['mean']}deg v={ta['v_out_mps']['mean']}m/s Topp={ta['T_opp_s']['mean']}s | "
            f"arr={mh['move_arrived']['pct']:5.1f}% bg={tb['body_falls']} rnet={tb['robot_net_faults']} BMS={tb['bms_safe']['k']}/{o['n']}"
        )
    os._exit(0)


if __name__ == "__main__":
    main()
