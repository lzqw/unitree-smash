#!/usr/bin/env python3
"""Exp. 2 New: Unified 16 kHz Grounded Whole-Body Hit Evaluator for Common-Target Benchmark (L = 4.1 m).

Evaluates Grounded Whole-Body Hit (`eth_normal_hit`, full-body movement + reach + autonomous intercept timing,
maintaining effective ground support at contact) on the EXACT SAME:
  - real feathered shuttlecock serves (`L = 4.1 m`, `k = 0.243902 m^-1`, `m = 5.2 g`)
  - world-frame initial robot poses (`start_xy_m`)
  - causal observation latency (`10 ms` 1-step streaming delay + `40 ms` acquisition lock)
  - 16 kHz PhysX racket/shuttle dynamics (`dt = 6.25e-5 s`), calibrated 21.485 kg Go2+PiPER, 1.524 m net at x = 1.50 m
  - Go2 69% SoC BMS safety guard and robot/net/fall fault rules

Measures exact release-to-first-landing time `T_flight = t_first_landing - t_release` (from PhysX `release_time_s`),
ground-support foot contact count during hit, complete failure taxonomy, and optional 100 Hz 3D trajectories.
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

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
EXPERIMENTS_DIR = Path("/home/autodrive/LZQW/experiments")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
E2_DIR = EXPERIMENTS_DIR / "E2_clean_move_highjump_c5"
MOVE_ROOT = EXPERIMENTS_DIR / "move_to_takeoff_jumpspike"
FROZEN_E1 = REAL_ROOT / "champions/FROZEN_STEP32B_L41_OPTIMAL_20261222/eval_train"
for _p in (str(REAL_ROOT), str(FROZEN_E1), str(EXPERIMENTS_DIR), str(EXP1_DIR), str(E2_DIR), str(MOVE_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

NET_X_M = 1.50
NET_TOP_Z_M = 1.524
JS_SRC_CKPT = E2_DIR / "final_2147kg_calibrated_champion/step31v_downaim_4regime_champion.pt"
BRIDGE_V5_CKPT = E2_DIR / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt"
DEFAULT_ETH_CKPT = EXPERIMENTS_DIR / "eth_normal_hit/runs/champion_physx_real_L41/champion_physx_real_L41.pt"


def classify_episode_outcome(
    *,
    valid_hit: bool,
    released: bool,
    crossed_net: bool,
    shuttle_net_contact: bool,
    robot_net_fault: bool,
    body_landing: bool,
    bms_safe: bool,
    land_ok: bool,
    lx: float,
    ly: float,
    box: dict[str, float] | None,
) -> tuple[bool, bool, str]:
    """Return (lrs, in_target, mutually_exclusive_outcome)."""
    if not valid_hit:
        return False, False, "no_hit"
    if robot_net_fault or body_landing or (not bms_safe):
        return False, False, "robot_safety_fault"
    if (not released) or shuttle_net_contact or (not crossed_net):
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
        "LRS_n": len(lrs_eps),
        "LRS_pct": round(100.0 * len(lrs_eps) / max(1, n), 2),
        "in_target_n": len(tgt_eps),
        "in_target_pct": round(100.0 * len(tgt_eps) / max(1, n), 2),
        "bms_safe_n": sum(1 for e in eps if e["bms_safe"]),
        "grounded_at_hit_n": sum(1 for e in hit_eps if (e.get("feet_at_hit") or 0) >= 2),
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
    from real_shuttle_trajectories import REAL_SHUTTLE_AERO_LENGTH_M, convert_cases_to_real_highclear_batch
    from run_exp1_real_shuttle import build_zone_main_trials

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", type=str, default="grounded_eval")
    ap.add_argument("--aero-length-m", type=float, default=REAL_SHUTTLE_AERO_LENGTH_M)
    ap.add_argument("--serve-set", choices=["val128", "fixed128"], default="val128")
    ap.add_argument("--mode", choices=["d0_anchor", "zone_abc1"], default="d0_anchor")
    ap.add_argument("--val-spec", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json"))
    ap.add_argument("--dt-clear", type=float, default=1.05)
    ap.add_argument("--intercept-x", type=float, default=1.10)
    ap.add_argument("--zone-bounds", type=str, default="0.06,0.34,0.50,1.20")
    ap.add_argument("--seed", type=int, default=882072)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_ETH_CKPT)
    ap.add_argument("--aim-x", type=float, default=3.60)
    ap.add_argument("--aim-y", type=float, default=0.00)
    ap.add_argument("--goal-id", type=int, default=1)
    ap.add_argument("--z-min", type=float, default=0.78)
    ap.add_argument("--z-max", type=float, default=1.34)
    ap.add_argument("--z-sweet", type=float, default=1.25)
    ap.add_argument("--net-margin-m", type=float, default=0.30, help="Net clearance above 1.524 m passed to ballistic solver")
    ap.add_argument("--mocap-latency-steps", type=int, default=1, help="Causal observation latency in 100 Hz steps (1 = 10 ms)")
    ap.add_argument("--target-box", type=str, default=None, help="Optional x_min,x_max,y_min,y_max target box")
    ap.add_argument("--sweep-json", type=Path, default=None, help="Optional JSON list of config dicts to sweep in one launch")
    ap.add_argument("--save-traj", action="store_true", help="Record 100 Hz 3D post-release shuttle trajectories")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    import torch
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from clean_highjump_controller import Go2BMS69SoCGuard
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract
    from eth_normal_hit.config import resolve_robot_usd_path
    from eth_normal_hit.deployment_adapter import MocapNormalHitCommandPlanner
    from eth_normal_hit.eval_eth_normal_hit import load_actor_from_checkpoint
    from eth_normal_hit.models import ACT_DIM
    from eth_normal_hit.shuttle_perception import quat_inverse_rotate, quat_rotate
    from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4, full_racket_cfg

    drag_k = 1.0 / float(args.aero_length_m)
    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)
    args.output.mkdir(parents=True, exist_ok=True)

    # Resolve canonical anchor XY identically to Step 32B Jump-Smash (`base_ax + 0.144, base_ay`)
    b_meta = torch.load(BRIDGE_V5_CKPT, map_location="cpu", weights_only=False)
    ready_x = float(b_meta["anchor_xy_m"][0]) + 0.144
    ready_y = float(b_meta["anchor_xy_m"][1])

    js_ck = torch.load(JS_SRC_CKPT, map_location="cpu", weights_only=False)
    src_p = Path(js_ck["metadata"]["init_policy_checkpoint"]["path"])
    src = torch.load(src_p, map_location="cpu", weights_only=False)
    contract, _, _, _ = resolve_task_contract(src, src_p, execution_root=exec_root, root=exec_root)

    if args.serve_set == "val128":
        val256_all = json.loads(args.val_spec.read_text())["cases"]
        cases_raw = [c for c in val256_all if c["panel"] == "A"][:64] + [c for c in val256_all if c["panel"] == "B"][:64]
    else:
        cases_raw, _ = fixed128_cases(contract["protocol_sha256"], args.seed)

    hc128 = convert_cases_to_real_highclear_batch(
        cases_raw, dt_clear_s=float(args.dt_clear), handoff_slice_rem_s=None,
        drag_k=drag_k, flight_time_mode="add_dt", intercept_x_override=float(args.intercept_x),
    )

    zone_bounds = tuple(float(x.strip()) for x in args.zone_bounds.split(","))
    if args.mode == "d0_anchor":
        all_trials = [
            {
                "trial_global_idx": ci, "zone_key": "d0_anchor", "zone_label": "Anchor (d=0)",
                "case_idx": ci, "case_id": hc128[ci]["case_id"], "panel": hc128[ci]["panel"],
                "spawn_dir": "center", "spawn_phi_deg": 0.0, "d_xy_m": 0.0,
                "delta_xy_m": [0.0, 0.0], "start_xy_m": [round(ready_x, 5), round(ready_y, 5)],
                "anchor_xy_m": [round(ready_x, 5), round(ready_y, 5)],
                "flight_time_s": round(float(hc128[ci]["prediction_only"]["flight_time_s"]), 4),
            }
            for ci in range(len(hc128))
        ]
    else:
        all_trials = build_zone_main_trials(hc128, (ready_x, ready_y), include_c2=False, zone_bounds=zone_bounds)

    # Build list of configs to run
    if args.sweep_json is not None:
        run_configs = json.loads(args.sweep_json.read_text())
    else:
        tbox = None
        if args.target_box:
            xs = [float(v) for v in args.target_box.split(",")]
            tbox = {"x_min": xs[0], "x_max": xs[1], "y_min": xs[2], "y_max": xs[3]}
        run_configs = [{
            "tag": args.tag,
            "ckpt": str(args.ckpt),
            "aim_x": float(args.aim_x),
            "aim_y": float(args.aim_y),
            "goal_id": int(args.goal_id),
            "z_min": float(args.z_min),
            "z_max": float(args.z_max),
            "z_sweet": float(args.z_sweet),
            "net_margin_m": float(args.net_margin_m),
            "target_box": tbox,
        }]

    # Load first checkpoint to configure env USD & robot parameters
    actor_cache: dict[str, tuple[Any, Any]] = {}
    first_ckpt = str(run_configs[0].get("ckpt", args.ckpt))
    actor0, cfg0, _ = load_actor_from_checkpoint(Path(first_ckpt), str(device), use_ema=False)
    actor_cache[first_ckpt] = (actor0, cfg0)
    robot_usd = resolve_robot_usd_path(cfg0)

    batch_size = min(int(args.batch_size), len(all_trials))
    fr_cfg = full_racket_cfg(num_envs=batch_size, physics_dt=6.25e-5)
    fr_cfg.robot.spawn.usd_path = str(robot_usd)
    if cfg0.robot.use_badminton_ready_arm_default:
        for i, qv in enumerate(cfg0.robot.badminton_ready_arm_rad):
            fr_cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)
    fr_cfg.sim.device = str(device)
    fr_cfg.episode_length_s = 4.80
    fr_cfg.seed = int(args.seed)
    fr_cfg.drag_k_per_m = float(drag_k)

    init_cases = [hc128[i % len(hc128)] for i in range(batch_size)]
    env = FullRacketEnvV4(fr_cfg, cases=init_cases)
    env.court_config["rally_preparation_seconds"] = 0.0

    jids = list(env.joint_ids)
    all_ids = torch.arange(batch_size, dtype=torch.long, device=device)
    leg_ids = jids[:12]
    bms_guard = Go2BMS69SoCGuard(batch_size, leg_ids, device, dt_s=0.01)
    mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())

    _, foot_names_ordered = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
    sensor_names = list(env.feet_contact.body_names)
    sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ordered], dtype=torch.long, device=device)
    default_q18 = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
    limits18 = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=device).expand(batch_size, -1)

    drag_verified = False
    sweep_summaries: list[dict[str, Any]] = []

    with torch.inference_mode():
        for ci_cfg, rcfg in enumerate(run_configs):
            tag = str(rcfg["tag"])
            ckpt_s = str(rcfg.get("ckpt", args.ckpt))
            if ckpt_s not in actor_cache:
                a_i, c_i, _ = load_actor_from_checkpoint(Path(ckpt_s), str(device), use_ema=False)
                actor_cache[ckpt_s] = (a_i, c_i)
            actor, cfg = actor_cache[ckpt_s]

            # Configure exact L=4.1 m real feathered shuttlecock drag & aiming parameters
            cfg.targets.target_z_range_m = (float(rcfg.get("z_min", args.z_min)), float(rcfg.get("z_max", args.z_max)))
            cfg.targets.shuttle_physics_mode = "eth_real"
            cfg.targets.eth_aero_length_range_m = (float(args.aero_length_m), float(args.aero_length_m))
            # Allow net clearance margin tuning (`deployment_adapter` uses `net_center_top_m + 0.30`)
            net_margin = float(rcfg.get("net_margin_m", args.net_margin_m))
            cfg.targets.net_center_top_m = NET_TOP_Z_M + (net_margin - 0.30)
            cfg.mocap.mocap_latency_steps = int(args.mocap_latency_steps)
            if "swing_speed_max" in rcfg:
                cfg.targets.swing_speed_range_mps = (cfg.targets.swing_speed_range_mps[0], float(rcfg["swing_speed_max"]))
            if "pd_lag_comp_mps" in rcfg:
                cfg.targets.high_drag_pd_lag_comp_mps = float(rcfg["pd_lag_comp_mps"])

            eff = env.robot.data.joint_effort_limits.clone()
            vel = env.robot.data.joint_vel_limits.clone()
            kp = env.robot.data.joint_stiffness.clone()
            kd = env.robot.data.joint_damping.clone()
            eff[:, jids[:8]] = cfg.robot.go2_hip_thigh_effort_nm
            eff[:, jids[8:12]] = cfg.robot.go2_calf_effort_nm
            vel[:, jids[:8]] = cfg.robot.go2_hip_thigh_vel_rad_s
            vel[:, jids[8:12]] = cfg.robot.go2_calf_vel_rad_s
            kp[:, jids[:12]] = cfg.robot.go2_kp
            kd[:, jids[:12]] = cfg.robot.go2_kd
            if cfg.robot.piper_real_caps:
                eff[:, jids[12:]] = torch.tensor(cfg.robot.piper_effort_nm, device=device)[None, :]
                vel[:, jids[12:]] = torch.tensor(cfg.robot.piper_vel_rad_s, device=device)[None, :]
            kp[:, jids[12:]] = cfg.robot.piper_kp
            kd[:, jids[12:]] = cfg.robot.piper_kd
            env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_ids)
            env.robot.write_joint_velocity_limit_to_sim(vel, env_ids=all_ids)
            env.robot.write_joint_stiffness_to_sim(kp, env_ids=all_ids)
            env.robot.write_joint_damping_to_sim(kd, env_ids=all_ids)
            for act_name in ("legs", "arm"):
                act_obj = env.robot.actuators.get(act_name)
                if act_obj is None:
                    continue
                for attr, src_t in (
                    ("effort_limit_sim", eff), ("effort_limit", eff),
                    ("velocity_limit_sim", vel), ("velocity_limit", vel),
                    ("stiffness", kp), ("damping", kd),
                ):
                    buf = getattr(act_obj, attr, None)
                    if buf is not None:
                        buf.copy_(src_t[:, act_obj.joint_indices])

            scales18 = torch.cat((
                torch.full((12,), cfg.robot.leg_action_scale_rad, device=device),
                torch.full((6,), cfg.robot.arm_action_scale_rad, device=device),
            ))

            aim_x = float(rcfg.get("aim_x", args.aim_x))
            aim_y = float(rcfg.get("aim_y", args.aim_y))
            z_sweet = float(rcfg.get("z_sweet", args.z_sweet))
            goal_id = int(rcfg.get("goal_id", args.goal_id))
            tbox = rcfg.get("target_box", None)

            planner = MocapNormalHitCommandPlanner(
                batch_size, cfg,
                target_height_z_m=z_sweet,
                aim_opponent_xy_m=(aim_x, aim_y),
                device=device,
            )
            assert abs(planner.drag_k - drag_k) < 1e-12
            planner.set_tactical_goal(goal_id=goal_id, external_target_landing_xy=(aim_x, aim_y))

            results_ep: list[dict[str, Any]] = []
            traj_store: dict[int, list[list[float]]] = {}
            n_batches = (len(all_trials) + batch_size - 1) // batch_size
            t_cfg0 = time.perf_counter()

            for bi in range(n_batches):
                batch = all_trials[bi * batch_size : (bi + 1) * batch_size]
                n_real = len(batch)
                b_cases = [hc128[tr["case_idx"]] for tr in batch]
                if n_real < batch_size:
                    b_cases = b_cases + [b_cases[-1]] * (batch_size - n_real)

                env.cases = b_cases
                env.reset()
                bms_guard.reset()
                planner.reset()
                planner.set_tactical_goal(goal_id=goal_id, external_target_landing_xy=(aim_x, aim_y))

                root = env.robot.data.default_root_state.clone()
                root[:, :3] += env.scene.env_origins
                ready_arr = np.zeros((batch_size, 2), dtype=np.float32)
                for i in range(batch_size):
                    tr = batch[i] if i < n_real else batch[-1]
                    root[i, 0] = env.scene.env_origins[i, 0] + float(tr["start_xy_m"][0])
                    root[i, 1] = env.scene.env_origins[i, 1] + float(tr["start_xy_m"][1])
                    ready_arr[i] = tr["anchor_xy_m"]
                env.robot.write_root_state_to_sim(root, env_ids=all_ids)
                env.sim.forward()
                planner.set_ready_pos_xy(ready_arr)

                prev_act18 = torch.zeros((batch_size, ACT_DIM), device=device)
                active_real = torch.zeros(batch_size, dtype=torch.bool, device=device)
                active_real[:n_real] = True
                v_check_prev = None
                feet_at_hit = torch.full((batch_size,), -1, dtype=torch.long, device=device)
                airborne_at_hit = torch.zeros(batch_size, dtype=torch.bool, device=device)
                hit_logged = torch.zeros(batch_size, dtype=torch.bool, device=device)
                b_trajs: list[list[list[float]]] = [[] for _ in range(n_real)] if args.save_traj else []

                for step in range(420):
                    if (not drag_verified) and bool(env.launch_done[0]):
                        v0_now = env.shuttle.data.root_lin_vel_w[0].cpu().numpy()
                        if v_check_prev is None:
                            v_check_prev = v0_now.copy()
                        else:
                            a_meas = (v0_now - v_check_prev) / 0.01
                            v_mid = 0.5 * (v0_now + v_check_prev)
                            a_drag = a_meas - np.array([0.0, 0.0, -9.81])
                            k_meas = float(-np.dot(a_drag, v_mid) / max(np.linalg.norm(v_mid) ** 3, 1e-6))
                            print(f"  [PHYSICS AUDIT] Grounded PhysX drag k_meas={k_meas:.5f} m^-1 (target={drag_k:.5f}, L={1.0/k_meas:.2f} m)", flush=True)
                            assert abs(k_meas - drag_k) / drag_k < 0.06
                            drag_verified = True

                    now_s = env.episode_length_buf.float() * env.step_dt
                    d = env.robot.data
                    base_pos_c = d.root_pos_w - env.scene.env_origins
                    base_q = d.root_link_quat_w
                    omega_w = d.root_com_ang_vel_w
                    base_vel_w = d.root_com_lin_vel_w - torch.linalg.cross(omega_w, quat_rotate(base_q, d.body_com_pos_b[:, 0]))
                    v_b = quat_inverse_rotate(base_q, base_vel_w)
                    w_b = quat_inverse_rotate(base_q, omega_w)
                    fwd_w = quat_rotate(base_q, x_axis)
                    h_xy = fwd_w[:, :2] / fwd_w[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)

                    ee_pos_c = d.body_link_pos_w[:, env.racket_body_id] - env.scene.env_origins
                    ee_q = d.body_link_quat_w[:, env.racket_body_id]
                    ee_n_c = quat_rotate(ee_q, x_axis)
                    ee_v_c = d.body_link_lin_vel_w[:, env.racket_body_id]
                    rkt_p_b = quat_inverse_rotate(base_q, ee_pos_c - base_pos_c)
                    rkt_n_b = quat_inverse_rotate(base_q, ee_n_c)
                    rkt_v_b = quat_inverse_rotate(base_q, ee_v_c)
                    foot_c = (env.feet_contact.data.net_forces_w.norm(dim=-1)[:, sensor_foot_perm] > 1.0).float()

                    # Capture foot contact count & airborne status on first tick after contact
                    newly_hit = env.rally.had_contact & (~hit_logged)
                    if bool(newly_hit.any()):
                        feet_at_hit = torch.where(newly_hit, foot_c.sum(dim=-1).long(), feet_at_hit)
                        airborne_at_hit = torch.where(newly_hit, env.observed_airborne, airborne_at_hit)
                        hit_logged |= newly_hit

                    ball_pos_c = env.shuttle.data.root_pos_w - env.scene.env_origins
                    if args.save_traj:
                        rel_mask = env.rally.released[:n_real] & (~env.rally.ground_seen[:n_real])
                        if bool(rel_mask.any()):
                            bp_np = ball_pos_c[:n_real].cpu().numpy()
                            t_np = (env.ball_clock[:n_real] - env.rally.release_time[:n_real]).cpu().numpy()
                            for i_r in torch.where(rel_mask)[0].cpu().tolist():
                                if math.isfinite(float(t_np[i_r])) and t_np[i_r] >= -0.005:
                                    b_trajs[i_r].append([
                                        round(float(max(0.0, t_np[i_r])), 4),
                                        round(float(bp_np[i_r, 0]), 4),
                                        round(float(bp_np[i_r, 1]), 4),
                                        round(float(bp_np[i_r, 2]), 4),
                                    ])

                    ball_vis = env.ball_observation_enabled & (~env.rally.had_contact)
                    plan = planner.step(
                        dt_s=0.01, now_s=now_s, ball_pos_court=ball_pos_c, ball_present=ball_vis,
                        ball_vel_court=None, base_pos_court=base_pos_c, base_vel_xy=base_vel_w[:, :2], add_noise=False,
                    )

                    m_pres_f = plan["mocap_present"].float().unsqueeze(-1)
                    ball_p_b = quat_inverse_rotate(base_q, plan["mocap_pos_court"] - base_pos_c) * m_pres_f
                    ball_v_b = quat_inverse_rotate(base_q, plan["mocap_vel_court"]) * m_pres_f
                    vis_f = plan["has_cmd"].float().unsqueeze(-1)
                    rel_p = quat_inverse_rotate(base_q, plan["cmd_pos_court"] - ee_pos_c) * vis_f
                    cmd_n = quat_inverse_rotate(base_q, plan["cmd_normal_court"]) * vis_f
                    cmd_v = quat_inverse_rotate(base_q, plan["cmd_vel_court"]) * vis_f
                    t_rem = plan["time_to_hit_s"].clamp(-0.6, 2.5).unsqueeze(-1) * vis_f

                    actor_obs = torch.cat((
                        v_b, w_b, d.projected_gravity_b, h_xy, base_pos_c[:, :2],
                        d.joint_pos[:, env.joint_ids] - default_q18.unsqueeze(0),
                        d.joint_vel[:, env.joint_ids], prev_act18, foot_c,
                        rkt_p_b, rkt_n_b, rkt_v_b, ball_p_b, ball_v_b, m_pres_f,
                        (ball_p_b - rkt_p_b) * m_pres_f, (ball_v_b - rkt_v_b) * m_pres_f,
                        rel_p, cmd_n, cmd_v, t_rem, vis_f,
                    ), dim=-1)
                    raw = actor.mean_action(actor_obs).clamp(-cfg.robot.action_clip, cfg.robot.action_clip)
                    prev_act18.copy_(raw)
                    q_tgt = (default_q18.unsqueeze(0) + scales18.unsqueeze(0) * raw).clamp(limits18[:, 0], limits18[:, 1])
                    norm_act = 2.0 * (q_tgt - limits18[:, 0]) / (limits18[:, 1] - limits18[:, 0]).clamp_min(1e-6) - 1.0
                    env.step(norm_act.clamp(-1.0, 1.0))
                    bms_guard.update(env.robot.data.applied_torque, active_mask=active_real & env.rally.in_play)

                    if step >= 220 and bool((env.launch_done[:n_real] & (~env.rally.in_play[:n_real])).all()):
                        break

                cursor = len(env.rally_records)
                env._inside_step = True
                try:
                    env.reset_time_outs[:] = True
                    env._reset_idx(all_ids)
                finally:
                    env._inside_step = False
                recs = {int(r["env_id"]): r for r in env.rally_records[cursor:]}

                for i in range(n_real):
                    tr = batch[i]
                    r = recs[i]
                    cp = r.get("contact_point_m") or [float("nan")] * 3
                    vel_o = r.get("outgoing_velocity_mps") or [float("nan")] * 3
                    land = r.get("first_landing_m") or [float("nan")] * 2
                    ct = float(r.get("contact_time_s", float("nan")))
                    rt = float(r.get("release_time_s", float("nan")))
                    xt = float(r.get("crossing_time_s", float("nan")))
                    lt = float(r.get("first_landing_time_s", float("nan")))
                    released = bool(r.get("released", False))
                    cp_ok = all(math.isfinite(float(x)) for x in cp)
                    vel_ok = all(math.isfinite(float(x)) for x in vel_o) and released
                    land_ok = all(math.isfinite(float(x)) for x in land)
                    bg = bool(r.get("jump", {}).get("body_landing", False))
                    rn = bool(r.get("robot_net_fault", False))
                    bn = bool(r.get("shuttle_net_contact", False))
                    vh = bool(r.get("legal_initial_contact", False) and r.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
                    lx = float(land[0]) if land_ok else float("nan")
                    ly = float(land[1]) if land_ok else float("nan")
                    pk = float(bms_guard.peak_sum12_nm[i].item())
                    gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                    bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)

                    lrs, in_tgt, outcome = classify_episode_outcome(
                        valid_hit=vh, released=released, crossed_net=bool(r.get("crossed_net", False)),
                        shuttle_net_contact=bn, robot_net_fault=rn, body_landing=bg, bms_safe=bok,
                        land_ok=land_ok, lx=lx, ly=ly, box=tbox,
                    )
                    v_mag = math.sqrt(sum(float(x) ** 2 for x in vel_o)) if (vh and vel_ok) else float("nan")
                    th_deg = math.degrees(math.atan2(float(vel_o[2]), math.hypot(float(vel_o[0]), float(vel_o[1])))) if (vh and vel_ok) else float("nan")
                    t_flight_ms = round(1000.0 * (lt - rt), 2) if (lrs and math.isfinite(lt) and math.isfinite(rt) and lt >= rt) else None
                    t_net_ms = round(1000.0 * (lt - xt), 2) if (lrs and math.isfinite(lt) and math.isfinite(xt) and lt >= xt) else None
                    d_land = round(lx - NET_X_M, 3) if lrs else None
                    fh = int(feet_at_hit[i].item())

                    if args.save_traj and lrs and cp_ok and land_ok:
                        pts = [[0.0, round(float(cp[0]), 4), round(float(cp[1]), 4), round(float(cp[2]), 4)]]
                        pts.extend(b_trajs[i])
                        if t_flight_ms is not None:
                            pts.append([round(t_flight_ms / 1000.0, 4), round(lx, 4), round(ly, 4), 0.0])
                        traj_store[int(tr["trial_global_idx"])] = pts

                    results_ep.append({
                        **tr,
                        "method": "Grounded Whole-Body Hit",
                        "tag": tag,
                        "HR": vh, "released": released, "LRS": lrs, "in_target": in_tgt,
                        "outcome": outcome, "bms_safe": bok,
                        "feet_at_hit": fh if fh >= 0 else None,
                        "airborne_at_hit": bool(airborne_at_hit[i].item()) if vh else False,
                        "peak_sum12_tau_nm": round(pk, 1), "max_cont_gt230nm_ms": round(gt, 1),
                        "body_landing": bg, "robot_net_fault": rn, "shuttle_net_contact": bn,
                        "contact_point_m": [round(float(x), 4) for x in cp] if cp_ok else None,
                        "z_hit_m": round(float(cp[2]), 4) if vh else None,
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
                "tag": tag, "ckpt": ckpt_s, "serve_set": args.serve_set, "mode": args.mode,
                "aim_x": aim_x, "aim_y": aim_y, "z_sweet": z_sweet, "goal_id": goal_id,
                "net_margin_m": net_margin, "mocap_latency_steps": int(args.mocap_latency_steps),
                "aero_length_m": float(args.aero_length_m), "physx_mass_kg": round(mass_kg, 4),
                "target_box": tbox, "wall_s": round(time.perf_counter() - t_cfg0, 1),
            }
            sweep_summaries.append(summ)
            print(
                f"[{ci_cfg+1}/{len(run_configs)} {tag}] HR={summ['HR_pct']:.1f}% LRS={summ['LRS_pct']:.1f}% "
                f"InTgt={summ['in_target_n']}/{summ['n']} ({summ['in_target_pct']:.1f}%) "
                f"x={summ['LRS_x_land_m']['mean']}±{summ['LRS_x_land_m']['std']} (d={summ['LRS_d_land_m']['mean']}) "
                f"y={summ['LRS_y_land_m']['mean']}±{summ['LRS_y_land_m']['std']} "
                f"th={summ['theta_out_deg']['mean']} v={summ['v_out_mps']['mean']} "
                f"T_fl={summ['T_flight_ms']['mean']}±{summ['T_flight_ms']['std']}ms "
                f"grd={summ['grounded_at_hit_n']}/{summ['HR_n']} wall={summ['config']['wall_s']}s",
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
    print(f"[DONE] Saved Grounded Whole-Body Hit results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
