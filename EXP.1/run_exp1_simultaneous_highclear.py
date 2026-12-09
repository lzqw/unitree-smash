#!/usr/bin/env python3
"""Exp. 1 (Scheme B): Physically Self-Consistent t=0 Simultaneous Launch & Move Evaluator (16 kHz).

Strict Physical Contract (Zero Waiting, Zero Shortcuts, Zero Data Leakage):
  - At t = 0.00 s: HighClear shuttlecock launches from opponent backcourt (x in [6.01, 7.79] m)
    under locked `shuttle_physics_v2.json` (k = 0.0254423 m^-1, T_flight in [2.14, 2.36] s, mean 2.25 s)
    STRICTLY SIMULTANEOUSLY with robot starting from rest (v_0 = 0) at initial spawn p_base^(0).
  - After causal observation window `obs_delay_s` (default 0.04 s, matching real mocap EKF),
    strictly-causal RK4 flight predictor estimates remaining time tau_rem(t) = t_hit_hat - t
    from live observed (ball_pos, ball_vel) ONLY (no case ID or future simulator labels!).
  - Dual-regime causal handoff scheduler:
      * Regime A (Early arrival / settled): runs aggressive `loco_v3` + anti-windup `--sym-pi`
        toward exact takeoff anchor `p_anchor* = (0.6424, +0.0098) m`. If arrived early
        (`pos_err < 0.05 m`), PI locks pose and waits until `tau_rem(t) <= T_handoff (0.75 s)`.
      * Regime B (Far-field deadline forced handoff): keeps sprinting until latest feasible
        takeoff deadline `tau_rem(t) <= T_handoff_min (0.70 s)`, then FORCIBLY detaches `loco_v3`
        and switches into `TempoFastCrouchBridge v4` -> `Step 30 HighClear` regardless of residual
        position shortfall or velocity (except if `pos_err > d_abort (0.90 m)`, where controlled
        safe braking stop is executed and honestly recorded as miss in denominator).

Supports two evaluation modes:
  1. `--mode zone_main`: Zone A [0,0.30), Zone B [0.30,0.80), Zone C1 [0.80,1.25], Zone C2 (1.25,1.60]
     on full HighClear128 (N=128/zone, 512 total; or d0_anchor N=128) across methods.
  2. `--mode polar41`: Court-plane polar grid strictly centered on `p_anchor* = (0.6424, +0.0098) m`
     (center + 8 rays x {0.20, 0.55, 0.95, 1.25, 1.55} m + 3 near-net boundary nodes r=0.45 m)
     running the EXACT SAME 32 left-right mirror-paired HighClear serves at every legal own-half node.
     Polar angle convention (right-handed bird's-eye court view, +X up toward Net, +Y left):
       Delta_x0 = r * sin(phi),  Delta_y0 = -r * cos(phi)
       phi =  90 deg -> Near-Net Spawn (Backward Retreat, +X)
       phi = 270 deg -> Rear-Court Spawn (Forward Approach, -X)
       phi =   0 deg -> Right-Court Spawn (Left Strafe, -Y)
       phi = 180 deg -> Left-Court Spawn (Right Strafe, +Y)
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

LOCO_V3 = HERE / "final_2147kg_calibrated_champion/loco_ppo_v3_sim2real.pt"
BRIDGE_V4 = HERE / "final_2147kg_calibrated_champion/run_in_bridge_v4_2147kg.pt"
TEMPO_BRIDGE = HERE / "final_2147kg_calibrated_champion/step29_tempo_bridge_v4_champion.pt"
STEP29D_CKPT = HERE / "final_2147kg_calibrated_champion/step29d_zerowait_actor_champion.pt"
NET_SAFE_MAX_X_M = 1.195  # Head_lower +0.293 m -> max_body_x <= 1.488 m (< 1.500 m net plane)


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hw = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return [round(max(0.0, ctr - hw) * 100.0, 2), round(min(1.0, ctr + hw) * 100.0, 2)]


def build_zone_main_trials(
    hc128: list[dict[str, Any]],
    anchor_xy: tuple[float, float],
    include_c2: bool = True,
    seed: int = 20261209,
) -> list[dict[str, Any]]:
    """Build Zone A / B / C1 (/ C2) trials centered strictly on `anchor_xy`, net-safe in own half."""
    ax, ay = anchor_xy
    max_dx_net = max(0.25, min(0.50, NET_SAFE_MAX_X_M - 0.040 - ax))  # >= 4.0 cm extra clearance inside legal net bound
    zones = [
        ("zone_a_micro", "Zone A ([0, 0.30) m)", 0.020, 0.295),
        ("zone_b_approach", "Zone B ([0.30, 0.80) m)", 0.305, 0.795),
        ("zone_c1_extend", "Zone C1 ([0.80, 1.25] m)", 0.805, 1.250),
    ]
    if include_c2:
        zones.append(("zone_c2_outer", "Zone C2 ((1.25, 1.60] m)", 1.260, 1.600))

    # 4 orthogonal spawn directions relative to anchor (court-plane spawn coordinates):
    #   rear_court (270 deg): dx = -d, dy = 0   (Forward Approach)
    #   near_net   ( 90 deg): dx = +d, dy = 0   (Backward Retreat, projected onto circle if d > 0.50 m)
    #   left_court (180 deg): dx = 0,  dy = +d  (Right Strafe)
    #   right_court(  0 deg): dx = 0,  dy = -d  (Left Strafe)
    dirs = ("rear_court", "near_net", "left_court", "right_court")
    pa_idx = [i for i, c in enumerate(hc128) if c["panel"] == "A"]
    pb_idx = [i for i, c in enumerate(hc128) if c["panel"] == "B"]
    rng = np.random.default_rng(seed)
    pa_perm = rng.permutation(pa_idx).tolist()
    pb_perm = rng.permutation(pb_idx).tolist()

    trials: list[dict[str, Any]] = []
    gid = 0
    for z_idx, (zk, zl, d_lo, d_hi) in enumerate(zones):
        dir_assign: dict[int, str] = {}
        for k, ci in enumerate(pa_perm):
            dir_assign[ci] = dirs[(k // 16 + z_idx) % 4]
        for k, ci in enumerate(pb_perm):
            dir_assign[ci] = dirs[(k // 16 + z_idx) % 4]

        d_assign: dict[int, float] = {}
        for dn in dirs:
            for cell in (
                [ci for ci in pa_perm if dir_assign[ci] == dn],
                [ci for ci in pb_perm if dir_assign[ci] == dn],
            ):
                edges = np.linspace(d_lo, d_hi, len(cell) + 1)
                vals = rng.uniform(edges[:-1], edges[1:])
                rng.shuffle(vals)
                for ci, dv in zip(cell, vals):
                    d_assign[ci] = float(dv)

        sign_flip = 1.0
        for ci in range(len(hc128)):
            dn = dir_assign[ci]
            dv = d_assign[ci]
            net_proj = False
            if dn == "rear_court":
                dx, dy, phi_deg = -dv, 0.0, 270.0
            elif dn == "near_net":
                if dv <= max_dx_net:
                    dx, dy, phi_deg = +dv, 0.0, 90.0
                else:
                    dx = max_dx_net
                    dy = sign_flip * math.sqrt(max(0.0, dv * dv - dx * dx))
                    sign_flip *= -1.0
                    phi_deg = math.degrees(math.atan2(dx, -dy)) % 360.0
                    net_proj = True
            elif dn == "left_court":
                dx, dy, phi_deg = 0.0, +dv, 180.0
            elif dn == "right_court":
                dx, dy, phi_deg = 0.0, -dv, 0.0
            else:
                raise ValueError(dn)

            sx, sy = ax + dx, ay + dy
            assert sx <= NET_SAFE_MAX_X_M, f"Net-unsafe spawn x={sx}"
            trials.append({
                "trial_global_idx": gid,
                "zone_key": zk,
                "zone_label": zl,
                "case_idx": ci,
                "case_id": hc128[ci]["case_id"],
                "panel": hc128[ci]["panel"],
                "spawn_dir": dn,
                "spawn_phi_deg": round(phi_deg, 2),
                "d_xy_m": round(dv, 5),
                "delta_xy_m": [round(dx, 5), round(dy, 5)],
                "start_xy_m": [round(sx, 5), round(sy, 5)],
                "anchor_xy_m": [round(ax, 5), round(ay, 5)],
                "net_projected": net_proj,
                "net_blocked": False,
                "flight_time_s": round(float(hc128[ci]["prediction_only"]["flight_time_s"]), 4),
            })
            gid += 1
    return trials


def build_polar41_trials(
    paired32: list[dict[str, Any]],
    anchor_xy: tuple[float, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 41-node (+3 near-net boundary r=0.45m) court-plane polar grid with identical 32 mirror-paired serves.

    Returns `(sim_trials, blocked_trials)`. Nodes with `x_spawn > NET_SAFE_MAX_X_M` lie across/into
    the physical x=1.50 m badminton net plane and are returned in `blocked_trials` (0% legal reachability).
    """
    ax, ay = anchor_xy
    nodes: list[tuple[float, float]] = [(0.0, 0.0)]  # (r_m, phi_deg)
    rays = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    radii = [0.20, 0.55, 0.95, 1.25, 1.55]
    for r in radii:
        for phi in rays:
            nodes.append((r, phi))
    # Extra legal boundary samples on near-net rays (45, 90, 135 deg) so contours right up to net are dense
    r_near = round(max(0.25, min(0.45, NET_SAFE_MAX_X_M - 0.030 - ax)), 2)
    for phi in (45.0, 90.0, 135.0):
        nodes.append((r_near, phi))

    sim_trials: list[dict[str, Any]] = []
    blocked_trials: list[dict[str, Any]] = []
    gid = 0
    for ni, (r, phi) in enumerate(nodes):
        rad = math.radians(phi)
        dx = r * math.sin(rad)
        dy = -r * math.cos(rad)
        sx, sy = ax + dx, ay + dy
        blocked = sx > NET_SAFE_MAX_X_M
        zk = "center" if r == 0.0 else ("zone_a" if r < 0.30 else ("zone_b" if r < 0.80 else ("zone_c1" if r <= 1.25 else "zone_c2")))
        for si, c in enumerate(paired32):
            rec = {
                "trial_global_idx": gid,
                "node_idx": ni,
                "zone_key": zk,
                "case_idx": si,
                "case_id": c["case_id"],
                "panel": c["panel"],
                "spawn_phi_deg": phi,
                "d_xy_m": round(r, 4),
                "delta_xy_m": [round(dx, 5), round(dy, 5)],
                "start_xy_m": [round(sx, 5), round(sy, 5)],
                "anchor_xy_m": [round(ax, 5), round(ay, 5)],
                "net_projected": False,
                "net_blocked": blocked,
                "flight_time_s": round(float(c["prediction_only"]["flight_time_s"]), 4),
            }
            gid += 1
            if blocked:
                blocked_trials.append(rec)
            else:
                sim_trials.append(rec)
    return sim_trials, blocked_trials


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from highclear_trajectories import (
        build_mirror_paired_32, causal_predict_intercept_batch, convert_cases_to_highclear_batch,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["zone_main", "d0_anchor", "polar41"])
    ap.add_argument(
        "--method", required=True,
        choices=["ours_sim", "static_jump", "vendor_walk", "no_bridge_direct", "m5_2s_bridge", "step29d_unadapted"],
    )
    ap.add_argument("--actor-ckpt", type=Path, required=True, help="Step 30 HighClear actor checkpoint (or Step 29D for ablation)")
    ap.add_argument("--bridge-ckpt", type=Path, default=TEMPO_BRIDGE)
    ap.add_argument("--dt-clear", type=float, default=1.50)
    ap.add_argument("--obs-delay-s", type=float, default=0.04, help="Causal trajectory-lock observation delay (s)")
    ap.add_argument("--t-handoff-nom", type=float, default=0.755, help="Nominal handoff tau_rem for settled early arrival (s)")
    ap.add_argument("--t-handoff-min", type=float, default=0.730, help="Hard forced-deadline handoff tau_rem for far-field (s)")
    ap.add_argument("--d-abort-m", type=float, default=0.35, help="Abort blind jump & brake safely if pos_err > d_abort at deadline")
    ap.add_argument("--bridge-off-x", type=float, default=None, help="Override HighClear anchor X offset relative to bridge anchor")
    ap.add_argument("--bridge-off-y", type=float, default=0.040, help="Calibrated FastCrouchBridge dynamic Y bias compensating loco_v3 crouch roll drift (val128 C2: 81.2% AHR / 75.0% REL / 0 falls)")
    ap.add_argument("--loco-sag-x", type=float, default=0.023, help="Target X pre-compensation for loco_v3 steady-state idle sag (m)")
    ap.add_argument("--clamp-pos-err-m", type=float, default=0.08, help="FastCrouchBridge body-frame pos_err clamp (prevents far-field forced-deadline crouch trips)")
    ap.add_argument("--include-c2", action="store_true", help="Include Zone C2 (1.25-1.60 m) in zone_main")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--physics-dt", type=float, default=6.25e-5)
    ap.add_argument("--seed", type=int, default=882072)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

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
    from move_and_jumpspike_env import TwoStageMoveAndJumpSpikeController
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

    trained = torch.load(args.actor_ckpt, map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    b_meta = torch.load(args.bridge_ckpt, map_location="cpu", weights_only=False)
    anchor_off = meta_c.get("highclear_anchor_offset_xy", [0.15, 0.00])
    anchor_dx = float(args.bridge_off_x) if args.bridge_off_x is not None else float(anchor_off[0])
    anchor_dy = float(args.bridge_off_y)
    ready_x = float(b_meta["anchor_xy_m"][0]) + anchor_dx
    # Keep physical navigation & polar spawn anchor strictly centered on base_y (0.0098 m);
    # anchor_dy (+0.040 m, calibrated on val128 C2) is applied ONLY as FastCrouchBridge dynamic roll-drift compensation!
    ready_y = float(b_meta["anchor_xy_m"][1])

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    f128, _ = fixed128_cases(contract["protocol_sha256"], args.seed)
    hc128 = convert_cases_to_highclear_batch(f128, dt_clear_s=args.dt_clear, handoff_slice_rem_s=None)

    blocked_trials: list[dict[str, Any]] = []
    if args.mode == "d0_anchor":
        serve_bank = hc128
        sim_trials = [
            {
                "trial_global_idx": ci, "zone_key": "d0_anchor", "zone_label": "Anchor (d=0)",
                "case_idx": ci, "case_id": hc128[ci]["case_id"], "panel": hc128[ci]["panel"],
                "spawn_dir": "center", "spawn_phi_deg": 0.0, "d_xy_m": 0.0,
                "delta_xy_m": [0.0, 0.0], "start_xy_m": [round(ready_x, 5), round(ready_y, 5)],
                "anchor_xy_m": [round(ready_x, 5), round(ready_y, 5)],
                "net_projected": False, "net_blocked": False,
                "flight_time_s": round(float(hc128[ci]["prediction_only"]["flight_time_s"]), 4),
            }
            for ci in range(len(hc128))
        ]
    elif args.mode == "zone_main":
        serve_bank = hc128
        sim_trials = build_zone_main_trials(hc128, (ready_x, ready_y), include_c2=args.include_c2)
    else:
        serve_bank = build_mirror_paired_32(f128, dt_clear_s=args.dt_clear)
        sim_trials, blocked_trials = build_polar41_trials(serve_bank, (ready_x, ready_y))

    batch_size = min(int(args.batch_size), len(sim_trials))
    n_batches = (len(sim_trials) + batch_size - 1) // batch_size
    print(
        f"[Exp1 Simultaneous HighClear 16kHz] mode={args.mode} method={args.method} "
        f"sim_trials={len(sim_trials)} blocked={len(blocked_trials)} batch={batch_size}x{n_batches} "
        f"anchor=({ready_x:.4f},{ready_y:.4f}) obs_delay={args.obs_delay_s:.2f}s "
        f"T_ho={args.t_handoff_nom:.2f}/{args.t_handoff_min:.2f}s",
        flush=True,
    )

    cfg = make_task_cfg(batch_size, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 5.60
    cfg.seed = args.seed
    cfg.sim.device = "cuda:0"
    if abs(cfg.sim.dt - 6.25e-5) < 1e-9:
        validate_sweep_contract(cfg, run_contract, None)
    apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    class TrueSimLaunchEnv(SuperMimicEnvV1, FrozenPanelEnv):
        """Launches HighClear shuttle strictly at t = 0.00 s (tick 0) simultaneously with robot start!"""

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

    init_cases = [serve_bank[sim_trials[i % len(sim_trials)]["case_idx"]] for i in range(batch_size)]
    env = TrueSimLaunchEnv(
        cfg, cases=init_cases, reset_noise=zero_panel_reset_noise(batch_size, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    assert abs(phys_mass_kg - 21.47) < 0.05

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

    def load_act(key: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(trained.get(key, trained["actor"]), strict=True)
        a.configure_approach_gate(pe["arm_preparation_seconds"]); a.eval()
        return a

    exec_actor = CausalHighZGatedDualActor(
        load_act("actor"), load_act("actor_highz_specialist"), env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
        actor_ext_hz=load_act("actor_ext_highz_specialist"), dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
        actor_lf=load_act("actor_lf_specialist"), dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )

    use_fast_bridge = args.method in ("ours_sim", "static_jump", "vendor_walk", "step29d_unadapted")
    fast_bridge = FastCrouchBridgeRunner(args.bridge_ckpt, batch_size, device) if use_fast_bridge else None

    use_vendor = (args.method == "vendor_walk")
    use_m5_bridge = (args.method == "m5_2s_bridge")
    loco_cfg = BasicLocomotionConfig(
        kp_x=3.20, kd_x=0.22, vx_max_fwd=0.95, vx_max_bwd=0.68,
        kp_y=3.20, kd_y=0.22, vy_max=0.58,
        ki_xy=(0.0 if use_vendor else 1.80), i_max_mps=0.16, i_radius_m=0.18,
        kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
        deadband_pos_m=0.008, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.08,
        walk_actor_gain=1.0,
        thigh_offset_rad=(-0.05 if use_vendor else 0.0),
        front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode="neutral",
        tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060, settle_ticks=10,
        settle_leg_blend_alpha=0.0, move_timeout_s=10.0,
        use_crouch_run_in=use_m5_bridge,
        run_in_stage_tol_pos_m=0.020, run_in_stage_tol_yaw_rad=0.045,
        run_in_stage_tol_vel_mps=0.060, run_in_stage_ticks=10,
    )
    loco = BasicLocomotionPolicy(
        batch_size, device, cfg=loco_cfg,
        locomotion_checkpoint=(None if use_vendor else LOCO_V3),
        run_in_bridge_checkpoint=(BRIDGE_V4 if use_m5_bridge else None),
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
        execution_root=exec_root,
    )
    shadow_ctrl = TwoStageMoveAndJumpSpikeController(
        locomotion_policy=loco, frozen_actor=exec_actor, frozen_guard=None,
        recovery_gate_mode=rec_mode, shadow_warmup_walk=True,
    ) if use_m5_bridge else None

    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    t0_wall = time.perf_counter()
    results_ep: list[dict[str, Any]] = []
    anchor_t = torch.tensor([ready_x, ready_y], device=device)
    bridge_off_t = torch.tensor([[anchor_dx, anchor_dy]], device=device).expand(batch_size, 2).clone()

    with torch.inference_mode():
        for bi in range(n_batches):
            b_start = bi * batch_size
            batch = sim_trials[b_start : b_start + batch_size]
            n_real = len(batch)
            padded = batch + [batch[-1]] * (batch_size - n_real)

            env.cases = [serve_bank[tr["case_idx"]] for tr in padded]
            noise = zero_panel_reset_noise(batch_size, args.seed + bi)
            tgt_xy = torch.zeros((batch_size, 2), device=device)
            tgt_yaw = torch.zeros(batch_size, device=device)
            for i, tr in enumerate(padded):
                noise["root_xy_m"][i, 0] = tr["start_xy_m"][0]
                noise["root_xy_m"][i, 1] = tr["start_xy_m"][1]
                if args.method == "static_jump":
                    # Static jump stays right at its initial spawn (zero locomotion!)
                    tgt_xy[i, 0] = tr["start_xy_m"][0] + args.loco_sag_x
                    tgt_xy[i, 1] = tr["start_xy_m"][1]
                elif use_m5_bridge:
                    # BasicLocomotionPolicy with run_in_bridge automatically subtracts bridge_ref_pos[-1] from target_xy!
                    tgt_xy[i, 0] = ready_x
                    tgt_xy[i, 1] = ready_y
                else:
                    tgt_xy[i, 0] = ready_x + args.loco_sag_x
                    tgt_xy[i, 1] = ready_y

            env.reset_noise = noise
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            bms_guard.reset(); loco.reset()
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
            aborted = torch.zeros(batch_size, dtype=torch.bool, device=device)
            jump_start_s = torch.zeros(batch_size, device=device)
            t_hit_pred = torch.full((batch_size,), float("nan"), device=device)
            pred_locked = torch.zeros(batch_size, dtype=torch.bool, device=device)

            ho_pos_err = torch.full((batch_size,), float("nan"), device=device)
            ho_vel_mps = torch.full((batch_size,), float("nan"), device=device)
            ho_tau_rem = torch.full((batch_size,), float("nan"), device=device)
            ho_mode_code = torch.zeros(batch_size, dtype=torch.long, device=device)  # 0=none,1=early_settled,2=forced_deadline,3=aborted

            cursor = len(env.rally_records)
            first_rec: dict[int, dict] = {}
            max_ticks = 460

            for tick in range(max_ticks):
                t_now = env.episode_length_buf.float() * env.step_dt
                rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
                rvel = env.robot.data.root_com_lin_vel_w[:, :2]
                pos_err = (rloc[:, :2] - anchor_t[None, :]).norm(dim=-1)
                spd_xy = rvel.norm(dim=-1)

                # Strictly causal shuttle trajectory lock at t >= obs_delay_s once ball is airborne!
                need_pred = ep0_active & (~pred_locked) & env.launch_done & (t_now >= args.obs_delay_s - 1e-6)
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

                # Dual-regime causal handoff decision:
                can_trigger = ep0_active & (~in_jump) & (~aborted) & pred_locked
                if args.method == "static_jump":
                    # Static jump triggers right at nominal tau_rem <= t_handoff_nom
                    early_fire = can_trigger & (tau_rem <= args.t_handoff_nom + 1e-6)
                    deadline_fire = torch.zeros_like(can_trigger)
                elif use_m5_bridge:
                    # M5 sequential 2.00 s bridge triggers at tau_rem <= 0.75 s regardless of bridge readiness
                    early_fire = can_trigger & (tau_rem <= args.t_handoff_nom + 1e-6)
                    deadline_fire = torch.zeros_like(can_trigger)
                else:
                    settled_near = (pos_err < 0.05) & (spd_xy < 0.14)
                    early_fire = can_trigger & settled_near & (tau_rem <= args.t_handoff_nom + 1e-6)
                    deadline_fire = can_trigger & (~early_fire) & (tau_rem <= args.t_handoff_min + 1e-6)

                # Safe emergency stop if still beyond physical reach (d_abort) at deadline!
                abort_now = deadline_fire & (pos_err > args.d_abort_m)
                if bool(abort_now.any()):
                    aids = torch.where(abort_now)[0]
                    aborted[aids] = True
                    ho_pos_err[aids] = pos_err[aids]
                    ho_vel_mps[aids] = spd_xy[aids]
                    ho_tau_rem[aids] = tau_rem[aids]
                    ho_mode_code[aids] = 3

                enter_now = early_fire | (deadline_fire & (~abort_now))
                if bool(enter_now.any()):
                    eids = torch.where(enter_now)[0]
                    in_jump[eids] = True
                    jump_start_s[eids] = t_now[eids]
                    ho_pos_err[eids] = pos_err[eids]
                    ho_vel_mps[eids] = spd_xy[eids]
                    ho_tau_rem[eids] = tau_rem[eids]
                    ho_mode_code[eids] = torch.where(early_fire[eids], torch.ones_like(eids), torch.full_like(eids, 2))
                    if fast_bridge is not None:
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
                    if shadow_ctrl is not None:
                        env._sm_residual_controller.reference_controller.teacher.walk.last_raw[eids] = shadow_ctrl._shadow_walk_raw[eids]

                in_move = ep0_active & (~in_jump)
                act = torch.zeros((batch_size, 18), device=device, dtype=p_obs.dtype)
                if bool(in_move.any()):
                    if shadow_ctrl is not None:
                        shadow_ctrl._update_shadow_walk_observer(env, p_obs, in_move)
                    # Before obs_delay_s OR after safe abort: hold upright cleanly at current xy (v_cmd=0)
                    hold_cur = (~pred_locked) | aborted
                    eff_tgt_xy = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)
                    prev_arm_cmd = torch.where(
                        loco.arm_cmd_init[:, None], loco.last_arm_cmd,
                        default_q[12:][None, :].expand(batch_size, -1),
                    ).clone()
                    m_act, _ = loco.act(
                        public_obs=p_obs, root_xy=rloc[:, :2],
                        root_yaw=yaw_from_quat_wxyz(env.robot.data.root_link_quat_w),
                        target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                        default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
                    )
                    if use_m5_bridge and loco.run_in_bridge is not None:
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

                    if fast_bridge is not None:
                        done_br = fast_bridge.update_tempo_from_rc(rc, in_jump & ep0_active)
                        in_fb = in_jump & ep0_active & (~done_br)
                        in_act = in_jump & ep0_active & done_br
                    else:
                        in_fb = torch.zeros(batch_size, dtype=torch.bool, device=device)
                        in_act = in_jump & ep0_active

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
                        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
                        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
                        j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
                    else:
                        _ = env._sm_residual_controller.base.action({"policy": jobs}, default_q, limits)
                        update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235)
                        j_act = act.clone()

                    if bool(in_fb.any()):
                        br_act = fast_bridge.step_action(env, default_q, limits, active_mask=in_fb, anchor_offset_xy=bridge_off_t, clamp_pos_err_m=args.clamp_pos_err_m)
                        env._sm_residual_controller.mixer.reset(torch.where(in_fb)[0])
                        j_act = torch.where(in_fb[:, None], br_act, j_act)
                    act = torch.where(in_jump[:, None], j_act, act)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"]
                bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)

                for rec in env.rally_records[cursor:]:
                    ln = int(rec["env_id"])
                    if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec; ep0_active[ln] = False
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

            mode_names = {0: "none", 1: "early_settled", 2: "forced_deadline", 3: "aborted_unreachable"}
            for i in range(n_real):
                tr = batch[i]
                raw = first_rec[i]
                sr = score_terminal_episode(raw, scoring_rel)
                ss = score_terminal_episode(raw, scoring_str)
                pk = float(bms_guard.peak_sum12_nm[i].item())
                gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
                ahr = bool(ss["qualified_airborne_string_contact"])
                tsr_s = bool(ss["ball_side_complete_except_recovery"])
                tsr_r = bool(sr["ball_side_complete_except_recovery"])
                rec_ok_s = bool(ss["recovery_success"] and bok)
                rec_ok_r = bool(sr["recovery_success"] and bok)
                land = raw.get("first_landing_m") or [float("nan"), float("nan")]
                v_out = raw.get("outgoing_velocity_mps") or [float("nan"), float("nan"), float("nan")]
                c_pos = raw.get("contact_point_m") or [float("nan"), float("nan"), float("nan")]
                cp_ok = all(math.isfinite(float(x)) for x in c_pos)
                vel_ok = all(math.isfinite(float(x)) for x in v_out) and bool(raw.get("released", False))
                land_ok = all(math.isfinite(float(x)) for x in land)
                bg = bool(raw["jump"].get("body_landing", False))
                rnet = bool(raw.get("robot_net_fault", False))
                bnet = bool(raw.get("shuttle_net_contact", False))
                fault_any = bool(ss.get("rally_fault", False))
                valid_hit = bool(raw.get("legal_initial_contact", False) and raw.get("string_hit", False) and cp_ok and float(c_pos[0]) < 1.50)
                v_mag = math.sqrt(sum(float(x) * float(x) for x in v_out)) if (valid_hit and vel_ok) else float("nan")
                theta_deg = math.degrees(math.atan2(float(v_out[2]), math.hypot(float(v_out[0]), float(v_out[1])))) if (valid_hit and vel_ok) else float("nan")
                # Track A Legal Return Success (LRS): legal hit, crossed net, no faults/fall, landed in singles court (x in [1.5,8.2], |y|<=2.59)
                lrs = bool(
                    valid_hit and raw.get("crossed_net", False) and (not bnet) and (not rnet)
                    and (not bg) and (not fault_any) and land_ok
                    and (1.50 <= float(land[0]) <= 8.20) and (abs(float(land[1])) <= 2.59)
                )
                results_ep.append({
                    **tr,
                    "AHR": ahr,
                    "TSR_str": tsr_s,
                    "TSR_rel": tsr_r,
                    "SRR_str": rec_ok_s,
                    "SRR_rel": rec_ok_r,
                    "CSSR_str": bool(ss["complete5"] and bok),
                    "CSSR_rel": bool(sr["complete5"] and bok),
                    "LRS": lrs,
                    "bms_safe": bok,
                    "peak_sum12_tau_nm": round(pk, 1),
                    "max_cont_gt230nm_ms": round(gt, 1),
                    "body_landing": bool(raw["jump"].get("body_landing", False)),
                    "robot_net_fault": bool(raw.get("robot_net_fault", False)),
                    "shuttle_net_contact": bool(raw.get("shuttle_net_contact", False)),
                    "first_landing_m": [round(float(land[0]), 3) if math.isfinite(land[0]) else None, round(float(land[1]), 3) if math.isfinite(land[1]) else None],
                    "z_hit_m": round(float(c_pos[2]), 4) if valid_hit else None,
                    "v_out_mps": round(v_mag, 3) if math.isfinite(v_mag) else None,
                    "theta_out_deg": round(theta_deg, 2) if math.isfinite(theta_deg) else None,
                    "handoff_pos_err_m": round(float(ho_pos_err[i].item()), 4) if math.isfinite(float(ho_pos_err[i].item())) else None,
                    "handoff_vel_mps": round(float(ho_vel_mps[i].item()), 3) if math.isfinite(float(ho_vel_mps[i].item())) else None,
                    "handoff_tau_rem_s": round(float(ho_tau_rem[i].item()), 4) if math.isfinite(float(ho_tau_rem[i].item())) else None,
                    "handoff_mode": mode_names[int(ho_mode_code[i].item())],
                })

            dt_w = time.perf_counter() - t0_wall
            b_rel = sum(r["CSSR_rel"] for r in results_ep[-n_real:])
            b_str = sum(r["CSSR_str"] for r in results_ep[-n_real:])
            print(f"  [batch {bi+1}/{n_batches}] n={n_real} CSSR_rel={b_rel}/{n_real} ({100*b_rel/n_real:.1f}%) CSSR_str={b_str}/{n_real} ({100*b_str/n_real:.1f}%) wall={dt_w:.1f}s", flush=True)

    # Append net-blocked polar trials cleanly (0% legal reachability, explicitly flagged!)
    for tr in blocked_trials:
        results_ep.append({
            **tr,
            "AHR": False, "TSR_str": False, "TSR_rel": False, "SRR_str": False, "SRR_rel": False,
            "CSSR_str": False, "CSSR_rel": False, "LRS": False, "bms_safe": True,
            "peak_sum12_tau_nm": 0.0, "max_cont_gt230nm_ms": 0.0,
            "body_landing": False, "robot_net_fault": False, "shuttle_net_contact": False,
            "first_landing_m": [None, None], "z_hit_m": None, "v_out_mps": None, "theta_out_deg": None,
            "handoff_pos_err_m": None, "handoff_vel_mps": None, "handoff_tau_rem_s": None,
            "handoff_mode": "net_blocked",
        })

    # Summarize by zone
    def agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        def m(key: str):
            k = sum(1 for r in sub if r[key])
            return {"k": k, "n": n, "pct": round(100.0 * k / n, 2), "ci95": wilson_ci_pct(k, n)}
        perrs = [r["handoff_pos_err_m"] for r in sub if r["handoff_pos_err_m"] is not None]
        pvels = [r["handoff_vel_mps"] for r in sub if r["handoff_vel_mps"] is not None]
        zhits = [r["z_hit_m"] for r in sub if r["z_hit_m"] is not None]
        vouts = [r["v_out_mps"] for r in sub if r["v_out_mps"] is not None]
        thouts = [r["theta_out_deg"] for r in sub if r["theta_out_deg"] is not None]
        return {
            "n": n,
            "AHR": m("AHR"), "TSR_str": m("TSR_str"), "TSR_rel": m("TSR_rel"),
            "SRR_str": m("SRR_str"), "SRR_rel": m("SRR_rel"),
            "CSSR_str": m("CSSR_str"), "CSSR_rel": m("CSSR_rel"), "LRS": m("LRS"),
            "bms_safe": m("bms_safe"),
            "body_falls": sum(1 for r in sub if r["body_landing"]),
            "robot_net_faults": sum(1 for r in sub if r["robot_net_fault"]),
            "shuttle_net_hits": sum(1 for r in sub if r["shuttle_net_contact"]),
            "aborted_unreachable": sum(1 for r in sub if r["handoff_mode"] == "aborted_unreachable"),
            "mean_ho_pos_err_m": round(float(np.mean(perrs)), 4) if perrs else None,
            "mean_ho_vel_mps": round(float(np.mean(pvels)), 3) if pvels else None,
            "z_hit_m_mean": round(float(np.mean(zhits)), 3) if zhits else None,
            "v_out_mps_mean": round(float(np.mean(vouts)), 2) if vouts else None,
            "theta_out_deg_mean": round(float(np.mean(thouts)), 2) if thouts else None,
        }

    zones_present = list(dict.fromkeys(r["zone_key"] for r in results_ep))
    by_zone = {zk: agg([r for r in results_ep if r["zone_key"] == zk]) for zk in zones_present}
    # For zone_main, compute both Zone A+B+C1 (N=384) overall and all-zones overall
    abc_eps = [r for r in results_ep if r["zone_key"] in ("zone_a_micro", "zone_b_approach", "zone_c1_extend")]
    summary = {
        "schema": "exp1-simultaneous-highclear-v1",
        "mode": args.mode,
        "method": args.method,
        "actor_ckpt": str(args.actor_ckpt.resolve()),
        "bridge_ckpt": str(args.bridge_ckpt.resolve()),
        "dt_clear_s": args.dt_clear,
        "obs_delay_s": args.obs_delay_s,
        "t_handoff_nom_s": args.t_handoff_nom,
        "t_handoff_min_s": args.t_handoff_min,
        "d_abort_m": args.d_abort_m,
        "bridge_off_xy_m": [round(anchor_dx, 5), round(anchor_dy, 5)],
        "loco_sag_x_m": round(args.loco_sag_x, 5),
        "clamp_pos_err_m": round(args.clamp_pos_err_m, 5),
        "anchor_xy_m": [round(ready_x, 5), round(ready_y, 5)],
        "physics_dt_s": cfg.sim.dt,
        "physx_mass_kg": round(phys_mass_kg, 4),
        "wall_s": round(time.perf_counter() - t0_wall, 1),
        "overall_all": agg(results_ep),
        "overall_abc1_384": agg(abc_eps) if abc_eps else None,
        "by_zone": by_zone,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"method": args.method, "mode": args.mode, "episodes": results_ep}, indent=2) + "\n")

    print(f"\n=== [DONE {args.mode} / {args.method}] wall={summary['wall_s']}s ===")
    for zk in zones_present:
        z = by_zone[zk]
        print(f"  {zk:16s} (N={z['n']:3d}): AHR={z['AHR']['pct']:5.2f}% | CSSR_rel={z['CSSR_rel']['pct']:5.2f}% ({z['CSSR_rel']['k']:3d}) | CSSR_str={z['CSSR_str']['pct']:5.2f}% ({z['CSSR_str']['k']:3d}) | LRS={z['LRS']['pct']:5.2f}% | bg={z['body_falls']} rn={z['robot_net_faults']} abort={z['aborted_unreachable']} ho_err={z['mean_ho_pos_err_m']}m")
    if summary["overall_abc1_384"]:
        ov = summary["overall_abc1_384"]
        print(f"  OVERALL A+B+C1   (N={ov['n']:3d}): AHR={ov['AHR']['pct']:5.2f}% | CSSR_rel={ov['CSSR_rel']['pct']:5.2f}% {ov['CSSR_rel']['ci95']} | CSSR_str={ov['CSSR_str']['pct']:5.2f}% {ov['CSSR_str']['ci95']} | BMS={ov['bms_safe']['pct']:.1f}%")
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
