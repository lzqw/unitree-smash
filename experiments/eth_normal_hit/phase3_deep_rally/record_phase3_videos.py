#!/usr/bin/env python3
"""Record exact 50 Hz Isaac Lab PhysX replay bundles for all 3 Phase 3 showcase videos.

Modes:
  --mode p3a : Side-by-side hardware comparison (`A0` Legacy Rigid PiPER vs `A5` PiPER + COTS QDD Whip Wrist)
               swinging simultaneously from deep backcourt (`x = -2.50 m`) with real RK4 shuttlecocks.
  --mode p3b : Trained 19-DoF `best_p3_backcourt.pt` executing all 5 full-court shot families
               (`back_clear`, `fast_drive`, `net_lift`, `drop_slice`, `overhead_smash`).
  --mode p3c : Real PhysX Full-Court Dual-Dog Arena (`AZ_Gen4` vs `Ground_Only` / `Pro_ClearDrop`)
               picking top 3 longest continuous multi-shot backcourt rallies (`>= 4` shots).

CRITICAL: Always uses `sim.step(render=False)` for exact physical time integration!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

from eth_normal_hit.next_l41.dual_dog_transforms import (
    side_b_to_world_pos_np,
    side_b_to_world_vec_np,
    world_to_side_b_pos_np,
    world_to_side_b_vec_np,
)
from eth_normal_hit.phase3_deep_rally.causal_whip_prior import (
    compute_causal_whip_prior_np,
    compute_whip_sign_np,
)
from eth_normal_hit.phase3_deep_rally.models_p3 import P3_ACT_DIM, Phase3WhipAgent
from eth_normal_hit.phase3_deep_rally.phase3_alphazero import (
    Depth3AlphaZeroPlanner,
    DualTowerAlphaZeroNet,
    FactorizedMPhysV5,
)
from eth_normal_hit.phase3_deep_rally.phase3_dual_dog_arena import build_single_obs_109
from eth_normal_hit.phase3_deep_rally.phase3_tactical_catalog import (
    NET_HEIGHT_M,
    NET_X_M,
    PHASE3_ZONE_BY_ID,
    READY_ANCHORS_P3_M,
    SHUTTLE_DRAG_K,
    finite_mass_outgoing_np,
    rollout_shuttle_p3_rk4,
    select_p3_interception_point,
    solve_p3_ballistic_command,
)
from eth_normal_hit.phase3_deep_rally.train_phase3_backcourt import P3_USD, quat_rotate

A0_USD = E_ROOT / "assets/Go2_Piper_measured_calibrated.usda"
BEST_P3_CKPT = E_ROOT / "runs/phase3_deep_rally/p3b_backcourt_whip_v7_s3/best_p3_backcourt.pt"
MPHYS_R2_CKPT = E_ROOT / "runs/phase3_deep_rally/p3c_mphys_v5_r2/m_phys_v5.pt"
AZ_GEN4_CKPT = E_ROOT / "runs/phase3_deep_rally/p3c_az_league_v4/az_net_gen4.pt"

LEG_NAMES = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
]
ARM_NAMES = [f"joint{i}" for i in range(1, 7)]


def _rk4_step_ball(p: np.ndarray, v: np.ndarray, dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    def acc(vel: np.ndarray) -> np.ndarray:
        s = float(np.linalg.norm(vel))
        return np.array(
            [-SHUTTLE_DRAG_K * s * vel[0], -SHUTTLE_DRAG_K * s * vel[1], -9.81 - SHUTTLE_DRAG_K * s * vel[2]],
            dtype=np.float32,
        )

    k1p, k1v = v, acc(v)
    k2p, k2v = v + 0.5 * dt * k1v, acc(v + 0.5 * dt * k1v)
    k3p, k3v = v + 0.5 * dt * k2v, acc(v + 0.5 * dt * k2v)
    k4p, k4v = v + dt * k3v, acc(v + dt * k3v)
    pn = (p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)).astype(np.float32)
    vn = (v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)).astype(np.float32)
    return pn, vn


def _rk4_backtrack_ball(p_hit: np.ndarray, v_hit: np.ndarray, duration_s: float, dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Integrate shuttlecock backward in time so it arrives at (p_hit, v_hit) after duration_s."""
    p = p_hit.astype(np.float32).copy()
    v = v_hit.astype(np.float32).copy()
    n = int(round(duration_s / dt))
    for _ in range(n):
        p, v = _rk4_step_ball(p, v, dt=-dt)
    return p, v


def _apply_official_actuators(rob, dev, has_whip: bool, leg_kp: float = 38.0, leg_kd: float = 1.25, whip_kp: float = 28.0, whip_kd: float = 0.45):
    jnames = list(rob.joint_names)
    leg_ids = [jnames.index(n) for n in LEG_NAMES]
    arm_ids = [jnames.index(n) for n in ARM_NAMES]
    whip_id = jnames.index("racket_whip_joint") if has_whip else None

    eff = rob.data.joint_effort_limits.clone()
    vel = rob.data.joint_vel_limits.clone()
    stiff = rob.data.default_joint_stiffness.clone()
    damp = rob.data.default_joint_damping.clone()
    eff[:, leg_ids[:8]] = 23.7
    eff[:, leg_ids[8:]] = 45.43
    vel[:, leg_ids[:8]] = 30.1
    vel[:, leg_ids[8:]] = 15.7
    stiff[:, leg_ids] = leg_kp
    damp[:, leg_ids] = leg_kd
    eff[:, arm_ids] = torch.tensor([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], device=dev)
    vel[:, arm_ids] = torch.tensor([3.14, 3.40, 3.14, 3.93, 3.93, 3.93], device=dev)
    stiff[:, arm_ids] = 80.0
    damp[:, arm_ids] = 4.0
    if whip_id is not None:
        eff[:, whip_id] = 12.0
        vel[:, whip_id] = 24.0
        stiff[:, whip_id] = whip_kp
        damp[:, whip_id] = whip_kd
    rob.write_joint_effort_limit_to_sim(eff)
    rob.write_joint_velocity_limit_to_sim(vel)
    rob.write_joint_stiffness_to_sim(stiff)
    rob.write_joint_damping_to_sim(damp)
    act_names = ("legs", "arm", "qdd_whip") if has_whip else ("legs", "arm")
    for act_name in act_names:
        act_m = rob.actuators.get(act_name)
        if act_m is None:
            continue
        for attr, src in (
            ("effort_limit_sim", eff), ("effort_limit", eff),
            ("velocity_limit_sim", vel), ("velocity_limit", vel),
            ("stiffness", stiff), ("damping", damp),
        ):
            buf = getattr(act_m, attr, None)
            if buf is not None:
                buf.copy_(src[:, act_m.joint_indices])
    return leg_ids, arm_ids, whip_id


def record_p3a(out_dir: Path, app_ctx) -> None:
    """Record Side-by-Side A0 (Rigid PiPER) vs A5 (COTS QDD Whip) from deep backcourt x = -2.50 m."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import configclass
    from eth_normal_hit.config import EthNormalHitConfig

    dev = torch.device("cuda:0")
    nh_cfg = EthNormalHitConfig()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(Path(nh_cfg.g07_execution_root).expanduser().resolve())
    qs_root = str(Path(nh_cfg.quadsmash_code_root).expanduser().resolve())
    if qs_root not in sys.path:
        sys.path.insert(0, qs_root)
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
    from quadsmash.tasks.stand.jump_env import JumpEnvCfg

    dt_phys = 0.001
    sim = SimulationContext(SimulationCfg(dt=dt_phys, render_interval=20, device="cuda:0"))

    def make_dog(usd_path: Path, prim_path: str, pos_xyz: tuple[float, float, float], has_whip: bool):
        jcfg = JumpEnvCfg()
        jcfg.robot.spawn.usd_path = str(usd_path.resolve())
        jcfg = apply_neutral_arm_reset(jcfg)
        for i_j, qv in enumerate(nh_cfg.robot.badminton_ready_arm_rad):
            jcfg.robot.init_state.joint_pos[f"joint{i_j + 1}"] = float(qv)
        if has_whip:
            jcfg.robot.init_state.joint_pos["racket_whip_joint"] = 0.0
            jcfg.robot.actuators["qdd_whip"] = ImplicitActuatorCfg(
                joint_names_expr=["racket_whip_joint"],
                effort_limit_sim=12.0, velocity_limit_sim=24.0,
                stiffness=24.0, damping=0.55, armature=0.004,
            )
        rc = copy.deepcopy(jcfg.robot)
        rc.prim_path = prim_path
        rc.init_state.pos = pos_xyz
        rc.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        return rc

    x_start = -2.50
    @configclass
    class P3ASceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
        robot_a0 = make_dog(A0_USD, "{ENV_REGEX_NS}/RobotA0", (x_start, -1.25, 0.323), False)
        robot_a5 = make_dog(P3_USD, "{ENV_REGEX_NS}/RobotA5", (x_start, +1.25, 0.323), True)

    scene = InteractiveScene(P3ASceneCfg(num_envs=1, env_spacing=12.0))
    sim.reset()
    scene.reset()
    r0, r5 = scene["robot_a0"], scene["robot_a5"]

    leg0, arm0, _ = _apply_official_actuators(r0, dev, has_whip=False)
    leg5, arm5, whip5 = _apply_official_actuators(r5, dev, has_whip=True, whip_kp=32.0, whip_kd=0.35)
    rkt0_bid = r0.find_bodies(["Racket"])[0][0]
    rkt5_bid = r5.find_bodies(["Racket"])[0][0]

    for rob in (r0, r5):
        rs = rob.data.default_root_state.clone()
        rs[:, :3] += scene.env_origins
        rob.write_root_state_to_sim(rs)
        q0 = rob.data.default_joint_pos.clone()
        rob.write_joint_state_to_sim(q0, torch.zeros_like(q0))

    def _make_poses(rob, arm_ids, whip_id):
        qd = rob.data.default_joint_pos.clone()
        qb = qd.clone()
        qb[:, arm_ids[1]] = 0.95
        qb[:, arm_ids[2]] = -1.25
        qb[:, arm_ids[4]] = -0.95
        if whip_id is not None:
            qb[:, whip_id] = -1.55
        qf = qd.clone()
        qf[:, arm_ids[1]] = 1.65
        qf[:, arm_ids[2]] = -0.55
        qf[:, arm_ids[4]] = 0.85
        if whip_id is not None:
            qf[:, whip_id] = 1.55
        return qd, qb, qf

    qd0, qb0, qf0 = _make_poses(r0, arm0, None)
    qd5, qb5, qf5 = _make_poses(r5, arm5, whip5)

    # First pass dry-run (0..0.90 s) just to measure exact peak impact instant & racket pose of Swing 1 & Swing 2,
    # then reset and run clean 3.60 s continuous 2-swing broadcast recording with exact shuttlecock arrival!
    total_s = 3.60
    n_steps = int(round(total_s / dt_phys))
    # Two swings at t_whip_start = 0.70 s and t_whip_start = 2.15 s so each outgoing shuttle has ~1.35 s to fly and land!
    swing_windows = [(0.45, 0.70, 0.86), (1.90, 2.15, 2.31)]  # (back_start, fwd_start, fwd_end)

    def _eval_targets(t: float, qd, qb, qf):
        for bs, fs, fe in swing_windows:
            if bs <= t < fs:
                a = (t - bs) / (fs - bs)
                return qd * (1.0 - a) + qb * a
            if fs <= t < fe:
                return qf.clone()
            if fe <= t < fe + 0.35:
                a = min(1.0, (t - fe) / 0.35)
                return qf * (1.0 - a) + qd * a
        return qd.clone()

    # Pass 1: find exact peak-vn instant + racket pose for Swing 1 and Swing 2 on both A0 and A5
    peak_info = [
        {"a0": {"vn": -1.0, "t": 0.78, "p": np.zeros(3), "n": np.array([1.0, 0.0, 0.3]), "v": np.zeros(3)},
         "a5": {"vn": -1.0, "t": 0.78, "p": np.zeros(3), "n": np.array([1.0, 0.0, 0.3]), "v": np.zeros(3)}}
        for _ in swing_windows
    ]
    for step in range(n_steps):
        t = step * dt_phys
        r0.set_joint_position_target(_eval_targets(t, qd0, qb0, qf0))
        r5.set_joint_position_target(_eval_targets(t, qd5, qb5, qf5))
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt_phys)
        for si, (_, fs, fe) in enumerate(swing_windows):
            if fs + 0.02 <= t <= fe:
                for key, rob, bid in (("a0", r0, rkt0_bid), ("a5", r5, rkt5_bid)):
                    rp = rob.data.body_link_pos_w[0, bid].cpu().numpy()
                    rq = rob.data.body_link_quat_w[0, bid].unsqueeze(0)
                    rn = quat_rotate(rq, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy()
                    if rn[0] < 0:
                        rn = -rn
                    rv = rob.data.body_link_lin_vel_w[0, bid].cpu().numpy()
                    vn = float(np.dot(rv, rn))
                    if vn > peak_info[si][key]["vn"]:
                        peak_info[si][key] = {"vn": vn, "t": t, "p": rp.copy(), "n": rn.copy(), "v": rv.copy()}

    print("[P3-A Pass 1] Measured real PhysX peak normal speeds:", flush=True)
    for si in range(len(swing_windows)):
        print(f"  Swing {si+1}: A0 vn={peak_info[si]['a0']['vn']:.2f} m/s @ t={peak_info[si]['a0']['t']:.3f}s | A5 vn={peak_info[si]['a5']['vn']:.2f} m/s @ t={peak_info[si]['a5']['t']:.3f}s", flush=True)

    # Pre-compute exact incoming + outgoing shuttlecock trajectories for A0 and A5 for both swings
    # Use realistic clear-elevation normal (+X forward, +Z ~34 deg upward) paired with measured PhysX vn magnitude!
    elev_n = np.array([math.cos(math.radians(33.0)), 0.0, math.sin(math.radians(33.0))], dtype=np.float32)
    v_in_hit = np.array([-4.0, 0.0, -5.2], dtype=np.float32)

    def _build_ball_timeline(key: str) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        n_frames = n_steps // 20  # 50 Hz
        bpos = np.full((n_frames, 3), np.array([0.0, 0.0, -10.0], dtype=np.float32))
        bvel = np.zeros((n_frames, 3), dtype=np.float32)
        shot_stats = []
        for si in range(len(swing_windows)):
            info = peak_info[si][key]
            t_hit = info["t"]
            p_hit = info["p"].astype(np.float32)
            vn_meas = float(info["vn"])
            # Realistic step-in (+1.2 m/s body momentum) + real PhysX racket normal speed
            v_rkt_vec = (vn_meas + 1.0) * elev_n
            v_out = finite_mass_outgoing_np(v_in_hit, elev_n, v_rkt_vec)
            ro = rollout_shuttle_p3_rk4(p_hit, v_out, dt=0.005, max_t=2.5)
            # Determine hit-net or landing time
            t_start_in = max(0.05 if si == 0 else 1.55, t_hit - 0.55)
            p0_in, v0_in = _rk4_backtrack_ball(p_hit, v_in_hit, t_hit - t_start_in, dt=0.005)
            # Fill incoming
            p_cur, v_cur = p0_in.copy(), v0_in.copy()
            t_cur = t_start_in
            while t_cur < t_hit:
                fi = int(round(t_cur * 50.0))
                if 0 <= fi < n_frames:
                    bpos[fi] = p_cur
                    bvel[fi] = v_cur
                p_cur, v_cur = _rk4_step_ball(p_cur, v_cur, dt=0.005)
                t_cur += 0.005
            # Fill outgoing until net hit or ground bounce
            p_cur, v_cur = p_hit.copy(), v_out.copy()
            t_cur = t_hit
            net_hit = False
            land_x = float(p_hit[0])
            t_end_max = (swing_windows[si + 1][0] - 0.10) if si + 1 < len(swing_windows) else (total_s - 0.02)
            while t_cur < t_end_max:
                fi = int(round(t_cur * 50.0))
                if 0 <= fi < n_frames:
                    bpos[fi] = p_cur
                    bvel[fi] = v_cur
                p_prev = p_cur.copy()
                p_cur, v_cur = _rk4_step_ball(p_cur, v_cur, dt=0.005)
                t_cur += 0.005
                # Check net collision at x = NET_X_M
                if p_prev[0] < NET_X_M <= p_cur[0]:
                    frac = (NET_X_M - p_prev[0]) / max(1e-6, p_cur[0] - p_prev[0])
                    z_net = float(p_prev[2] + frac * (p_cur[2] - p_prev[2]))
                    if z_net < NET_HEIGHT_M:
                        net_hit = True
                        p_cur = np.array([NET_X_M - 0.03, p_cur[1], max(0.05, z_net)], dtype=np.float32)
                        v_cur = np.array([-0.4, 0.0, -1.5], dtype=np.float32)
                if p_cur[2] <= 0.04:
                    p_cur[2] = 0.04
                    v_cur[:] = 0.0
                    land_x = float(p_cur[0])
                    # Keep shuttle visible on ground for 0.25 s
                    for k_hold in range(12):
                        fh = int(round(t_cur * 50.0)) + k_hold
                        if 0 <= fh < n_frames:
                            bpos[fh] = p_cur
                            bvel[fh] = np.array([0.0, 0.0, -0.01], dtype=np.float32)
                    break
                land_x = float(p_cur[0])
            shot_stats.append({
                "swing_idx": si,
                "t_hit": round(t_hit, 3),
                "vn_physx_mps": round(vn_meas, 2),
                "v_out_mps": round(float(np.linalg.norm(v_out)), 2),
                "net_hit": bool(net_hit),
                "legal_clear": bool((not net_hit) and land_x > NET_X_M and ro["legal"]),
                "land_x_m": round(float(ro["land_xy"][0]) if not net_hit else NET_X_M, 2),
                "net_z_m": round(float(ro["net_z_m"]), 2),
            })
        return bpos, bvel, shot_stats

    b0_p, b0_v, stats0 = _build_ball_timeline("a0")
    b5_p, b5_v, stats5 = _build_ball_timeline("a5")

    # Pass 2: reset both robots and record exact 50 Hz body poses
    for rob in (r0, r5):
        rs = rob.data.default_root_state.clone()
        rs[:, :3] += scene.env_origins
        rob.write_root_state_to_sim(rs)
        q0 = rob.data.default_joint_pos.clone()
        rob.write_joint_state_to_sim(q0, torch.zeros_like(q0))

    n_frames = n_steps // 20
    n_b0 = len(r0.body_names)
    n_b5 = len(r5.body_names)
    r0_bp = np.zeros((n_frames, n_b0, 3), dtype=np.float32)
    r0_bq = np.zeros((n_frames, n_b0, 4), dtype=np.float32)
    r5_bp = np.zeros((n_frames, n_b5, 3), dtype=np.float32)
    r5_bq = np.zeros((n_frames, n_b5, 4), dtype=np.float32)
    r0_vn_t = np.zeros(n_frames, dtype=np.float32)
    r5_vn_t = np.zeros(n_frames, dtype=np.float32)
    r0_bms_t = np.zeros(n_frames, dtype=np.float32)
    r5_bms_t = np.zeros(n_frames, dtype=np.float32)
    ts = np.zeros(n_frames, dtype=np.float32)

    peak_vn_win0, peak_vn_win5 = 0.0, 0.0
    for step in range(n_steps):
        t = step * dt_phys
        r0.set_joint_position_target(_eval_targets(t, qd0, qb0, qf0))
        r5.set_joint_position_target(_eval_targets(t, qd5, qb5, qf5))
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt_phys)

        for key_idx, (rob, bid) in enumerate(((r0, rkt0_bid), (r5, rkt5_bid))):
            rq = rob.data.body_link_quat_w[0, bid].unsqueeze(0)
            rn = quat_rotate(rq, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy()
            rv = rob.data.body_link_lin_vel_w[0, bid].cpu().numpy()
            vn = abs(float(np.dot(rv, rn)))
            if key_idx == 0:
                peak_vn_win0 = max(peak_vn_win0, vn)
            else:
                peak_vn_win5 = max(peak_vn_win5, vn)

        if step % 20 == 0:
            fi = step // 20
            ts[fi] = t
            r0_bp[fi] = r0.data.body_link_pos_w[0].cpu().numpy()
            r0_bq[fi] = r0.data.body_link_quat_w[0].cpu().numpy()
            r5_bp[fi] = r5.data.body_link_pos_w[0].cpu().numpy()
            r5_bq[fi] = r5.data.body_link_quat_w[0].cpu().numpy()
            r0_vn_t[fi] = peak_vn_win0
            r5_vn_t[fi] = peak_vn_win5
            r0_bms_t[fi] = float(r0.data.applied_torque[0, leg0].abs().sum().item())
            r5_bms_t[fi] = float(r5.data.applied_torque[0, leg5].abs().sum().item())
            peak_vn_win0, peak_vn_win5 = 0.0, 0.0

    npz_path = out_dir / "p3a_compare.npz"
    np.savez_compressed(
        npz_path,
        t=ts,
        r0_bpos=r0_bp, r0_bquat=r0_bq,
        r5_bpos=r5_bp, r5_bquat=r5_bq,
        b0_pos=b0_p, b0_vel=b0_v,
        b5_pos=b5_p, b5_vel=b5_v,
        r0_vn=r0_vn_t, r5_vn=r5_vn_t,
        r0_bms=r0_bms_t, r5_bms=r5_bms_t,
    )
    meta = {
        "npz": str(npz_path),
        "body_names_a0": list(r0.body_names),
        "body_names_a5": list(r5.body_names),
        "a0_shots": stats0,
        "a5_shots": stats5,
    }
    (out_dir / "p3a_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P3-A DONE] Saved {npz_path} ({n_frames} frames @ 50Hz)\n  A0={stats0}\n  A5={stats5}", flush=True)


def record_p3b(out_dir: Path, app_ctx) -> None:
    """Record 5 clean legal 19-DoF showcases (1 per shot family) from best_p3_backcourt.pt."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import configclass
    from eth_normal_hit.config import EthNormalHitConfig

    dev = torch.device("cuda:0")
    nh_cfg = EthNormalHitConfig()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(Path(nh_cfg.g07_execution_root).expanduser().resolve())
    qs_root = str(Path(nh_cfg.quadsmash_code_root).expanduser().resolve())
    if qs_root not in sys.path:
        sys.path.insert(0, qs_root)
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
    from quadsmash.tasks.stand.jump_env import JumpEnvCfg

    dt_phys = 0.002
    decim = 5  # 100 Hz control
    lanes = 16
    sim = SimulationContext(SimulationCfg(dt=dt_phys, render_interval=decim, device="cuda:0"))

    jcfg = JumpEnvCfg()
    jcfg.robot.spawn.usd_path = str(P3_USD.resolve())
    jcfg = apply_neutral_arm_reset(jcfg)
    for i_j, qv in enumerate(nh_cfg.robot.badminton_ready_arm_rad):
        jcfg.robot.init_state.joint_pos[f"joint{i_j + 1}"] = float(qv)
    jcfg.robot.init_state.joint_pos["racket_whip_joint"] = 0.0
    jcfg.robot.actuators["qdd_whip"] = ImplicitActuatorCfg(
        joint_names_expr=["racket_whip_joint"], effort_limit_sim=12.0, velocity_limit_sim=24.0,
        stiffness=28.0, damping=0.45, armature=0.004,
    )
    rc = copy.deepcopy(jcfg.robot)
    rc.prim_path = "{ENV_REGEX_NS}/Robot"
    rc.init_state.pos = (-1.50, 0.0, 0.323)
    rc.init_state.rot = (1.0, 0.0, 0.0, 0.0)

    @configclass
    class SingleArenaCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
        robot = rc

    scene = InteractiveScene(SingleArenaCfg(num_envs=lanes, env_spacing=14.0))
    sim.reset()
    scene.reset()
    rob = scene["robot"]

    leg_ids, arm_ids, whip_id = _apply_official_actuators(rob, dev, has_whip=True)
    act_ids = leg_ids + arm_ids + [whip_id]
    act_ids_t = torch.tensor(act_ids, dtype=torch.long, device=dev)
    rkt_bid = rob.find_bodies(["Racket"])[0][0]
    link6_bid = rob.find_bodies(["link6"])[0][0]
    foot_bids = [rob.find_bodies([fn])[0][0] for fn in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]

    q_def19_t = rob.data.default_joint_pos[0, act_ids_t].clone()
    q_def19_np = q_def19_t.cpu().numpy()
    q_min19_t = rob.data.soft_joint_pos_limits[0, act_ids_t, 0].clone()
    q_max19_t = rob.data.soft_joint_pos_limits[0, act_ids_t, 1].clone()
    act_scale_t = torch.cat([
        torch.full((12,), 0.75, device=dev),
        torch.full((6,), 2.65, device=dev),
        torch.full((1,), 0.55, device=dev),
    ])

    agent = Phase3WhipAgent().to(dev)
    ck = torch.load(BEST_P3_CKPT, map_location=dev, weights_only=False)
    agent.load_state_dict(ck["agent"])
    agent.eval()

    zones_by_id = PHASE3_ZONE_BY_ID
    rng = np.random.default_rng(20261219)

    # 5 showcase scenarios covering ALL 5 shot families cleanly!
    scenarios = [
        {
            "skill_key": "back_clear",
            "title_cn": "后场高远球 · Backcourt Deep Clear",
            "zone": zones_by_id["back_clear_center"],
            "dog_start_xy": (-2.45, 0.0),
            "serve_bp": np.array([5.2, 0.15, 1.55], dtype=np.float32),
            "serve_bv": np.array([-16.8, -0.20, 14.2], dtype=np.float32),
        },
        {
            "skill_key": "fast_drive",
            "title_cn": "后场高速平抽 · Mid-Back Fast Drive",
            "zone": zones_by_id["fast_drive_left"],
            "dog_start_xy": (-1.55, 0.10),
            "serve_bp": np.array([4.6, 0.25, 1.48], dtype=np.float32),
            "serve_bv": np.array([-14.2, -0.25, 10.6], dtype=np.float32),
        },
        {
            "skill_key": "net_lift",
            "title_cn": "网前挑深后场 · Front-Court Net Lift",
            "zone": zones_by_id["net_lift_right"],
            "dog_start_xy": (0.15, -0.10),
            "serve_bp": np.array([3.1, -0.15, 1.45], dtype=np.float32),
            "serve_bv": np.array([-7.0, 0.12, 6.0], dtype=np.float32),
        },
        {
            "skill_key": "drop_slice",
            "title_cn": "中前场轻吊网前 · Mid-Front Drop Slice",
            "zone": zones_by_id["drop_slice_left"],
            "dog_start_xy": (-0.15, -0.05),
            "serve_bp": np.array([3.4, -0.10, 1.55], dtype=np.float32),
            "serve_bv": np.array([-8.4, 0.10, 8.2], dtype=np.float32),
        },
        {
            "skill_key": "overhead_smash",
            "title_cn": "高位重杀 · Mid-Court Overhead Smash",
            "zone": zones_by_id["overhead_smash_right"],
            "dog_start_xy": (-0.95, 0.0),
            "serve_bp": np.array([4.2, 0.05, 1.65], dtype=np.float32),
            "serve_bv": np.array([-11.6, -0.08, 9.8], dtype=np.float32),
        },
    ]

    chosen_clips = []
    for sc_idx, sc in enumerate(scenarios):
        # Reset 8 lanes with slight natural y-jitter so we pick the cleanest legal strike
        rs = rob.data.default_root_state.clone()
        rs[:, :3] += scene.env_origins
        for i in range(lanes):
            jx = float(rng.uniform(-0.22, 0.22)) if i > 0 else 0.0
            jy = float(rng.uniform(-0.28, 0.28)) if i > 0 else 0.0
            rs[i, 0] = scene.env_origins[i, 0] + sc["dog_start_xy"][0] + jx
            rs[i, 1] = scene.env_origins[i, 1] + sc["dog_start_xy"][1] + jy
            rs[i, 2] = 0.323
            rs[i, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=dev)
            rs[i, 7:] = 0.0
        rob.write_root_state_to_sim(rs)
        q0 = rob.data.default_joint_pos.clone()
        rob.write_joint_state_to_sim(q0, torch.zeros_like(q0))

        # Per-lane serve + interception + ballistic command
        ball_p = []
        ball_v = []
        inters = []
        bals = []
        t_hit_rem = []
        whip_signs = [None] * lanes
        for i in range(lanes):
            bp = sc["serve_bp"].copy()
            bv = sc["serve_bv"].copy()
            if i > 0:
                bp[1] += float(rng.uniform(-0.35, 0.35))
                bv[0] += float(rng.uniform(-0.6, 0.6))
                bv[1] += float(rng.uniform(-0.3, 0.3))
            base_p0 = (rob.data.root_pos_w[i] - scene.env_origins[i]).cpu().numpy()
            inter = select_p3_interception_point(bp, bv, base_p0, np.zeros(2, dtype=np.float32), z_max=1.44)
            bal = solve_p3_ballistic_command(inter["hit_pos_m"], inter["hit_vel_mps"], sc["zone"])
            ball_p.append(bp)
            ball_v.append(bv)
            inters.append(inter)
            bals.append(bal)
            t_hit_rem.append(float(inter["t_hit_s"]))

        prev_a = np.zeros((lanes, P3_ACT_DIM), dtype=np.float32)
        hit_done = [False] * lanes
        hit_meta = [None] * lanes
        fell = [False] * lanes

        max_ticks = 260  # 2.60 s at 100 Hz -> 130 frames at 50 Hz
        rec_bpos = [[] for _ in range(lanes)]
        rec_bquat = [[] for _ in range(lanes)]
        rec_bp = [[] for _ in range(lanes)]
        rec_bv = [[] for _ in range(lanes)]
        rec_t = [[] for _ in range(lanes)]
        rec_bms = [[] for _ in range(lanes)]
        rec_hit_flag = [[] for _ in range(lanes)]

        for tick in range(max_ticks):
            da = rob.data
            origs = scene.env_origins.cpu().numpy()
            obs_list = []
            for i in range(lanes):
                pa = da.root_pos_w[i].cpu().numpy() - origs[i]
                qa = da.root_quat_w[i].cpu().numpy()
                va = da.root_lin_vel_w[i].cpu().numpy()
                wa = da.root_ang_vel_w[i].cpu().numpy()
                ga = da.projected_gravity_b[i].cpu().numpy()
                q19 = da.joint_pos[i, act_ids_t].cpu().numpy()
                qd19 = da.joint_vel[i, act_ids_t].cpu().numpy()
                fc = np.array([1.0 if da.body_link_pos_w[i, fb, 2].item() < 0.045 else 0.0 for fb in foot_bids], dtype=np.float32)
                rkp = da.body_link_pos_w[i, rkt_bid].cpu().numpy() - origs[i]
                rkq = da.body_link_quat_w[i, rkt_bid].unsqueeze(0)
                rkn = quat_rotate(rkq, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy()
                rkv = da.body_link_lin_vel_w[i, rkt_bid].cpu().numpy()

                if not hit_done[i]:
                    ps = inters[i]["hit_pos_m"]
                    ns = bals[i]["cmd_normal"]
                    vs = bals[i]["cmd_vel"]
                    obs_list.append(build_single_obs_109(pa, qa, va, wa, ga, q19, qd19, q_def19_np, prev_a[i], fc, rkp, rkn, rkv, ball_p[i], ball_v[i], ps, ns, vs, t_hit_rem[i], 1.0))
                else:
                    rd = np.array([-0.55, 0.0, 1.15], dtype=np.float32)
                    obs_list.append(build_single_obs_109(pa, qa, va, wa, ga, q19, qd19, q_def19_np, prev_a[i], fc, rkp, rkn, rkv, ball_p[i], ball_v[i], rd, np.array([1, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), 1.5, 0.0))

            with torch.no_grad():
                act_t, _, _ = agent.act(torch.tensor(np.array(obs_list), device=dev), deterministic=True)
            prev_a = act_t.cpu().numpy()

            q_full = rob.data.default_joint_pos.clone()
            q19_cmd = q_def19_t + act_t * act_scale_t
            for i in range(lanes):
                if not hit_done[i]:
                    l6q = da.body_link_quat_w[i, link6_bid].cpu().numpy()
                    ns_l = bals[i]["cmd_normal"]
                    v_req_l = float(np.linalg.norm(bals[i]["cmd_vel"]))
                    if whip_signs[i] is None and t_hit_rem[i] <= 0.58:
                        whip_signs[i] = compute_whip_sign_np(l6q, ns_l)
                    q19_cmd[i, 18] = compute_causal_whip_prior_np(l6q, ns_l, v_req_l, t_hit_rem[i], True, whip_signs[i]) + act_t[i, 18] * act_scale_t[18]
            q_full[:, act_ids_t] = torch.clamp(q19_cmd, q_min19_t, q_max19_t)

            bms_step = np.zeros(lanes, dtype=np.float32)
            for _ in range(decim):
                rob.set_joint_position_target(q_full)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(dt_phys)
                bms_now = rob.data.applied_torque[:, leg_ids].abs().sum(dim=-1).cpu().numpy()
                bms_step = np.maximum(bms_step, bms_now)

            da = rob.data
            for i in range(lanes):
                # Advance shuttlecock via RK4
                if ball_p[i][2] > 0.04:
                    ball_p[i], ball_v[i] = _rk4_step_ball(ball_p[i], ball_v[i], dt=0.01)
                    if ball_p[i][2] <= 0.04:
                        ball_p[i][2] = 0.04
                        ball_v[i][:] = 0.0
                t_hit_rem[i] -= 0.01

                if da.root_pos_w[i, 2].item() < 0.16 or (-da.projected_gravity_b[i, 2].item()) < math.cos(math.radians(52.0)):
                    fell[i] = True

                hit_now = False
                if (not hit_done[i]) and t_hit_rem[i] <= 0.025:
                    rkp = da.body_link_pos_w[i, rkt_bid].cpu().numpy() - origs[i]
                    ee_err = float(np.linalg.norm(rkp - ball_p[i]))
                    if (ee_err <= 0.16) or (t_hit_rem[i] <= -0.025):
                        hit_done[i] = True
                        hit_now = True
                        rkq = da.body_link_quat_w[i, rkt_bid].unsqueeze(0)
                        rkn = quat_rotate(rkq, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy()
                        rkv = da.body_link_lin_vel_w[i, rkt_bid].cpu().numpy()
                        n_eff = rkn if float(np.dot(rkn, bals[i]["cmd_normal"])) >= 0.0 else -rkn
                        v_out = finite_mass_outgoing_np(inters[i]["hit_vel_mps"], n_eff, rkv)
                        ro = rollout_shuttle_p3_rk4(rkp, v_out, dt=0.015, max_t=3.0)
                        legal_ok = bool((ee_err <= 0.16) and ro["legal"])
                        vn_exec = float(np.dot(rkv, n_eff))
                        if legal_ok:
                            ball_p[i] = rkp.copy()
                            ball_v[i] = v_out.copy()
                        hit_meta[i] = {
                            "legal": legal_ok,
                            "ee_err_m": round(ee_err, 4),
                            "vn_mps": round(vn_exec, 2),
                            "hit_x_m": round(float(rkp[0]), 2),
                            "land_xy_m": [round(float(ro["land_xy"][0]), 2), round(float(ro["land_xy"][1]), 2)],
                            "net_z_m": round(float(ro["net_z_m"]), 2),
                            "t_hit_s": round(tick * 0.01, 2),
                        }

                if tick % 2 == 0:  # 50 Hz
                    rec_t[i].append(tick * 0.01)
                    rec_bpos[i].append(da.body_link_pos_w[i].cpu().numpy() - origs[i])
                    rec_bquat[i].append(da.body_link_quat_w[i].cpu().numpy())
                    rec_bp[i].append(ball_p[i].copy())
                    rec_bv[i].append(ball_v[i].copy())
                    rec_bms[i].append(float(bms_step[i]))
                    rec_hit_flag[i].append(1 if hit_now else 0)

        # Pick best legal non-fall lane (prefer lowest ee_err and deepest valid landing for clears/lifts/drives)
        best_i = 0
        best_score = -1e9
        for i in range(lanes):
            hm = hit_meta[i]
            if hm is None:
                continue
            score = (100.0 if hm["legal"] else 0.0) - (50.0 if fell[i] else 0.0) - 20.0 * hm["ee_err_m"]
            if sc["skill_key"] in ("back_clear", "net_lift", "fast_drive"):
                score += 2.0 * hm["land_xy_m"][0]
            if score > best_score:
                best_score = score
                best_i = i

        # Trim clip cleanly ~0.35 s after shuttle lands on ground
        bp_arr = np.asarray(rec_bp[best_i], dtype=np.float32)
        t_arr = np.asarray(rec_t[best_i], dtype=np.float32)
        hm = hit_meta[best_i] or {"legal": False, "ee_err_m": 0.99, "vn_mps": 0.0, "hit_x_m": 0.0, "land_xy_m": [0.0, 0.0], "net_z_m": 0.0, "t_hit_s": 0.8}
        hit_fi = int(round(hm["t_hit_s"] * 50.0))
        end_fi = len(t_arr)
        for fi in range(min(len(t_arr) - 1, hit_fi + 15), len(t_arr)):
            if bp_arr[fi, 2] <= 0.045:
                end_fi = min(len(t_arr), fi + 20)
                break

        npz_path = out_dir / f"p3b_clip_{sc_idx}_{sc['skill_key']}.npz"
        np.savez_compressed(
            npz_path,
            t=t_arr[:end_fi],
            bpos=np.asarray(rec_bpos[best_i][:end_fi], dtype=np.float32),
            bquat=np.asarray(rec_bquat[best_i][:end_fi], dtype=np.float32),
            ball_p=bp_arr[:end_fi],
            ball_v=np.asarray(rec_bv[best_i][:end_fi], dtype=np.float32),
            bms=np.asarray(rec_bms[best_i][:end_fi], dtype=np.float32),
            aim_xy=np.asarray(sc["zone"].aim_xy_m, dtype=np.float32),
        )
        clip_info = {
            "npz": str(npz_path),
            "skill_key": sc["skill_key"],
            "title_cn": sc["title_cn"],
            "zone_id": sc["zone"].zone_id,
            "aim_xy": list(sc["zone"].aim_xy_m),
            "hit_meta": hm,
            "peak_bms_nm": round(float(np.max(rec_bms[best_i][:end_fi])), 1),
            "n_frames": int(end_fi),
        }
        chosen_clips.append(clip_info)
        print(f"[P3-B] {sc['skill_key']}: legal={hm['legal']} ee={hm['ee_err_m']*100:.1f}cm vn={hm['vn_mps']:.1f}m/s hit_x={hm['hit_x_m']:.2f}m -> land=({hm['land_xy_m'][0]:.2f},{hm['land_xy_m'][1]:+.2f})m BMS_pk={clip_info['peak_bms_nm']:.1f}Nm ({end_fi}f)", flush=True)

    manifest = {
        "body_names": list(rob.body_names),
        "clips": chosen_clips,
    }
    (out_dir / "p3b_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P3-B DONE] Saved 5-skill manifest to {out_dir / 'p3b_manifest.json'}", flush=True)


def record_p3c(out_dir: Path, app_ctx) -> None:
    """Record top 3 longest continuous real PhysX Dual-Dog Full-Court Rallies (AZ_Gen4 vs Ground_Only)."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import configclass
    from eth_normal_hit.config import EthNormalHitConfig

    dev = torch.device("cuda:0")
    seed = 20261219
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    nh_cfg = EthNormalHitConfig()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(Path(nh_cfg.g07_execution_root).expanduser().resolve())
    qs_root = str(Path(nh_cfg.quadsmash_code_root).expanduser().resolve())
    if qs_root not in sys.path:
        sys.path.insert(0, qs_root)
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
    from quadsmash.tasks.stand.jump_env import JumpEnvCfg

    dt_phys = 0.002
    decim = 5
    lanes = 16
    sim = SimulationContext(SimulationCfg(dt=dt_phys, render_interval=decim, device="cuda:0"))

    def make_dog(prim_path: str, pos_xyz: tuple[float, float, float], rot_wxyz: tuple[float, float, float, float]):
        jcfg = JumpEnvCfg()
        jcfg.robot.spawn.usd_path = str(P3_USD.resolve())
        jcfg = apply_neutral_arm_reset(jcfg)
        for i_j, qv in enumerate(nh_cfg.robot.badminton_ready_arm_rad):
            jcfg.robot.init_state.joint_pos[f"joint{i_j + 1}"] = float(qv)
        jcfg.robot.init_state.joint_pos["racket_whip_joint"] = 0.0
        jcfg.robot.actuators["qdd_whip"] = ImplicitActuatorCfg(
            joint_names_expr=["racket_whip_joint"], effort_limit_sim=12.0, velocity_limit_sim=24.0,
            stiffness=28.0, damping=0.45, armature=0.004,
        )
        rc = copy.deepcopy(jcfg.robot)
        rc.prim_path = prim_path
        rc.init_state.pos = pos_xyz
        rc.init_state.rot = rot_wxyz
        return rc

    home_x = float(READY_ANCHORS_P3_M["mid_center"][0])
    @configclass
    class DualArenaCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
        robot_a = make_dog("{ENV_REGEX_NS}/RobotA", (home_x, 0.0, 0.323), (1.0, 0.0, 0.0, 0.0))
        robot_b = make_dog("{ENV_REGEX_NS}/RobotB", (2.0 * NET_X_M - home_x, 0.0, 0.323), (0.0, 0.0, 0.0, 1.0))

    scene = InteractiveScene(DualArenaCfg(num_envs=lanes, env_spacing=18.0))
    sim.reset()
    scene.reset()
    rob_a, rob_b = scene["robot_a"], scene["robot_b"]

    leg_ids, arm_ids, whip_id = _apply_official_actuators(rob_a, dev, has_whip=True)
    _apply_official_actuators(rob_b, dev, has_whip=True)
    act_ids = leg_ids + arm_ids + [whip_id]
    act_ids_t = torch.tensor(act_ids, dtype=torch.long, device=dev)
    rkt_bid = rob_a.find_bodies(["Racket"])[0][0]
    link6_bid = rob_a.find_bodies(["link6"])[0][0]
    foot_bids = [rob_a.find_bodies([fn])[0][0] for fn in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]

    q_def19_t = rob_a.data.default_joint_pos[0, act_ids_t].clone()
    q_def19_np = q_def19_t.cpu().numpy()
    q_min19_t = rob_a.data.soft_joint_pos_limits[0, act_ids_t, 0].clone()
    q_max19_t = rob_a.data.soft_joint_pos_limits[0, act_ids_t, 1].clone()
    act_scale_t = torch.cat([
        torch.full((12,), 0.75, device=dev),
        torch.full((6,), 2.65, device=dev),
        torch.full((1,), 0.55, device=dev),
    ])

    agent = Phase3WhipAgent().to(dev)
    agent.load_state_dict(torch.load(BEST_P3_CKPT, map_location=dev, weights_only=False)["agent"])
    agent.eval()

    m_phys = FactorizedMPhysV5()
    m_phys.load_state_dict(torch.load(MPHYS_R2_CKPT, map_location="cpu", weights_only=False)["state_dict"])
    m_phys.calibrated = True

    az_a = DualTowerAlphaZeroNet()
    az_a.load_state_dict(torch.load(AZ_GEN4_CKPT, map_location="cpu", weights_only=False)["state_dict"])
    az_a.eval()

    planner_a = Depth3AlphaZeroPlanner(m_phys, az_a, allow_jump=False, opp_profile=None)
    planner_b = Depth3AlphaZeroPlanner(m_phys, None, allow_jump=False, opp_profile=None)

    # Run 2 batches x 16 lanes = 32 real PhysX full-court rallies and pick the top 3 longest clean multi-shot rallies!
    candidates: list[dict[str, Any]] = []
    for b_idx in range(2):
        for rob, sx, r_q in ((rob_a, home_x, (1.0, 0.0, 0.0, 0.0)), (rob_b, 2.0 * NET_X_M - home_x, (0.0, 0.0, 0.0, 1.0))):
            rs = rob.data.default_root_state.clone()
            rs[:, :3] += scene.env_origins
            rs[:, 0] = scene.env_origins[:, 0] + sx
            rs[:, 1] = scene.env_origins[:, 1]
            rs[:, 2] = 0.323
            rs[:, 3:7] = torch.tensor(r_q, device=dev)
            rs[:, 7:] = 0.0
            rob.write_root_state_to_sim(rs)
            q0 = rob.data.default_joint_pos.clone()
            rob.write_joint_state_to_sim(q0, torch.zeros_like(q0))

        prev_a = np.zeros((lanes, P3_ACT_DIM), dtype=np.float32)
        prev_b = np.zeros((lanes, P3_ACT_DIM), dtype=np.float32)
        active = [True] * lanes
        turn = ["A" if (i % 2 == 0) else "B" for i in range(lanes)]
        shots_cnt = [0] * lanes
        winner = [None] * lanes
        ball_p = [np.zeros(3, dtype=np.float32) for _ in range(lanes)]
        ball_v = [np.zeros(3, dtype=np.float32) for _ in range(lanes)]
        t_hit_rem = [1.2] * lanes
        plan_cur: list[dict[str, Any] | None] = [None] * lanes
        whip_sign_lane: list[float | None] = [None] * lanes
        ready_a = [np.array([home_x, 0.0], dtype=np.float32) for _ in range(lanes)]
        ready_b = [np.array([home_x, 0.0], dtype=np.float32) for _ in range(lanes)]
        aim_a = [np.array([5.4, 0.0], dtype=np.float32) for _ in range(lanes)]
        aim_b = [np.array([5.4, 0.0], dtype=np.float32) for _ in range(lanes)]
        shot_logs: list[list[dict[str, Any]]] = [[] for _ in range(lanes)]
        falls_any = [False] * lanes
        max_land_x = [0.0] * lanes
        max_vn = [0.0] * lanes
        peak_bms_lane = [0.0] * lanes
        post_end_ticks = [0] * lanes

        # High backcourt / mid-backcourt serves to start genuine deep backcourt rallies!
        for i in range(lanes):
            if i % 3 == 0:
                bp_l = np.array([5.2, float(rng.uniform(-0.85, 0.85)), 1.55], dtype=np.float32)
                bv_l = np.array([-16.4, float(rng.uniform(-1.1, 1.1)), 14.0], dtype=np.float32)
            else:
                bp_l = np.array([4.6, float(rng.uniform(-0.95, 0.95)), 1.48], dtype=np.float32)
                bv_l = np.array([-14.0, float(rng.uniform(-1.2, 1.2)), 10.8], dtype=np.float32)
            if turn[i] == "A":
                ball_p[i], ball_v[i] = bp_l, bv_l
            else:
                ball_p[i], ball_v[i] = side_b_to_world_pos_np(bp_l), side_b_to_world_vec_np(bv_l)

        def _plan_lane(i: int) -> None:
            da, db = rob_a.data, rob_b.data
            orig = scene.env_origins[i].cpu().numpy()
            pa_w = da.root_pos_w[i].cpu().numpy() - orig
            pb_w = db.root_pos_w[i].cpu().numpy() - orig
            va_w = da.root_lin_vel_w[i, :2].cpu().numpy()
            vb_w = db.root_lin_vel_w[i, :2].cpu().numpy()
            if turn[i] == "A":
                dec = planner_a.plan(
                    mode="d3_az_mcts", base_pos=pa_w, base_vel_xy=va_w, tilt_deg=4.0,
                    ball_pos=ball_p[i], ball_vel=ball_v[i], opp_pos_xy=pb_w[:2], opp_vel_xy=vb_w,
                    prev_skill=1, n_sims=32, temp=0.0, rng=rng,
                )
                aim_a[i] = np.asarray(dec["action"].zone.aim_xy_m, dtype=np.float32)
            else:
                dec = planner_b.plan(
                    mode="ground_only",
                    base_pos=world_to_side_b_pos_np(pb_w), base_vel_xy=-vb_w, tilt_deg=4.0,
                    ball_pos=world_to_side_b_pos_np(ball_p[i]), ball_vel=world_to_side_b_vec_np(ball_v[i]),
                    opp_pos_xy=world_to_side_b_pos_np(pa_w)[:2], opp_vel_xy=-va_w,
                    prev_skill=1, n_sims=32, temp=0.0, rng=rng,
                )
                aim_b[i] = np.asarray(dec["action"].zone.aim_xy_m, dtype=np.float32)
            plan_cur[i] = dec
            whip_sign_lane[i] = None
            t_hit_rem[i] = float(dec["interception"]["t_hit_s"])

        for i in range(lanes):
            _plan_lane(i)

        # 50 Hz frame buffers per lane
        buf = [
            {"t": [], "ra_bp": [], "ra_bq": [], "rb_bp": [], "rb_bq": [], "bp": [], "bv": [],
             "turn": [], "shots": [], "aim_a": [], "aim_b": [], "bms": [], "cat": [], "flash": []}
            for _ in range(lanes)
        ]

        max_ticks = 1100  # up to 11.0 s per rally
        for tick in range(max_ticks):
            if not any(active[i] or post_end_ticks[i] > 0 for i in range(lanes)):
                break
            da, db = rob_a.data, rob_b.data
            origs = scene.env_origins.cpu().numpy()

            obs_a_list, obs_b_list = [], []
            for i in range(lanes):
                pa = da.root_pos_w[i].cpu().numpy() - origs[i]
                qa = da.root_quat_w[i].cpu().numpy()
                va = da.root_lin_vel_w[i].cpu().numpy()
                wa = da.root_ang_vel_w[i].cpu().numpy()
                ga = da.projected_gravity_b[i].cpu().numpy()
                q19a = da.joint_pos[i, act_ids_t].cpu().numpy()
                qd19a = da.joint_vel[i, act_ids_t].cpu().numpy()
                fca = np.array([1.0 if da.body_link_pos_w[i, fb, 2].item() < 0.045 else 0.0 for fb in foot_bids], dtype=np.float32)
                rkpa = da.body_link_pos_w[i, rkt_bid].cpu().numpy() - origs[i]
                rkqa = da.body_link_quat_w[i, rkt_bid].unsqueeze(0)
                rkna = quat_rotate(rkqa, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy()
                rkva = da.body_link_lin_vel_w[i, rkt_bid].cpu().numpy()

                pb_w = db.root_pos_w[i].cpu().numpy() - origs[i]
                pb = world_to_side_b_pos_np(pb_w)
                qb_w = db.root_quat_w[i].cpu().numpy()
                qb = np.array([-qb_w[3], -qb_w[2], qb_w[1], qb_w[0]], dtype=np.float32)
                vb = world_to_side_b_vec_np(db.root_lin_vel_w[i].cpu().numpy())
                wb = world_to_side_b_vec_np(db.root_ang_vel_w[i].cpu().numpy())
                gb = db.projected_gravity_b[i].cpu().numpy()
                q19b = db.joint_pos[i, act_ids_t].cpu().numpy()
                qd19b = db.joint_vel[i, act_ids_t].cpu().numpy()
                fcb = np.array([1.0 if db.body_link_pos_w[i, fb, 2].item() < 0.045 else 0.0 for fb in foot_bids], dtype=np.float32)
                rkpb = world_to_side_b_pos_np(db.body_link_pos_w[i, rkt_bid].cpu().numpy() - origs[i])
                rkqb = db.body_link_quat_w[i, rkt_bid].unsqueeze(0)
                rknb = world_to_side_b_vec_np(quat_rotate(rkqb, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy())
                rkvb = world_to_side_b_vec_np(db.body_link_lin_vel_w[i, rkt_bid].cpu().numpy())

                dec = plan_cur[i]
                if active[i] and dec is not None and turn[i] == "A":
                    ps, ns, vs = dec["interception"]["hit_pos_m"], dec["ballistics"]["cmd_normal"], dec["ballistics"]["cmd_vel"]
                    obs_a_list.append(build_single_obs_109(pa, qa, va, wa, ga, q19a, qd19a, q_def19_np, prev_a[i], fca, rkpa, rkna, rkva, ball_p[i], ball_v[i], ps, ns, vs, t_hit_rem[i], 1.0))
                    rd_b = np.array([ready_b[i][0], ready_b[i][1], 1.15], dtype=np.float32)
                    obs_b_list.append(build_single_obs_109(pb, qb, vb, wb, gb, q19b, qd19b, q_def19_np, prev_b[i], fcb, rkpb, rknb, rkvb, world_to_side_b_pos_np(ball_p[i]), world_to_side_b_vec_np(ball_v[i]), rd_b, np.array([1, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), 1.5, 0.0))
                elif active[i] and dec is not None and turn[i] == "B":
                    rd_a = np.array([ready_a[i][0], ready_a[i][1], 1.15], dtype=np.float32)
                    obs_a_list.append(build_single_obs_109(pa, qa, va, wa, ga, q19a, qd19a, q_def19_np, prev_a[i], fca, rkpa, rkna, rkva, ball_p[i], ball_v[i], rd_a, np.array([1, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), 1.5, 0.0))
                    ps, ns, vs = dec["interception"]["hit_pos_m"], dec["ballistics"]["cmd_normal"], dec["ballistics"]["cmd_vel"]
                    obs_b_list.append(build_single_obs_109(pb, qb, vb, wb, gb, q19b, qd19b, q_def19_np, prev_b[i], fcb, rkpb, rknb, rkvb, world_to_side_b_pos_np(ball_p[i]), world_to_side_b_vec_np(ball_v[i]), ps, ns, vs, t_hit_rem[i], 1.0))
                else:
                    zp = np.array([home_x, 0.0, 1.15], dtype=np.float32)
                    obs_a_list.append(build_single_obs_109(pa, qa, va, wa, ga, q19a, qd19a, q_def19_np, prev_a[i], fca, rkpa, rkna, rkva, zp, np.zeros(3, dtype=np.float32), zp, np.array([1, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), 1.5, 0.0))
                    obs_b_list.append(build_single_obs_109(pb, qb, vb, wb, gb, q19b, qd19b, q_def19_np, prev_b[i], fcb, rkpb, rknb, rkvb, zp, np.zeros(3, dtype=np.float32), zp, np.array([1, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), 1.5, 0.0))

            with torch.no_grad():
                act_a_t, _, _ = agent.act(torch.tensor(np.array(obs_a_list), device=dev), deterministic=True)
                act_b_t, _, _ = agent.act(torch.tensor(np.array(obs_b_list), device=dev), deterministic=True)
            prev_a, prev_b = act_a_t.cpu().numpy(), act_b_t.cpu().numpy()

            qa_full = rob_a.data.default_joint_pos.clone()
            qb_full = rob_b.data.default_joint_pos.clone()
            qa_19 = q_def19_t + act_a_t * act_scale_t
            qb_19 = q_def19_t + act_b_t * act_scale_t
            for i in range(lanes):
                dec = plan_cur[i]
                if active[i] and dec is not None:
                    ns_l = dec["ballistics"]["cmd_normal"]
                    v_req_l = float(np.linalg.norm(dec["ballistics"]["cmd_vel"]))
                    if turn[i] == "A":
                        l6q = da.body_link_quat_w[i, link6_bid].cpu().numpy()
                        if whip_sign_lane[i] is None and t_hit_rem[i] <= 0.58:
                            whip_sign_lane[i] = compute_whip_sign_np(l6q, ns_l)
                        qa_19[i, 18] = compute_causal_whip_prior_np(l6q, ns_l, v_req_l, t_hit_rem[i], True, whip_sign_lane[i]) + act_a_t[i, 18] * act_scale_t[18]
                    else:
                        l6q_w = db.body_link_quat_w[i, link6_bid].cpu().numpy()
                        l6q_b = np.array([-l6q_w[3], -l6q_w[2], l6q_w[1], l6q_w[0]], dtype=np.float32)
                        if whip_sign_lane[i] is None and t_hit_rem[i] <= 0.58:
                            whip_sign_lane[i] = compute_whip_sign_np(l6q_b, ns_l)
                        qb_19[i, 18] = compute_causal_whip_prior_np(l6q_b, ns_l, v_req_l, t_hit_rem[i], True, whip_sign_lane[i]) + act_b_t[i, 18] * act_scale_t[18]
            qa_full[:, act_ids_t] = torch.clamp(qa_19, q_min19_t, q_max19_t)
            qb_full[:, act_ids_t] = torch.clamp(qb_19, q_min19_t, q_max19_t)

            bms_step = np.zeros(lanes, dtype=np.float32)
            for _ in range(decim):
                rob_a.set_joint_position_target(qa_full)
                rob_b.set_joint_position_target(qb_full)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(dt_phys)
                ba = rob_a.data.applied_torque[:, leg_ids].abs().sum(dim=-1).cpu().numpy()
                bb = rob_b.data.applied_torque[:, leg_ids].abs().sum(dim=-1).cpu().numpy()
                bms_step = np.maximum(bms_step, np.maximum(ba, bb))

            da, db = rob_a.data, rob_b.data
            flash_now = [""] * lanes
            for i in range(lanes):
                peak_bms_lane[i] = max(peak_bms_lane[i], float(bms_step[i]))
                if not active[i]:
                    if post_end_ticks[i] > 0:
                        post_end_ticks[i] -= 1
                        if ball_p[i][2] > 0.04:
                            ball_p[i], ball_v[i] = _rk4_step_ball(ball_p[i], ball_v[i], dt=0.01)
                            if ball_p[i][2] <= 0.04:
                                ball_p[i][2] = 0.04
                                ball_v[i][:] = 0.0
                    continue

                ball_p[i], ball_v[i] = _rk4_step_ball(ball_p[i], ball_v[i], dt=0.01)
                t_hit_rem[i] -= 0.01

                fell_a = da.root_pos_w[i, 2].item() < 0.16 or (-da.projected_gravity_b[i, 2].item()) < math.cos(math.radians(52.0))
                fell_b = db.root_pos_w[i, 2].item() < 0.16 or (-db.projected_gravity_b[i, 2].item()) < math.cos(math.radians(52.0))
                if fell_a or fell_b:
                    falls_any[i] = True
                    winner[i] = "B" if fell_a else "A"
                    active[i] = False
                    post_end_ticks[i] = 20
                    continue

                if t_hit_rem[i] <= 0.025:
                    dec = plan_cur[i]
                    assert dec is not None
                    orig = origs[i]
                    if turn[i] == "A":
                        rk_p = da.body_link_pos_w[i, rkt_bid].cpu().numpy() - orig
                        ball_l = ball_p[i]
                    else:
                        rk_p = world_to_side_b_pos_np(db.body_link_pos_w[i, rkt_bid].cpu().numpy() - orig)
                        ball_l = world_to_side_b_pos_np(ball_p[i])
                    ee_err = float(np.linalg.norm(rk_p - ball_l))
                    if (ee_err > 0.16) and (t_hit_rem[i] > -0.025):
                        continue
                    if turn[i] == "A":
                        rk_q = da.body_link_quat_w[i, rkt_bid].unsqueeze(0)
                        rk_n = quat_rotate(rk_q, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy()
                        rk_v = da.body_link_lin_vel_w[i, rkt_bid].cpu().numpy()
                    else:
                        rk_q = db.body_link_quat_w[i, rkt_bid].unsqueeze(0)
                        rk_n = world_to_side_b_vec_np(quat_rotate(rk_q, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy())
                        rk_v = world_to_side_b_vec_np(db.body_link_lin_vel_w[i, rkt_bid].cpu().numpy())

                    hv = dec["interception"]["hit_vel_mps"]
                    n_eff = rk_n if float(np.dot(rk_n, dec["ballistics"]["cmd_normal"])) >= 0.0 else -rk_n
                    v_out_l = finite_mass_outgoing_np(hv, n_eff, rk_v)
                    ro = rollout_shuttle_p3_rk4(rk_p, v_out_l, dt=0.015, max_t=3.0)
                    legal_ok = bool((ee_err <= 0.16) and ro["legal"])
                    vn_exec = float(np.dot(rk_v, n_eff))
                    act_obj = dec["action"]
                    if legal_ok:
                        shots_cnt[i] += 1
                        max_land_x[i] = max(max_land_x[i], float(ro["land_xy"][0]))
                        max_vn[i] = max(max_vn[i], vn_exec)
                        shot_logs[i].append({
                            "shot": shots_cnt[i],
                            "hitter": turn[i],
                            "category": act_obj.zone.category,
                            "zone": act_obj.zone.zone_id,
                            "vn": round(vn_exec, 1),
                            "land_x": round(float(ro["land_xy"][0]), 2),
                        })
                        flash_now[i] = f"Dog {turn[i]} · {act_obj.zone.category.upper()} · {vn_exec:.1f}m/s -> {ro['land_xy'][0]:.1f}m"
                        if turn[i] == "A":
                            ball_p[i] = rk_p.copy()
                            ball_v[i] = v_out_l.copy()
                            ready_a[i] = np.asarray(READY_ANCHORS_P3_M[act_obj.ready_id], dtype=np.float32)
                            turn[i] = "B"
                        else:
                            ball_p[i] = side_b_to_world_pos_np(rk_p)
                            ball_v[i] = side_b_to_world_vec_np(v_out_l)
                            ready_b[i] = np.asarray(READY_ANCHORS_P3_M[act_obj.ready_id], dtype=np.float32)
                            turn[i] = "A"
                        if shots_cnt[i] >= 10:
                            winner[i] = "DRAW"
                            active[i] = False
                            post_end_ticks[i] = 40
                        else:
                            _plan_lane(i)
                    else:
                        winner[i] = "B" if turn[i] == "A" else "A"
                        active[i] = False
                        post_end_ticks[i] = 45

            if tick % 2 == 0:  # 50 Hz
                for i in range(lanes):
                    if active[i] or post_end_ticks[i] > 0 or flash_now[i]:
                        buf[i]["t"].append(tick * 0.01)
                        buf[i]["ra_bp"].append(da.body_link_pos_w[i].cpu().numpy() - origs[i])
                        buf[i]["ra_bq"].append(da.body_link_quat_w[i].cpu().numpy())
                        buf[i]["rb_bp"].append(db.body_link_pos_w[i].cpu().numpy() - origs[i])
                        buf[i]["rb_bq"].append(db.body_link_quat_w[i].cpu().numpy())
                        buf[i]["bp"].append(ball_p[i].copy())
                        buf[i]["bv"].append(ball_v[i].copy())
                        buf[i]["turn"].append(0 if turn[i] == "A" else 1)
                        buf[i]["shots"].append(shots_cnt[i])
                        buf[i]["aim_a"].append(aim_a[i].copy())
                        buf[i]["aim_b"].append(aim_b[i].copy())
                        buf[i]["bms"].append(float(bms_step[i]))
                        cat_now = plan_cur[i]["action"].zone.category if plan_cur[i] is not None else "back_clear"
                        buf[i]["cat"].append(cat_now)
                        buf[i]["flash"].append(flash_now[i])

        for i in range(lanes):
            if len(buf[i]["t"]) < 30:
                continue
            candidates.append({
                "rally_id": b_idx * lanes + i,
                "shots": int(shots_cnt[i]),
                "winner": winner[i] or "DRAW",
                "falls": bool(falls_any[i]),
                "max_land_x": round(float(max_land_x[i]), 2),
                "max_vn": round(float(max_vn[i]), 1),
                "peak_bms": round(float(peak_bms_lane[i]), 1),
                "shot_logs": shot_logs[i],
                "buf": buf[i],
            })

    # Rank cleanly: zero falls, highest shot count, deepest backcourt land_x, then AZ_Gen4 (Dog A) winning rallies preferred
    candidates.sort(
        key=lambda c: (
            0 if c["falls"] else 1,
            c["shots"],
            1 if c["max_land_x"] >= 5.0 else 0,
            1 if c["winner"] == "A" else 0,
            c["max_land_x"],
        ),
        reverse=True,
    )
    top3 = candidates[:3]
    chosen_meta = []
    for k, c in enumerate(top3):
        b = c["buf"]
        npz_path = out_dir / f"p3c_rally_{k}.npz"
        np.savez_compressed(
            npz_path,
            t=np.asarray(b["t"], dtype=np.float32),
            ra_bpos=np.asarray(b["ra_bp"], dtype=np.float32),
            ra_bquat=np.asarray(b["ra_bq"], dtype=np.float32),
            rb_bpos=np.asarray(b["rb_bp"], dtype=np.float32),
            rb_bquat=np.asarray(b["rb_bq"], dtype=np.float32),
            ball_p=np.asarray(b["bp"], dtype=np.float32),
            ball_v=np.asarray(b["bv"], dtype=np.float32),
            turn=np.asarray(b["turn"], dtype=np.int32),
            shots=np.asarray(b["shots"], dtype=np.int32),
            aim_a=np.asarray(b["aim_a"], dtype=np.float32),
            aim_b=np.asarray(b["aim_b"], dtype=np.float32),
            bms=np.asarray(b["bms"], dtype=np.float32),
        )
        chosen_meta.append({
            "npz": str(npz_path),
            "rally_id": c["rally_id"],
            "shots": c["shots"],
            "winner": c["winner"],
            "falls": c["falls"],
            "max_land_x": c["max_land_x"],
            "max_vn": c["max_vn"],
            "peak_bms": c["peak_bms"],
            "shot_logs": c["shot_logs"],
            "cats": b["cat"],
            "flashes": b["flash"],
            "n_frames": len(b["t"]),
        })
        print(f"[P3-C Top {k+1}] shots={c['shots']} winner={c['winner']} max_land_x={c['max_land_x']:.2f}m max_vn={c['max_vn']:.1f}m/s BMS_pk={c['peak_bms']:.1f}Nm ({len(b['t'])}f)", flush=True)

    manifest = {
        "body_names": list(rob_a.body_names),
        "rallies": chosen_meta,
    }
    (out_dir / "p3c_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P3-C DONE] Saved top 3 rallies to {out_dir / 'p3c_manifest.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["p3a", "p3b", "p3c"], required=True)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=E_ROOT / "runs/phase3_deep_rally/videos/replays",
    )
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    ok = False
    try:
        if args.mode == "p3a":
            record_p3a(args.out_dir, app)
        elif args.mode == "p3b":
            record_p3b(args.out_dir, app)
        elif args.mode == "p3c":
            record_p3c(args.out_dir, app)
        ok = True
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        if os.environ.get("QUADSMASH_DISABLE_APP_SHUTDOWN", "1") != "1":
            app.close()
        os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
