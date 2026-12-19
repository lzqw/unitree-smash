#!/usr/bin/env python3
"""Stage P3-C: Real Isaac Lab PhysX Full-Court Dual-Dog Arena (19-DoF QDD Whip Wrist on BOTH Dogs).

Plays continuous, zero-reset multi-shot full-court rallies (`x in [-4.80, +7.80] m`, `y in [-2.59, +2.59] m`)
with BOTH `RobotA` and `RobotB` running `Go2_Piper_QDDWrist_v1.usda` (19-DoF) + `Phase3WhipAgent` driven by
`Depth3AlphaZeroPlanner` (or `ground_only` / `height_fsm` / `d1_mcts` / `Pro_*` / `explore_all`).

Key scientific guarantees:
  - Exact Side-B pi-rotation equivariance (`p_B = (3 - x, -y, z)`, `v_B = (-vx, -vy, vz)`).
  - Exact paired side-swapped seeds with bootstrap 95% CI.
  - Zero-cherry-picking export of EVERY shot into `shot_records_p3.jsonl` (for Dyna-PhysX `FactorizedMPhysV5` re-grounding).
  - Honest reporting of backcourt carry depth, continuous multi-shot rally length, per-skill usage, falls, and BMS/power.
"""
from __future__ import annotations

import argparse
import copy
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

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

from eth_normal_hit.next_l41.dual_dog_transforms import (
    paired_winrate_bootstrap_ci,
    side_b_to_world_pos_np,
    side_b_to_world_vec_np,
    world_to_side_b_pos_np,
    world_to_side_b_vec_np,
)
from eth_normal_hit.phase3_deep_rally.causal_whip_prior import compute_causal_whip_prior_np, compute_whip_sign_np
from eth_normal_hit.phase3_deep_rally.models_p3 import P3_ACT_DIM, Phase3WhipAgent
from eth_normal_hit.phase3_deep_rally.phase3_alphazero import (
    PRO_ATHLETES,
    Depth3AlphaZeroPlanner,
    DualTowerAlphaZeroNet,
    FactorizedMPhysV5,
    build_p3_exec_feat,
)
from eth_normal_hit.phase3_deep_rally.phase3_tactical_catalog import (
    COURT_BACK_X_B_M,
    COURT_HALF_W_M,
    NET_HEIGHT_M,
    NET_X_M,
    READY_ANCHORS_P3_M,
    SHUTTLE_DRAG_K,
    finite_mass_outgoing_np,
    rollout_shuttle_p3_rk4,
)
from eth_normal_hit.phase3_deep_rally.train_phase3_backcourt import P3_USD, quat_inv_rotate, quat_rotate


def build_single_obs_109(
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    base_lin_v: np.ndarray,
    base_ang_v: np.ndarray,
    proj_g: np.ndarray,
    q19: np.ndarray,
    qd19: np.ndarray,
    q_def19: np.ndarray,
    prev_act19: np.ndarray,
    foot_c: np.ndarray,
    rkt_p: np.ndarray,
    rkt_n: np.ndarray,
    rkt_v: np.ndarray,
    ball_p: np.ndarray,
    ball_v: np.ndarray,
    p_star: np.ndarray,
    n_star: np.ndarray,
    v_star: np.ndarray,
    t_to_hit: float,
    valid: float,
) -> np.ndarray:
    """Assemble exact 114D causal observation in robot's own Side-A local frame (bit-exact with train_phase3_backcourt)."""
    bq = torch.tensor(base_quat, dtype=torch.float32).unsqueeze(0)
    def to_b(vec: np.ndarray) -> np.ndarray:
        return quat_inv_rotate(bq, torch.tensor(vec, dtype=torch.float32).unsqueeze(0))[0].numpy()

    fwd_w = quat_rotate(bq, torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32))[0].numpy()
    fn = math.hypot(float(fwd_w[0]), float(fwd_w[1])) + 1e-6
    head_xy = np.array([fwd_w[0] / fn, fwd_w[1] / fn], dtype=np.float32)

    v_b = to_b(base_lin_v)
    w_b = to_b(base_ang_v)
    rkt_p_b = to_b(rkt_p - base_pos)
    rkt_n_b = to_b(rkt_n)
    rkt_v_b = to_b(rkt_v)

    ball_pres = 1.0 if (valid > 0.5 and -0.05 <= t_to_hit <= 1.05) else 0.0
    ball_p_b = to_b(ball_p - base_pos) * ball_pres
    ball_v_b = to_b(ball_v) * ball_pres
    rel_bp_b = (ball_p_b - rkt_p_b) * ball_pres
    rel_bv_b = (ball_v_b - rkt_v_b) * ball_pres

    anchor_xy = np.array([p_star[0] - 0.35, p_star[1]], dtype=np.float32)
    base_xy_local = np.clip(base_pos[:2] - anchor_xy, -1.20, 1.20)

    cmd_pos_raw = to_b(p_star - rkt_p)
    cpr_n = max(1e-6, float(np.linalg.norm(cmd_pos_raw)))
    cmd_pos_b = cmd_pos_raw * (min(cpr_n, 1.40) / cpr_n)
    cmd_n_b = to_b(n_star)
    cmd_v_full_b = to_b(v_star)
    v_mag = max(1e-6, float(np.linalg.norm(cmd_v_full_b)))
    cmd_v_legacy_b = cmd_v_full_b * (min(v_mag, 3.60) / v_mag)

    obs104 = np.concatenate([
        v_b, w_b, proj_g, head_xy, base_xy_local,
        q19[:18] - q_def19[:18], qd19[:18], prev_act19[:18], foot_c,
        rkt_p_b, rkt_n_b, rkt_v_b,
        ball_p_b, ball_v_b, np.array([ball_pres], dtype=np.float32),
        rel_bp_b, rel_bv_b,
        cmd_pos_b, cmd_n_b, cmd_v_legacy_b,
        np.array([np.clip(t_to_hit, -0.5, 1.50), valid], dtype=np.float32),
    ]).astype(np.float32)
    v_req_mag = float(np.linalg.norm(v_star))
    extra10 = np.concatenate([
        np.array([float(q19[18] - q_def19[18]), float(qd19[18]) / 24.0, float(prev_act19[18])], dtype=np.float32),
        (cmd_v_full_b / 15.0).astype(np.float32),
        np.array([v_req_mag / 15.0, 1.0 if v_req_mag >= 7.0 else 0.0, float(base_pos[0]) / 4.0, float(base_pos[1]) / 2.5], dtype=np.float32),
    ], axis=0)
    return np.concatenate([obs104, extra10], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy-ckpt", type=Path, required=True)
    ap.add_argument("--usd", type=Path, default=P3_USD)
    ap.add_argument("--mphys-ckpt", type=Path, default=None)
    ap.add_argument("--az-ckpt-a", type=Path, default=None)
    ap.add_argument("--az-ckpt-b", type=Path, default=None)
    ap.add_argument("--router-a", type=str, default="d3_az_mcts")
    ap.add_argument("--router-b", type=str, default="ground_only")
    ap.add_argument("--opponent-id", type=str, default="opp_b")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--num-serves", type=int, default=32, help="Paired side-swapped serves (x2 total rallies)")
    ap.add_argument("--max-shots", type=int, default=10)
    ap.add_argument("--physics-dt", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--output", type=Path, required=True)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    try:
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.utils import configclass

        from eth_normal_hit.config import EthNormalHitConfig

        dev = torch.device("cuda:0")
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rng = np.random.default_rng(args.seed)

        nh_cfg = EthNormalHitConfig()
        os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(Path(nh_cfg.g07_execution_root).expanduser().resolve())
        qs_root = str(Path(nh_cfg.quadsmash_code_root).expanduser().resolve())
        if qs_root not in sys.path:
            sys.path.insert(0, qs_root)
        from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
        from quadsmash.tasks.stand.jump_env import JumpEnvCfg

        dt_phys = float(args.physics_dt)
        decim = max(1, int(round(0.01 / dt_phys)))
        lanes = int(args.num_envs)
        sim = SimulationContext(SimulationCfg(dt=dt_phys, render_interval=decim, device="cuda:0"))

        def make_dog(prim_path: str, pos_xyz: tuple[float, float, float], rot_wxyz: tuple[float, float, float, float]):
            jcfg = JumpEnvCfg()
            jcfg.robot.spawn.usd_path = str(args.usd.resolve())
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

        home_x = float(READY_ANCHORS_P3_M["mid_center"][0])  # -0.55 m
        @configclass
        class DualArenaCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
            robot_a = make_dog("{ENV_REGEX_NS}/RobotA", (home_x, 0.0, 0.323), (1.0, 0.0, 0.0, 0.0))
            robot_b = make_dog("{ENV_REGEX_NS}/RobotB", (2.0 * NET_X_M - home_x, 0.0, 0.323), (0.0, 0.0, 0.0, 1.0))

        scene = InteractiveScene(DualArenaCfg(num_envs=lanes, env_spacing=18.0))
        sim.reset()
        scene.reset()
        rob_a, rob_b = scene["robot_a"], scene["robot_b"]

        jnames = list(rob_a.joint_names)
        leg_names = [
            "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
            "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
            "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
        ]
        arm_names = [f"joint{i}" for i in range(1, 7)]
        leg_ids = [jnames.index(n) for n in leg_names]
        arm_ids = [jnames.index(n) for n in arm_names]
        whip_id = jnames.index("racket_whip_joint")
        act_ids = leg_ids + arm_ids + [whip_id]
        act_ids_t = torch.tensor(act_ids, dtype=torch.long, device=dev)
        rkt_bid = rob_a.find_bodies(["Racket"])[0][0]
        link6_bid = rob_a.find_bodies(["link6"])[0][0]
        foot_bids = [rob_a.find_bodies([fn])[0][0] for fn in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]

        for rob in (rob_a, rob_b):
            eff = rob.data.joint_effort_limits.clone()
            vel = rob.data.joint_vel_limits.clone()
            stiff = rob.data.default_joint_stiffness.clone()
            damp = rob.data.default_joint_damping.clone()
            eff[:, leg_ids[:8]] = 23.7
            eff[:, leg_ids[8:]] = 45.43
            vel[:, leg_ids[:8]] = 30.1
            vel[:, leg_ids[8:]] = 15.7
            stiff[:, leg_ids] = 38.0
            damp[:, leg_ids] = 1.25
            eff[:, arm_ids] = torch.tensor([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], device=dev)
            vel[:, arm_ids] = torch.tensor([3.14, 3.40, 3.14, 3.93, 3.93, 3.93], device=dev)
            stiff[:, arm_ids] = 80.0
            damp[:, arm_ids] = 4.0
            eff[:, whip_id] = 12.0
            vel[:, whip_id] = 24.0
            stiff[:, whip_id] = 28.0
            damp[:, whip_id] = 0.45
            rob.write_joint_effort_limit_to_sim(eff)
            rob.write_joint_velocity_limit_to_sim(vel)
            rob.write_joint_stiffness_to_sim(stiff)
            rob.write_joint_damping_to_sim(damp)
            for act_name in ("legs", "arm", "qdd_whip"):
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

        q_def19_t = rob_a.data.default_joint_pos[0, act_ids_t].clone()
        q_def19_np = q_def19_t.cpu().numpy()
        q_min19_t = rob_a.data.soft_joint_pos_limits[0, act_ids_t, 0].clone()
        q_max19_t = rob_a.data.soft_joint_pos_limits[0, act_ids_t, 1].clone()
        act_scale_t = torch.cat([
            torch.full((12,), 0.75, device=dev),
            torch.full((6,), 2.65, device=dev),
            torch.full((1,), 0.55, device=dev),
        ])

        # Load trained 19-DoF low-level policy
        agent = Phase3WhipAgent().to(dev)
        ck = torch.load(args.policy_ckpt, map_location=dev, weights_only=False)
        agent.load_state_dict(ck["agent"])
        agent.eval()

        # Keep M_phys & AlphaZero nets on CPU for zero-sync single-rally MCTS speed!
        m_phys = FactorizedMPhysV5()
        if args.mphys_ckpt and args.mphys_ckpt.is_file():
            mp_ck = torch.load(args.mphys_ckpt, map_location="cpu", weights_only=False)
            m_phys.load_state_dict(mp_ck["state_dict"])
            m_phys.calibrated = True

        az_a = None
        if args.az_ckpt_a and args.az_ckpt_a.is_file():
            az_a = DualTowerAlphaZeroNet()
            az_a.load_state_dict(torch.load(args.az_ckpt_a, map_location="cpu", weights_only=False)["state_dict"])
            az_a.eval()

        az_b = None
        if args.az_ckpt_b and args.az_ckpt_b.is_file():
            az_b = DualTowerAlphaZeroNet()
            az_b.load_state_dict(torch.load(args.az_ckpt_b, map_location="cpu", weights_only=False)["state_dict"])
            az_b.eval()

        # Note: use ground/overhead skills in 19-DoF QDD arena (disable legacy 18-DoF jump_smash here so all shots execute natively in 19-DoF PhysX!)
        prof_b = PRO_ATHLETES.get(args.router_b)
        planner_a = Depth3AlphaZeroPlanner(m_phys, az_a, allow_jump=False, opp_profile=prof_b)
        planner_b = Depth3AlphaZeroPlanner(m_phys, az_b, allow_jump=False, opp_profile=None)

        # Build paired side-swapped serve table (`2 * num_serves` rallies) spanning deep backcourt -> mid-court -> net!
        serves = []
        for s_i in range(args.num_serves):
            u_s = rng.random()
            if u_s < 0.45:
                # Deep backcourt high serve (lands x ~ -1.8..-2.6 m)
                bp_local = np.array([5.2, float(rng.uniform(-1.1, 1.1)), 1.55], dtype=np.float32)
                bv_local = np.array([-16.5, float(rng.uniform(-1.6, 1.6)), 14.0], dtype=np.float32)
            elif u_s < 0.80:
                # Mid-back / mid-court drive-clear serve (lands x ~ -0.8..-1.5 m)
                bp_local = np.array([4.6, float(rng.uniform(-1.2, 1.2)), 1.45], dtype=np.float32)
                bv_local = np.array([-13.8, float(rng.uniform(-1.8, 1.8)), 10.5], dtype=np.float32)
            else:
                # Front-court drop serve (lands x ~ +0.2..+0.8 m -> triggers net_lift!)
                bp_local = np.array([3.2, float(rng.uniform(-1.0, 1.0)), 1.45], dtype=np.float32)
                bv_local = np.array([-7.2, float(rng.uniform(-1.2, 1.2)), 6.2], dtype=np.float32)
            serves.append({"pair_id": s_i, "serve_to": "A", "bp": bp_local, "bv": bv_local})
            serves.append({"pair_id": s_i, "serve_to": "B", "bp": bp_local.copy(), "bv": bv_local.copy()})

        all_rallies: list[dict[str, Any]] = []
        shot_records: list[dict[str, Any]] = []
        n_batches = math.ceil(len(serves) / lanes)

        for b_idx in range(n_batches):
            batch = serves[b_idx * lanes : (b_idx + 1) * lanes]
            B_cur = len(batch)
            # Reset both dogs to home positions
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

            # Per-lane rally state
            prev_a = np.zeros((lanes, P3_ACT_DIM), dtype=np.float32)
            prev_b = np.zeros((lanes, P3_ACT_DIM), dtype=np.float32)
            active = [i < B_cur for i in range(lanes)]
            turn = [batch[i]["serve_to"] if i < B_cur else "A" for i in range(lanes)]
            shots_cnt = [0] * lanes
            winner = [None] * lanes
            ball_p = [np.zeros(3, dtype=np.float32) for _ in range(lanes)]
            ball_v = [np.zeros(3, dtype=np.float32) for _ in range(lanes)]
            t_hit_rem = [1.2] * lanes
            plan_cur: list[dict[str, Any] | None] = [None] * lanes
            whip_sign_lane: list[float | None] = [None] * lanes
            ready_a = [np.array([home_x, 0.0], dtype=np.float32) for _ in range(lanes)]
            ready_b = [np.array([home_x, 0.0], dtype=np.float32) for _ in range(lanes)]
            rally_cats: list[list[str]] = [[] for _ in range(lanes)]
            rally_lands: list[list[float]] = [[] for _ in range(lanes)]
            falls_a, falls_b = [0] * lanes, [0] * lanes
            peak_bms = 0.0

            # Initialize serves in world frame
            for i in range(B_cur):
                if turn[i] == "A":
                    ball_p[i] = batch[i]["bp"].copy()
                    ball_v[i] = batch[i]["bv"].copy()
                else:
                    ball_p[i] = side_b_to_world_pos_np(batch[i]["bp"])
                    ball_v[i] = side_b_to_world_vec_np(batch[i]["bv"])

            def _plan_lane(i: int) -> None:
                da, db = rob_a.data, rob_b.data
                orig = scene.env_origins[i].cpu().numpy()
                pa_w = da.root_pos_w[i].cpu().numpy() - orig
                pb_w = db.root_pos_w[i].cpu().numpy() - orig
                va_w = da.root_lin_vel_w[i, :2].cpu().numpy()
                vb_w = db.root_lin_vel_w[i, :2].cpu().numpy()
                if turn[i] == "A":
                    bp_l, bv_l = ball_p[i], ball_v[i]
                    self_p, self_v = pa_w, va_w
                    opp_p, opp_v = pb_w[:2], vb_w
                    mode = args.router_a
                    pl = planner_a
                else:
                    bp_l = world_to_side_b_pos_np(ball_p[i])
                    bv_l = world_to_side_b_vec_np(ball_v[i])
                    self_p = world_to_side_b_pos_np(pb_w)
                    self_v = -vb_w
                    opp_p = world_to_side_b_pos_np(pa_w)[:2]
                    opp_v = -va_w
                    mode = args.router_b
                    pl = planner_b

                if mode == "explore_all":
                    # Diverse uniform-over-category exploration covering ALL 5 ground/overhead families for Dyna-PhysX!
                    dec = pl.plan(
                        mode="d3_az_mcts", base_pos=self_p, base_vel_xy=self_v, tilt_deg=4.0,
                        ball_pos=bp_l, ball_vel=bv_l, opp_pos_xy=opp_p, opp_vel_xy=opp_v,
                        prev_skill=1, n_sims=16, temp=2.5, rng=rng,
                    )
                    # With 60% probability pick uniformly among valid feasible categories so ALL 5 skills get balanced PhysX records!
                    if rng.random() < 0.60:
                        inter = dec["interception"]
                        valid_acts, _, _ = pl._valid_actions(inter["hit_pos_m"], self_p)
                        cats_avail = sorted({a.zone.category for a in valid_acts})
                        if cats_avail:
                            c_pick = cats_avail[int(rng.integers(len(cats_avail)))]
                            c_acts = [a for a in valid_acts if a.zone.category == c_pick]
                            a_pick = c_acts[int(rng.integers(len(c_acts)))]
                            from eth_normal_hit.phase3_deep_rally.phase3_tactical_catalog import solve_p3_ballistic_command
                            dec = {
                                "action": a_pick,
                                "ballistics": solve_p3_ballistic_command(inter["hit_pos_m"], inter["hit_vel_mps"], a_pick.zone),
                                "interception": inter,
                                "pi_mcts": None,
                                "root_v": 0.0,
                            }
                else:
                    dec = pl.plan(
                        mode=mode, base_pos=self_p, base_vel_xy=self_v, tilt_deg=4.0,
                        ball_pos=bp_l, ball_vel=bv_l, opp_pos_xy=opp_p, opp_vel_xy=opp_v,
                        prev_skill=1, n_sims=32, temp=0.0, rng=rng,
                    )
                plan_cur[i] = dec
                whip_sign_lane[i] = None
                t_hit_rem[i] = float(dec["interception"]["t_hit_s"])

            for i in range(B_cur):
                _plan_lane(i)

            # Run real 100 Hz control / 500 Hz PhysX closed-loop continuous multi-shot rallies!
            max_ticks = args.max_shots * 165
            for tick in range(max_ticks):
                if not any(active):
                    break
                da, db = rob_a.data, rob_b.data
                origs = scene.env_origins.cpu().numpy()

                obs_a_list, obs_b_list = [], []
                for i in range(lanes):
                    # Extract A state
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

                    # Extract B state mapped cleanly into Side-B's canonical Side-A-equivariant frame!
                    pb_w = db.root_pos_w[i].cpu().numpy() - origs[i]
                    pb = world_to_side_b_pos_np(pb_w)
                    # Mirror root quaternion by pi around Z
                    qb_w = db.root_quat_w[i].cpu().numpy()
                    qb = np.array([-qb_w[3], -qb_w[2], qb_w[1], qb_w[0]], dtype=np.float32)  # q_z(pi) * q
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
                        ps = dec["interception"]["hit_pos_m"]
                        ns = dec["ballistics"]["cmd_normal"]
                        vs = dec["ballistics"]["cmd_vel"]
                        obs_a_list.append(build_single_obs_109(pa, qa, va, wa, ga, q19a, qd19a, q_def19_np, prev_a[i], fca, rkpa, rkna, rkva, ball_p[i], ball_v[i], ps, ns, vs, t_hit_rem[i], 1.0))
                        # B holds its chosen tactical ready anchor
                        rd_b = np.array([ready_b[i][0], ready_b[i][1], 1.15], dtype=np.float32)
                        obs_b_list.append(build_single_obs_109(pb, qb, vb, wb, gb, q19b, qd19b, q_def19_np, prev_b[i], fcb, rkpb, rknb, rkvb, world_to_side_b_pos_np(ball_p[i]), world_to_side_b_vec_np(ball_v[i]), rd_b, np.array([1, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), 1.5, 0.0))
                    elif active[i] and dec is not None and turn[i] == "B":
                        rd_a = np.array([ready_a[i][0], ready_a[i][1], 1.15], dtype=np.float32)
                        obs_a_list.append(build_single_obs_109(pa, qa, va, wa, ga, q19a, qd19a, q_def19_np, prev_a[i], fca, rkpa, rkna, rkva, ball_p[i], ball_v[i], rd_a, np.array([1, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), 1.5, 0.0))
                        ps = dec["interception"]["hit_pos_m"]
                        ns = dec["ballistics"]["cmd_normal"]
                        vs = dec["ballistics"]["cmd_vel"]
                        obs_b_list.append(build_single_obs_109(pb, qb, vb, wb, gb, q19b, qd19b, q_def19_np, prev_b[i], fcb, rkpb, rknb, rkvb, world_to_side_b_pos_np(ball_p[i]), world_to_side_b_vec_np(ball_v[i]), ps, ns, vs, t_hit_rem[i], 1.0))
                    else:
                        zero_p = np.array([home_x, 0.0, 1.15], dtype=np.float32)
                        obs_a_list.append(build_single_obs_109(pa, qa, va, wa, ga, q19a, qd19a, q_def19_np, prev_a[i], fca, rkpa, rkna, rkva, zero_p, np.zeros(3, dtype=np.float32), zero_p, np.array([1, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), 1.5, 0.0))
                        obs_b_list.append(build_single_obs_109(pb, qb, vb, wb, gb, q19b, qd19b, q_def19_np, prev_b[i], fcb, rkpb, rknb, rkvb, zero_p, np.zeros(3, dtype=np.float32), zero_p, np.array([1, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), 1.5, 0.0))

                with torch.no_grad():
                    act_a_t, _, _ = agent.act(torch.tensor(np.array(obs_a_list), device=dev), deterministic=True)
                    act_b_t, _, _ = agent.act(torch.tensor(np.array(obs_b_list), device=dev), deterministic=True)
                prev_a = act_a_t.cpu().numpy()
                prev_b = act_b_t.cpu().numpy()

                qa_full = rob_a.data.default_joint_pos.clone()
                qb_full = rob_b.data.default_joint_pos.clone()
                qa_19 = q_def19_t + act_a_t * act_scale_t
                qb_19 = q_def19_t + act_b_t * act_scale_t
                # Apply identical 100% causal QDD whip feedforward prior + learned RL residual to both dogs!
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

                for _ in range(decim):
                    rob_a.set_joint_position_target(qa_full)
                    rob_b.set_joint_position_target(qb_full)
                    scene.write_data_to_sim()
                    sim.step(render=False)
                    scene.update(dt_phys)
                    bms_a = float(rob_a.data.applied_torque[:, leg_ids].abs().sum(dim=-1).max().item())
                    bms_b = float(rob_b.data.applied_torque[:, leg_ids].abs().sum(dim=-1).max().item())
                    peak_bms = max(peak_bms, bms_a, bms_b)

                # Advance shuttlecock & resolve impacts / falls
                da, db = rob_a.data, rob_b.data
                for i in range(B_cur):
                    if not active[i]:
                        continue
                    # Advance ball_p/ball_v via exact 4th-order RK4 over 0.01 s
                    def acc_np(vel: np.ndarray) -> np.ndarray:
                        s = float(np.linalg.norm(vel))
                        return np.array([-SHUTTLE_DRAG_K * s * vel[0], -SHUTTLE_DRAG_K * s * vel[1], -9.81 - SHUTTLE_DRAG_K * s * vel[2]], dtype=np.float32)
                    dt_b = 0.01
                    k1p, k1v = ball_v[i], acc_np(ball_v[i])
                    k2p, k2v = ball_v[i] + 0.5 * dt_b * k1v, acc_np(ball_v[i] + 0.5 * dt_b * k1v)
                    k3p, k3v = ball_v[i] + 0.5 * dt_b * k2v, acc_np(ball_v[i] + 0.5 * dt_b * k2v)
                    k4p, k4v = ball_v[i] + dt_b * k3v, acc_np(ball_v[i] + dt_b * k3v)
                    ball_p[i] = (ball_p[i] + (dt_b / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)).astype(np.float32)
                    ball_v[i] = (ball_v[i] + (dt_b / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)).astype(np.float32)
                    t_hit_rem[i] -= dt_b

                    # Check falls
                    fell_a = da.root_pos_w[i, 2].item() < 0.16 or (-da.projected_gravity_b[i, 2].item()) < math.cos(math.radians(52.0))
                    fell_b = db.root_pos_w[i, 2].item() < 0.16 or (-db.projected_gravity_b[i, 2].item()) < math.cos(math.radians(52.0))
                    if fell_a:
                        falls_a[i] += 1; winner[i] = "B"; active[i] = False; continue
                    if fell_b:
                        falls_b[i] += 1; winner[i] = "A"; active[i] = False; continue

                    # Physical continuous shuttle-racket sweep intersection (`t_hit_rem in [-0.025, +0.025] s`)
                    if t_hit_rem[i] <= 0.025:
                        dec = plan_cur[i]
                        assert dec is not None
                        orig = scene.env_origins[i].cpu().numpy()
                        if turn[i] == "A":
                            rk_p = da.body_link_pos_w[i, rkt_bid].cpu().numpy() - orig
                            ball_l = ball_p[i]
                        else:
                            rk_p = world_to_side_b_pos_np(db.body_link_pos_w[i, rkt_bid].cpu().numpy() - orig)
                            ball_l = world_to_side_b_pos_np(ball_p[i])
                        ee_err_live = float(np.linalg.norm(rk_p - ball_l))
                        if (ee_err_live > 0.16) and (t_hit_rem[i] > -0.025):
                            continue
                        if turn[i] == "A":
                            rk_q = da.body_link_quat_w[i, rkt_bid].unsqueeze(0)
                            rk_n = quat_rotate(rk_q, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy()
                            rk_v = da.body_link_lin_vel_w[i, rkt_bid].cpu().numpy()
                            self_p = da.root_pos_w[i].cpu().numpy() - orig
                            self_v = da.root_lin_vel_w[i, :2].cpu().numpy()
                            tilt_d = math.degrees(math.acos(max(-1.0, min(1.0, float(-da.projected_gravity_b[i, 2].item())))))
                        else:
                            rk_q = db.body_link_quat_w[i, rkt_bid].unsqueeze(0)
                            rk_n = world_to_side_b_vec_np(quat_rotate(rk_q, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0].cpu().numpy())
                            rk_v = world_to_side_b_vec_np(db.body_link_lin_vel_w[i, rkt_bid].cpu().numpy())
                            self_p = world_to_side_b_pos_np(db.root_pos_w[i].cpu().numpy() - orig)
                            self_v = -db.root_lin_vel_w[i, :2].cpu().numpy()
                            tilt_d = math.degrees(math.acos(max(-1.0, min(1.0, float(-db.projected_gravity_b[i, 2].item())))))

                        hp = dec["interception"]["hit_pos_m"]
                        hv = dec["interception"]["hit_vel_mps"]
                        ee_err = ee_err_live
                        contact_ok = ee_err <= 0.16
                        n_eff_l = rk_n if float(np.dot(rk_n, dec["ballistics"]["cmd_normal"])) >= 0.0 else -rk_n
                        v_out_l = finite_mass_outgoing_np(hv, n_eff_l, rk_v)
                        ro = rollout_shuttle_p3_rk4(rk_p, v_out_l, dt=0.015, max_t=3.0)
                        legal_ok = bool(contact_ok and ro["legal"])
                        vn_exec = float(np.dot(rk_v, n_eff_l))

                        act_obj = dec["action"]
                        exec_feat = build_p3_exec_feat(
                            self_p, self_v, tilt_d, hp, hv, dec["interception"]["t_hit_s"],
                            1, act_obj, dec["ballistics"]["v_rkt_req_mps"], dec["ballistics"]["pred_net_z_m"],
                        )
                        shot_records.append({
                            "rally_id": b_idx * lanes + i,
                            "opponent_id": args.opponent_id,
                            "seed": args.seed,
                            "hitter": turn[i],
                            "shot_idx": shots_cnt[i],
                            "zone_id": act_obj.zone.zone_id,
                            "category": act_obj.zone.category,
                            "hit_x_m": round(float(hp[0]), 3),
                            "ee_err_m": round(ee_err, 4),
                            "vn_exec_mps": round(vn_exec, 3),
                            "legal_return": legal_ok,
                            "robot_fall": False,
                            "pred_land_xy_m": [round(float(x), 3) for x in dec["ballistics"]["pred_land_xy"]],
                            "actual_land_xy_m": [round(float(x), 3) for x in ro["land_xy"]],
                            "actual_apex_z_m": round(float(ro["apex_z_m"]), 3),
                            "pred_flight_t_s": round(float(dec["ballistics"]["pred_flight_t_s"]), 3),
                            "actual_flight_t_s": round(float(ro["flight_t_s"]), 3),
                            "pred_post_self_xy_m": [round(float(x), 3) for x in act_obj.ready_xy_m],
                            "actual_post_self_xy_m": [round(float(x), 3) for x in self_p[:2]],
                            "exec_feat": [round(float(x), 5) for x in exec_feat],
                        })

                        if turn[i] == "A":
                            rally_cats[i].append(act_obj.zone.category)
                            if legal_ok:
                                rally_lands[i].append(float(ro["land_xy"][0]))

                        if not legal_ok:
                            winner[i] = "B" if turn[i] == "A" else "A"
                            active[i] = False
                        else:
                            shots_cnt[i] += 1
                            if shots_cnt[i] >= args.max_shots:
                                winner[i] = "draw"
                                active[i] = False
                            else:
                                # Launch real outgoing shuttle to other side & update hitter's tactical ready anchor!
                                if turn[i] == "A":
                                    ready_a[i] = np.array(act_obj.ready_xy_m, dtype=np.float32)
                                    ball_p[i] = rk_p.copy()
                                    ball_v[i] = v_out_l.copy()
                                    turn[i] = "B"
                                else:
                                    ready_b[i] = np.array(act_obj.ready_xy_m, dtype=np.float32)
                                    ball_p[i] = side_b_to_world_pos_np(rk_p)
                                    ball_v[i] = side_b_to_world_vec_np(v_out_l)
                                    turn[i] = "A"
                                _plan_lane(i)

            for i in range(B_cur):
                all_rallies.append({
                    "pair_id": batch[i]["pair_id"],
                    "serve_to": batch[i]["serve_to"],
                    "winner": winner[i] or "draw",
                    "shots": shots_cnt[i],
                    "cats_a": rally_cats[i],
                    "lands_a": rally_lands[i],
                    "falls_a": falls_a[i],
                    "falls_b": falls_b[i],
                })

        # Write zero-cherry-picking shot records
        jsonl_path = args.output / "shot_records_p3.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in shot_records:
                f.write(json.dumps(r) + "\n")

        # Aggregate paired side-swapped win rate & full-court rally metrics
        a_wins = sum(1 for r in all_rallies if r["winner"] == "A")
        b_wins = sum(1 for r in all_rallies if r["winner"] == "B")
        draws = sum(1 for r in all_rallies if r["winner"] == "draw")
        out_a, out_b = [], []
        for pid in range(args.num_serves):
            pr = [r for r in all_rallies if r["pair_id"] == pid]
            for r in pr:
                out_a.append(1.0 if r["winner"] == "A" else (0.5 if r["winner"] == "draw" else 0.0))
                out_b.append(1.0 if r["winner"] == "B" else (0.5 if r["winner"] == "draw" else 0.0))
        ci = paired_winrate_bootstrap_ci(np.array(out_a, dtype=np.float64), np.array(out_b, dtype=np.float64)) if out_a else {}

        leg_shots = [r for r in shot_records if r["legal_return"]]
        back_shots = [r for r in shot_records if r["hit_x_m"] <= -1.2]
        back_leg = [r for r in back_shots if r["legal_return"]]

        summary = {
            "schema": "phase3-real-physx-dual-dog-v1",
            "router_a": args.router_a,
            "router_b": args.router_b,
            "rallies": len(all_rallies),
            "a_wins": a_wins,
            "b_wins": b_wins,
            "draws": draws,
            "a_win_rate": round((a_wins + 0.5 * draws) / max(1, len(all_rallies)), 4),
            "paired_bootstrap_ci": ci,
            "mean_rally_shots": round(float(np.mean([r["shots"] for r in all_rallies])), 2),
            "rallies_ge_4shots": sum(1 for r in all_rallies if r["shots"] >= 4),
            "total_shots_logged": len(shot_records),
            "overall_shot_legal_rate": round(len(leg_shots) / max(1, len(shot_records)), 4),
            "mean_legal_land_x_m": round(float(np.mean([r["actual_land_xy_m"][0] for r in leg_shots])), 2) if leg_shots else None,
            "p90_legal_land_x_m": round(float(np.percentile([r["actual_land_xy_m"][0] for r in leg_shots], 90)), 2) if leg_shots else None,
            "mean_legal_apex_m": round(float(np.mean([r["actual_apex_z_m"] for r in leg_shots])), 2) if leg_shots else None,
            "mean_vn_exec_mps": round(float(np.mean([r["vn_exec_mps"] for r in leg_shots])), 2) if leg_shots else None,
            "backcourt_shots_n": len(back_shots),
            "backcourt_legal_rate": round(len(back_leg) / max(1, len(back_shots)), 4) if back_shots else None,
            "backcourt_mean_land_x_m": round(float(np.mean([r["actual_land_xy_m"][0] for r in back_leg])), 2) if back_leg else None,
            "falls_a": sum(r["falls_a"] for r in all_rallies),
            "falls_b": sum(r["falls_b"] for r in all_rallies),
            "peak_bms_sum12_nm": round(peak_bms, 2),
            "shot_records_path": str(jsonl_path),
        }
        (args.output / "summary_dual_dog_p3.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("=== PHASE 3 REAL PHYSX DUAL-DOG FULL-COURT MATCH SUMMARY ===")
        print(json.dumps(summary, indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)
    finally:
        if os.environ.get("QUADSMASH_DISABLE_APP_SHUTDOWN") != "1":
            app.close()
        os._exit(0)


if __name__ == "__main__":
    main()
