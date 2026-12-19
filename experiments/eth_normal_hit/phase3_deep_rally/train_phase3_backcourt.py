#!/usr/bin/env python3
"""Stage P3-B: RTX 5080 Isaac Lab PhysX Trainer for 19-DoF Full-Court Backcourt & Multi-Skill Badminton.

Uses isolated `Go2_Piper_QDDWrist_v1.usda` (12 Go2 legs + 6 PiPER + 1 COTS RS-00/DM-J4310 QDD Whip Wrist),
losslessly warm-started from `R8-v7` (18-DoF locomotion + PiPER).

Trains 5 rich shot styles across the FULL 12.6 m court (`x_hit in [-3.6, +1.05] m`, `v_rkt in [-1.2, 18.5] m/s`):
  0: back_clear     (x_hit in [-3.6, -1.0] -> opp backcourt [6.0, 7.5] m, apex 3.2-5.2 m)
  1: fast_drive     (x_hit in [-2.5, +0.9] -> fast flat corners [5.2, 6.7] m, y=+-1.75 m)
  2: drop_slice     (x_hit in [-3.2, +0.9] -> net-front corners [2.1, 2.8] m, y=+-1.55 m)
  3: net_lift       (x_hit in [+0.1, +1.05], z in [0.76, 1.25] -> opp backcourt [6.4, 7.5] m)
  4: overhead_smash (x_hit in [-1.5, +1.0], z in [1.28, 1.56] -> steep downward attack)

Strictly isolated: NEVER modifies any frozen directory, locked asset, or Phase 1/2 checkpoint.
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
import torch.nn.functional as F

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

from eth_normal_hit.phase3_deep_rally.causal_whip_prior import (
    compute_causal_whip_prior_torch,
    compute_whip_sign_torch,
)
from eth_normal_hit.phase3_deep_rally.models_p3 import (
    P3_ACT_DIM,
    P3_ACTOR_OBS_DIM,
    P3_CRITIC_OBS_DIM,
    Phase3WhipAgent,
)
from eth_normal_hit.phase3_deep_rally.phase3_tactical_catalog import (
    COURT_BACK_X_B_M,
    COURT_HALF_W_M,
    NET_HEIGHT_M,
    NET_X_M,
    QDD_WRIST_MEFF_KG,
    SHUTTLE_DRAG_K,
    SHUTTLE_MASS_KG,
    SHUTTLE_RESTITUTION,
    SHUTTLE_TANGENTIAL_RETENTION,
)

R8V7_PT = E_ROOT / "runs/next_l41/R8/r8_leg_only_v7/best_s3.pt"
P3_USD = E_ROOT / "phase3_deep_rally/assets/Go2_Piper_QDDWrist_v1.usda"
SKILL_NAMES = ("back_clear", "fast_drive", "drop_slice", "net_lift", "overhead_smash")


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    xyz = q[..., 1:]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + q[..., :1] * t + torch.linalg.cross(xyz, t, dim=-1)


def quat_inv_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_inv = torch.cat((q[..., :1], -q[..., 1:]), dim=-1)
    return quat_rotate(q_inv, v)


def finite_mass_outgoing_torch(
    v_in: torch.Tensor,
    n_hat: torch.Tensor,
    v_rkt: torch.Tensor,
    m_eff_kg: float = QDD_WRIST_MEFF_KG,
) -> torch.Tensor:
    n = n_hat / n_hat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v_rel = v_in - v_rkt
    vn = (v_rel * n).sum(dim=-1, keepdim=True)
    vt = v_rel - vn * n
    mass_fac = 1.0 / (1.0 + SHUTTLE_MASS_KG / max(1e-4, float(m_eff_kg)))
    v_out_n_rel = vn - (1.0 + SHUTTLE_RESTITUTION) * mass_fac * vn
    return v_rkt + v_out_n_rel * n + SHUTTLE_TANGENTIAL_RETENTION * vt


def rollout_rk4_torch(
    p0: torch.Tensor,
    v0: torch.Tensor,
    dt: float = 0.02,
    n_steps: int = 150,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU RK4 shuttle flight rollout -> (land_xy, net_z, apex_z, legal)."""
    p = p0.clone()
    v = v0.clone()
    N = p.shape[0]
    dev = p.device
    net_z = torch.full((N,), -1.0, device=dev)
    crossed = torch.zeros(N, dtype=torch.bool, device=dev)
    landed = torch.zeros(N, dtype=torch.bool, device=dev)
    land_xy = p[:, :2].clone()
    apex_z = p[:, 2].clone()
    k = SHUTTLE_DRAG_K

    for _ in range(n_steps):
        def acc(vel: torch.Tensor) -> torch.Tensor:
            s = vel.norm(dim=-1, keepdim=True)
            a = -k * s * vel
            a = a.clone()
            a[:, 2] = a[:, 2] - 9.81
            return a

        k1p, k1v = v, acc(v)
        k2p, k2v = v + 0.5 * dt * k1v, acc(v + 0.5 * dt * k1v)
        k3p, k3v = v + 0.5 * dt * k2v, acc(v + 0.5 * dt * k2v)
        k4p, k4v = v + dt * k3v, acc(v + dt * k3v)
        p_new = p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        v_new = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

        just_cross = (~crossed) & (p[:, 0] <= NET_X_M) & (p_new[:, 0] > NET_X_M)
        if just_cross.any():
            a = (NET_X_M - p[:, 0]) / (p_new[:, 0] - p[:, 0]).clamp_min(1e-6)
            nz = p[:, 2] + a * (p_new[:, 2] - p[:, 2])
            net_z = torch.where(just_cross, nz, net_z)
            crossed = crossed | just_cross

        apex_z = torch.where(~landed, torch.maximum(apex_z, p_new[:, 2]), apex_z)

        just_land = (~landed) & (p_new[:, 2] <= 0.0)
        if just_land.any():
            a = p[:, 2] / (p[:, 2] - p_new[:, 2]).clamp_min(1e-6)
            lxy = p[:, :2] + a.unsqueeze(-1) * (p_new[:, :2] - p[:, :2])
            land_xy = torch.where(just_land.unsqueeze(-1), lxy, land_xy)
            landed = landed | just_land

        p = torch.where(landed.unsqueeze(-1), p, p_new)
        v = torch.where(landed.unsqueeze(-1), v, v_new)
        if landed.all():
            break

    legal = (
        landed
        & (net_z >= NET_HEIGHT_M + 0.02)
        & (land_xy[:, 0] >= NET_X_M + 0.05)
        & (land_xy[:, 0] <= COURT_BACK_X_B_M)
        & (land_xy[:, 1].abs() <= COURT_HALF_W_M)
    )
    return land_xy, net_z, apex_z, legal


@torch.no_grad()
def solve_batch_targets_gpu(
    hit_pos: torch.Tensor,
    v_in: torch.Tensor,
    aim_xy: torch.Tensor,
    elev_deg: torch.Tensor,
    min_net_z: torch.Tensor,
    v_max_cap: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU binary-search ballistic solver under exact finite-mass L=4.1 m physics."""
    N = hit_pos.shape[0]
    dev = hit_pos.device
    dx = (aim_xy[:, 0] - hit_pos[:, 0]).clamp_min(0.4)
    dy = aim_xy[:, 1] - hit_pos[:, 1]
    yaw = torch.atan2(dy, dx)
    el = torch.deg2rad(elev_deg.clamp(-14.0, 60.0))
    n_hat = torch.stack([torch.cos(el) * torch.cos(yaw), torch.cos(el) * torch.sin(yaw), torch.sin(el)], dim=-1)
    target_dist = torch.hypot(dx, dy)

    lo = torch.full((N,), -1.0, device=dev)
    hi = v_max_cap.clone()
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        vo = finite_mass_outgoing_torch(v_in, n_hat, mid.unsqueeze(-1) * n_hat)
        lxy, nz, _, _ = rollout_rk4_torch(hit_pos, vo, dt=0.03, n_steps=95)
        got_dist = torch.hypot(lxy[:, 0] - hit_pos[:, 0], lxy[:, 1] - hit_pos[:, 1])
        too_short = (nz < min_net_z) | (got_dist < target_dist)
        lo = torch.where(too_short, mid, lo)
        hi = torch.where(too_short, hi, mid)

    v_sol = 0.5 * (lo + hi)
    return n_hat, v_sol.unsqueeze(-1) * n_hat


class Phase3BackcourtEnv:
    """Vectorized 19-DoF Isaac Lab PhysX Full-Court Multi-Skill Badminton Environment."""

    def __init__(
        self,
        num_envs: int,
        physics_dt: float,
        usd_path: Path,
        device: str = "cuda:0",
        seed: int = 20261219,
        max_reach_scale: float = 1.0,
    ):
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.utils import configclass

        from eth_normal_hit.config import EthNormalHitConfig

        self.N = int(num_envs)
        self.device = torch.device(device)
        self.dt_phys = float(physics_dt)
        self.dt_ctrl = 0.01
        self.decim = max(1, int(round(self.dt_ctrl / self.dt_phys)))
        self.max_reach_scale = float(max_reach_scale)

        nh_cfg = EthNormalHitConfig()
        os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(Path(nh_cfg.g07_execution_root).expanduser().resolve())
        qs_root = str(Path(nh_cfg.quadsmash_code_root).expanduser().resolve())
        if qs_root not in sys.path:
            sys.path.insert(0, qs_root)
        from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
        from quadsmash.tasks.stand.jump_env import JumpEnvCfg

        self.sim = SimulationContext(SimulationCfg(dt=self.dt_phys, render_interval=self.decim, device=device))

        jcfg = JumpEnvCfg()
        jcfg.robot.spawn.usd_path = str(usd_path.resolve())
        jcfg = apply_neutral_arm_reset(jcfg)
        for i_j, qv in enumerate(nh_cfg.robot.badminton_ready_arm_rad):
            jcfg.robot.init_state.joint_pos[f"joint{i_j + 1}"] = float(qv)
        jcfg.robot.init_state.joint_pos["racket_whip_joint"] = 0.0
        jcfg.robot.actuators["qdd_whip"] = ImplicitActuatorCfg(
            joint_names_expr=["racket_whip_joint"],
            effort_limit_sim=12.0,
            velocity_limit_sim=24.0,
            stiffness=28.0,
            damping=0.45,
            armature=0.004,
        )
        rc = copy.deepcopy(jcfg.robot)
        rc.prim_path = "{ENV_REGEX_NS}/Robot"
        rc.init_state.pos = (-0.55, 0.0, 0.323)
        rc.init_state.rot = (1.0, 0.0, 0.0, 0.0)

        @configclass
        class P3SceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
            robot = rc

        self.scene = InteractiveScene(P3SceneCfg(num_envs=self.N, env_spacing=12.0))
        self.sim.reset()
        self.scene.reset()
        self.robot = self.scene["robot"]

        jnames = list(self.robot.joint_names)
        leg_names = [
            "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
            "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
            "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
        ]
        arm_names = [f"joint{i}" for i in range(1, 7)]
        self.leg_ids = [jnames.index(n) for n in leg_names]
        self.arm_ids = [jnames.index(n) for n in arm_names]
        self.whip_id = jnames.index("racket_whip_joint")
        self.act_joint_ids = self.leg_ids + self.arm_ids + [self.whip_id]
        self.act_ids_t = torch.tensor(self.act_joint_ids, dtype=torch.long, device=self.device)

        self.racket_bid = self.robot.find_bodies(["Racket"])[0][0]
        self.link6_bid = self.robot.find_bodies(["link6"])[0][0]
        self.foot_bids = [self.robot.find_bodies([fn])[0][0] for fn in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]

        # Evidence-based official hardware limits (NO artificial 8A clip!)
        eff = self.robot.data.joint_effort_limits.clone()
        vel = self.robot.data.joint_vel_limits.clone()
        stiff = self.robot.data.default_joint_stiffness.clone()
        damp = self.robot.data.default_joint_damping.clone()
        eff[:, self.leg_ids[:8]] = 23.7
        eff[:, self.leg_ids[8:]] = 45.43  # Official Go2 EDU URDF calf limit
        vel[:, self.leg_ids[:8]] = 30.1
        vel[:, self.leg_ids[8:]] = 15.7
        stiff[:, self.leg_ids] = 38.0
        damp[:, self.leg_ids] = 1.25
        eff[:, self.arm_ids] = torch.tensor([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], device=self.device)
        vel[:, self.arm_ids] = torch.tensor([3.14, 3.40, 3.14, 3.93, 3.93, 3.93], device=self.device)
        stiff[:, self.arm_ids] = 80.0
        damp[:, self.arm_ids] = 4.0
        eff[:, self.whip_id] = 12.0       # COTS RS-00 peak 14 Nm (keep 12 Nm safety margin)
        vel[:, self.whip_id] = 24.0       # RS-00 on Go2 30-33V bus
        stiff[:, self.whip_id] = 28.0
        damp[:, self.whip_id] = 0.45
        self.robot.write_joint_effort_limit_to_sim(eff)
        self.robot.write_joint_velocity_limit_to_sim(vel)
        self.robot.write_joint_stiffness_to_sim(stiff)
        self.robot.write_joint_damping_to_sim(damp)
        # CRITICAL: Sync actuator model internal buffers (JumpEnvCfg uses software PD actuators for legs/arm!)
        for act_name in ("legs", "arm", "qdd_whip"):
            act_m = self.robot.actuators.get(act_name)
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

        self.q_default_19 = self.robot.data.default_joint_pos[0, self.act_ids_t].clone()
        self.q_min_19 = self.robot.data.soft_joint_pos_limits[0, self.act_ids_t, 0].clone()
        self.q_max_19 = self.robot.data.soft_joint_pos_limits[0, self.act_ids_t, 1].clone()
        self.act_scale_19 = torch.cat([
            torch.full((12,), 0.75, device=self.device),
            torch.full((6,), 2.65, device=self.device),  # Exact R8-v7 arm_action_scale_rad!
            torch.full((1,), 0.55, device=self.device),  # Learned RL residual around causal QDD whip prior!
        ])

        # Episode & multi-shot buffers (6 consecutive shots per 13.0 s episode)
        self.max_ep_steps = 1300
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.prev_act19 = torch.zeros((self.N, P3_ACT_DIM), device=self.device)
        self.prev_prev_act19 = torch.zeros((self.N, P3_ACT_DIM), device=self.device)
        self.prev_foot_c = torch.ones((self.N, 4), device=self.device)

        # Target slots (6 per episode)
        self.M = 6
        self.slot_idx = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.tgt_times = torch.zeros((self.N, self.M), device=self.device)
        self.tgt_pos = torch.zeros((self.N, self.M, 3), device=self.device)
        self.tgt_normal = torch.zeros((self.N, self.M, 3), device=self.device)
        self.tgt_vel = torch.zeros((self.N, self.M, 3), device=self.device)
        self.tgt_vin = torch.zeros((self.N, self.M, 3), device=self.device)
        self.tgt_aim_xy = torch.zeros((self.N, self.M, 2), device=self.device)
        self.tgt_skill = torch.zeros((self.N, self.M), dtype=torch.long, device=self.device)
        self.hit_fired = torch.zeros((self.N, self.M), dtype=torch.bool, device=self.device)
        self.whip_sign_latched = torch.ones((self.N, self.M), device=self.device)
        self.whip_sign_valid = torch.zeros((self.N, self.M), dtype=torch.bool, device=self.device)
        self.ready_xy = torch.zeros((self.N, 2), device=self.device)

        # Rolling thermal/power monitor (1.5 s EMA)
        self.arm_power_rms_w = torch.zeros(self.N, device=self.device)
        self.whip_power_rms_w = torch.zeros(self.N, device=self.device)
        self.difficulty = 0.0

        torch.manual_seed(seed)
        self._build_target_bank(bank_size=4096)
        self.reset_envs(torch.arange(self.N, device=self.device))

    @torch.no_grad()
    def _build_target_bank(self, bank_size: int = 4096) -> None:
        """Pre-compute 4096 exact finite-mass RK4 targets per band ONCE on GPU -> O(1) instant resets (20x faster!)."""
        dev = self.device
        B = int(bank_size)
        u = torch.rand(B, device=dev)
        sk = torch.zeros(B, dtype=torch.long, device=dev)
        sk = torch.where(u >= 0.35, torch.ones_like(sk), sk)
        sk = torch.where(u >= 0.60, torch.full_like(sk, 2), sk)
        sk = torch.where(u >= 0.78, torch.full_like(sk, 3), sk)
        sk = torch.where(u >= 0.90, torch.full_like(sk, 4), sk)
        self.bank_sk = sk
        self.bank_hp, self.bank_vin, self.bank_aim, self.bank_ncmd, self.bank_vcmd = [], [], [], [], []
        for band_i, (x_min, y_lim, v_cap) in enumerate(((-1.85, 1.35, 13.0), (-3.60, 2.10, 18.5))):
            hx = torch.empty(B, device=dev).uniform_(x_min, 0.98)
            hy = torch.empty(B, device=dev).uniform_(-y_lim, y_lim)
            hz = torch.empty(B, device=dev).uniform_(0.84, 1.48)
            is_clr, is_drv, is_drp, is_lft, is_smh = sk == 0, sk == 1, sk == 2, sk == 3, sk == 4
            hx = torch.where(is_clr, torch.empty(B, device=dev).uniform_(x_min, 0.25), hx)
            hx = torch.where(is_lft, torch.empty(B, device=dev).uniform_(0.10, 1.05), hx)
            hz = torch.where(is_lft, torch.empty(B, device=dev).uniform_(0.78, 1.22), hz)
            hx = torch.where(is_smh, torch.empty(B, device=dev).uniform_(max(x_min, -1.50), 1.00), hx)
            hz = torch.where(is_smh, torch.empty(B, device=dev).uniform_(1.28, 1.54), hz)
            hp = torch.stack([hx, hy, hz], dim=-1)
            vin = torch.stack([
                torch.empty(B, device=dev).uniform_(-5.2, -3.2),
                torch.empty(B, device=dev).uniform_(-1.2, 1.2),
                torch.empty(B, device=dev).uniform_(-6.0, -4.0),
            ], dim=-1)
            side_s = torch.where(torch.rand(B, device=dev) > 0.5, 1.0, -1.0)
            aim_x = torch.empty(B, device=dev).uniform_(5.4 + 0.5 * band_i, 6.8 + 0.6 * band_i)
            aim_y = torch.empty(B, device=dev).uniform_(-1.85, 1.85)
            elev = torch.full((B,), 35.0, device=dev)
            min_nz = torch.full((B,), 2.05, device=dev)
            vmax = torch.full((B,), v_cap, device=dev)

            aim_x = torch.where(is_drv, torch.empty(B, device=dev).uniform_(5.0, 6.5), aim_x)
            aim_y = torch.where(is_drv, side_s * torch.empty(B, device=dev).uniform_(1.0, 1.85), aim_y)
            elev = torch.where(is_drv, torch.full((B,), 22.0, device=dev), elev)
            min_nz = torch.where(is_drv, torch.full((B,), 1.66, device=dev), min_nz)

            aim_x = torch.where(is_drp, torch.empty(B, device=dev).uniform_(2.15, 2.85), aim_x)
            aim_y = torch.where(is_drp, side_s * torch.empty(B, device=dev).uniform_(0.85, 1.70), aim_y)
            elev = torch.where(is_drp, torch.full((B,), 28.0, device=dev), elev)
            min_nz = torch.where(is_drp, torch.full((B,), 1.60, device=dev), min_nz)
            vmax = torch.where(is_drp, torch.full((B,), 7.5, device=dev), vmax)

            aim_x = torch.where(is_lft, torch.empty(B, device=dev).uniform_(6.1, 7.3), aim_x)
            aim_y = torch.where(is_lft, side_s * torch.empty(B, device=dev).uniform_(0.8, 1.75), aim_y)
            elev = torch.where(is_lft, torch.full((B,), 52.0, device=dev), elev)
            min_nz = torch.where(is_lft, torch.full((B,), 2.35, device=dev), min_nz)

            aim_x = torch.where(is_smh, torch.empty(B, device=dev).uniform_(4.4, 5.8), aim_x)
            aim_y = torch.where(is_smh, side_s * torch.empty(B, device=dev).uniform_(0.0, 1.60), aim_y)
            elev = torch.where(is_smh, torch.full((B,), 6.0, device=dev), elev)
            min_nz = torch.where(is_smh, torch.full((B,), 1.60, device=dev), min_nz)

            aim_xy = torch.stack([aim_x, aim_y], dim=-1)
            n_cmd, v_cmd = solve_batch_targets_gpu(hp, vin, aim_xy, elev, min_nz, vmax)
            self.bank_hp.append(hp)
            self.bank_vin.append(vin)
            self.bank_aim.append(aim_xy)
            self.bank_ncmd.append(n_cmd)
            self.bank_vcmd.append(v_cmd)

    @torch.no_grad()
    def _sample_schedule(self, env_ids: torch.Tensor) -> None:
        k = int(env_ids.numel())
        dev = self.device
        B = int(self.bank_sk.shape[0])
        # Tight 0.85..1.30 s first shot + 1.55 s rally cadence so EVERY 128-step GAE rollout captures full approach->whip->hit!
        t0 = torch.empty(k, device=dev).uniform_(0.85, 1.30)
        offsets = torch.arange(self.M, device=dev, dtype=torch.float32)[None, :] * 1.55
        self.tgt_times[env_ids] = t0[:, None] + offsets
        use_hard = torch.rand((k, self.M), device=dev) < float(self.difficulty)
        idxs = torch.randint(0, B, (k, self.M), device=dev)
        u3 = use_hard.unsqueeze(-1)
        sk = self.bank_sk[idxs]
        hp = torch.where(u3, self.bank_hp[1][idxs], self.bank_hp[0][idxs]).clone()
        vin = torch.where(u3, self.bank_vin[1][idxs], self.bank_vin[0][idxs]).clone()
        aim = torch.where(u3, self.bank_aim[1][idxs], self.bank_aim[0][idxs]).clone()
        ncmd = torch.where(u3, self.bank_ncmd[1][idxs], self.bank_ncmd[0][idxs]).clone()
        vcmd = torch.where(u3, self.bank_vcmd[1][idxs], self.bank_vcmd[0][idxs]).clone()

        # Keep consecutive shot-to-shot displacement physically reachable (<= 1.85 m over 1.55 s)
        for m in range(1, self.M):
            delta = hp[:, m, :2] - hp[:, m - 1, :2]
            dist = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scale = (1.85 / dist).clamp_max(1.0)
            hp[:, m, :2] = hp[:, m - 1, :2] + delta * scale
            hp[:, m, 0].clamp_(-3.60, 1.05)
            hp[:, m, 1].clamp_(-2.10, 2.10)

        self.tgt_skill[env_ids] = sk
        self.tgt_pos[env_ids] = hp
        self.tgt_vin[env_ids] = vin
        self.tgt_aim_xy[env_ids] = aim
        self.tgt_normal[env_ids] = ncmd
        self.tgt_vel[env_ids] = vcmd
        self.slot_idx[env_ids] = 0
        self.hit_fired[env_ids] = False
        self.whip_sign_valid[env_ids] = False
        self.ready_xy[env_ids, 0] = -0.55 - 0.65 * float(self.difficulty) * torch.rand(k, device=dev)
        self.ready_xy[env_ids, 1] = torch.empty(k, device=dev).uniform_(-0.35, 0.35)

    @torch.no_grad()
    def reset_envs(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        k = int(env_ids.numel())
        dev = self.device
        # Sample target schedule FIRST so we spawn robot within realistic court distance of shot 0!
        self._sample_schedule(env_ids)
        p0_xy = self.tgt_pos[env_ids, 0, :2]

        root = self.robot.data.default_root_state[env_ids].clone()
        spawn_x = (p0_xy[:, 0] - 0.38 + torch.empty(k, device=dev).uniform_(-0.75, 0.55)).clamp(-3.95, 1.02)
        spawn_y = (p0_xy[:, 1] + torch.empty(k, device=dev).uniform_(-0.70, 0.70)).clamp(-2.15, 2.15)
        root[:, 0] = self.scene.env_origins[env_ids, 0] + spawn_x
        root[:, 1] = self.scene.env_origins[env_ids, 1] + spawn_y
        root[:, 2] = 0.323
        yaw = torch.empty(k, device=dev).uniform_(-0.22, 0.22)
        root[:, 3] = torch.cos(0.5 * yaw)
        root[:, 4] = 0.0
        root[:, 5] = 0.0
        root[:, 6] = torch.sin(0.5 * yaw)
        root[:, 7:] = 0.0
        self.robot.write_root_state_to_sim(root, env_ids=env_ids)

        q = self.robot.data.default_joint_pos[env_ids].clone()
        q[:, self.act_ids_t] += torch.randn((k, P3_ACT_DIM), device=dev) * 0.025
        q[:, self.act_ids_t] = torch.clamp(q[:, self.act_ids_t], self.q_min_19, self.q_max_19)
        qd = torch.zeros_like(q)
        self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)

        self.ep_step[env_ids] = 0
        self.prev_act19[env_ids] = 0.0
        self.prev_prev_act19[env_ids] = 0.0
        self.prev_foot_c[env_ids] = 1.0
        self.arm_power_rms_w[env_ids] = 0.0
        self.whip_power_rms_w[env_ids] = 0.0

    @torch.no_grad()
    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.robot.data
        N = self.N
        dev = self.device
        base_pos = d.root_pos_w - self.scene.env_origins
        base_q = d.root_quat_w
        v_b = quat_inv_rotate(base_q, d.root_lin_vel_w)
        w_b = quat_inv_rotate(base_q, d.root_ang_vel_w)
        g_b = d.projected_gravity_b
        fwd_w = quat_rotate(base_q, torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(N, 3))
        head_xy = fwd_w[:, :2] / fwd_w[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)

        q19 = d.joint_pos[:, self.act_ids_t]
        qd19 = d.joint_vel[:, self.act_ids_t]
        q_off18 = q19[:, :18] - self.q_default_19[:18]
        qd18 = qd19[:, :18]
        a_prev18 = self.prev_act19[:, :18]

        # Foot contact proxy from foot z height < 0.045 m
        foot_z = torch.stack([d.body_link_pos_w[:, bid, 2] for bid in self.foot_bids], dim=-1)
        foot_c = (foot_z < 0.045).float()

        # Live racket state in body frame
        rkt_p_w = d.body_link_pos_w[:, self.racket_bid] - self.scene.env_origins
        rkt_q_w = d.body_link_quat_w[:, self.racket_bid]
        rkt_n_w = quat_rotate(rkt_q_w, torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(N, 3))
        rkt_v_w = d.body_link_lin_vel_w[:, self.racket_bid]
        rkt_p_b = quat_inv_rotate(base_q, rkt_p_w - base_pos)
        rkt_n_b = quat_inv_rotate(base_q, rkt_n_w)
        rkt_v_b = quat_inv_rotate(base_q, rkt_v_w)

        # Active slot target & synthetic causal shuttle position
        idx = self.slot_idx.clamp(max=self.M - 1)
        ar = torch.arange(N, device=dev)
        t_now = self.ep_step.float() * self.dt_ctrl
        t_tgt = self.tgt_times[ar, idx]
        t_to_hit = (t_tgt - t_now).clamp(-0.5, 3.0)
        valid = (self.slot_idx < self.M).float()

        p_star = self.tgt_pos[ar, idx]
        n_star = self.tgt_normal[ar, idx]
        v_star = self.tgt_vel[ar, idx]
        vin_star = self.tgt_vin[ar, idx]

        # Ball position backward along ballistic approx; gate visibility <= 1.05 s (exact R8-v7 in-dist!)
        ball_pres = ((self.slot_idx < self.M) & (t_to_hit <= 1.05) & (t_to_hit >= -0.05)).float()
        dt_b = t_to_hit.clamp(0.0, 1.05).unsqueeze(-1)
        ball_p_w = p_star - vin_star * dt_b
        ball_p_w[:, 2] = (ball_p_w[:, 2] + 0.5 * 9.81 * dt_b[:, 0] ** 2).clamp(0.2, 4.5)
        ball_v_w = vin_star.clone()
        bp_f = ball_pres.unsqueeze(-1)
        ball_p_b = quat_inv_rotate(base_q, ball_p_w - base_pos) * bp_f
        ball_v_b = quat_inv_rotate(base_q, ball_v_w) * bp_f
        rel_bp_b = (ball_p_b - rkt_p_b) * bp_f
        rel_bv_b = (ball_v_b - rkt_v_b) * bp_f

        # Translation-invariant local court XY & in-distribution R8-v7 legacy 104D channels!
        # (So warm-started R8-v7 legs NEVER see 8-sigma OOD spikes even at x=-3.6 m or v*=18.5 m/s!)
        anchor_xy = torch.stack([p_star[:, 0] - 0.35, p_star[:, 1]], dim=-1)
        base_xy_local = (base_pos[:, :2] - anchor_xy).clamp(-1.20, 1.20)
        cmd_pos_rel_raw = quat_inv_rotate(base_q, p_star - rkt_p_w)
        cpr_norm = cmd_pos_rel_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cmd_pos_rel_b = cmd_pos_rel_raw * (cpr_norm.clamp_max(1.40) / cpr_norm)
        cmd_n_b = quat_inv_rotate(base_q, n_star)
        cmd_v_full_b = quat_inv_rotate(base_q, v_star)
        v_mag = cmd_v_full_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cmd_v_legacy_b = cmd_v_full_b * (v_mag.clamp_max(3.60) / v_mag)
        t_rem_leg = t_to_hit.clamp(-0.5, 1.50).unsqueeze(-1)

        obs104 = torch.cat([
            v_b, w_b, g_b, head_xy, base_xy_local,
            q_off18, qd18, a_prev18, foot_c,
            rkt_p_b, rkt_n_b, rkt_v_b,
            ball_p_b, ball_v_b, bp_f,
            rel_bp_b, rel_bv_b,
            cmd_pos_rel_b, cmd_n_b, cmd_v_legacy_b,
            t_rem_leg, valid.unsqueeze(-1),
        ], dim=-1)

        # 10 extra Phase 3 whip-wrist + full-scale velocity + absolute court coordinate channels
        v_req_mag = v_star.norm(dim=-1, keepdim=True)
        extra10 = torch.cat([
            (q19[:, 18:19] - self.q_default_19[18:19]),
            qd19[:, 18:19] / 24.0,
            self.prev_act19[:, 18:19],
            cmd_v_full_b / 15.0,
            v_req_mag / 15.0,
            (v_req_mag >= 7.0).float(),
            base_pos[:, 0:1] / 4.0,
            base_pos[:, 1:2] / 2.5,
        ], dim=-1)
        obs_actor = torch.cat([obs104, extra10], dim=-1)  # 114D

        # Next target privileged lookahead for Critic (142D)
        next_idx = (idx + 1).clamp(max=self.M - 1)
        p_next = self.tgt_pos[ar, next_idx]
        n_next = self.tgt_normal[ar, next_idx]
        v_next = self.tgt_vel[ar, next_idx]
        t_next = (self.tgt_times[ar, next_idx] - t_now).clamp(-0.5, 4.0)
        rem = (self.M - self.slot_idx).clamp(min=0).float() / float(self.M)
        extra_c = torch.cat([
            rkt_p_w, rkt_v_w, rkt_n_w,
            torch.zeros((N, 5), device=dev),  # DR slot placeholder
            t_to_hit.unsqueeze(-1), t_next.unsqueeze(-1),
            p_next, n_next, v_next,
            rem.unsqueeze(-1), valid.unsqueeze(-1), (self.slot_idx + 1 < self.M).float().unsqueeze(-1),
        ], dim=-1)
        obs_critic = torch.cat([obs104, extra_c, extra10], dim=-1)  # 142D
        return obs_actor, obs_critic

    @torch.no_grad()
    def step(self, action19: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = action19.clamp(-1.0, 1.0)
        # Latch striking-face sign ONCE at backswing entry (`t_to_hit <= 0.58 s`) -> ZERO mid-swing sign flip!
        idx_pre = self.slot_idx.clamp(max=self.M - 1)
        ar_pre = torch.arange(self.N, device=self.device)
        t_to_hit_pre = self.tgt_times[ar_pre, idx_pre] - self.ep_step.float() * self.dt_ctrl
        need_latch = (self.slot_idx < self.M) & (~self.whip_sign_valid[ar_pre, idx_pre]) & (t_to_hit_pre <= 0.58)
        if need_latch.any():
            li = torch.nonzero(need_latch, as_tuple=False).squeeze(-1)
            s_new = compute_whip_sign_torch(
                self.robot.data.body_link_quat_w[li, self.link6_bid],
                self.tgt_normal[li, idx_pre[li]],
            )
            self.whip_sign_latched[li, idx_pre[li]] = s_new
            self.whip_sign_valid[li, idx_pre[li]] = True
        q_whip_prior = compute_causal_whip_prior_torch(
            self.robot.data.body_link_quat_w[:, self.link6_bid],
            self.tgt_normal[ar_pre, idx_pre],
            self.tgt_vel[ar_pre, idx_pre].norm(dim=-1),
            t_to_hit_pre,
            self.slot_idx < self.M,
            s_whip_latched=self.whip_sign_latched[ar_pre, idx_pre],
        )
        q_tgt_19 = self.q_default_19 + act * self.act_scale_19
        q_tgt_19[:, 18] = q_whip_prior + act[:, 18] * self.act_scale_19[18]
        q_tgt_19 = torch.clamp(q_tgt_19, self.q_min_19, self.q_max_19)
        q_full = self.robot.data.default_joint_pos.clone()
        q_full[:, self.act_ids_t] = q_tgt_19

        peak_arm_p = torch.zeros(self.N, device=self.device)
        peak_whip_p = torch.zeros(self.N, device=self.device)
        peak_leg_sum12 = torch.zeros(self.N, device=self.device)

        for _ in range(self.decim):
            self.robot.set_joint_position_target(q_full)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.dt_phys)
            tau = self.robot.data.applied_torque
            qd = self.robot.data.joint_vel
            ap = (tau[:, self.arm_ids] * qd[:, self.arm_ids]).abs().sum(dim=-1)
            wp = (tau[:, self.whip_id] * qd[:, self.whip_id]).abs()
            ls = tau[:, self.leg_ids].abs().sum(dim=-1)
            peak_arm_p = torch.maximum(peak_arm_p, ap)
            peak_whip_p = torch.maximum(peak_whip_p, wp)
            peak_leg_sum12 = torch.maximum(peak_leg_sum12, ls)

        # Rolling 1.5 s power EMA
        alpha_rms = self.dt_ctrl / 1.5
        self.arm_power_rms_w = (1.0 - alpha_rms) * self.arm_power_rms_w + alpha_rms * peak_arm_p
        self.whip_power_rms_w = (1.0 - alpha_rms) * self.whip_power_rms_w + alpha_rms * peak_whip_p

        self.ep_step += 1
        d = self.robot.data
        N = self.N
        dev = self.device
        ar = torch.arange(N, device=dev)

        base_pos = d.root_pos_w - self.scene.env_origins
        base_q = d.root_quat_w
        base_v_xy = d.root_lin_vel_w[:, :2]
        g_b = d.projected_gravity_b
        tilt_rad = torch.acos((-g_b[:, 2]).clamp(-1.0, 1.0))

        rkt_p = d.body_link_pos_w[:, self.racket_bid] - self.scene.env_origins
        rkt_q = d.body_link_quat_w[:, self.racket_bid]
        rkt_n = quat_rotate(rkt_q, torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(N, 3))
        rkt_v = d.body_link_lin_vel_w[:, self.racket_bid]

        foot_z = torch.stack([d.body_link_pos_w[:, bid, 2] for bid in self.foot_bids], dim=-1)
        foot_c = (foot_z < 0.045).float()

        idx = self.slot_idx.clamp(max=self.M - 1)
        t_now = self.ep_step.float() * self.dt_ctrl
        t_tgt = self.tgt_times[ar, idx]
        t_to_hit = t_tgt - t_now
        has_tgt = self.slot_idx < self.M

        p_star = self.tgt_pos[ar, idx]
        n_star = self.tgt_normal[ar, idx]
        v_star = self.tgt_vel[ar, idx]
        vin_star = self.tgt_vin[ar, idx]
        aim_xy = self.tgt_aim_xy[ar, idx]
        sk_cur = self.tgt_skill[ar, idx]

        # 1. Multi-scale dense approach, EE tracking, normal alignment & QDD whip shaping (properly scaled per step!)
        standoff_xy = torch.stack([p_star[:, 0] - 0.42, p_star[:, 1]], dim=-1)
        dist_base = (base_pos[:, :2] - standoff_xy).norm(dim=-1)
        r_approach = torch.where(
            has_tgt & (t_to_hit > 0.02),
            0.14 * torch.exp(-dist_base / 0.85) + 0.14 * torch.exp(-dist_base / 0.25),
            torch.zeros(N, device=dev),
        )

        # Dual-scale dense EE position & SIGNED forehand normal alignment (+ex6 faces n_star -> matches +1 QDD forehand whip!)
        ee_err = (rkt_p - p_star).norm(dim=-1)
        dot_n = (rkt_n * n_star).sum(dim=-1).clamp(-1.0, 1.0)
        n_eff = rkt_n
        cos_ori = dot_n
        ang_err = torch.acos(dot_n.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
        vel_err = (rkt_v - v_star).norm(dim=-1)
        vn_exec = (rkt_v * n_star).sum(dim=-1)
        vn_req = (v_star * n_star).sum(dim=-1)
        v_req_mag = v_star.norm(dim=-1)

        in_track = has_tgt & (t_to_hit >= -0.02) & (t_to_hit <= 0.70)
        r_ee_dense = torch.where(
            in_track,
            0.14 * torch.exp(-ee_err / 0.55) + 0.26 * torch.exp(-ee_err / 0.14) + 0.18 * (0.5 * (1.0 + cos_ori)) ** 2,
            torch.zeros(N, device=dev),
        )

        # Causal whip prior handles coarse backswing/snap; reward clean residual & exact impact-corridor tracking!
        in_corr = has_tgt & (t_to_hit >= -0.015) & (t_to_hit <= 0.065)
        r_whip_cock = -0.004 * (act[:, 18] ** 2)
        r_corr = torch.where(
            in_corr,
            0.28 * torch.exp(-(ee_err ** 2) / 0.05)
            + 0.24 * torch.exp(-(ang_err ** 2) / 0.045)
            + 0.30 * torch.exp(-((vn_exec - vn_req) ** 2) / (9.0 + 0.20 * vn_req ** 2)),
            torch.zeros(N, device=dev),
        )

        # 2. Physical Continuous Shuttle-Racket Sweep Intersection (`t_to_hit in [-0.025, +0.025] s`)!
        # Fires on the exact tick the sweeping racket head (`<= 0.16 m`) intersects the flying shuttlecock,
        # or settles as a miss at `t_to_hit <= -0.025` if the racket never intersected.
        ball_now_w = p_star - vin_star * t_to_hit.unsqueeze(-1)
        ee_ball_err = (rkt_p - ball_now_w).norm(dim=-1)
        in_sweep_win = (t_to_hit <= 0.025) & (t_to_hit >= -0.025)
        hit_contact = in_sweep_win & (ee_ball_err <= 0.16)
        hit_missed = t_to_hit < -0.025
        hit_now = has_tgt & (~self.hit_fired[ar, idx]) & (hit_contact | hit_missed)
        r_hit = torch.zeros(N, device=dev)
        hit_metrics: dict[str, Any] = {"n_hits": 0}
        if hit_now.any():
            hi = torch.nonzero(hit_now, as_tuple=False).squeeze(-1)
            self.hit_fired[hi, idx[hi]] = True
            err_eval = ee_ball_err[hi]

            # Multi-scale tracking impulse (never vanishes at ee_err=0.5 m!)
            r_pos = 7.0 * torch.exp(-err_eval / 0.40) + 12.0 * torch.exp(-(err_eval ** 2) / 0.035)
            r_ori = 6.0 * torch.exp(-(ang_err[hi] ** 2) / 0.14) + 6.0 * torch.exp(-(ang_err[hi] ** 2) / 0.025)
            r_vel = 12.0 * torch.exp(-((vn_exec[hi] - vn_req[hi]) ** 2) / (8.0 + 0.22 * v_req_mag[hi] ** 2))

            # REAL Finite-Mass Shuttlecock Outgoing Flight Evaluation (using two-sided striking face n_eff)!
            v_out_real = finite_mass_outgoing_torch(vin_star[hi], n_eff[hi], rkt_v[hi])
            lxy_r, nz_r, apex_r, leg_r = rollout_rk4_torch(rkt_p[hi], v_out_real, dt=0.04, n_steps=75)
            contact_ok = err_eval <= 0.16  # AXFORCE80 head + shuttlecock skirt contact radius
            legal_hit = contact_ok & leg_r
            land_err = (lxy_r - aim_xy[hi]).norm(dim=-1)
            r_ballistic = torch.where(
                legal_hit,
                20.0 + 14.0 * torch.exp(-(land_err ** 2) / 2.0),
                torch.where(contact_ok, 5.0 * torch.exp(-(land_err ** 2) / 5.0), torch.zeros_like(land_err)),
            )
            r_hit[hi] = r_pos + r_ori + r_vel + r_ballistic

            hit_metrics = {
                "n_hits": int(hi.numel()),
                "hit_14cm": float(contact_ok.float().mean().item()),
                "legal_rate": float(legal_hit.float().mean().item()),
                "ee_err_cm": float(err_eval.mean().item() * 100.0),
                "ori_err_deg": float(torch.rad2deg(ang_err[hi]).mean().item()),
                "vn_exec_mps": float(vn_exec[hi].mean().item()),
                "vn_req_mps": float(vn_req[hi].mean().item()),
                "land_x_legal": float(lxy_r[legal_hit, 0].mean().item()) if legal_hit.any() else 0.0,
                "skills": sk_cur[hi].cpu().numpy(),
                "legal_mask": legal_hit.cpu().numpy(),
                "land_x_arr": lxy_r[:, 0].cpu().numpy(),
                "apex_arr": apex_r.cpu().numpy(),
                "vn_arr": vn_exec[hi].cpu().numpy(),
                "ori_arr": torch.rad2deg(ang_err[hi]).cpu().numpy(),
            }

        # Advance slot 0.12 s after hit
        adv = has_tgt & (t_to_hit < -0.12)
        if adv.any():
            self.slot_idx = torch.where(adv, self.slot_idx + 1, self.slot_idx)

        # 3. Anti-microstep real-world gait, alive upright stability, and evidence-based power shaping
        near_goal = dist_base < 0.30
        foot_flip = (foot_c - self.prev_foot_c).abs().sum(dim=-1)
        r_alive = 0.08 * (1.0 - (tilt_rad / math.radians(45.0)).clamp(0.0, 1.0))
        r_plant = torch.where(near_goal, 0.03 * (foot_c.sum(dim=-1) / 4.0) - 0.025 * foot_flip, -0.006 * foot_flip)
        r_tilt = -0.18 * (tilt_rad ** 2) - 0.80 * F.relu(tilt_rad - math.radians(16.0)) ** 2
        r_ang = -0.015 * d.root_ang_vel_w[:, :2].square().sum(dim=-1)
        r_act_rate = -0.008 * (act - self.prev_act19).square().sum(dim=-1) - 0.003 * (act - 2.0 * self.prev_act19 + self.prev_prev_act19).square().sum(dim=-1)
        # Evidence-based RMS power & Go2 BMS regularization
        r_power = (
            -0.0005 * F.relu(self.arm_power_rms_w - 115.0)
            - 0.0005 * F.relu(self.whip_power_rms_w - 65.0)
            - 0.0012 * F.relu(peak_leg_sum12 - 220.0)
        )
        r_net = -0.40 * F.relu(base_pos[:, 0] - 1.15) ** 2 - 0.25 * F.relu(-4.35 - base_pos[:, 0]) ** 2

        # Termination (fall / body collapse / net crash)
        fell = (base_pos[:, 2] < 0.16) | (tilt_rad > math.radians(52.0)) | (base_pos[:, 0] > 1.38)
        timeout = self.ep_step >= self.max_ep_steps
        done = fell | timeout

        reward = (r_alive + r_approach + r_ee_dense + r_whip_cock + r_corr + r_plant + r_tilt + r_ang + r_act_rate + r_power + r_net) + r_hit
        reward = torch.where(fell, reward - 12.0, reward)

        self.prev_prev_act19.copy_(self.prev_act19)
        self.prev_act19.copy_(act)
        self.prev_foot_c.copy_(foot_c)

        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            self.reset_envs(done_ids)

        obs_a, obs_c = self.get_obs()
        info = {
            "fell": fell,
            "timeout": timeout,
            "hit_metrics": hit_metrics,
            "arm_rms_w": float(self.arm_power_rms_w.mean().item()),
            "whip_rms_w": float(self.whip_power_rms_w.mean().item()),
            "peak_leg_sum12": float(peak_leg_sum12.max().item()),
        }
        return obs_a, obs_c, reward, done, info


@torch.no_grad()
def eval_deterministic(env: Phase3BackcourtEnv, agent: Phase3WhipAgent, eval_steps: int = 420) -> dict[str, Any]:
    """Deterministic multi-shot full-court evaluation across all 5 shot skills."""
    old_diff = env.difficulty
    env.difficulty = 1.0  # ALWAYS evaluate at FULL backcourt difficulty [-3.6, +1.05] m!
    env.reset_envs(torch.arange(env.N, device=env.device))
    obs_a, _ = env.get_obs()

    per_skill: dict[str, dict[str, list[float]]] = {
        s: {"legal": [], "land_x": [], "apex": [], "vn": [], "ori": []} for s in SKILL_NAMES
    }
    n_falls = 0
    total_hits = 0
    total_legal = 0
    peak_sum12 = 0.0
    max_arm_rms = 0.0
    max_whip_rms = 0.0

    for _ in range(eval_steps):
        act, _, _ = agent.act(obs_a, deterministic=True)
        obs_a, _, _, _, info = env.step(act)
        n_falls += int(info["fell"].sum().item())
        peak_sum12 = max(peak_sum12, info["peak_leg_sum12"])
        max_arm_rms = max(max_arm_rms, info["arm_rms_w"])
        max_whip_rms = max(max_whip_rms, info["whip_rms_w"])
        hm = info["hit_metrics"]
        if hm["n_hits"] > 0:
            total_hits += hm["n_hits"]
            for sk_i, leg_b, lx, apx, vn, oe in zip(
                hm["skills"], hm["legal_mask"], hm["land_x_arr"], hm["apex_arr"], hm["vn_arr"], hm["ori_arr"]
            ):
                sname = SKILL_NAMES[int(sk_i)]
                per_skill[sname]["legal"].append(1.0 if leg_b else 0.0)
                if leg_b:
                    total_legal += 1
                    per_skill[sname]["land_x"].append(float(lx))
                    per_skill[sname]["apex"].append(float(apx))
                per_skill[sname]["vn"].append(float(vn))
                per_skill[sname]["ori"].append(float(oe))

    env.difficulty = old_diff
    env.reset_envs(torch.arange(env.N, device=env.device))

    summary_skills = {}
    for sname, d in per_skill.items():
        n_s = len(d["legal"])
        summary_skills[sname] = {
            "n": n_s,
            "legal_rate": round(float(np.mean(d["legal"])), 4) if n_s else 0.0,
            "mean_land_x_m": round(float(np.mean(d["land_x"])), 2) if d["land_x"] else None,
            "mean_apex_m": round(float(np.mean(d["apex"])), 2) if d["apex"] else None,
            "mean_vn_mps": round(float(np.mean(d["vn"])), 2) if n_s else 0.0,
            "mean_ori_deg": round(float(np.mean(d["ori"])), 2) if n_s else 0.0,
        }
    return {
        "total_hits": total_hits,
        "overall_legal_rate": round(total_legal / max(1, total_hits), 4),
        "falls": n_falls,
        "fall_rate_per_env": round(n_falls / max(1, env.N), 4),
        "peak_leg_sum12_nm": round(peak_sum12, 2),
        "mean_arm_rms_w": round(max_arm_rms, 1),
        "mean_whip_rms_w": round(max_whip_rms, 1),
        "per_skill": summary_skills,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=E_ROOT / "runs/phase3_deep_rally/p3b_backcourt_whip_v1")
    ap.add_argument("--usd", type=Path, default=P3_USD)
    ap.add_argument("--warmstart", type=Path, default=R8V7_PT)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--iterations", type=int, default=160)
    ap.add_argument("--steps-per-iter", type=int, default=96)
    ap.add_argument("--physics-dt", type=float, default=0.002)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--min-lr", type=float, default=4.0e-5)
    ap.add_argument("--eval-interval", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261219)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    try:
        dev = torch.device("cuda:0")
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        env = Phase3BackcourtEnv(args.num_envs, args.physics_dt, args.usd, device="cuda:0", seed=args.seed)
        agent = Phase3WhipAgent().to(dev)
        if args.resume and args.resume.is_file():
            ck = torch.load(args.resume, map_location=dev, weights_only=False)
            agent.load_state_dict(ck["agent"])
            print(f"[P3-B] Resumed full 19-DoF checkpoint from {args.resume}", flush=True)
        elif args.warmstart and args.warmstart.is_file():
            ws = agent.load_warmstart_from_18dof(args.warmstart)
            print(f"[P3-B] Lossless 18->19 DoF warm-start: {ws}", flush=True)

        # Differential LR: protect R8-v7 leg_head while trunk (incl. new 10D whip/vel inputs), arm+QDD-whip & critic learn fast!
        leg_params = list(agent.actor.leg_head.parameters())
        trunk_params = list(agent.actor.trunk.parameters())
        arm_params = list(agent.actor.arm_head.parameters()) + [agent.actor.log_std]
        crit_params = list(agent.critic.parameters())
        opt = torch.optim.Adam([
            {"params": leg_params, "lr": args.lr * 0.75, "base_mult": 0.75},
            {"params": trunk_params, "lr": args.lr * 1.15, "base_mult": 1.15},
            {"params": arm_params, "lr": args.lr * 1.75, "base_mult": 1.75},
            {"params": crit_params, "lr": args.lr * 2.00, "base_mult": 2.00},
        ], eps=1e-5)
        T = int(args.steps_per_iter)
        N = int(args.num_envs)
        obs_a_buf = torch.zeros((T, N, P3_ACTOR_OBS_DIM), device=dev)
        obs_c_buf = torch.zeros((T, N, P3_CRITIC_OBS_DIM), device=dev)
        act_buf = torch.zeros((T, N, P3_ACT_DIM), device=dev)
        logp_buf = torch.zeros((T, N), device=dev)
        rew_buf = torch.zeros((T, N), device=dev)
        done_buf = torch.zeros((T, N), device=dev)
        val_buf = torch.zeros((T, N), device=dev)
        hit_w_buf = torch.ones((T, N), device=dev)

        obs_a, obs_c = env.get_obs()
        best_score = -1.0
        history: list[dict[str, Any]] = []
        t0_all = time.time()

        for it in range(1, args.iterations + 1):
            t_it = time.time()
            # Keep full backcourt difficulty=1.0 when resuming; otherwise ramp 0.0 -> 1.0 over iters 20..80
            if args.resume and args.resume.is_file():
                env.difficulty = 1.0
            else:
                env.difficulty = min(1.0, max(0.0, (it - 20) / 60.0))
            # Cosine LR decay preserving differential group multipliers
            frac = (it - 1) / max(1, args.iterations - 1)
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr_now * float(pg.get("base_mult", 1.0))

            tot_hits = 0
            tot_leg = 0.0
            tot_vn = 0.0
            tot_ee_cm = 0.0
            tot_ori_deg = 0.0
            tot_falls = 0
            for t in range(T):
                obs_a_buf[t] = obs_a
                obs_c_buf[t] = obs_c
                # Freeze legacy 104D obs_norm so R8-v7 never drifts; normalize only extra10 naturally via static scaling!
                agent.critic_obs_norm.update(obs_c)
                act, logp, _ = agent.act(obs_a, deterministic=False)
                val = agent.value(obs_c)
                obs_a, obs_c, rew, done, info = env.step(act)

                act_buf[t] = act
                logp_buf[t] = logp
                rew_buf[t] = rew
                done_buf[t] = done.float()
                val_buf[t] = val
                # 3x upweight pre-hit & hit ticks for sharper swing learning!
                t_rem = obs_a[:, 102]
                hit_w_buf[t] = torch.where((t_rem >= -0.02) & (t_rem <= 0.14), 3.0, 1.0)
                tot_falls += int(info["fell"].sum().item())
                hm = info["hit_metrics"]
                if hm["n_hits"] > 0:
                    tot_hits += hm["n_hits"]
                    tot_leg += hm["legal_rate"] * hm["n_hits"]
                    tot_vn += hm["vn_exec_mps"] * hm["n_hits"]
                    tot_ee_cm += hm["ee_err_cm"] * hm["n_hits"]
                    tot_ori_deg += hm["ori_err_deg"] * hm["n_hits"]

            # GAE(0.99, 0.95)
            with torch.no_grad():
                last_v = agent.value(obs_c)
                adv = torch.zeros_like(rew_buf)
                gae = torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    nv = last_v if t == T - 1 else val_buf[t + 1]
                    mask = 1.0 - done_buf[t]
                    delta = rew_buf[t] + 0.99 * nv * mask - val_buf[t]
                    gae = delta + 0.99 * 0.95 * mask * gae
                    adv[t] = gae
                ret = adv + val_buf
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)

            # PPO update (4 epochs x 8 minibatches; warmup critic only for first 5 iters)
            B = T * N
            oa_f = obs_a_buf.reshape(B, P3_ACTOR_OBS_DIM)
            oc_f = obs_c_buf.reshape(B, P3_CRITIC_OBS_DIM)
            ac_f = act_buf.reshape(B, P3_ACT_DIM)
            lp_f = logp_buf.reshape(B)
            ad_f = adv.reshape(B)
            rt_f = ret.reshape(B)
            hw_f = hit_w_buf.reshape(B)

            mb = B // 8
            for _ in range(4):
                perm = torch.randperm(B, device=dev)
                for s0 in range(0, B, mb):
                    bi = perm[s0 : s0 + mb]
                    new_lp, ent, new_v = agent.evaluate_actions(oa_f[bi], oc_f[bi], ac_f[bi])
                    v_loss = F.smooth_l1_loss(new_v, rt_f[bi])
                    if it <= 5 and not (args.resume and args.resume.is_file()):
                        loss = v_loss
                    else:
                        ratio = torch.exp((new_lp - lp_f[bi]).clamp(-5.0, 5.0))
                        s1 = ratio * ad_f[bi]
                        s2 = ratio.clamp(0.8, 1.2) * ad_f[bi]
                        p_loss = -(torch.minimum(s1, s2) * hw_f[bi]).mean() / hw_f[bi].mean()
                        loss = p_loss + 0.5 * v_loss - 0.002 * ent.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                    opt.step()

            if it % 5 == 0 or it == 1:
                leg_pct = 100.0 * tot_leg / max(1, tot_hits)
                vn_avg = tot_vn / max(1, tot_hits)
                ee_avg = tot_ee_cm / max(1, tot_hits)
                ori_avg = tot_ori_deg / max(1, tot_hits)
                print(
                    f"[P3-B it={it:3d}/{args.iterations}] diff={env.difficulty:.2f} | "
                    f"rew={rew_buf.sum(dim=0).mean().item():+6.1f} | hits={tot_hits:4d} | "
                    f"legal={leg_pct:5.1f}% | ee={ee_avg:4.1f}cm | ori={ori_avg:4.1f}° | vn={vn_avg:5.2f}m/s | falls={tot_falls:3d} | "
                    f"dt={time.time()-t_it:.1f}s (tot {(time.time()-t0_all)/60:.1f}m)",
                    flush=True,
                )

            if it % args.eval_interval == 0 or it == args.iterations:
                ev = eval_deterministic(env, agent, eval_steps=440)
                obs_a, obs_c = env.get_obs()
                clr = ev["per_skill"]["back_clear"]
                drv = ev["per_skill"]["fast_drive"]
                drp = ev["per_skill"]["drop_slice"]
                lft = ev["per_skill"]["net_lift"]
                smh = ev["per_skill"]["overhead_smash"]
                print(
                    f"  >>> EVAL it={it:3d}: LEGAL={ev['overall_legal_rate']*100:5.1f}% (hits={ev['total_hits']}, falls={ev['falls']}) | "
                    f"CLEAR={clr['legal_rate']*100:4.1f}%(x={clr['mean_land_x_m']}m,vn={clr['mean_vn_mps']}) | "
                    f"DRIVE={drv['legal_rate']*100:4.1f}%(x={drv['mean_land_x_m']}m) | "
                    f"DROP={drp['legal_rate']*100:4.1f}%(x={drp['mean_land_x_m']}m) | "
                    f"LIFT={lft['legal_rate']*100:4.1f}%(x={lft['mean_land_x_m']}m) | "
                    f"SMASH={smh['legal_rate']*100:4.1f}% | BMS_pk={ev['peak_leg_sum12_nm']:.0f}Nm",
                    flush=True,
                )
                rec = {"iter": it, **ev}
                history.append(rec)
                # Composite score prioritizing overall legal rate + backcourt clear depth - fall penalty
                clr_x = float(clr["mean_land_x_m"] or 0.0)
                score = ev["overall_legal_rate"] + 0.15 * clr["legal_rate"] + 0.04 * max(0.0, clr_x - 4.0) - 0.8 * ev["fall_rate_per_env"]
                ckpt_obj = {
                    "schema": "phase3-whip-backcourt-v1",
                    "iter": it,
                    "usd": str(args.usd),
                    "agent": agent.state_dict(),
                    "eval": ev,
                }
                torch.save(ckpt_obj, args.output / "latest_p3_backcourt.pt")
                if score > best_score:
                    best_score = score
                    torch.save(ckpt_obj, args.output / "best_p3_backcourt.pt")
                    print(f"  *** NEW BEST P3-B saved (score={score:.4f}) ***", flush=True)
                (args.output / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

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
