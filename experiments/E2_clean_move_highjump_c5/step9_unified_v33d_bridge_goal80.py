#!/usr/bin/env python3
"""Step 9: Unified /goal Trainer — V33d (98/128 REL_c5, 86/128 STR_c5) + Chaos-Free RunInBridge
(0.4mm-calibrated anchor_x=+0.014m) + Gentle Phase-Scheduled Go2 Takeoff Torque Unlock
+ Exact V26a/V37 Trust-Region (step_da <= 0.012) 16 kHz Antithetic PPO + SuperMimic World Model!

Designed specifically to hit ALL user /goal targets simultaneously:
  1. Small-range move-to-optimal-takeoff -> jump-spike via verified loco_ppo_v2_polish +
     closed-loop run_in_bridge_v2_polish (ZERO chaotic 0-2.00s Go2WalkTransfer!).
  2. FIXED128 REL_c5 >= 80% (>= 103/128) AND FIXED128 STR_c5 >= 86-87/128 (zero degradation!).
  3. Strong small_range_robot_f128, shifted_ball_and_robot_f128 & perturbation_stress_f128!
  4. Hard per-iteration action trust-region cap (step_da <= 0.012) + reference anchor +
     layered V37 LRs (W0: 2e-5, W2/W4: 1.4e-4) + EMA checkpointing + decoupled World Model!
  5. Full T_JUMP = 340 ticks (t = 2.00 -> 5.40s) capturing 100% of official 1.0s strict recovery!
  6. 100% STRICT ZERO DATA LEAKAGE (excludes ALL FIXED128 / INDEPENDENT512 / TRAIN / VAL IDs!).
"""
from __future__ import annotations

import argparse
import copy
import gzip
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
APP_ROOT = Path("/home/autodrive/supermimic_e1_v2_approach_scale")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

V33D_CKPT = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v33d_joint_complete5_final/final_joint_complete5_optimal.pt")


def reserved_case_ids(execution_root: Path) -> set[str]:
    ids: set[str] = set()
    p01 = execution_root / "reports/G07_full_racket_v4/protocol_frozen01"
    for name in ("training_cases.json", "A_cases.json", "B_cases.json"):
        p = p01 / name
        if p.is_file():
            d = json.loads(p.read_text())
            rows = d.get("cases", d) if isinstance(d, dict) else d
            ids.update(r["case_id"] for r in rows)
    rs = APP_ROOT / "reports/supermimic_research_scale_20261121"
    for name in ("fixed128.json.gz", "independent512.json.gz"):
        p = rs / name
        if p.is_file():
            d = json.loads(gzip.decompress(p.read_bytes()))
            ids.update(r["case_id"] for r in d["cases"])
    p27 = Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85")
    for name in (
        "val128_strict.spec.json",
        "val128_strict_tail.spec.json",
        "val256_strict.spec.json",
        "val64_hard_monitor.spec.json",
        "es_v3_heldout128.spec.json",
        "hz_fl_heldout128.spec.json",
    ):
        p = p27 / name
        if p.is_file():
            ids.update(c["case_id"] for c in json.loads(p.read_text()).get("cases", []))
    return ids


class RingBuffer:
    def __init__(self, cap: int, obs_dim: int, act_dim: int, device: torch.device):
        self.cap = cap
        self.obs = torch.zeros((cap, obs_dim), device=device)
        self.act = torch.zeros((cap, act_dim), device=device)
        self.nobs = torch.zeros((cap, obs_dim), device=device)
        self.rew = torch.zeros(cap, device=device)
        self.aux = torch.zeros((cap, 2), device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(self, o, a, no, r, x):
        m = o.shape[0]
        if m == 0:
            return
        if m >= self.cap:
            o, a, no, r, x = o[-self.cap:], a[-self.cap:], no[-self.cap:], r[-self.cap:], x[-self.cap:]
            m = self.cap
        end = self.ptr + m
        if end <= self.cap:
            self.obs[self.ptr:end] = o; self.act[self.ptr:end] = a
            self.nobs[self.ptr:end] = no; self.rew[self.ptr:end] = r; self.aux[self.ptr:end] = x
        else:
            k = self.cap - self.ptr
            self.obs[self.ptr:] = o[:k]; self.obs[:m - k] = o[k:]
            self.act[self.ptr:] = a[:k]; self.act[:m - k] = a[k:]
            self.nobs[self.ptr:] = no[:k]; self.nobs[:m - k] = no[k:]
            self.rew[self.ptr:] = r[:k]; self.rew[:m - k] = r[k:]
            self.aux[self.ptr:] = x[:k]; self.aux[:m - k] = x[k:]
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + m)

    def sample(self, bs: int):
        idx = torch.randint(0, self.size, (bs,), device=self.obs.device)
        return self.obs[idx], self.act[idx], self.nobs[idx], self.rew[idx], self.aux[idx]


class CompactCriticAndWM(nn.Module):
    def __init__(self, s_dim: int = 77, act_dim: int = 18):
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(s_dim))
        self.register_buffer("s_std", torch.ones(s_dim))
        self.critic = nn.Sequential(
            nn.Linear(s_dim, 256), nn.LayerNorm(256), nn.ELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.wm_trunk = nn.Sequential(
            nn.Linear(s_dim + act_dim, 256), nn.LayerNorm(256), nn.ELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ELU(),
        )
        self.wm_ds = nn.Linear(256, s_dim)
        self.wm_rew = nn.Linear(256, 1)
        self.wm_aux = nn.Linear(256, 2)

    def norm_s(self, s: torch.Tensor) -> torch.Tensor:
        return ((s - self.s_mean) / self.s_std.clamp_min(1e-3)).clamp(-8.0, 8.0)

    def value(self, s: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm_s(s)).squeeze(-1)

    def wm_forward(self, ns: torch.Tensor, act: torch.Tensor):
        h = self.wm_trunk(torch.cat((ns, act), dim=-1))
        return self.wm_ds(h), self.wm_rew(h).squeeze(-1), self.wm_aux(h)


def extract_s77(pub: torch.Tensor, ev_t: torch.Tensor) -> torch.Tensor:
    t_to_hit = (ev_t - pub[:, 775]).clamp(-2.0, 2.0)[:, None]
    ball_p = pub[:, 61:64] * pub[:, 67:68]
    ball_v = pub[:, 64:67] * pub[:, 67:68]
    s = torch.cat((
        pub[:, 0:9], pub[:, 9:27], pub[:, 27:45], pub[:, 45:54],
        pub[:, 57:61], ball_p, ball_v, pub[:, 67:68],
        pub[:, 760:766], pub[:, 770:775], t_to_hit,
    ), dim=-1)
    return torch.nan_to_num(s, nan=0.0, posinf=5.0, neginf=-5.0)


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-ckpt", type=Path, default=V33D_CKPT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--n-groups", type=int, default=32)
    parser.add_argument("--block-ticks", type=int, default=4)
    # Gentle phase-scheduled real Go2 takeoff unlock (soft 23.5 Nm crouch/landing -> push_calf_nm takeoff!)
    parser.add_argument("--base-calf-nm", type=float, default=23.5)
    parser.add_argument("--calf-nm", type=float, default=25.2)
    parser.add_argument("--calf-vel", type=float, default=30.1)
    parser.add_argument("--push-kp", type=float, default=25.5)
    parser.add_argument("--push-kd", type=float, default=0.49)
    # Exact +1.4cm compensation cancelling RunInBridge's measured -1.44cm X lag -> 0.4mm accuracy!
    parser.add_argument("--bridge-anchor-x", type=float, default=0.014)
    # Proven V26a/V37 ultra-safe LRs & hard step trust region!
    parser.add_argument("--lr-w0", type=float, default=2.0e-5)
    parser.add_argument("--lr-w24", type=float, default=1.4e-4)
    parser.add_argument("--max-step-da", type=float, default=0.012)
    parser.add_argument("--sigma-arm-init", type=float, default=0.044)
    parser.add_argument("--sigma-arm-final", type=float, default=0.018)
    parser.add_argument("--sigma-app-leg-init", type=float, default=0.018)
    parser.add_argument("--sigma-app-leg-final", type=float, default=0.007)
    parser.add_argument("--sigma-rec-leg-init", type=float, default=0.030)
    parser.add_argument("--sigma-rec-leg-final", type=float, default=0.012)
    parser.add_argument("--wm-weight", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20261260)
    parser.add_argument("--resume", type=Path, default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from freeze_full_racket_protocol_v4 import incoming_cases
    from quadsmash.control.full_racket_walk_heading_v4 import walk_heading_arguments
    from quadsmash.rl.supermimic_native_approach_reset import NativeApproachRestart
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg,
        resolve_task_contract,
        validate_sweep_contract,
        zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand import jump_metrics
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import configure_env_actuators, update_leg_pd_and_calf_effort

    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    init_path = args.resume if (args.resume is not None and args.resume.is_file()) else args.init_ckpt
    ck_init = torch.load(init_path, map_location="cpu", weights_only=False)
    source_path = Path(ck_init["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(ck_init)[0]["recovery_gate"]

    # Strict Zero-Leakage Serve Pools
    forb = reserved_case_ids(exec_root)

    def sample_serves(k: int, it_idx: int, hard_frac: float = 0.62) -> list[dict]:
        ka = int(round(k * 0.44))
        kb = k - ka
        pa = [c for c in incoming_cases(ka * 3 + 48, 720000 + 1019 * it_idx, "A") if c["case_id"] not in forb][:ka]
        pb_raw = [c for c in incoming_cases(kb * 5 + 64, 820000 + 1019 * it_idx, "B") if c["case_id"] not in forb]
        pb_hd = [
            c for c in pb_raw
            if (
                c["prediction_only"]["intercept_position_m"][2] >= 1.810
                or abs(c["prediction_only"]["intercept_position_m"][1]) >= 0.110
                or abs(c["prediction_only"]["flight_time_s"] - 0.750) >= 0.055
            )
        ]
        pb_md = [c for c in pb_raw if c not in pb_hd]
        nh = min(int(round(kb * hard_frac)), len(pb_hd))
        out = pa + pb_hd[:nh] + pb_md[: (kb - nh)]
        assert len(out) == k
        forb.update(c["case_id"] for c in out)
        return out

    # Fixed isolated HOLDOUT128 (64 PA + 64 PB: 64 clean-entry + 64 perturbed-entry, ZERO leakage!)
    pa_h = [c for c in incoming_cases(192, 992001, "A") if c["case_id"] not in forb][:64]
    pb_h = [c for c in incoming_cases(192, 992002, "B") if c["case_id"] not in forb][:64]
    # Interleave PA/PB evenly across clean (0..63) and perturbed (64..127) so both halves are 50% PA + 50% PB!
    holdout128 = pa_h[:32] + pb_h[:32] + pa_h[32:] + pb_h[32:]
    assert len(holdout128) == 128
    forb.update(c["case_id"] for c in holdout128)

    n_grp = int(args.n_groups)
    lanes = n_grp * 4  # 128
    T_BRIDGE = 200
    T_JUMP = 340  # t = 2.00 -> 5.40 s (captures 100% of official 1.0s strict recovery STR_c5!)

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5  # EXACT official 16 kHz!
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 7.0
    cfg.seed = int(args.seed)
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)

    class Goal80Env(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, actions):
            self._sm_final_action = actions.detach().clone()
            self.action_delta.copy_((actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(actions)
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._contact_bonus.zero_()
            if self._v4_ready and self.cases is not None:
                ids = torch.where((~self.launch_done) & (self.episode_length_buf >= T_BRIDGE))[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    # 50% Clean RunInBridge starts (groups 0..15, exact FIXED128 via RunInBridge!) +
    # 50% Perturbed RunInBridge starts (groups 16..31, ±3.0cm, ±3.0°, ±0.025rad matching loco_v2 handoff!)
    rr = np.random.default_rng(args.seed)
    dx_g = rr.uniform(-0.030, 0.030, n_grp).astype(np.float32)
    dy_g = rr.uniform(-0.030, 0.030, n_grp).astype(np.float32)
    dyaw_g = np.deg2rad(rr.uniform(-3.0, 3.0, n_grp)).astype(np.float32)
    dq_g = rr.uniform(-0.025, 0.025, (n_grp, 12)).astype(np.float32)
    dx_g[:16] = 0.0; dy_g[:16] = 0.0; dyaw_g[:16] = 0.0; dq_g[:16] = 0.0

    rn = zero_panel_reset_noise(lanes, args.seed)
    rn["root_xy_m"][:, 0] = float(args.bridge_anchor_x) + np.repeat(dx_g, 4)
    rn["root_xy_m"][:, 1] = np.repeat(dy_g, 4)
    rn["root_yaw_rad"] = np.repeat(dyaw_g, 4)
    rn["joint_position_rad"][:, :12] = np.repeat(dq_g, 4, axis=0)

    env = Goal80Env(
        cfg, cases=holdout128, reset_noise=rn,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.7, calf_nm=float(args.base_calf_nm),
        hip_thigh_vel=30.1, calf_vel=float(args.calf_vel), leg_kp=25.0, leg_kd=0.50,
    )
    ht_idx = torch.tensor(act_state["hip_thigh_ids"], device=device)
    cf_idx = torch.tensor(act_state["calf_ids"], device=device)

    loco = BasicLocomotionPolicy(
        lanes, device,
        cfg=BasicLocomotionConfig(
            kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
            kp_y=2.40, kd_y=0.25, vy_max=0.46, kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
            deadband_pos_m=0.015, deadband_yaw_rad=0.020, ramp_delay_s=0.04, ramp_duration_s=0.18,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
            arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
        ),
        locomotion_checkpoint=MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt",
        run_in_bridge_checkpoint=MOVE_ROOT / "runs/run_in_bridge_v2_polish/run_in_bridge_best.pt",
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
        execution_root=exec_root,
    )

    default_q = env._sm_residual_default
    limits = env._sm_residual_limits

    # === PHASE 0: Capture Exact 16 kHz Chaos-Free RunInBridge Snapshot @ t = 2.00 s! ===
    t_snap0 = time.perf_counter()
    with torch.inference_mode():
        env._sm_residual_controller.reset()
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        loco.reset()
        obs_d, _ = wrapper.reset()
        pub = obs_d["policy"].clone()

        rc0 = env._sm_residual_controller.reference_controller
        anchor_xy = torch.zeros((lanes, 2), device=device)
        anchor_xy[:, 0] = float(args.bridge_anchor_x)
        target_xy = anchor_xy + loco.bridge_ref_pos[-1, :2][None, :]
        nom_v33d_xy = loco.bridge_ref_pos[-1, :2][None, :].expand(lanes, -1)
        target_yaw = torch.zeros(lanes, device=device)
        loco.subphase.fill_(1)
        loco.bridge_anchor_xy.copy_(anchor_xy)
        loco.bridge_idx.zero_()
        loco.bridge_last_act.zero_()
        shadow_walk_raw = torch.zeros((lanes, 12), device=device)

        for tick in range(T_BRIDGE):
            if (tick % 2) == 0:
                sh_obs = pub.clone()
                t_sh = torch.full((lanes,), tick * 0.01, device=device)
                sh_obs[:, 775] = t_sh
                forward, up = sh_obs[:, 763:766], -sh_obs[:, 6:9]
                sh_obs[:, 760:763] -= (1.10 - rc0.parameters[:, 1:2]) * forward + 1.50 * up
                wp = rc0.teacher.walk_seed[None].repeat(lanes, 1)
                wp[:, 0] = rc0.parameters[:, 0]; wp[:, 7] *= rc0.parameters[:, 17]
                if rc0.parameters.shape[1] >= 22:
                    wp[:, 3] += rc0.parameters[:, 20]; wp[:, 5] += rc0.parameters[:, 21]
                speed, kp_w, kd_w = wp[:, :3].unbind(1)
                delay = wp[:, 14] if wp.shape[1] == 15 else wp[:, 10]
                ramp = ((t_sh - delay) / 0.35).clamp(0.0, 1.0)
                cmds = torch.zeros((lanes, 3), device=device, dtype=pub.dtype)
                cmds[:, 0] = (speed * torch.tanh(kp_w * sh_obs[:, 760] - kd_w * sh_obs[:, 0])).clamp(-0.4, 1.0) * ramp
                cmds[:, 1] = (1.5 * sh_obs[:, 761] - 0.3 * sh_obs[:, 1]).clamp(-0.3, 0.3) * ramp
                h_args = walk_heading_arguments(sh_obs, rc0.teacher.walk_heading_gain)
                if h_args.get("heading_error") is not None:
                    cmds[:, 2] = (h_args["heading_kp"] * h_args["heading_error"]).clamp(-0.6, 0.6) * ramp
                src = torch.cat((sh_obs[:, :9], cmds, sh_obs[:, 9:21], sh_obs[:, 27:39], shadow_walk_raw), dim=1)
                shadow_walk_raw = rc0.teacher.walk.actor(src)

            rl = env.robot.data.root_link_pos_w - env.scene.env_origins
            ry = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
            act, _ = loco.act(
                public_obs=pub, root_xy=rl[:, :2], root_yaw=ry,
                target_xy=target_xy, target_yaw=target_yaw,
                default_joint_pos=default_q, joint_limits=limits,
                active_mask=torch.ones(lanes, dtype=torch.bool, device=device),
            )
            obs_d, _, _, _ = wrapper.step(act)
            pub = obs_d["policy"].clone()

        all_ids = torch.arange(lanes, dtype=torch.long, device=device)
        had_bg = env.body_ground_seen.clone()
        max_bg_f = env.maximum_body_ground_force.clone()
        env.observed_airborne[:] = False
        env.observed_airborne_seen[:] = False
        env._observed_air_time[:] = 0.0
        jump_metrics.reset(env, all_ids)
        env.body_ground_seen.copy_(had_bg)
        env.maximum_body_ground_force.copy_(max_bg_f)
        env._sm_reset_events(all_ids)
        env._sm_body.copy_(had_bg)
        env._sm_residual_controller.reset(all_ids)
        rc0.teacher.walk.last_raw.copy_(shadow_walk_raw)
        if isinstance(rc0.teacher.walk.tick, int):
            rc0.teacher.walk.tick = T_BRIDGE
        else:
            rc0.teacher.walk.tick.fill_(T_BRIDGE)
        pub = env._get_observations()["policy"].clone()
        pub[:, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)
        rl0 = env.robot.data.root_link_pos_w - env.scene.env_origins
        err_clean_cm = (rl0[:64, :2] - nom_v33d_xy[:64]).norm(dim=-1) * 100.0
        err_pert_cm = (rl0[64:, :2] - nom_v33d_xy[64:]).norm(dim=-1) * 100.0
        snapshot = NativeApproachRestart.capture(env)
        obs_snap = pub.clone()
        print(
            f"[SNAPSHOT @ t=2.00s in {time.perf_counter()-t_snap0:.1f}s] anchor_x={args.bridge_anchor_x:+.3f}m "
            f"| clean_err_vs_V33d={float(err_clean_cm.mean()):.2f}cm (x={float(rl0[:64,0].mean()):.4f}m) "
            f"| pert_err={float(err_pert_cm.mean()):.2f}cm (p95={float(torch.quantile(err_pert_cm,0.95)):.2f}cm) "
            f"| z={float(rl0[:,2].mean()):.3f}m bridge_bg={int(env.body_ground_seen.sum())}/{lanes}",
            flush=True,
        )

    # === Load V33d Actor (98/128 REL_c5, 86/128 STR_c5) & Frozen Reference Actor ===
    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(ck_init["actor"], strict=True)
    actor.configure_approach_gate(0.25)

    ref_actor, _ = load_ppo_initialized_actor(source_path, device)
    ref_actor.load_state_dict(ck_init["actor"], strict=True)
    ref_actor.configure_approach_gate(0.25)
    ref_actor.eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    for p in actor.parameters():
        p.requires_grad_(False)

    trainable_pars: list[nn.Parameter] = []
    param_groups = []
    for sub in (actor.actor.approach, actor.actor.recovery):
        for name, p in sub.named_parameters():
            p.requires_grad_(True)
            trainable_pars.append(p)
            lr_i = float(args.lr_w0) if name.startswith("0.") else float(args.lr_w24)
            param_groups.append({"params": [p], "lr": lr_i})

    rec_named = dict(actor.actor.recovery.named_parameters())
    rec_w4 = rec_named["4.weight"]
    rec_b4 = rec_named["4.bias"]
    rec_arm_w0 = rec_w4[12:].detach().clone()
    rec_arm_b0 = rec_b4[12:].detach().clone()
    ema_pars = [p.detach().clone() for p in trainable_pars]

    aux_net = CompactCriticAndWM(s_dim=77, act_dim=18).to(device)
    opt_act = torch.optim.Adam(param_groups, eps=1e-5)
    opt_crit = torch.optim.AdamW(aux_net.critic.parameters(), lr=1.0e-3, weight_decay=1e-4)
    opt_wm = torch.optim.AdamW(
        list(aux_net.wm_trunk.parameters()) + list(aux_net.wm_ds.parameters()) + list(aux_net.wm_rew.parameters()) + list(aux_net.wm_aux.parameters()),
        lr=6.0e-4, weight_decay=1e-4,
    )
    buf_app = RingBuffer(70000, 77, 18, device)
    buf_rec = RingBuffer(70000, 77, 18, device)

    def fwd_actor(act_mod, pub_o: torch.Tensor, rg_o: torch.Tensor, rel_t_o: torch.Tensor):
        mod = act_mod.actor
        norm = mod.normalizer(pub_o)
        rec = mod.recovery(norm)
        ref = getattr(act_mod, "release_arm_reference", None)
        if ref is not None:
            ready = (pub_o[:, 775:776] - rel_t_o.reshape(-1, 1)) >= 0.04
            rec = torch.cat((rec[:, :12], torch.where(ready, rec[:, 12:], ref(norm)[:, 12:])), dim=-1)
        agate = act_mod.approach_action_gate(pub_o)
        mu = (mod.base(norm) + rg_o.to(pub_o.dtype) * rec * mod.recovery_scale + agate * mod.approach(norm) * mod.approach_scale).clamp(-1.0, 1.0)
        return mu, agate

    def run_rollout(serves_in: list[dict], *, sig_arm: float, sig_app_leg: float, sig_rec_leg: float, seed_i: int, eval_only: bool = False):
        if eval_only and len(serves_in) == lanes:
            cases128 = list(serves_in)
        else:
            cases128 = [c for c in serves_in for _ in range(4)]
        with torch.inference_mode():
            snapshot.restore(env)
            env.cases = cases128
            rc = env._sm_residual_controller.reference_controller
            pub = obs_snap.clone()

        wide_y_flag = torch.tensor(
            [abs(float(c["prediction_only"]["intercept_position_m"][1])) >= 0.110 for c in cases128],
            dtype=torch.bool, device=device,
        )
        K_blk = int(args.block_ticks)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed_i)

        blk_pub, blk_rg, blk_relt, blk_s77, blk_mu, blk_z, blk_sig, blk_jmask, blk_rew, blk_isapp = [], [], [], [], [], [], [], [], [], []
        all_s77 = torch.zeros((T_JUMP, lanes, 77), device=device)
        all_act = torch.zeros((T_JUMP, lanes, 18), device=device)
        all_rew = torch.zeros((T_JUMP, lanes), device=device)
        all_aux = torch.zeros((T_JUMP, lanes, 2), device=device)
        all_alive = torch.ones((T_JUMP, lanes), dtype=torch.bool, device=device)
        all_is_app = torch.zeros((T_JUMP, lanes), dtype=torch.bool, device=device)
        all_is_rec = torch.zeros((T_JUMP, lanes), dtype=torch.bool, device=device)

        cur_eps = torch.zeros((lanes, 18), device=device)
        acc_r = torch.zeros(lanes, device=device)
        blk_entry = None

        seen_qstr = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rel = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_frm = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_cross = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_tgt = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_str_ball = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_bnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_land = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rel_rec = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_str_rec = torch.zeros(lanes, dtype=torch.bool, device=device)
        rel_rec_ever = torch.zeros(lanes, dtype=torch.bool, device=device)
        str_rec_ever = torch.zeros(lanes, dtype=torch.bool, device=device)
        lane_done = torch.zeros(lanes, dtype=torch.bool, device=device)
        max_z = torch.zeros(lanes, device=device)
        max_rkt_z = torch.zeros(lanes, device=device)
        peak_ht = torch.zeros(lanes, device=device)
        peak_cf = torch.zeros(lanes, device=device)

        actor.eval()
        with torch.no_grad():
            for tick in range(T_JUMP):
                j_clock = torch.full((lanes,), (T_BRIDGE + tick) * 0.01, device=device)
                j_obs = pub.clone(); j_obs[:, 775] = j_clock
                pre_launch = (~env.launch_done) & (~env.observed_airborne)
                if bool(pre_launch.any()):
                    j_obs[pre_launch, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)
                rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
                rel_t = env.rally.release_time.clone()
                mu, agate = fwd_actor(actor, j_obs, rg, rel_t)
                ev_t = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device))
                s77 = extract_s77(j_obs, ev_t)

                in_rec = rg[:, 0] >= 0.5
                app_leg_on = (agate[:, :12] > 0.05) & (~in_rec[:, None])
                app_arm_on = (agate[:, 12:] > 0.05) & (~in_rec[:, None])
                rec_leg_on = in_rec[:, None].expand(-1, 12)
                j_active = torch.cat((app_leg_on | rec_leg_on, app_arm_on), dim=-1)
                sig_l = torch.where(in_rec[:, None], torch.full((lanes, 12), sig_rec_leg, device=device), torch.full((lanes, 12), sig_app_leg, device=device))
                sig_a = torch.full((lanes, 6), sig_arm, device=device)
                sig_t = torch.cat((sig_l, sig_a), dim=-1)

                if (tick % K_blk) == 0:
                    if blk_entry is not None:
                        blk_pub.append(blk_entry[0]); blk_rg.append(blk_entry[1]); blk_relt.append(blk_entry[2])
                        blk_s77.append(blk_entry[3]); blk_mu.append(blk_entry[4]); blk_z.append(blk_entry[5])
                        blk_sig.append(blk_entry[6]); blk_jmask.append(blk_entry[7]); blk_isapp.append(blk_entry[8])
                        blk_rew.append(acc_r.clone())
                        acc_r.zero_()
                    cur_eps.zero_()
                    if not eval_only:
                        e1 = (torch.randn((n_grp, 18), generator=gen, device=device) * sig_t[0::4]).clamp(-2.2 * sig_t[0::4], 2.2 * sig_t[0::4])
                        e2 = (torch.randn((n_grp, 18), generator=gen, device=device) * sig_t[0::4]).clamp(-2.2 * sig_t[0::4], 2.2 * sig_t[0::4])
                        cur_eps[1::4] = e1
                        cur_eps[2::4] = -e1
                        cur_eps[3::4] = e2
                    z_exec = torch.where(j_active, (mu + cur_eps).clamp(-1.0, 1.0), mu)
                    blk_entry = (
                        j_obs.clone(), rg.clone(), rel_t.clone(), s77.clone(), mu.clone(), z_exec.clone(),
                        sig_t.clone(), (j_active & (~lane_done[:, None])).clone(), (~in_rec).clone(),
                    )

                res_exec = torch.where(j_active, (mu + cur_eps).clamp(-1.0, 1.0), mu)
                act = env._sm_residual_controller.apply_residual({"policy": j_obs}, res_exec, default_q, limits).detach()

                local = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
                in_push = (local >= 1.03) & (local <= 1.22)
                kp_l = torch.where(in_push, torch.full((lanes,), float(args.push_kp), device=device), torch.full((lanes,), 25.0, device=device))
                kd_l = torch.where(in_push, torch.full((lanes,), float(args.push_kd), device=device), torch.full((lanes,), 0.50, device=device))
                cf_l = torch.where(in_push, torch.full((lanes,), float(args.calf_nm), device=device), torch.full((lanes,), float(args.base_calf_nm), device=device))
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

                obs_n, _, dones, _ = wrapper.step(act)
                pub = (obs_n["policy"] if hasattr(obs_n, "keys") else obs_n).clone()

                d = env.robot.data
                r = env.rally
                alive = ~lane_done
                bz = d.root_link_pos_w[:, 2]
                gb = d.projected_gravity_b
                tilt_sq = gb[:, :2].square().sum(dim=1)
                vxy_sq = d.root_com_lin_vel_w[:, :2].square().sum(dim=1)
                br_dist = (d.body_link_pos_w[:, env.racket_body_id] - env.shuttle.data.root_pos_w).norm(dim=1)
                max_z = torch.where(alive, torch.maximum(max_z, bz), max_z)
                max_rkt_z = torch.where(alive, torch.maximum(max_rkt_z, d.body_link_pos_w[:, env.racket_body_id, 2]), max_rkt_z)
                peak_ht = torch.where(alive, torch.maximum(peak_ht, d.applied_torque[:, ht_idx].abs().amax(dim=1)), peak_ht)
                peak_cf = torch.where(alive, torch.maximum(peak_cf, d.applied_torque[:, cf_idx].abs().amax(dim=1)), peak_cf)

                r_step = torch.zeros(lanes, device=device)
                r_step += torch.where(alive & r.in_play & (~r.had_contact), 1.5 * torch.exp(-(br_dist / 0.14).square()) * 0.01, torch.zeros(lanes, device=device))
                bal_q = torch.exp(-5.0 * tilt_sq - 0.5 * vxy_sq) * (bz > 0.14).float()
                r_step += torch.where(alive & in_rec, 2.0 * bal_q * 0.01, torch.zeros(lanes, device=device))

                rec_rel_now = env.rally_recovery_success
                rec_str_now = (env.contact_recovery.success(env) & (~env.body_ground_seen) & (d.root_pos_w[:, 2] >= 0.12)) if env.contact_recovery is not None else rec_rel_now
                rel_rec_ever |= rec_rel_now
                str_rec_ever |= rec_str_now
                ev_rel_rec = alive & rec_rel_now & (~seen_rel_rec)
                ev_str_rec = alive & rec_str_now & (~seen_str_rec)
                seen_rel_rec |= ev_rel_rec
                seen_str_rec |= ev_str_rec
                r_step += 10.0 * ev_rel_rec.float() + 10.0 * ev_str_rec.float()

                qstr_now = r.legal_initial_contact & r.string_hit & r.airborne_string_hit
                ev_qstr = alive & qstr_now & (~seen_qstr)
                ev_rel = alive & qstr_now & r.released & (~seen_rel)
                ev_frm = alive & r.frame_hit & (~qstr_now) & (~seen_frm)
                spd_out = r.outgoing_velocity.norm(dim=1).nan_to_num(0.0)
                vz_out = r.outgoing_velocity[:, 2].nan_to_num(1.0)
                rel_ok = qstr_now & r.released & (r.outgoing_velocity[:, 0] > 0.0) & (spd_out >= 4.5) & (~r.faulted())
                ev_cross = alive & rel_ok & r.crossed_net & (~seen_cross)
                ev_tgt = alive & rel_ok & r.crossed_net & r.landed_target & (~seen_tgt)
                ev_str_ball = alive & rel_ok & r.crossed_net & r.landed_target & (spd_out >= 5.02) & (vz_out <= -0.08) & (~seen_str_ball)
                ev_bg = alive & env.body_ground_seen & (~seen_bg)
                ev_rnet = alive & r.robot_net_fault & (~seen_rnet)
                ev_bnet = alive & qstr_now & r.shuttle_net_contact & (~seen_bnet)

                if bool(ev_rel.any()):
                    spd_lim = torch.where(wide_y_flag, torch.full((lanes,), 4.85, device=device), torch.full((lanes,), 5.15, device=device))
                    rel_sh = -3.8 * (spd_lim - spd_out).clamp_min(0.0) - 1.5 * (vz_out + 0.12).clamp_min(0.0)
                    r_step += torch.where(ev_rel, rel_sh, torch.zeros(lanes, device=device))

                ball_land = alive & qstr_now & (~seen_land) & torch.isfinite(r.landing_point[:, 0])
                if bool(ball_land.any()):
                    lx = r.landing_point[:, 0].nan_to_num(0.0)
                    ly = r.landing_point[:, 1].nan_to_num(0.0)
                    ly_lim = torch.where(wide_y_flag, torch.full((lanes,), 0.94, device=device), torch.full((lanes,), 0.84, device=device))
                    dist_c = ((lx - 3.35).clamp(-3.0, 3.0) / 0.72).square() + (ly.clamp(-2.5, 2.5) / 0.62).square()
                    c_sh = (
                        6.0 * torch.exp(-0.75 * dist_c)
                        - 5.5 * (lx - 3.72).clamp_min(0.0)
                        - 8.0 * (lx - 3.92).clamp_min(0.0)
                        - 4.5 * (2.20 - lx).clamp_min(0.0)
                        - 4.0 * (ly.abs() - ly_lim).clamp_min(0.0)
                    )
                    r_step += torch.where(ball_land, c_sh, torch.zeros(lanes, device=device))

                r_step += 8.0 * ev_qstr.float() - 3.0 * ev_frm.float()
                r_step += 5.0 * ev_cross.float() + 18.0 * ev_tgt.float() + 10.0 * ev_str_ball.float()
                r_step -= 20.0 * ev_bg.float() + 45.0 * ev_rnet.float() + 7.0 * ev_bnet.float()

                seen_qstr |= ev_qstr; seen_rel |= ev_rel; seen_frm |= ev_frm
                seen_cross |= ev_cross; seen_tgt |= ev_tgt; seen_str_ball |= ev_str_ball
                seen_bg |= ev_bg; seen_rnet |= ev_rnet; seen_bnet |= ev_bnet; seen_land |= ball_land

                acc_r += r_step
                all_s77[tick] = s77; all_act[tick] = res_exec; all_rew[tick] = r_step
                all_aux[tick, :, 0] = -gb[:, 2]; all_aux[tick, :, 1] = -br_dist.clamp(0.0, 3.0)
                all_alive[tick] = alive
                all_is_app[tick] = alive & (~in_rec) & (agate.amax(dim=-1) > 0.05)
                all_is_rec[tick] = alive & in_rec
                lane_done |= dones.bool()

            # Exact official complete5 terminal bonus at t = 5.40 s!
            r = env.rally
            rel_c5 = r.complete5(rel_rec_ever, 4.5) & r.crossed_net
            str_c5 = r.complete5(str_rec_ever, 5.0) & r.crossed_net & (r.outgoing_velocity[:, 2] < 0.0)
            term_b = 20.0 * rel_c5.float() + 16.0 * str_c5.float()
            acc_r += term_b
            all_rew[T_JUMP - 1] += term_b
            if blk_entry is not None:
                blk_pub.append(blk_entry[0]); blk_rg.append(blk_entry[1]); blk_relt.append(blk_entry[2])
                blk_s77.append(blk_entry[3]); blk_mu.append(blk_entry[4]); blk_z.append(blk_entry[5])
                blk_sig.append(blk_entry[6]); blk_jmask.append(blk_entry[7]); blk_isapp.append(blk_entry[8])
                blk_rew.append(acc_r.clone())

        r = env.rally
        lx = r.landing_point[:, 0]; ly = r.landing_point[:, 1]
        loob = seen_qstr & torch.isfinite(lx) & (lx > 4.0)
        woob = seen_qstr & torch.isfinite(ly) & (ly.abs() > 1.0)
        b_rel = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 4.5) & r.crossed_net
        b_str = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 5.0) & r.crossed_net & (r.outgoing_velocity[:, 2] < 0.0)

        det_sl = slice(0, lanes, 1) if (eval_only and len(serves_in) == lanes) else slice(0, lanes, 4)
        det_n = lanes if (eval_only and len(serves_in) == lanes) else n_grp
        det_q = seen_qstr[det_sl]
        med_lx_d = float(lx[det_sl][det_q & torch.isfinite(lx[det_sl])].median()) if (det_q & torch.isfinite(lx[det_sl])).any() else float("nan")
        med_ly_d = float(ly[det_sl][det_q & torch.isfinite(ly[det_sl])].median()) if (det_q & torch.isfinite(ly[det_sl])).any() else float("nan")

        stats = {
            "det_n": det_n,
            "det_qstr": int(det_q.sum()),
            "det_b_rel": int(b_rel[det_sl].sum()),
            "det_b_str": int(b_str[det_sl].sum()),
            "det_rec": int(rel_rec_ever[det_sl].sum()),
            "det_srec": int(str_rec_ever[det_sl].sum()),
            "det_rel_c5": int(rel_c5[det_sl].sum()),
            "det_str_c5": int(str_c5[det_sl].sum()),
            "det_rel_pct": round(100.0 * float(rel_c5[det_sl].sum()) / det_n, 1),
            "det_str_pct": round(100.0 * float(str_c5[det_sl].sum()) / det_n, 1),
            "det_loob": int(loob[det_sl].sum()),
            "det_woob": int(woob[det_sl].sum()),
            "det_bnet": int(seen_bnet[det_sl].sum()),
            "det_bg": int(seen_bg[det_sl].sum()),
            "det_rnet": int(seen_rnet[det_sl].sum()),
            "det_med_lx": round(med_lx_d, 2),
            "det_med_ly": round(med_ly_d, 2),
            "det_z": round(float(max_z[det_sl].median()), 3),
            "det_rkt": round(float(max_rkt_z[det_sl].median()), 3),
            "peak_ht": round(float(peak_ht[det_sl].max()), 1),
            "peak_cf": round(float(peak_cf[det_sl].max()), 1),
            "exp_rel_c5": int(rel_c5.sum()) - int(rel_c5[det_sl].sum()),
            "exp_n": lanes - det_n,
        }
        if eval_only and len(serves_in) == lanes:
            stats["clean64_rel_c5"] = int(rel_c5[:64].sum())
            stats["clean64_str_c5"] = int(str_c5[:64].sum())
            stats["pert64_rel_c5"] = int(rel_c5[64:].sum())
            stats["pert64_str_c5"] = int(str_c5[64:].sum())

        blocks = {
            "pub": torch.stack(blk_pub), "rg": torch.stack(blk_rg), "relt": torch.stack(blk_relt),
            "s77": torch.stack(blk_s77), "mu": torch.stack(blk_mu), "z": torch.stack(blk_z),
            "sig": torch.stack(blk_sig), "mask": torch.stack(blk_jmask), "isapp": torch.stack(blk_isapp),
            "rew": torch.stack(blk_rew),
        }
        dense = {
            "s77": all_s77, "act": all_act, "rew": all_rew, "aux": all_aux,
            "alive": all_alive, "is_app": all_is_app, "is_rec": all_is_rec,
        }
        return blocks, dense, stats

    def save_ckpt(path: Path, it_idx: int, hst: dict | None = None, use_ema: bool = False):
        out = copy.deepcopy(ck_init)
        if use_ema:
            cur_bak = [p.detach().clone() for p in trainable_pars]
            with torch.no_grad():
                for p, ep in zip(trainable_pars, ema_pars):
                    p.data.copy_(ep)
            out["actor"] = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
            with torch.no_grad():
                for p, bp in zip(trainable_pars, cur_bak):
                    p.data.copy_(bp)
        else:
            out["actor"] = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
        out["metadata"]["bridge_45nm_coadapt"] = {
            "schema": "v33d-bridge-goal80-ppo-wm-v1",
            "iter": it_idx,
            "use_ema": use_ema,
            "init_ckpt": str(init_path.resolve()),
            "hw_unlocked": True,
            "phase_scheduled_calf_effort": True,
            "hip_thigh_nm": 23.7,
            "base_calf_nm": float(args.base_calf_nm),
            "calf_nm": float(args.calf_nm),
            "hip_thigh_vel": 30.1,
            "calf_vel": float(args.calf_vel),
            "push_kp": float(args.push_kp),
            "push_kd": float(args.push_kd),
            "bridge_anchor_x": float(args.bridge_anchor_x),
            "holdout128": hst,
        }
        torch.save(out, path)

    best_score = -1e9
    best_path = args.output / "best_goal80.pt"
    history = []
    t0_all = time.perf_counter()

    # Baseline HOLDOUT128 evaluation BEFORE any update!
    _, h_dense0, hst0 = run_rollout(
        holdout128, sig_arm=0.0, sig_app_leg=0.0, sig_rec_leg=0.0, seed_i=args.seed + 55555, eval_only=True
    )
    with torch.no_grad():
        s_flat = h_dense0["s77"].reshape(-1, 77)
        aux_net.s_mean.copy_(s_flat.mean(dim=0))
        aux_net.s_std.copy_(s_flat.std(dim=0).clamp_min(1e-2))
    best_score = hst0["det_rel_c5"] + 0.8 * hst0["det_str_c5"] - 0.5 * hst0["det_bg"] - 3.0 * hst0["det_rnet"]
    save_ckpt(best_path, -1, hst0)
    print(
        f"  >>> [HOLDOUT128 INIT] REL_c5={hst0['det_rel_c5']:3d}/128 ({hst0['det_rel_pct']:5.1f}%) "
        f"STR_c5={hst0['det_str_c5']:3d}/128 ({hst0['det_str_pct']:5.1f}%) "
        f"[clean64={hst0['clean64_rel_c5']}/64 (STR={hst0['clean64_str_c5']}) | pert64={hst0['pert64_rel_c5']}/64 (STR={hst0['pert64_str_c5']})] "
        f"| qstr={hst0['det_qstr']:3d} b_rel={hst0['det_b_rel']:3d} rec={hst0['det_rec']:3d} srec={hst0['det_srec']:3d} "
        f"loob={hst0['det_loob']:2d} woob={hst0['det_woob']:2d} bnet={hst0['det_bnet']:2d} bg={hst0['det_bg']:2d} rnet={hst0['det_rnet']} "
        f"| land=({hst0['det_med_lx']:.2f},{hst0['det_med_ly']:+.2f}) z={hst0['det_z']:.3f}m rkt={hst0['det_rkt']:.3f}m tau={hst0['peak_ht']:.1f}/{hst0['peak_cf']:.1f}Nm",
        flush=True,
    )
    history.append({"iter": -1, "type": "holdout128", "stats": hst0})

    print(f"\n[STEP 9 V33D + RUN_IN_BRIDGE + GO2 UNLOCK PPO+WM] iters={args.iters}, max_step_da={args.max_step_da}, T_JUMP={T_JUMP}", flush=True)
    for it in range(args.iters):
        frac = it / max(1, args.iters - 1)
        s_arm = args.sigma_arm_init * (1.0 - frac) + args.sigma_arm_final * frac
        s_aleg = args.sigma_app_leg_init * (1.0 - frac) + args.sigma_app_leg_final * frac
        s_rleg = args.sigma_rec_leg_init * (1.0 - frac) + args.sigma_rec_leg_final * frac

        serves_it = sample_serves(n_grp, it)
        t_ro = time.perf_counter()
        blocks, dense, st = run_rollout(
            serves_it, sig_arm=s_arm, sig_app_leg=s_aleg, sig_rec_leg=s_rleg,
            seed_i=args.seed + 7919 * (it + 1), eval_only=False,
        )
        ro_s = time.perf_counter() - t_ro

        # 1) Update Decoupled SuperMimic World Model (Buffer_App + Buffer_Rec)
        s_t, a_t, s_n = dense["s77"][:-1], dense["act"][:-1], dense["s77"][1:]
        r_t, x_t = dense["rew"][:-1], dense["aux"][:-1]
        al = dense["alive"][:-1] & dense["alive"][1:]
        buf_app.add(s_t[al & dense["is_app"][:-1]], a_t[al & dense["is_app"][:-1]], s_n[al & dense["is_app"][:-1]], r_t[al & dense["is_app"][:-1]], x_t[al & dense["is_app"][:-1]])
        buf_rec.add(s_t[al & dense["is_rec"][:-1]], a_t[al & dense["is_rec"][:-1]], s_n[al & dense["is_rec"][:-1]], r_t[al & dense["is_rec"][:-1]], x_t[al & dense["is_rec"][:-1]])

        aux_net.train()
        wm_loss_val = 0.0
        if buf_app.size >= 512 and buf_rec.size >= 512:
            for _ in range(28):
                oa, aa, ona, ra, xa = buf_app.sample(256)
                or_, ar, onr, rr_, xr = buf_rec.sample(256)
                ob = torch.cat((oa, or_)); ab = torch.cat((aa, ar))
                onb = torch.cat((ona, onr)); rb = torch.cat((ra, rr_)); xb = torch.cat((xa, xr))
                with torch.no_grad():
                    nob = aux_net.norm_s(ob)
                    d_tgt = aux_net.norm_s(onb) - nob
                pd_, pr_, px_ = aux_net.wm_forward(nob, ab)
                lw = F.smooth_l1_loss(pd_, d_tgt) + 0.25 * F.smooth_l1_loss(pr_, rb.clamp(-25, 30)) + 0.5 * F.smooth_l1_loss(px_, xb)
                opt_wm.zero_grad(); lw.backward(); torch.nn.utils.clip_grad_norm_(aux_net.parameters(), 2.0); opt_wm.step()
                wm_loss_val = float(lw.item())

        # 2) Compute 40ms Block GAE + Pairwise Antithetic Group Baseline
        B = blocks["s77"].shape[0]
        gamma_b, lam_b = 0.99, 0.95
        with torch.no_grad():
            vals = aux_net.value(blocks["s77"].reshape(-1, 77)).reshape(B, lanes)
        adv = torch.zeros((B, lanes), device=device)
        last_g = torch.zeros(lanes, device=device)
        for t in reversed(range(B)):
            nv = vals[t + 1] if t + 1 < B else torch.zeros(lanes, device=device)
            delta = blocks["rew"][t] + gamma_b * nv - vals[t]
            last_g = delta + gamma_b * lam_b * last_g
            adv[t] = last_g
        rets = adv + vals

        c_s = blocks["s77"].reshape(-1, 77); c_r = rets.reshape(-1)
        for _ in range(6):
            perm_c = torch.randperm(c_s.shape[0], device=device)
            for s0 in range(0, c_s.shape[0], 512):
                ic = perm_c[s0 : s0 + 512]
                vl = F.smooth_l1_loss(aux_net.value(c_s[ic]), c_r[ic])
                opt_crit.zero_grad(); vl.backward(); torch.nn.utils.clip_grad_norm_(aux_net.critic.parameters(), 1.5); opt_crit.step()

        adv_grp = adv.reshape(B, n_grp, 4)
        adv_centered = (adv_grp - adv_grp.mean(dim=-1, keepdim=True)).reshape(B, lanes)
        adv_mix = 0.72 * adv_centered + 0.28 * (adv - adv.mean(dim=-1, keepdim=True))

        exp_lane_mask = torch.ones(lanes, dtype=torch.bool, device=device)
        exp_lane_mask[0::4] = False
        b_has_act = blocks["mask"].any(dim=-1) & exp_lane_mask[None, :]
        f_pub = blocks["pub"][b_has_act]
        f_rg = blocks["rg"][b_has_act]
        f_relt = blocks["relt"][b_has_act]
        f_s77 = blocks["s77"][b_has_act]
        f_mu0 = blocks["mu"][b_has_act]
        f_z = blocks["z"][b_has_act]
        f_sig = blocks["sig"][b_has_act]
        f_jmask = blocks["mask"][b_has_act].float()
        f_isapp = blocks["isapp"][b_has_act]
        f_adv = adv_mix[b_has_act]
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-6)
        old_lp = (-0.5 * ((f_z - f_mu0) / f_sig).square() * f_jmask).sum(dim=-1)
        f_w = torch.where(f_isapp, 2.2, 1.0)
        f_w = f_w / f_w.mean()
        with torch.no_grad():
            f_muref, _ = fwd_actor(ref_actor, f_pub, f_rg, f_relt)

        # Save pre-step weights for hard per-iteration V26a action trust-region cap!
        pre_step_pars = [p.detach().clone() for p in trainable_pars]
        actor.train()
        aux_net.eval()
        M = f_pub.shape[0]
        mb = 512
        use_wm = (it >= 1) and (wm_loss_val < 0.25) and (args.wm_weight > 0.0)
        for p_w in aux_net.parameters(): p_w.requires_grad_(False)

        for epoch in range(4):
            perm = torch.randperm(M, device=device)
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                if idx.numel() < 64:
                    continue
                bpub, brg, brelt, bs77 = f_pub[idx], f_rg[idx], f_relt[idx], f_s77[idx]
                bz, bmu0, bmuref, bsig, bjm = f_z[idx], f_mu0[idx], f_muref[idx], f_sig[idx], f_jmask[idx]
                bolp, badv, bw = old_lp[idx], f_adv[idx], f_w[idx]

                mu_new, _ = fwd_actor(actor, bpub, brg, brelt)
                new_lp = (-0.5 * ((bz - mu_new) / bsig).square() * bjm).sum(dim=-1)
                ratio = (new_lp - bolp).clamp(-3.0, 3.0).exp()
                surr1 = ratio * badv
                surr2 = ratio.clamp(0.86, 1.14) * badv
                pol_loss = -(torch.minimum(surr1, surr2) * bw).mean()
                # Exact V26a/V37 dual L2 trust-region + V33d reference anchor!
                loss_tr = (
                    2.5 * ((mu_new - bmu0).square() * bjm).sum(dim=-1).mean() / 18.0
                    + 0.30 * ((mu_new - bmuref).square() * bjm).sum(dim=-1).mean() / 18.0
                )

                wm_act_loss = torch.tensor(0.0, device=device)
                if use_wm:
                    ns = aux_net.norm_s(bs77)
                    trust_a = bmu0 + (mu_new - bmu0).clamp(-0.020, 0.020)
                    pd_, pr_, px_ = aux_net.wm_forward(ns, trust_a)
                    vn_i = aux_net.critic((ns + pd_).clamp(-8.0, 8.0)).squeeze(-1).detach()
                    wm_act_loss = -((pr_ + 0.5 * px_[:, 0] + 0.5 * px_[:, 1] + gamma_b * vn_i) * bw).mean()

                loss = pol_loss + loss_tr + (args.wm_weight * wm_act_loss if use_wm else 0.0)
                opt_act.zero_grad(); loss.backward()
                if rec_w4.grad is not None:
                    rec_w4.grad[12:].zero_()
                if rec_b4.grad is not None:
                    rec_b4.grad[12:].zero_()
                torch.nn.utils.clip_grad_norm_(trainable_pars, 0.8)
                opt_act.step()
                with torch.no_grad():
                    rec_w4[12:].copy_(rec_arm_w0)
                    rec_b4[12:].copy_(rec_arm_b0)
        for p_w in aux_net.parameters(): p_w.requires_grad_(True)

        # HARD V26a PER-ITERATION ACTION TRUST-REGION CAP (`step_da <= max_step_da`) + EMA!
        with torch.no_grad():
            actor.eval()
            mu_after, _ = fwd_actor(actor, f_pub, f_rg, f_relt)
            d_step = float((((mu_after - f_mu0).square() * f_jmask).sum() / f_jmask.sum().clamp_min(1.0)).sqrt())
            if d_step > float(args.max_step_da):
                al_tr = float(args.max_step_da) / d_step
                for p_cur, p_old in zip(trainable_pars, pre_step_pars):
                    p_cur.data.copy_(p_old + al_tr * (p_cur.data - p_old))
                rec_w4[12:].copy_(rec_arm_w0)
                rec_b4[12:].copy_(rec_arm_b0)
                mu_after, _ = fwd_actor(actor, f_pub, f_rg, f_relt)
                d_step = float((((mu_after - f_mu0).square() * f_jmask).sum() / f_jmask.sum().clamp_min(1.0)).sqrt())
            d_ref = float((((mu_after - f_muref).square() * f_jmask).sum() / f_jmask.sum().clamp_min(1.0)).sqrt())
            kl_final = float((0.5 * ((mu_after - f_mu0) / f_sig).square() * f_jmask).sum(dim=-1).mean())
            for e_p, p_cur in zip(ema_pars, trainable_pars):
                e_p.mul_(0.75).add_(p_cur.data, alpha=0.25)

        print(
            f"  it={it:02d} ({time.perf_counter()-t0_all:5.0f}s | ro={ro_s:.0f}s) | "
            f"DET(32 unseen): REL_c5={st['det_rel_c5']:2d}/32 ({st['det_rel_pct']:5.1f}%) STR_c5={st['det_str_c5']:2d}/32 ({st['det_str_pct']:5.1f}%) | "
            f"qstr={st['det_qstr']:2d} b_rel={st['det_b_rel']:2d} rec={st['det_rec']:2d} srec={st['det_srec']:2d} "
            f"loob={st['det_loob']:2d} woob={st['det_woob']:2d} bnet={st['det_bnet']:2d} bg={st['det_bg']:2d} rnet={st['det_rnet']} | "
            f"land=({st['det_med_lx']:.2f},{st['det_med_ly']:+.2f}) z={st['det_z']:.3f}m rkt={st['det_rkt']:.3f}m | "
            f"exp_c5={st['exp_rel_c5']:2d}/{st['exp_n']} step_da={d_step:.4f} ref_da={d_ref:.4f} kl={kl_final:.3f} wmL={wm_loss_val:.3f}",
            flush=True,
        )
        history.append({"iter": it, "type": "train_it", "stats": st, "step_da": round(d_step, 4), "ref_da": round(d_ref, 4), "kl": round(kl_final, 4)})
        save_ckpt(args.output / "latest_goal80.pt", it)
        save_ckpt(args.output / "latest_goal80_ema.pt", it, use_ema=True)

        eval_set = {2, 5, 7, args.iters - 1}
        if it in eval_set:
            _, _, hst = run_rollout(
                holdout128, sig_arm=0.0, sig_app_leg=0.0, sig_rec_leg=0.0,
                seed_i=args.seed + 55555, eval_only=True,
            )
            h_sc = hst["det_rel_c5"] + 0.8 * hst["det_str_c5"] - 0.5 * hst["det_bg"] - 3.0 * hst["det_rnet"]
            is_best = h_sc > best_score
            if is_best:
                best_score = h_sc
                save_ckpt(best_path, it, hst)
            print(
                f"  >>> [HOLDOUT128 it={it:02d}] REL_c5={hst['det_rel_c5']:3d}/128 ({hst['det_rel_pct']:5.1f}%) "
                f"STR_c5={hst['det_str_c5']:3d}/128 ({hst['det_str_pct']:5.1f}%) "
                f"[clean64={hst['clean64_rel_c5']}/64 (STR={hst['clean64_str_c5']}) | pert64={hst['pert64_rel_c5']}/64 (STR={hst['pert64_str_c5']})] "
                f"| qstr={hst['det_qstr']:3d} b_rel={hst['det_b_rel']:3d} rec={hst['det_rec']:3d} srec={hst['det_srec']:3d} "
                f"loob={hst['det_loob']:2d} woob={hst['det_woob']:2d} bnet={hst['det_bnet']:2d} bg={hst['det_bg']:2d} rnet={hst['det_rnet']} "
                f"| land=({hst['det_med_lx']:.2f},{hst['det_med_ly']:+.2f}) z={hst['det_z']:.3f}m rkt={hst['det_rkt']:.3f}m {'*NEW BEST*' if is_best else ''}",
                flush=True,
            )
            history.append({"iter": it, "type": "holdout128", "stats": hst})
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    print(f"\n[STEP 9 DONE in {time.perf_counter()-t0_all:.1f}s] best={best_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
