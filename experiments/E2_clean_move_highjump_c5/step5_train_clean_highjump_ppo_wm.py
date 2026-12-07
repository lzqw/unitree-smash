#!/usr/bin/env python3
"""Step 5: Real-PhysX GAE-Critic PPO + Decoupled SuperMimic World Model Trainer
for Clean Chaos-Free Standing-Start 45.4 Nm High-Jump Smash + Dynamic Stepping Recovery.

Key design guarantees:
  - ZERO FIXED128 leakage: trains ONLY on TRAIN[0:96] with continuous initial-state
    perturbation randomization (Δx, Δy ∈ ±4.5 cm, Δyaw ∈ ±4.5°, Δq ∈ ±0.04 rad, Δv ∈ ±0.08 m/s).
  - Evaluates deterministically on held-out DEV_VAL = TRAIN[96:128] (32 clean + 32 perturbed = 64 eps).
  - Unlocks real Unitree Go2 actuators ([23.7, 23.7, 45.4] Nm, vel [30.1, 30.1, 15.7] rad/s,
    push Kp=65/Kd=0.35 -> catch Kp=38/Kd=1.2 -> stepping loco_v2_polish Kp=28/Kd=0.7).
  - Preserves G07 causal 6-DoF IK + frozen V33d Approach arm as base while training 3-head
    causal residual (TakeoffHead + ApproachHead + Leg-Only RecoveryHead) + Decoupled World Model!
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(HERE), str(MOVE_ROOT), str(REC_ROOT), str(REC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


class DecoupledRingBuffer:
    """Fixed-capacity GPU transition ring buffer for SuperMimic World Model training."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.cap = int(capacity)
        self.obs = torch.zeros((self.cap, obs_dim), device=device)
        self.act = torch.zeros((self.cap, act_dim), device=device)
        self.next_obs = torch.zeros((self.cap, obs_dim), device=device)
        self.rew = torch.zeros(self.cap, device=device)
        self.aux = torch.zeros((self.cap, 2), device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(self, obs, act, next_obs, rew, aux):
        m = obs.shape[0]
        if m == 0:
            return
        if m >= self.cap:
            obs, act, next_obs, rew, aux = obs[-self.cap:], act[-self.cap:], next_obs[-self.cap:], rew[-self.cap:], aux[-self.cap:]
            m = self.cap
        end = self.ptr + m
        if end <= self.cap:
            self.obs[self.ptr:end] = obs
            self.act[self.ptr:end] = act
            self.next_obs[self.ptr:end] = next_obs
            self.rew[self.ptr:end] = rew
            self.aux[self.ptr:end] = aux
        else:
            k = self.cap - self.ptr
            self.obs[self.ptr:] = obs[:k]; self.obs[:m - k] = obs[k:]
            self.act[self.ptr:] = act[:k]; self.act[:m - k] = act[k:]
            self.next_obs[self.ptr:] = next_obs[:k]; self.next_obs[:m - k] = next_obs[k:]
            self.rew[self.ptr:] = rew[:k]; self.rew[:m - k] = rew[k:]
            self.aux[self.ptr:] = aux[:k]; self.aux[:m - k] = aux[k:]
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + m)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.obs.device)
        return self.obs[idx], self.act[idx], self.next_obs[idx], self.rew[idx], self.aux[idx]


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import CHAMPION_CHECKPOINT, DEFAULT_G07_EXECUTION_ROOT

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--physics-dt", type=float, default=0.001)
    parser.add_argument("--lr", type=float, default=2.2e-4)
    parser.add_argument("--wm-lr", type=float, default=5.0e-4)
    parser.add_argument("--wm-weight", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--resume", type=Path, default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.control.full_racket_train_evaluation_v4 import training_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import make_task_cfg, resolve_task_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1

    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import (
        CleanHighJumpParams,
        CleanStandingHighJumpLegs,
        configure_env_actuators,
        decode_norm_to_q,
        encode_q_to_norm,
        update_leg_pd_gains,
    )
    from clean_residual_policy import (
        ACT_DIM,
        OBS_DIM,
        Clean3HeadResidualActorCritic,
        CleanTransitionWorldModel,
        build_phase_gates,
        extract_causal_obs90,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(CHAMPION_CHECKPOINT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(trained)[0]["recovery_gate"]

    # Strict Zero-Leakage Split: TRAIN[0:96] for PPO+WM training, TRAIN[96:128] for held-out DEV_VAL!
    all_train, _ = training_cases(exec_root, protocol)
    train_pool = all_train[:96]
    val_pool = all_train[96:128]  # 32 unseen serves!
    n = int(args.num_envs)
    assert n == 128

    # Use Step 5A verified 100%-safe level-pitch 45.4 Nm seed (p_hit=11.5°, safe=100%, rnet=0, qstr=75%!)
    hj_p = CleanHighJumpParams()

    J_CLOCK_START = 1.90
    T_EP = 285  # j_clock: 1.90 -> 4.75 s (jump 2.1..2.8, hit 2.75, ball land ~3.3, robot balance until 4.75s!)

    cfg = make_task_cfg(n, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = round(0.01 / float(args.physics_dt))
    cfg.episode_length_s = (T_EP + 25) * 0.01
    cfg.seed = int(args.seed)
    cfg.sim.device = "cuda:0"

    class TrainCleanEnv(SuperMimicEnvV1, FrozenPanelEnv):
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
                j_clock = J_CLOCK_START + self.episode_length_buf.float() * self.step_dt
                ids = torch.where((~self.launch_done) & (j_clock >= 2.00 - 1e-6))[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    init_cases = [train_pool[i % len(train_pool)] for i in range(n)]
    noise0 = zero_panel_reset_noise(n, args.seed)
    env = TrainCleanEnv(
        cfg, cases=init_cases, reset_noise=noise0,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.7, calf_nm=45.4,
        hip_thigh_vel=30.1, calf_vel=15.7, leg_kp=hj_p.stand_kp, leg_kd=hj_p.stand_kd,
    )

    # Frozen V33d base Approach arm actor (preserves V33d's 84.4% zero-shot contact rate!)
    v33d_actor, _ = load_ppo_initialized_actor(source_path, device)
    v33d_actor.load_state_dict(trained["actor"], strict=True)
    v33d_actor.configure_approach_gate(0.25)
    v33d_actor.eval()
    for p in v33d_actor.parameters():
        p.requires_grad_(False)

    # Verified loco_ppo_v2_polish dynamic stepping recovery balancer
    loco_ckpt = MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt"
    loco_rec_cfg = BasicLocomotionConfig(
        kp_x=0.8, kd_x=0.4, vx_max_fwd=0.35, vx_max_bwd=0.35,
        kp_y=0.8, kd_y=0.4, vy_max=0.30,
        kp_yaw=1.2, kd_yaw=0.25, wz_max=0.50,
        deadband_pos_m=0.10, deadband_yaw_rad=0.10,
        ramp_delay_s=0.0, ramp_duration_s=0.05,
        walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
        arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
    )
    loco_rec = BasicLocomotionPolicy(
        n, device, cfg=loco_rec_cfg, locomotion_checkpoint=loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    hj_legs = CleanStandingHighJumpLegs(n, device, hj_p)

    # Trainable 3-Head Residual Actor-Critic + Decoupled SuperMimic World Model
    policy = Clean3HeadResidualActorCritic(
        obs_dim=OBS_DIM,
        takeoff_scale_rad=0.25,
        approach_leg_scale_rad=0.24,
        approach_arm_scale_rad=0.52,
        recovery_leg_scale_rad=0.24,
    ).to(device)
    wm = CleanTransitionWorldModel(OBS_DIM, ACT_DIM).to(device)

    if args.resume is not None and args.resume.is_file():
        rck = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(rck["policy_state_dict"], strict=True)
        if "wm_state_dict" in rck:
            wm.load_state_dict(rck["wm_state_dict"], strict=True)
        print(f"[RESUMED] Loaded weights from {args.resume}", flush=True)

    opt_pol = torch.optim.Adam(policy.parameters(), lr=float(args.lr), eps=1e-5)
    opt_wm = torch.optim.Adam(wm.parameters(), lr=float(args.wm_lr), eps=1e-5)

    buf_app = DecoupledRingBuffer(80000, OBS_DIM, ACT_DIM, device)
    buf_rec = DecoupledRingBuffer(80000, OBS_DIM, ACT_DIM, device)

    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    leg_lo, leg_hi = limits[:12, 0] + 0.02, limits[:12, 1] - 0.02
    arm_lo, arm_hi = limits[12:, 0] + 0.02, limits[12:, 1] - 0.02
    prejump_arm_np = np.array([-0.980, 1.182, -2.370, -1.739, -0.992, -0.706], dtype=np.float32)
    default_arm_np = default_q[12:].cpu().numpy().astype(np.float32)

    def make_perturbed_noise(count: int, mode: str, seed_i: int) -> dict[str, np.ndarray]:
        rr = np.random.default_rng(seed_i)
        rn = zero_panel_reset_noise(count, seed_i)
        rn["root_xy_m"][:, 0] = hj_p.takeoff_x_m
        rn["root_xy_m"][:, 1] = hj_p.takeoff_y_m
        rn["joint_position_rad"][:, 12:] = (prejump_arm_np - default_arm_np)[None, :]
        if mode == "train":
            # Full initial-state perturbation DR (exceeding loco_v2_polish 1.9cm/0.7°/0.03m/s handoff!)
            rn["root_xy_m"][:, 0] += rr.uniform(-0.045, 0.045, count).astype(np.float32)
            rn["root_xy_m"][:, 1] += rr.uniform(-0.045, 0.045, count).astype(np.float32)
            rn["root_yaw_rad"] = np.deg2rad(rr.uniform(-4.5, 4.5, count)).astype(np.float32)
            rn["joint_position_rad"][:, :12] = rr.uniform(-0.04, 0.04, (count, 12)).astype(np.float32)
            rn["joint_velocity_rad_s"][:, :12] = rr.uniform(-0.20, 0.20, (count, 12)).astype(np.float32)
        elif mode == "val_mixed":
            # First 64: clean (32x2); Last 64: perturbed ±3.5cm, ±3.5°, ±0.03rad (32x2)
            half = count // 2
            rn["root_xy_m"][half:, 0] += rr.uniform(-0.035, 0.035, count - half).astype(np.float32)
            rn["root_xy_m"][half:, 1] += rr.uniform(-0.035, 0.035, count - half).astype(np.float32)
            rn["root_yaw_rad"][half:] = np.deg2rad(rr.uniform(-3.5, 3.5, count - half)).astype(np.float32)
            rn["joint_position_rad"][half:, :12] = rr.uniform(-0.03, 0.03, (count - half, 12)).astype(np.float32)
        return rn

    def rollout_batch(cases_batch: list[dict], noise_batch: dict[str, np.ndarray], *, deterministic: bool, update_norm: bool):
        env.cases = cases_batch
        env.reset_noise = noise_batch
        with torch.inference_mode():
            env._sm_residual_controller.reset()
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            env.rally_records.clear()
            env.episode_records.clear()
            hj_legs.reset()
            loco_rec.reset()
            obs, _ = wrapper.reset()

        # Pre-allocate normal (non-inference) rollout buffers for GAE PPO + WM backward!
        buf_obs = torch.zeros((T_EP, n, OBS_DIM), device=device)
        buf_gtk = torch.zeros((T_EP, n, 1), device=device)
        buf_gap = torch.zeros((T_EP, n, 18), device=device)
        buf_grc = torch.zeros((T_EP, n, 1), device=device)
        buf_act = torch.zeros((T_EP, n, 18), device=device)
        buf_lp = torch.zeros((T_EP, n), device=device)
        buf_val = torch.zeros((T_EP, n), device=device)
        buf_rew = torch.zeros((T_EP, n), device=device)
        buf_aux = torch.zeros((T_EP, n, 2), device=device)
        buf_alive = torch.ones((T_EP, n), dtype=torch.bool, device=device)

        landed_tick = torch.full((n,), -1, dtype=torch.long, device=device)
        land_anchor_xy = torch.zeros((n, 2), device=device)
        prev_arm_q = default_q[12:][None, :].expand(n, -1).clone()
        prev_res_rad = torch.zeros((n, 18), device=device)

        # Event latches for crisp dense/event reward attribution
        seen_qstr = torch.zeros(n, dtype=torch.bool, device=device)
        seen_frm = torch.zeros(n, dtype=torch.bool, device=device)
        seen_cross = torch.zeros(n, dtype=torch.bool, device=device)
        seen_tgt = torch.zeros(n, dtype=torch.bool, device=device)
        seen_down = torch.zeros(n, dtype=torch.bool, device=device)
        seen_bg = torch.zeros(n, dtype=torch.bool, device=device)
        seen_rnet = torch.zeros(n, dtype=torch.bool, device=device)
        seen_bnet = torch.zeros(n, dtype=torch.bool, device=device)
        seen_land_ball = torch.zeros(n, dtype=torch.bool, device=device)
        max_apex_z = torch.zeros(n, device=device)
        peak_pitch_hit = torch.zeros(n, device=device)
        lane_done_early = torch.zeros(n, dtype=torch.bool, device=device)

        policy.eval()
        with torch.no_grad():
            for tick in range(T_EP):
                pub = (obs["policy"] if hasattr(obs, "keys") else obs).clone()
                j_clock = torch.full((n,), J_CLOCK_START + tick * 0.01, device=device)
                j_obs = pub.clone()
                j_obs[:, 775] = j_clock
                if tick < 10:
                    j_obs[:, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)

                # Base G07 causal IK + frozen V33d arm Approach residual
                rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
                local_rel_t = env.rally.release_time + J_CLOCK_START
                v33d_res = v33d_actor._gated_distribution(j_obs, rg, release_time=local_rel_t).loc.clamp(-1.0, 1.0)
                arm_only_res = torch.zeros_like(v33d_res)
                arm_only_res[:, 12:] = v33d_res[:, 12:]
                g07_act = env._sm_residual_controller.apply_residual(
                    {"policy": j_obs}, arm_only_res, default_q, limits
                ).detach().clone()

                rc = env._sm_residual_controller.reference_controller
                newly = rc.planned & (~hj_legs.jump_triggered)
                if bool(newly.any()):
                    np_ids = torch.where(newly)[0]
                    hj_legs.latch_plan(np_ids, rc.event_time, j_clock, rc.target_offset_world)

                q_leg, kp_l, kd_l, ph = hj_legs.compute(j_obs, j_clock, default_q, limits, released=None)
                q_base = decode_norm_to_q(g07_act, limits)
                q_base[:, :12] = q_leg

                # Detect touchdown -> after 0.10s damped catch, switch base recovery to loco_v2_polish stepping balancer!
                ft_cnt = (j_obs[:, 57:61] > 0.5).sum(dim=1)
                just_land = (landed_tick < 0) & env.observed_airborne_seen & (ft_cnt >= 2) & (j_clock >= hj_legs.t_crouch0 + 0.52)
                if bool(just_land.any()):
                    jl = torch.where(just_land)[0]
                    landed_tick[jl] = tick
                    rloc = env.robot.data.root_link_pos_w[jl] - env.scene.env_origins[jl]
                    land_anchor_xy[jl] = rloc[:, :2]
                    with torch.inference_mode():
                        loco_rec.reset(jl)

                in_loco_rec = (landed_tick >= 0) & ((tick - landed_tick) >= 10)
                if bool(in_loco_rec.any()):
                    rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
                    ryaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                    l_act, _ = loco_rec.act(
                        public_obs=j_obs, root_xy=rloc[:, :2], root_yaw=ryaw,
                        target_xy=land_anchor_xy, target_yaw=torch.zeros(n, device=device),
                        default_joint_pos=default_q, joint_limits=limits, active_mask=in_loco_rec,
                    )
                    q_lrec = decode_norm_to_q(l_act.clone(), limits)
                    q_base[:, :12] = torch.where(in_loco_rec[:, None], q_lrec[:, :12], q_base[:, :12])
                    kp_l = torch.where(in_loco_rec, torch.full_like(kp_l, 28.0), kp_l)
                    kd_l = torch.where(in_loco_rec, torch.full_like(kd_l, 0.70), kd_l)

                # Build strictly causal 90D obs & 3-head gates
                released_now = env.rally.had_contact & env.rally.released
                in_air_now = ph["in_tuck"] | (env.observed_airborne & (~ph["in_land"]))
                in_rec_now = ph["in_land"] | (landed_tick >= 0)
                obs90 = extract_causal_obs90(
                    j_obs,
                    j_clock=j_clock,
                    event_time=rc.event_time,
                    t_crouch0=hj_legs.t_crouch0,
                    target_offset_world=rc.target_offset_world,
                    in_crouch=ph["in_crouch"],
                    in_push=ph["in_push"],
                    in_air=in_air_now,
                    had_contact=env.rally.had_contact,
                    released=released_now,
                    in_rec=in_rec_now,
                    release_time_local=local_rel_t,
                )
                if update_norm:
                    policy.obs_norm.update(obs90)

                g_tk, g_ap, g_rc = build_phase_gates(
                    in_crouch=ph["in_crouch"],
                    in_push=ph["in_push"],
                    in_air=in_air_now,
                    in_rec=in_rec_now,
                    released=released_now,
                    t_to_hit=(rc.event_time - j_clock),
                    ball_present=(j_obs[:, 67] > 0.5),
                )

                dist, val, act_scale = policy.dist_and_value(obs90, g_tk, g_ap, g_rc)
                if deterministic:
                    res_rad = dist.loc
                else:
                    res_rad = dist.sample()
                # Mask inactive joints strictly to 0
                active_j = act_scale > 1e-4
                res_rad = torch.where(active_j, res_rad.clamp(-0.70, 0.70), torch.zeros_like(res_rad))
                lp = (dist.log_prob(res_rad) * active_j.float()).sum(dim=-1)

                # Apply residual to base joint targets with hardware-safe 10 rad/s arm slew guard
                q_cmd = q_base + res_rad
                q_cmd[:, :12] = q_cmd[:, :12].clamp(leg_lo[None, :], leg_hi[None, :])
                if tick == 0:
                    prev_arm_q = q_cmd[:, 12:].clamp(arm_lo[None, :], arm_hi[None, :])
                else:
                    arm_des = q_cmd[:, 12:].clamp(arm_lo[None, :], arm_hi[None, :])
                    arm_slew = prev_arm_q + (arm_des - prev_arm_q).clamp(-0.10, 0.10)  # 10 rad/s
                    q_cmd[:, 12:] = arm_slew
                    prev_arm_q = arm_slew

                update_leg_pd_gains(env, act_state, kp_l, kd_l)
                obs, _, dones, _ = wrapper.step(encode_q_to_norm(q_cmd, limits))

                # Compute rich dense + exact event rewards!
                d = env.robot.data
                r = env.rally
                alive_now = ~lane_done_early

                bz = d.root_link_pos_w[:, 2]
                gb_now = d.projected_gravity_b
                tilt_sq = gb_now[:, :2].square().sum(dim=1)
                pitch_abs_deg = torch.rad2deg(torch.atan2(gb_now[:, 0], -gb_now[:, 2].clamp(max=-1e-4)).abs())
                max_apex_z = torch.where(alive_now, torch.maximum(max_apex_z, bz), max_apex_z)
                near_hit = alive_now & ((j_clock - rc.event_time).abs() < 0.06)
                peak_pitch_hit = torch.where(near_hit, torch.maximum(peak_pitch_hit, pitch_abs_deg), peak_pitch_hit)

                rp = d.body_link_pos_w[:, env.racket_body_id]
                sp = env.shuttle.data.root_pos_w
                br_dist = (rp - sp).norm(dim=1)

                # Dense shaping
                r_step = torch.zeros(n, device=device)
                pre_hit_play = alive_now & r.in_play & (~r.had_contact)
                r_step += torch.where(pre_hit_play, 2.2 * torch.exp(-(br_dist / 0.18).square()) * 0.01, torch.zeros(n, device=device))
                # Level pitch reward during takeoff & airborne approach (crushes the 31 deg forward flip!)
                in_jump_air = alive_now & (ph["in_push"] | in_air_now)
                r_step -= torch.where(in_jump_air, 0.055 * (pitch_abs_deg - 10.0).clamp_min(0.0) * 0.01, torch.zeros(n, device=device))
                # Encourage high jump apex (0.72-0.82 m) during airborne window
                r_step += torch.where(in_air_now & alive_now, 1.2 * (bz - 0.65).clamp(-0.2, 0.20) * 0.01, torch.zeros(n, device=device))
                # Post-release upright landing balance quality
                vxy_sq = d.root_com_lin_vel_w[:, :2].square().sum(dim=1)
                w_sq = d.root_com_ang_vel_w.square().sum(dim=1)
                bal_q = torch.exp(-5.0 * tilt_sq - 0.5 * vxy_sq - 0.2 * w_sq) * (bz > 0.23).float()
                r_step += torch.where(alive_now & in_rec_now, 1.8 * bal_q * 0.01, torch.zeros(n, device=device))
                # Smooth residual action cost
                r_step -= 0.012 * (res_rad - prev_res_rad).square().sum(dim=1) * alive_now.float()
                prev_res_rad = res_rad

                # One-shot physical events
                qstr_now = r.legal_initial_contact & r.string_hit & r.airborne_string_hit
                ev_qstr = alive_now & qstr_now & (~seen_qstr)
                ev_frm = alive_now & r.frame_hit & (~qstr_now) & (~seen_frm)
                rel_ok = qstr_now & r.released & (r.outgoing_velocity[:, 0] > 0.0) & (r.outgoing_velocity.norm(dim=1) >= 5.0)
                ev_cross = alive_now & rel_ok & r.crossed_net & (~r.faulted()) & (~seen_cross)
                ev_tgt = alive_now & rel_ok & r.crossed_net & r.landed_target & (~r.faulted()) & (~seen_tgt)
                ev_down = alive_now & rel_ok & (r.outgoing_velocity[:, 2] <= -1.0) & (~seen_down)
                ev_bg = alive_now & env.body_ground_seen & (~seen_bg)
                ev_rnet = alive_now & r.robot_net_fault & (~seen_rnet)
                ev_bnet = alive_now & qstr_now & r.shuttle_net_contact & (~seen_bnet)

                # Continuous court-landing margin shaping the instant the ball lands!
                ball_landed_now = alive_now & qstr_now & (~seen_land_ball) & torch.isfinite(r.landing_point[:, 0])
                if bool(ball_landed_now.any()):
                    lx = r.landing_point[:, 0].nan_to_num(0.0)
                    ly = r.landing_point[:, 1].nan_to_num(0.0)
                    # Reward dead-center landing inside [2.30, 3.65] x [-0.75, +0.75] & pull loob/woob in!
                    over_back = (lx - 3.72).clamp_min(0.0)
                    under_front = (2.22 - lx).clamp_min(0.0)
                    over_side = (ly.abs() - 0.78).clamp_min(0.0)
                    land_shape = -4.0 * over_back - 3.5 * under_front - 4.0 * over_side
                    # Also smooth downward velocity bonus for STR_c5!
                    vz_bonus = 1.6 * (-r.outgoing_velocity[:, 2].nan_to_num(0.0)).clamp(-1.0, 2.5)
                    r_step += torch.where(ball_landed_now, land_shape + vz_bonus, torch.zeros(n, device=device))

                r_step += 10.0 * ev_qstr.float() - 2.5 * ev_frm.float()
                r_step += 5.0 * ev_cross.float() + 14.0 * ev_tgt.float() + 5.0 * ev_down.float()
                r_step -= 16.0 * ev_bg.float() + 14.0 * ev_rnet.float() + 4.0 * ev_bnet.float()

                seen_qstr |= ev_qstr; seen_frm |= ev_frm; seen_cross |= ev_cross
                seen_tgt |= ev_tgt; seen_down |= ev_down; seen_bg |= ev_bg
                seen_rnet |= ev_rnet; seen_bnet |= ev_bnet; seen_land_ball |= ball_landed_now

                buf_obs[tick] = obs90
                buf_gtk[tick] = g_tk
                buf_gap[tick] = g_ap
                buf_grc[tick] = g_rc
                buf_act[tick] = res_rad
                buf_lp[tick] = lp
                buf_val[tick] = val
                buf_rew[tick] = r_step
                buf_aux[tick, :, 0] = -gb_now[:, 2]  # uprightness (+1 upright)
                buf_aux[tick, :, 1] = -br_dist.clamp(0.0, 3.0)
                buf_alive[tick] = alive_now

                # Mark fallen lanes (so they don't accumulate garbage after reset)
                lane_done_early |= dones.bool()

            # Terminal complete5 & safe recovery bonus on final tick!
            d = env.robot.data
            final_z = d.root_link_pos_w[:, 2]
            final_tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))
            safe_rec = (~seen_bg) & (~lane_done_early) & (~seen_rnet) & (final_z > 0.23) & (final_tilt < 22.0)
            rel_c5 = seen_tgt & safe_rec & (~seen_bnet) & (~seen_rnet)
            str_c5 = rel_c5 & seen_down
            term_bonus = 10.0 * safe_rec.float() + 14.0 * rel_c5.float() + 10.0 * str_c5.float()
            buf_rew[T_EP - 1] += term_bonus

        # Compute terminal diagnostics
        r = env.rally
        lx = r.landing_point[:, 0]
        ly = r.landing_point[:, 1]
        loob = seen_qstr & torch.isfinite(lx) & (lx > 4.0)
        woob = seen_qstr & torch.isfinite(ly) & (ly.abs() > 1.0)
        low5 = seen_qstr & r.released & (r.outgoing_velocity.norm(dim=1) < 5.0)

        stats = {
            "n": n,
            "qstr": int(seen_qstr.sum()),
            "frm": int(seen_frm.sum()),
            "bnet": int(seen_bnet.sum()),
            "loob": int(loob.sum()),
            "woob": int(woob.sum()),
            "low5": int(low5.sum()),
            "rnet": int(seen_rnet.sum()),
            "bg": int(seen_bg.sum()),
            "safe_rec": int(safe_rec.sum()),
            "b_rel": int((seen_tgt & (~seen_bnet) & (~seen_rnet)).sum()),
            "b_str": int((seen_tgt & seen_down & (~seen_bnet) & (~seen_rnet)).sum()),
            "rel_c5": int(rel_c5.sum()),
            "str_c5": int(str_c5.sum()),
            "rel_c5_pct": round(100.0 * float(rel_c5.sum()) / n, 2),
            "str_c5_pct": round(100.0 * float(str_c5.sum()) / n, 2),
            "med_apex_z": round(float(max_apex_z.median()), 3),
            "med_pitch_hit": round(float(peak_pitch_hit.median()), 1),
            "mean_ret": round(float(buf_rew.sum(dim=0).mean()), 2),
            # Split first half (clean) vs second half (perturbed) for val_mixed!
            "h0_rel_c5": int(rel_c5[: n // 2].sum()),
            "h0_str_c5": int(str_c5[: n // 2].sum()),
            "h1_rel_c5": int(rel_c5[n // 2 :].sum()),
            "h1_str_c5": int(str_c5[n // 2 :].sum()),
            "h0_bg": int(seen_bg[: n // 2].sum()),
            "h1_bg": int(seen_bg[n // 2 :].sum()),
        }

        rollout = {
            "obs": buf_obs, "gtk": buf_gtk, "gap": buf_gap, "grc": buf_grc,
            "act": buf_act, "lp": buf_lp, "val": buf_val, "rew": buf_rew,
            "aux": buf_aux, "alive": buf_alive,
        }
        return rollout, stats

    # Build fixed held-out DEV_VAL batch (32 unseen serves x 2 clean + 32 unseen serves x 2 perturbed = 128 lanes!)
    val_cases = val_pool * 4
    val_noise = make_perturbed_noise(n, "val_mixed", args.seed + 9999)

    best_val_metric = -1e9
    best_path = args.output / "clean_highjump_best.pt"
    history = []
    t0_all = time.perf_counter()

    print(f"\n[STEP 5 PPO + DECOUPLED WM TRAINING] iters={args.iters}, envs={n}, dt={args.physics_dt}s, lr={args.lr}, wm_w={args.wm_weight}", flush=True)
    for it in range(args.iters + 1):
        # Periodic held-out DEV_VAL evaluation (it=0 baseline, every 3 iters, and final iter)
        if it in (0, 3, 6, 9, 12, 15, 18, 21, 24, args.iters):
            _, vst = rollout_batch(val_cases, val_noise, deterministic=True, update_norm=False)
            val_metric = vst["rel_c5"] + 0.6 * vst["str_c5"] - 0.5 * vst["bg"] - 2.0 * vst["rnet"]
            is_best = val_metric > best_val_metric
            if is_best:
                best_val_metric = val_metric
                torch.save({
                    "schema": "clean-highjump-3head-ppo-wm-v1",
                    "iter": it,
                    "hj_params": hj_p.to_dict(),
                    "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                    "wm_state_dict": {k: v.detach().cpu() for k, v in wm.state_dict().items()},
                    "val_stats": vst,
                }, best_path)
            print(
                f"  [DEV_VAL it={it:02d} | {time.perf_counter()-t0_all:5.0f}s] "
                f"REL_c5={vst['rel_c5']:3d}/128 ({vst['rel_c5_pct']:5.1f}%) [clean={vst['h0_rel_c5']:2d}/64 pert={vst['h1_rel_c5']:2d}/64] | "
                f"STR_c5={vst['str_c5']:3d}/128 ({vst['str_c5_pct']:5.1f}%) [clean={vst['h0_str_c5']:2d}/64 pert={vst['h1_str_c5']:2d}/64] | "
                f"qstr={vst['qstr']:3d} b_rel={vst['b_rel']:3d} b_str={vst['b_str']:3d} loob={vst['loob']:2d} bnet={vst['bnet']:2d} low5={vst['low5']:2d} rnet={vst['rnet']} bg={vst['bg']:2d} | "
                f"z={vst['med_apex_z']:.3f}m p={vst['med_pitch_hit']:4.1f}° {'*BEST*' if is_best else ''}",
                flush=True,
            )
            history.append({"iter": it, "type": "dev_val", "stats": vst})
            if it == args.iters:
                break

        # Sample 128 training episodes from TRAIN[0:96] with continuous fresh initial-state perturbations!
        t_idxs = rng.integers(0, len(train_pool), size=n).tolist()
        t_cases = [train_pool[idx] for idx in t_idxs]
        t_noise = make_perturbed_noise(n, "train", args.seed + 1000 + it)
        roll, tst = rollout_batch(t_cases, t_noise, deterministic=False, update_norm=(it < 10))

        # 1) Populate Decoupled World Model Ring Buffers (Approach vs Recovery)
        o_t = roll["obs"][:-1]
        a_t = roll["act"][:-1]
        o_n = roll["obs"][1:]
        r_t = roll["rew"][:-1]
        aux_t = roll["aux"][:-1]
        al_t = roll["alive"][:-1] & roll["alive"][1:]
        is_app = al_t & ((roll["gtk"][:-1, :, 0] > 0.5) | (roll["gap"][:-1].amax(dim=-1) > 0.5))
        is_rec = al_t & (roll["grc"][:-1, :, 0] > 0.5)
        buf_app.add(o_t[is_app], a_t[is_app], o_n[is_app], r_t[is_app], aux_t[is_app])
        buf_rec.add(o_t[is_rec], a_t[is_rec], o_n[is_rec], r_t[is_rec], aux_t[is_rec])

        # 2) Train World Model (balanced 50/50 Approach + Recovery minibatches)
        wm.train()
        wm_loss_val = 0.0
        if buf_app.size >= 512 and buf_rec.size >= 512:
            for _ in range(18):
                oa, aa, ona, ra, xa = buf_app.sample(256)
                or_, ar, onr, rr, xr = buf_rec.sample(256)
                ob = torch.cat((oa, or_), dim=0)
                ab = torch.cat((aa, ar), dim=0)
                onb = torch.cat((ona, onr), dim=0)
                rb = torch.cat((ra, rr), dim=0)
                xb = torch.cat((xa, xr), dim=0)
                with torch.no_grad():
                    nob = policy.obs_norm(ob)
                    d_target = policy.obs_norm(onb) - nob
                pred_d, pred_r, pred_x = wm(nob, ab)
                l_wm = (
                    F.smooth_l1_loss(pred_d, d_target)
                    + 0.25 * F.smooth_l1_loss(pred_r, rb.clamp(-20.0, 25.0))
                    + 0.50 * F.smooth_l1_loss(pred_x, xb)
                )
                opt_wm.zero_grad()
                l_wm.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
                opt_wm.step()
                wm_loss_val = float(l_wm.item())
        wm.eval()

        # 3) Compute GAE(gamma=0.992, lam=0.95) advantages
        gamma, lam = 0.992, 0.95
        adv = torch.zeros((T_EP, n), device=device)
        last_gae = torch.zeros(n, device=device)
        for t in reversed(range(T_EP)):
            next_v = roll["val"][t + 1] if t + 1 < T_EP else torch.zeros(n, device=device)
            next_al = roll["alive"][t + 1].float() if t + 1 < T_EP else torch.zeros(n, device=device)
            delta = roll["rew"][t] + gamma * next_v * next_al - roll["val"][t]
            last_gae = delta + gamma * lam * next_al * last_gae
            adv[t] = last_gae
        ret = adv + roll["val"]

        # Select active transitions where at least one head is gated on & lane alive
        act_mask = roll["alive"] & ((roll["gtk"][:, :, 0] > 0.5) | (roll["gap"].amax(dim=-1) > 0.5) | (roll["grc"][:, :, 0] > 0.5))
        f_obs = roll["obs"][act_mask]
        f_gtk = roll["gtk"][act_mask]
        f_gap = roll["gap"][act_mask]
        f_grc = roll["grc"][act_mask]
        f_act = roll["act"][act_mask]
        f_lp = roll["lp"][act_mask]
        f_adv = adv[act_mask]
        f_ret = ret[act_mask]
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-6)

        # 4) PPO + Trust-Region SuperMimic WM Auxiliary Update (balanced 3:1 takeoff/approach vs recovery weight!)
        policy.train()
        M = f_obs.shape[0]
        mb = 1024
        kl_acc = 0.0
        n_upd = 0
        use_wm_grad = (it >= 2) and (wm_loss_val < 0.25) and (args.wm_weight > 0.0)
        for p_wm in wm.parameters():
            p_wm.requires_grad_(False)

        # Upweight takeoff & approach ticks 3.0x so they aren't drowned out by long landing recovery tails!
        f_w = torch.where((f_gtk[:, 0] > 0.5) | (f_gap.amax(dim=-1) > 0.5), 3.0, 1.0)
        f_w = f_w / f_w.mean()

        for epoch in range(4):
            perm = torch.randperm(M, device=device)
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                if idx.numel() < 128:
                    continue
                b_o, b_tk, b_ap, b_rc = f_obs[idx], f_gtk[idx], f_gap[idx], f_grc[idx]
                b_a, b_olp, b_adv, b_ret, b_w = f_act[idx], f_lp[idx], f_adv[idx], f_ret[idx], f_w[idx]

                dist, v_pred, act_scale = policy.dist_and_value(b_o, b_tk, b_ap, b_rc)
                active_j = act_scale > 1e-4
                new_lp = (dist.log_prob(b_a) * active_j.float()).sum(dim=-1)
                ratio = (new_lp - b_olp).clamp(-4.0, 4.0).exp()
                surr1 = ratio * b_adv
                surr2 = ratio.clamp(0.85, 1.15) * b_adv
                pol_loss = -(torch.minimum(surr1, surr2) * b_w).mean()
                val_loss = F.smooth_l1_loss(v_pred, b_ret)
                ent = (dist.entropy() * active_j.float()).sum(dim=-1).mean()

                # SuperMimic WM 1-step trust-region imagined gradient guidance!
                wm_actor_loss = torch.tensor(0.0, device=device)
                if use_wm_grad:
                    nob = policy.obs_norm(b_o)
                    mean_a = dist.loc
                    trust_a = b_a.detach() + (mean_a - b_a.detach()).clamp(-0.025, 0.025)
                    pred_d, pred_r, pred_x = wm(nob, trust_a)
                    next_nob = (nob + pred_d).clamp(-8.0, 8.0)
                    v_next_imag = policy.critic(next_nob).squeeze(-1).detach()
                    imag_val = pred_r + 0.5 * pred_x[:, 0] + 0.5 * pred_x[:, 1] + gamma * v_next_imag
                    wm_actor_loss = -(imag_val * b_w).mean()

                loss = pol_loss + 0.5 * val_loss - 0.001 * ent + (args.wm_weight * wm_actor_loss if use_wm_grad else 0.0)
                opt_pol.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.7)
                opt_pol.step()

                with torch.no_grad():
                    kl_acc += float((b_olp - new_lp).mean().abs())
                    n_upd += 1
            if n_upd > 0 and (kl_acc / n_upd) > 0.018:
                break

        for p_wm in wm.parameters():
            p_wm.requires_grad_(True)

        print(
            f"  it={it:02d} ({time.perf_counter()-t0_all:5.0f}s) | "
            f"TRAIN: REL_c5={tst['rel_c5']:3d}/128 ({tst['rel_c5_pct']:4.1f}%) STR_c5={tst['str_c5']:3d}/128 ({tst['str_c5_pct']:4.1f}%) "
            f"qstr={tst['qstr']:3d} b_rel={tst['b_rel']:3d} loob={tst['loob']:2d} bnet={tst['bnet']:2d} rnet={tst['rnet']} bg={tst['bg']:2d} "
            f"z={tst['med_apex_z']:.3f}m p={tst['med_pitch_hit']:4.1f}° ret={tst['mean_ret']:+5.1f} | "
            f"wmL={wm_loss_val:.3f} kl={kl_acc/max(n_upd,1):.4f} buf=({buf_app.size}/{buf_rec.size})",
            flush=True,
        )
        history.append({"iter": it, "type": "train", "stats": tst, "wm_loss": round(wm_loss_val, 4)})

    torch.save({
        "schema": "clean-highjump-3head-ppo-wm-v1",
        "iter": args.iters,
        "hj_params": hj_p.to_dict(),
        "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        "wm_state_dict": {k: v.detach().cpu() for k, v in wm.state_dict().items()},
    }, args.output / "clean_highjump_final.pt")
    (args.output / "training_history.json").write_text(json.dumps(history, indent=2))
    print(f"\n[STEP 5 TRAINING COMPLETE] best={best_path} | total_wall={time.perf_counter()-t0_all:.1f}s", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
