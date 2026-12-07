#!/usr/bin/env python3
"""Step 5D: Exact 16 kHz (62.5 us) Resident 4-Way Antithetic 40ms-Chunked GAE-Critic PPO
+ Decoupled SuperMimic World Model Trainer for Clean Chaos-Free 45.4 Nm High-Jump Smash.

Combines ALL proven breakthroughs from V26a (107/128) + Steps 2-5C:
  1. EXACT 16 kHz (dt = 6.25e-5 s) shuttle-racket physics (zero 1kHz/2kHz tunneling gap!).
  2. ZERO chaotic 0.00-2.08 s Go2WalkTransfer: starts directly from calm perturbed standing
     matching loco_ppo_v2_polish's exact handoff distribution (Δx,Δy ∈ ±3.5cm, Δyaw ∈ ±3.5°, Δq ∈ ±0.03rad).
  3. Real 20.71 kg Go2 hardware actuators: hip/thigh = 23.7 Nm / 30.1 rad/s, calf = 45.4 Nm / 15.7 rad/s,
     phase-scheduled push Kp=58/Kd=0.35 -> catch Kp=38/Kd=1.2 -> stepping loco_v2_polish Kp=28/Kd=0.7.
  4. Preserves G07 causal 6-DoF IK + frozen V33d Approach arm as base (96.9% qstr at iter 0!) while
     jointly training our 3-Head Causal Residual (TakeoffHead + ApproachHead + Leg-Only RecoveryHead)
     with 4-way antithetic pairing ([0: det, 1: +e1, 2: -e1, 3: +e2]) and 40 ms chunked exploration!
  5. Decoupled SuperMimic World Model (Buffer_App + Buffer_Rec) providing trust-region 1-step imagined
     gradient guidance on exact 16 kHz transitions.
  6. STRICT ZERO DATA LEAKAGE: excludes ALL reserved/FIXED128/INDEPENDENT512 case IDs via reserved_case_ids().
"""
from __future__ import annotations

import argparse
import gzip
import inspect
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
APP_ROOT = Path("/home/autodrive/supermimic_e1_v2_approach_scale")
# Order matters: REC_ROOT MUST stay ahead of any other quadsmash copy!
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def reserved_case_ids(execution_root: Path) -> set[str]:
    """Collect ALL official eval/train/val case IDs to enforce 100% zero leakage."""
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


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import CHAMPION_CHECKPOINT, DEFAULT_G07_EXECUTION_ROOT

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=16)
    parser.add_argument("--n-groups", type=int, default=32, help="32 serves x 4 antithetic = 128 lanes")
    parser.add_argument("--block-ticks", type=int, default=6, help="60ms temporally correlated smooth blocks")
    parser.add_argument("--sigma-arm-init", type=float, default=0.075)
    parser.add_argument("--sigma-arm-final", type=float, default=0.020)
    parser.add_argument("--sigma-leg-init", type=float, default=0.026)
    parser.add_argument("--sigma-leg-final", type=float, default=0.008)
    parser.add_argument("--lr", type=float, default=4.5e-4)
    parser.add_argument("--wm-weight", type=float, default=0.015)
    parser.add_argument("--c7-warmstart", type=float, default=0.55, help="Warmstart ApproachHead arm bias to -c7*dq_unit")
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--resume", type=Path, default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from freeze_full_racket_protocol_v4 import incoming_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg,
        resolve_task_contract,
        validate_sweep_contract,
        zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor), (
        f"Wrong quadsmash imported: {inspect.getfile(load_ppo_initialized_actor)}"
    )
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
    rng_np = np.random.default_rng(args.seed)

    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(CHAMPION_CHECKPOINT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(trained)[0]["recovery_gate"]

    # Strict Zero-Leakage Case Generator (excludes ALL FIXED128, INDEPENDENT512, TRAIN, and reserved IDs!)
    forb = set(reserved_case_ids(exec_root))

    def sample_fresh_serves(k: int, it_idx: int) -> list[dict]:
        """50% Panel A + 50% Panel B fresh disjoint serves (never overlaps FIXED128/INDEP512!)."""
        ka = k // 2
        kb = k - ka
        pa = [c for c in incoming_cases(ka * 3 + 32, 770000 + 997 * it_idx, "A") if c["case_id"] not in forb][:ka]
        pb = [c for c in incoming_cases(kb * 3 + 32, 880000 + 997 * it_idx, "B") if c["case_id"] not in forb][:kb]
        out = pa + pb
        assert len(out) == k
        forb.update(c["case_id"] for c in out)
        return out

    # Fixed 128 unseen holdout serves (64 PA + 64 PB, completely disjoint from training & FIXED128!)
    holdout128 = sample_fresh_serves(128, 9999)

    n_grp = int(args.n_groups)
    lanes = n_grp * 4  # 128 lanes = 32 unique serves x 4 antithetic explorations!
    hj_p = CleanHighJumpParams()
    J_CLOCK_START = 1.90
    T_EP = 185  # j_clock: 1.90 -> 3.75 s (100ms calm settle -> launch 2.00 -> hit ~2.75 -> land ~3.35 -> rec ~3.75s!)

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5  # EXACT 16 kHz official physics!
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 2.50
    cfg.seed = int(args.seed)
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)

    class Exact16kTrainEnv(SuperMimicEnvV1, FrozenPanelEnv):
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

    serves0 = sample_fresh_serves(n_grp, 0)
    cases0 = [c for c in serves0 for _ in range(4)]
    env = Exact16kTrainEnv(
        cfg, cases=cases0, reset_noise=zero_panel_reset_noise(lanes, args.seed),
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

    v33d_actor, _ = load_ppo_initialized_actor(source_path, device)
    v33d_actor.load_state_dict(trained["actor"], strict=True)
    v33d_actor.configure_approach_gate(0.25)
    v33d_actor.eval()
    for p in v33d_actor.parameters():
        p.requires_grad_(False)

    loco_ckpt = MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt"
    loco_rec = BasicLocomotionPolicy(
        lanes, device,
        cfg=BasicLocomotionConfig(
            kp_x=0.8, kd_x=0.4, vx_max_fwd=0.35, vx_max_bwd=0.35,
            kp_y=0.8, kd_y=0.4, vy_max=0.30, kp_yaw=1.2, kd_yaw=0.25, wz_max=0.50,
            deadband_pos_m=0.10, deadband_yaw_rad=0.10, ramp_delay_s=0.0, ramp_duration_s=0.05,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
            arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
        ),
        locomotion_checkpoint=loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    hj_legs = CleanStandingHighJumpLegs(lanes, device, hj_p)

    # 3-Head Causal Residual Actor-Critic + Decoupled SuperMimic World Model
    policy = Clean3HeadResidualActorCritic(
        obs_dim=OBS_DIM,
        takeoff_scale_rad=0.28,
        approach_leg_scale_rad=0.24,
        approach_arm_scale_rad=0.65,  # full authority to pull long shots to 3.15m & center ly!
        recovery_leg_scale_rad=0.28,
    ).to(device)
    # Warm-start ApproachHead arm output bias to Step 5C-V4 verified C7 centerline downward-smash bias (woob=0, ly=-0.04m!)
    if float(args.c7_warmstart) != 0.0 and args.resume is None:
        with torch.no_grad():
            dq_unit = torch.tensor([-0.13, -0.12, +0.06, -0.01, +0.19, -0.02], device=device)
            init_rad = (-float(args.c7_warmstart) * dq_unit).clamp(-0.50, 0.50)
            policy.approach_head[-1].bias[12:].copy_(torch.atanh((init_rad / 0.65).clamp(-0.92, 0.92)))
            print(f"[WARMSTART] ApproachHead arm bias initialized to C7 ({args.c7_warmstart:.2f}x): {init_rad.tolist()}", flush=True)
    wm = CleanTransitionWorldModel(OBS_DIM, ACT_DIM).to(device)

    if args.resume is not None and args.resume.is_file():
        rck = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(rck["policy_state_dict"], strict=True)
        if "wm_state_dict" in rck:
            wm.load_state_dict(rck["wm_state_dict"], strict=True)
        print(f"[RESUMED] {args.resume}", flush=True)

    opt_pol = torch.optim.Adam(policy.parameters(), lr=float(args.lr), eps=1e-5)
    opt_wm = torch.optim.Adam(wm.parameters(), lr=6.0e-4, eps=1e-5)
    buf_app = RingBuffer(60000, OBS_DIM, ACT_DIM, device)
    buf_rec = RingBuffer(60000, OBS_DIM, ACT_DIM, device)

    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    leg_lo, leg_hi = limits[:12, 0] + 0.02, limits[:12, 1] - 0.02
    arm_lo, arm_hi = limits[12:, 0] + 0.02, limits[12:, 1] - 0.02
    prejump_arm_np = np.array([-0.980, 1.182, -2.370, -1.739, -0.992, -0.706], dtype=np.float32)
    default_arm_np = default_q[12:].cpu().numpy().astype(np.float32)

    def make_grouped_perturbed_noise(seed_i: int, perturb_scale: float = 1.0) -> dict[str, np.ndarray]:
        """All 4 antithetic lanes of serve group g share the EXACT SAME initial perturbation!"""
        rr = np.random.default_rng(seed_i)
        rn = zero_panel_reset_noise(lanes, seed_i)
        # Per-group perturbation tiled x4 so antithetic pairs are strictly apple-to-apple!
        dx_g = rr.uniform(-0.035, 0.035, n_grp).astype(np.float32) * perturb_scale
        dy_g = rr.uniform(-0.035, 0.035, n_grp).astype(np.float32) * perturb_scale
        dyaw_g = np.deg2rad(rr.uniform(-3.5, 3.5, n_grp)).astype(np.float32) * perturb_scale
        dq_g = rr.uniform(-0.015, 0.015, (n_grp, 12)).astype(np.float32) * perturb_scale
        # Keep first 8 groups clean (0 pert) + remaining 24 groups perturbed matching loco_v2 handoff + margin!
        dx_g[:8] = 0.0; dy_g[:8] = 0.0; dyaw_g[:8] = 0.0; dq_g[:8] = 0.0

        rn["root_xy_m"][:, 0] = hj_p.takeoff_x_m + np.repeat(dx_g, 4)
        rn["root_xy_m"][:, 1] = hj_p.takeoff_y_m + np.repeat(dy_g, 4)
        rn["root_yaw_rad"] = np.repeat(dyaw_g, 4)
        rn["joint_position_rad"][:, :12] = np.repeat(dq_g, 4, axis=0)
        rn["joint_position_rad"][:, 12:] = (prejump_arm_np - default_arm_np)[None, :]
        return rn

    def run_antithetic_rollout(serves_in: list[dict], noise128: dict[str, np.ndarray], *, sigma_arm: float, sigma_leg: float, seed_i: int, update_norm: bool, eval_only: bool = False):
        """Run 32 serves x 4 antithetic lanes [0: det, 1: +e1, 2: -e1, 3: +e2] (or 128 unique serves when eval_only)."""
        if eval_only and len(serves_in) == lanes:
            cases128 = list(serves_in)
        else:
            cases128 = [c for c in serves_in for _ in range(4)]
        env.cases = cases128
        env.reset_noise = noise128
        with torch.inference_mode():
            env._sm_residual_controller.reset()
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            env.rally_records.clear()
            env.episode_records.clear()
            hj_legs.reset()
            loco_rec.reset()
            obs, _ = wrapper.reset()

        K_blk = int(args.block_ticks)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed_i)

        # Storage for 40ms block-Markov PPO + dense WM transitions
        blk_obs, blk_gtk, blk_gap, blk_grc, blk_mu, blk_z, blk_sig, blk_actmask, blk_rew = [], [], [], [], [], [], [], [], []
        all_obs = torch.zeros((T_EP, lanes, OBS_DIM), device=device)
        all_act = torch.zeros((T_EP, lanes, ACT_DIM), device=device)
        all_rew = torch.zeros((T_EP, lanes), device=device)
        all_aux = torch.zeros((T_EP, lanes, 2), device=device)
        all_alive = torch.ones((T_EP, lanes), dtype=torch.bool, device=device)
        all_is_app = torch.zeros((T_EP, lanes), dtype=torch.bool, device=device)
        all_is_rec = torch.zeros((T_EP, lanes), dtype=torch.bool, device=device)

        cur_eps = torch.zeros((lanes, 18), device=device)
        sig_vec = torch.tensor([sigma_leg] * 12 + [sigma_arm] * 6, device=device)
        landed_tick = torch.full((lanes,), -1, dtype=torch.long, device=device)
        land_xy = torch.zeros((lanes, 2), device=device)
        prev_arm_q = default_q[12:][None, :].expand(lanes, -1).clone()
        prev_res = torch.zeros((lanes, 18), device=device)

        seen_qstr = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rel = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_frm = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_cross = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_tgt = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_down = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_bnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_land_ball = torch.zeros(lanes, dtype=torch.bool, device=device)
        lane_done_early = torch.zeros(lanes, dtype=torch.bool, device=device)
        max_z = torch.zeros(lanes, device=device)
        peak_p_hit = torch.zeros(lanes, device=device)

        # Accumulator for current 40ms block
        acc_r = torch.zeros(lanes, device=device)
        blk_entry = None

        policy.eval()
        with torch.no_grad():
            for tick in range(T_EP):
                pub = (obs["policy"] if hasattr(obs, "keys") else obs).clone()
                j_clock = torch.full((lanes,), J_CLOCK_START + tick * 0.01, device=device)
                j_obs = pub.clone(); j_obs[:, 775] = j_clock
                if tick < 10:
                    j_obs[:, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)

                rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
                local_rel_t = env.rally.release_time + J_CLOCK_START
                v33d_res = v33d_actor._gated_distribution(j_obs, rg, release_time=local_rel_t).loc.clamp(-1.0, 1.0)
                arm_res = torch.zeros_like(v33d_res); arm_res[:, 12:] = v33d_res[:, 12:]
                g07_act = env._sm_residual_controller.apply_residual({"policy": j_obs}, arm_res, default_q, limits).detach().clone()

                rc = env._sm_residual_controller.reference_controller
                newly = rc.planned & (~hj_legs.jump_triggered)
                if bool(newly.any()):
                    hj_legs.latch_plan(torch.where(newly)[0], rc.event_time, j_clock, rc.target_offset_world)

                q_leg, kp_l, kd_l, ph = hj_legs.compute(j_obs, j_clock, default_q, limits, released=None)
                q_base = decode_norm_to_q(g07_act, limits)
                q_base[:, :12] = q_leg

                ft_cnt = (j_obs[:, 57:61] > 0.5).sum(dim=1)
                jl = (landed_tick < 0) & env.observed_airborne_seen & (ft_cnt >= 2) & (j_clock >= hj_legs.t_crouch0 + 0.52)
                if bool(jl.any()):
                    ji = torch.where(jl)[0]
                    landed_tick[ji] = tick
                    land_xy[ji] = (env.robot.data.root_link_pos_w[ji] - env.scene.env_origins[ji])[:, :2]
                    with torch.inference_mode():
                        loco_rec.reset(ji)
                in_lrec = (landed_tick >= 0) & ((tick - landed_tick) >= 10)
                if bool(in_lrec.any()):
                    rl = env.robot.data.root_link_pos_w - env.scene.env_origins
                    ry = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                    la, _ = loco_rec.act(public_obs=j_obs, root_xy=rl[:, :2], root_yaw=ry, target_xy=land_xy, target_yaw=torch.zeros(lanes, device=device), default_joint_pos=default_q, joint_limits=limits, active_mask=in_lrec)
                    q_base[:, :12] = torch.where(in_lrec[:, None], decode_norm_to_q(la.clone(), limits)[:, :12], q_base[:, :12])
                    kp_l = torch.where(in_lrec, torch.full_like(kp_l, 28.0), kp_l)
                    kd_l = torch.where(in_lrec, torch.full_like(kd_l, 0.70), kd_l)

                released_now = env.rally.had_contact & env.rally.released
                in_air_now = ph["in_tuck"] | (env.observed_airborne & (~ph["in_land"]))
                in_rec_now = ph["in_land"] | (landed_tick >= 0)

                obs90 = extract_causal_obs90(
                    j_obs, j_clock=j_clock, event_time=rc.event_time, t_crouch0=hj_legs.t_crouch0,
                    target_offset_world=rc.target_offset_world, in_crouch=ph["in_crouch"], in_push=ph["in_push"],
                    in_air=in_air_now, had_contact=env.rally.had_contact, released=released_now,
                    in_rec=in_rec_now, release_time_local=local_rel_t,
                )
                if update_norm:
                    policy.obs_norm.update(obs90)

                g_tk, g_ap, g_rc = build_phase_gates(
                    in_crouch=ph["in_crouch"], in_push=ph["in_push"], in_air=in_air_now, in_rec=in_rec_now,
                    released=released_now, t_to_hit=(rc.event_time - j_clock), ball_present=(j_obs[:, 67] > 0.5),
                )
                mu_rad, act_scale = policy.raw_mean_rad(obs90, g_tk, g_ap, g_rc)
                active_j = act_scale > 1e-4

                # 40 ms block boundary: finalize previous block & sample fresh antithetic [0, +e1, -e1, +e2] noise!
                if (tick % K_blk) == 0:
                    if blk_entry is not None:
                        blk_obs.append(blk_entry[0]); blk_gtk.append(blk_entry[1]); blk_gap.append(blk_entry[2])
                        blk_grc.append(blk_entry[3]); blk_mu.append(blk_entry[4]); blk_z.append(blk_entry[5])
                        blk_sig.append(blk_entry[6]); blk_actmask.append(blk_entry[7]); blk_rew.append(acc_r.clone())
                        acc_r.zero_()
                    cur_eps.zero_()
                    if not eval_only:
                        e1 = (torch.randn((n_grp, 18), generator=gen, device=device) * sig_vec[None, :]).clamp(-2.2 * sig_vec[None, :], 2.2 * sig_vec[None, :])
                        e2 = (torch.randn((n_grp, 18), generator=gen, device=device) * sig_vec[None, :]).clamp(-2.2 * sig_vec[None, :], 2.2 * sig_vec[None, :])
                        cur_eps[1::4] = e1
                        cur_eps[2::4] = -e1
                        cur_eps[3::4] = e2
                    z_exec = torch.where(active_j, (mu_rad + cur_eps).clamp(-0.75, 0.75), torch.zeros_like(mu_rad))
                    blk_entry = (
                        obs90.clone(), g_tk.clone(), g_ap.clone(), g_rc.clone(),
                        mu_rad.clone(), z_exec.clone(), sig_vec[None, :].expand(lanes, -1).clone(),
                        (active_j & (~lane_done_early[:, None])).clone(),
                    )
                res_rad = torch.where(active_j, (mu_rad + cur_eps).clamp(-0.75, 0.75), torch.zeros_like(mu_rad))

                # Apply residual directly (NO artificial 10 rad/s arm clamp — native G07/PiPER slew preserves full smash whip!)
                q_cmd = q_base + res_rad
                q_cmd[:, :12] = q_cmd[:, :12].clamp(leg_lo[None], leg_hi[None])
                q_cmd[:, 12:] = q_cmd[:, 12:].clamp(arm_lo[None], arm_hi[None])
                prev_arm_q = q_cmd[:, 12:]

                update_leg_pd_gains(env, act_state, kp_l, kd_l)
                obs, _, dones, _ = wrapper.step(encode_q_to_norm(q_cmd, limits))

                # Exact 16 kHz rewards (heavily rewarding in-bounds center landing, downward STR_c5, & zero-fall!)
                d = env.robot.data
                r = env.rally
                alive_now = ~lane_done_early
                bz = d.root_link_pos_w[:, 2]
                gb = d.projected_gravity_b
                tilt_sq = gb[:, :2].square().sum(dim=1)
                p_abs = torch.rad2deg(torch.atan2(gb[:, 0], -gb[:, 2].clamp(max=-1e-4)).abs())
                max_z = torch.where(alive_now, torch.maximum(max_z, bz), max_z)
                peak_p_hit = torch.where(alive_now & ((j_clock - rc.event_time).abs() < 0.05), torch.maximum(peak_p_hit, p_abs), peak_p_hit)
                br_dist = (d.body_link_pos_w[:, env.racket_body_id] - env.shuttle.data.root_pos_w).norm(dim=1)

                r_step = torch.zeros(lanes, device=device)
                r_step += torch.where(alive_now & r.in_play & (~r.had_contact), 1.5 * torch.exp(-(br_dist / 0.16).square()) * 0.01, torch.zeros(lanes, device=device))
                r_step -= torch.where(alive_now & (ph["in_push"] | in_air_now), 0.04 * (p_abs - 10.0).clamp_min(0.0) * 0.01, torch.zeros(lanes, device=device))
                vxy_sq = d.root_com_lin_vel_w[:, :2].square().sum(dim=1)
                bal_q = torch.exp(-5.0 * tilt_sq - 0.5 * vxy_sq) * (bz > 0.23).float()
                r_step += torch.where(alive_now & in_rec_now, 1.5 * bal_q * 0.01, torch.zeros(lanes, device=device))
                r_step -= 0.01 * (res_rad - prev_res).square().sum(dim=1) * alive_now.float()
                prev_res = res_rad

                qstr_now = r.legal_initial_contact & r.string_hit & r.airborne_string_hit
                ev_qstr = alive_now & qstr_now & (~seen_qstr)
                ev_rel = alive_now & qstr_now & r.released & (~seen_rel)
                ev_frm = alive_now & r.frame_hit & (~qstr_now) & (~seen_frm)
                rel_ok = qstr_now & r.released & (r.outgoing_velocity[:, 0] > 0.0) & (r.outgoing_velocity.norm(dim=1) >= 5.0)
                ev_cross = alive_now & rel_ok & r.crossed_net & (~r.faulted()) & (~seen_cross)
                ev_tgt = alive_now & rel_ok & r.crossed_net & r.landed_target & (~r.faulted()) & (~seen_tgt)
                # Only reward downward velocity when the shot ALSO clears the net and lands in target!
                ev_down = alive_now & rel_ok & r.crossed_net & r.landed_target & (~r.faulted()) & (r.outgoing_velocity[:, 2] <= -1.0) & (~seen_down)
                ev_bg = alive_now & env.body_ground_seen & (~seen_bg)
                ev_rnet = alive_now & r.robot_net_fault & (~seen_rnet)
                ev_bnet = alive_now & qstr_now & r.shuttle_net_contact & (~seen_bnet)

                # Immediate crisp velocity shaping right at shuttle release (0.01s credit assignment to swing blocks!)
                if bool(ev_rel.any()):
                    rvx = r.outgoing_velocity[:, 0].nan_to_num(0.0)
                    rvy = r.outgoing_velocity[:, 1].nan_to_num(0.0)
                    rvz = r.outgoing_velocity[:, 2].nan_to_num(0.0)
                    rel_shape = (
                        -1.5 * (rvy.abs() - 0.65).clamp_min(0.0)
                        - 1.8 * (rvx - 6.6).clamp_min(0.0)
                        - 1.5 * (5.2 - rvx).clamp_min(0.0)
                        + torch.where(rvx >= 5.0, 1.5 * (-rvz).clamp(-0.5, 2.2), torch.zeros_like(rvx))
                    )
                    r_step += torch.where(ev_rel, rel_shape, torch.zeros(lanes, device=device))

                # Super-crisp continuous court-aiming gradient right when ball lands!
                ball_land = alive_now & qstr_now & (~seen_land_ball) & torch.isfinite(r.landing_point[:, 0])
                if bool(ball_land.any()):
                    lx = r.landing_point[:, 0].nan_to_num(0.0)
                    ly = r.landing_point[:, 1].nan_to_num(0.0)
                    vx = r.outgoing_velocity[:, 0].nan_to_num(0.0)
                    vy = r.outgoing_velocity[:, 1].nan_to_num(0.0)
                    vz = r.outgoing_velocity[:, 2].nan_to_num(0.0)
                    # Strong monotonic pull from long (4.8m -> 3.10m) & centerline ly (-0.04 -> 0.0)!
                    dist_center = ((lx - 3.10).clamp(-3.5, 3.5) / 0.75).square() + (ly.clamp(-2.5, 2.5) / 0.55).square()
                    aim_shape = 10.0 * torch.exp(-0.75 * dist_center) - 6.0 * (lx - 3.75).clamp_min(0.0) - 6.0 * (2.20 - lx).clamp_min(0.0) - 5.0 * (ly.abs() - 0.78).clamp_min(0.0)
                    vz_shape = 1.5 * (-vz).clamp(-1.0, 1.8) + 1.0 * ((vx.square() + vy.square() + vz.square()).sqrt() - 5.0).clamp(-3.0, 2.0)
                    r_step += torch.where(ball_land, aim_shape + vz_shape, torch.zeros(lanes, device=device))

                r_step += 8.0 * ev_qstr.float() - 2.5 * ev_frm.float()
                r_step += 5.0 * ev_cross.float() + 18.0 * ev_tgt.float() + 8.0 * ev_down.float()
                r_step -= 14.0 * ev_bg.float() + 14.0 * ev_rnet.float() + 6.0 * ev_bnet.float()

                seen_qstr |= ev_qstr; seen_rel |= ev_rel; seen_frm |= ev_frm; seen_cross |= ev_cross
                seen_tgt |= ev_tgt; seen_down |= ev_down; seen_bg |= ev_bg
                seen_rnet |= ev_rnet; seen_bnet |= ev_bnet; seen_land_ball |= ball_land

                acc_r += r_step
                all_obs[tick] = obs90; all_act[tick] = res_rad; all_rew[tick] = r_step
                all_aux[tick, :, 0] = -gb[:, 2]; all_aux[tick, :, 1] = -br_dist.clamp(0.0, 3.0)
                all_alive[tick] = alive_now
                all_is_app[tick] = alive_now & ((g_tk[:, 0] > 0.5) | (g_ap.amax(dim=-1) > 0.5))
                all_is_rec[tick] = alive_now & (g_rc[:, 0] > 0.5)
                lane_done_early |= dones.bool()

            # Terminal complete5 bonus added to final block
            d = env.robot.data
            final_z = d.root_link_pos_w[:, 2]
            final_tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))
            safe_rec = (~seen_bg) & (~lane_done_early) & (~seen_rnet) & (final_z > 0.23) & (final_tilt < 22.0)
            rel_c5 = seen_tgt & safe_rec & (~seen_bnet) & (~seen_rnet)
            str_c5 = rel_c5 & seen_down
            term_b = 8.0 * safe_rec.float() + 14.0 * rel_c5.float() + 10.0 * str_c5.float()
            acc_r += term_b
            all_rew[T_EP - 1] += term_b
            if blk_entry is not None:
                blk_obs.append(blk_entry[0]); blk_gtk.append(blk_entry[1]); blk_gap.append(blk_entry[2])
                blk_grc.append(blk_entry[3]); blk_mu.append(blk_entry[4]); blk_z.append(blk_entry[5])
                blk_sig.append(blk_entry[6]); blk_actmask.append(blk_entry[7]); blk_rew.append(acc_r.clone())

        # Metrics for deterministic lane 0::4 (32 unseen serves!) AND exploration lanes 1..3
        r = env.rally
        lx = r.landing_point[:, 0]; ly = r.landing_point[:, 1]
        loob = seen_qstr & torch.isfinite(lx) & (lx > 4.0)
        woob = seen_qstr & torch.isfinite(ly) & (ly.abs() > 1.0)
        b_rel = seen_tgt & (~seen_bnet) & (~seen_rnet)
        b_str = b_rel & seen_down

        det_sl = slice(0, lanes, 1) if (eval_only and len(serves_in) == lanes) else slice(0, lanes, 4)
        det_n = lanes if (eval_only and len(serves_in) == lanes) else n_grp
        det_q = seen_qstr[det_sl]
        med_lx_d = float(lx[det_sl][det_q & torch.isfinite(lx[det_sl])].median()) if (det_q & torch.isfinite(lx[det_sl])).any() else float("nan")
        med_ly_d = float(ly[det_sl][det_q & torch.isfinite(ly[det_sl])].median()) if (det_q & torch.isfinite(ly[det_sl])).any() else float("nan")
        med_vz_d = float(r.outgoing_velocity[det_sl, 2][det_q].median()) if det_q.any() else float("nan")

        stats = {
            "det_n": det_n,
            "det_qstr": int(det_q.sum()),
            "det_b_rel": int(b_rel[det_sl].sum()),
            "det_b_str": int(b_str[det_sl].sum()),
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
            "det_med_vz": round(med_vz_d, 2),
            "det_z": round(float(max_z[det_sl].median()), 3),
            "det_p": round(float(peak_p_hit[det_sl].median()), 1),
            "exp_rel_c5": int(rel_c5.sum()) - int(rel_c5[det_sl].sum()),
            "exp_str_c5": int(str_c5.sum()) - int(str_c5[det_sl].sum()),
            "exp_n": lanes - n_grp,
            "mean_ret": round(float(all_rew.sum(dim=0).mean()), 2),
        }

        blocks = {
            "obs": torch.stack(blk_obs), "gtk": torch.stack(blk_gtk), "gap": torch.stack(blk_gap),
            "grc": torch.stack(blk_grc), "mu": torch.stack(blk_mu), "z": torch.stack(blk_z),
            "sig": torch.stack(blk_sig), "mask": torch.stack(blk_actmask), "rew": torch.stack(blk_rew),
        }
        dense = {
            "obs": all_obs, "act": all_act, "rew": all_rew, "aux": all_aux,
            "alive": all_alive, "is_app": all_is_app, "is_rec": all_is_rec,
        }
        return blocks, dense, stats

    best_score = -1e9
    best_path = args.output / "clean_16khz_best.pt"
    history = []
    t0_all = time.perf_counter()

    print(f"\n[STEP 5D EXACT 16 kHz ANTITHETIC 40ms-CHUNKED GAE-CRITIC PPO + WM] iters={args.iters}, lanes={lanes} ({n_grp}x4), T={T_EP}", flush=True)
    for it in range(args.iters):
        frac = it / max(1, args.iters - 1)
        sig_arm = args.sigma_arm_init * (1.0 - frac) + args.sigma_arm_final * frac
        sig_leg = args.sigma_leg_init * (1.0 - frac) + args.sigma_leg_final * frac

        # Alternate fresh training serves; check fixed holdout32 on iter 0, 3, 6, 9, final!
        serves_it = serves0 if it == 0 else sample_fresh_serves(n_grp, it)
        noise_it = make_grouped_perturbed_noise(args.seed + 1009 * (it + 1), perturb_scale=1.0)
        t_ro = time.perf_counter()
        blocks, dense, st = run_antithetic_rollout(
            serves_it, noise_it, sigma_arm=sig_arm, sigma_leg=sig_leg,
            seed_i=args.seed + 7919 * (it + 1), update_norm=(it == 0 and args.resume is None), eval_only=False,
        )
        ro_s = time.perf_counter() - t_ro

        # 1) Update Decoupled SuperMimic World Model buffers & fit WM
        o_t, a_t, o_n = dense["obs"][:-1], dense["act"][:-1], dense["obs"][1:]
        r_t, x_t = dense["rew"][:-1], dense["aux"][:-1]
        al = dense["alive"][:-1] & dense["alive"][1:]
        m_app = al & dense["is_app"][:-1]
        m_rec = al & dense["is_rec"][:-1]
        buf_app.add(o_t[m_app], a_t[m_app], o_n[m_app], r_t[m_app], x_t[m_app])
        buf_rec.add(o_t[m_rec], a_t[m_rec], o_n[m_rec], r_t[m_rec], x_t[m_rec])

        wm.train()
        wm_loss_val = 0.0
        if buf_app.size >= 512 and buf_rec.size >= 512:
            for _ in range(24):
                oa, aa, ona, ra, xa = buf_app.sample(256)
                or_, ar, onr, rr, xr = buf_rec.sample(256)
                ob = torch.cat((oa, or_)); ab = torch.cat((aa, ar))
                onb = torch.cat((ona, onr)); rb = torch.cat((ra, rr)); xb = torch.cat((xa, xr))
                with torch.no_grad():
                    nob = policy.obs_norm(ob)
                    d_tgt = policy.obs_norm(onb) - nob
                pd_, pr_, px_ = wm(nob, ab)
                lw = F.smooth_l1_loss(pd_, d_tgt) + 0.25 * F.smooth_l1_loss(pr_, rb.clamp(-20, 25)) + 0.5 * F.smooth_l1_loss(px_, xb)
                opt_wm.zero_grad(); lw.backward(); torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0); opt_wm.step()
                wm_loss_val = float(lw.item())
        wm.eval()

        # 2) Compute 40ms Block GAE + Pairwise Antithetic Group Baseline!
        B = blocks["obs"].shape[0]
        gamma_b, lam_b = 0.99, 0.95
        with torch.no_grad():
            vals = policy.critic(policy.obs_norm(blocks["obs"].reshape(-1, OBS_DIM))).reshape(B, lanes)
        adv = torch.zeros((B, lanes), device=device)
        last_g = torch.zeros(lanes, device=device)
        for t in reversed(range(B)):
            nv = vals[t + 1] if t + 1 < B else torch.zeros(lanes, device=device)
            delta = blocks["rew"][t] + gamma_b * nv - vals[t]
            last_g = delta + gamma_b * lam_b * last_g
            adv[t] = last_g
        rets = adv + vals

        # Pairwise antithetic group baseline subtraction across each serve's 4 lanes [0, +e1, -e1, +e2]!
        # Gives ultra-low-variance credit assignment per serve & per initial perturbation!
        adv_grp = adv.reshape(B, n_grp, 4)
        adv_centered = (adv_grp - adv_grp.mean(dim=-1, keepdim=True)).reshape(B, lanes)
        # Blend 70% pairwise antithetic advantage + 30% global GAE advantage
        adv_mix = 0.70 * adv_centered + 0.30 * (adv - adv.mean(dim=-1, keepdim=True))

        # Flatten active exploration blocks (lanes 1,2,3 have exploration; lane 0 updates critic + WM!)
        exp_lane_mask = torch.ones(lanes, dtype=torch.bool, device=device)
        exp_lane_mask[0::4] = False
        b_has_act = blocks["mask"].any(dim=-1) & exp_lane_mask[None, :]
        f_obs = blocks["obs"][b_has_act]
        f_gtk = blocks["gtk"][b_has_act]
        f_gap = blocks["gap"][b_has_act]
        f_grc = blocks["grc"][b_has_act]
        f_mu0 = blocks["mu"][b_has_act]
        f_z = blocks["z"][b_has_act]
        f_sig = blocks["sig"][b_has_act]
        f_jmask = blocks["mask"][b_has_act].float()
        f_adv = adv_mix[b_has_act]
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-6)
        f_ret = rets[b_has_act]

        # Old Gaussian log-prob under exact block-entry mean f_mu0 & sigma f_sig (ratio == 1.0 at epoch 0!)
        old_lp = (-0.5 * ((f_z - f_mu0) / f_sig).square() * f_jmask).sum(dim=-1)

        # Upweight takeoff & approach blocks 3.0x over landing tail blocks
        f_w = torch.where((f_gtk[:, 0] > 0.5) | (f_gap.amax(dim=-1) > 0.5), 3.0, 1.0)
        f_w = f_w / f_w.mean()

        policy.train()
        M = f_obs.shape[0]
        mb = 512
        kl_acc = 0.0; n_upd = 0
        use_wm = (it >= 1) and (wm_loss_val < 0.25) and (args.wm_weight > 0.0)
        for p_wm in wm.parameters(): p_wm.requires_grad_(False)

        for epoch in range(8):
            perm = torch.randperm(M, device=device)
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                if idx.numel() < 64:
                    continue
                bo, btk, bap, brc = f_obs[idx], f_gtk[idx], f_gap[idx], f_grc[idx]
                bz, bmu0, bsig, bjm = f_z[idx], f_mu0[idx], f_sig[idx], f_jmask[idx]
                bolp, badv, bret, bw = old_lp[idx], f_adv[idx], f_ret[idx], f_w[idx]

                mu_new, _ = policy.raw_mean_rad(bo, btk, bap, brc)
                new_lp = (-0.5 * ((bz - mu_new) / bsig).square() * bjm).sum(dim=-1)
                ratio = (new_lp - bolp).clamp(-4.0, 4.0).exp()
                surr1 = ratio * badv
                surr2 = ratio.clamp(0.84, 1.16) * badv
                pol_loss = -(torch.minimum(surr1, surr2) * bw).mean()
                # Step trust-region anchor so per-iter action drift stays smooth!
                da_pen = 0.04 * ((mu_new - bmu0).square() * bjm).sum(dim=-1).mean()
                v_pred = policy.critic(policy.obs_norm(bo)).squeeze(-1)
                val_loss = F.smooth_l1_loss(v_pred, bret)

                wm_loss_act = torch.tensor(0.0, device=device)
                if use_wm:
                    nob = policy.obs_norm(bo)
                    trust_a = bmu0 + (mu_new - bmu0).clamp(-0.03, 0.03)
                    pd_, pr_, px_ = wm(nob, trust_a)
                    vn_imag = policy.critic((nob + pd_).clamp(-8.0, 8.0)).squeeze(-1).detach()
                    wm_loss_act = -((pr_ + 0.5 * px_[:, 0] + 0.5 * px_[:, 1] + gamma_b * vn_imag) * bw).mean()

                loss = pol_loss + 0.5 * val_loss + da_pen + (args.wm_weight * wm_loss_act if use_wm else 0.0)
                opt_pol.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt_pol.step()

                with torch.no_grad():
                    kl_exact = 0.5 * (((mu_new - bmu0) / bsig).square() * bjm).sum(dim=-1).mean()
                    kl_acc += float(kl_exact)
                    n_upd += 1
            if n_upd > 0 and (kl_acc / n_upd) > 0.080:
                break
        for p_wm in wm.parameters(): p_wm.requires_grad_(True)

        # Save latest & track best on deterministic fresh unseen serves (plus periodic fixed holdout32 check!)
        print(
            f"  it={it:02d} ({time.perf_counter()-t0_all:5.0f}s | ro={ro_s:.0f}s) | "
            f"DET(32 unseen): REL_c5={st['det_rel_c5']:2d}/32 ({st['det_rel_pct']:5.1f}%) STR_c5={st['det_str_c5']:2d}/32 ({st['det_str_pct']:5.1f}%) | "
            f"qstr={st['det_qstr']:2d} b_rel={st['det_b_rel']:2d} b_str={st['det_b_str']:2d} loob={st['det_loob']:2d} woob={st['det_woob']:2d} bnet={st['det_bnet']:2d} bg={st['det_bg']:2d} rnet={st['det_rnet']} | "
            f"land=({st['det_med_lx']:.2f},{st['det_med_ly']:+.2f}) vz={st['det_med_vz']:+.1f} z={st['det_z']:.3f}m p={st['det_p']:4.1f}° | "
            f"exp_c5={st['exp_rel_c5']:2d}/{st['exp_n']} wmL={wm_loss_val:.3f} kl={kl_acc/max(n_upd,1):.4f}",
            flush=True,
        )
        history.append({"iter": it, "type": "train_it", "stats": st, "wm_loss": round(wm_loss_val, 4)})

        # Fixed unseen HOLDOUT128 (64 PA + 64 PB, 32 clean + 96 perturbed) deterministic check!
        eval_iters = {3, 7, 11, args.iters - 1} if args.iters >= 12 else {2, args.iters - 1}
        if it in eval_iters:
            h_noise = make_grouped_perturbed_noise(args.seed + 55555, perturb_scale=1.0)
            _, _, hst = run_antithetic_rollout(
                holdout128, h_noise, sigma_arm=0.0, sigma_leg=0.0,
                seed_i=args.seed + 55555, update_norm=False, eval_only=True,
            )
            h_sc = hst["det_rel_c5"] + 0.6 * hst["det_str_c5"] - 0.5 * hst["det_bg"] - 2.0 * hst["det_rnet"]
            is_best = h_sc > best_score
            if is_best:
                best_score = h_sc
                torch.save({
                    "schema": "clean-highjump-3head-16khz-ppo-wm-v1",
                    "iter": it,
                    "hj_params": hj_p.to_dict(),
                    "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                    "wm_state_dict": {k: v.detach().cpu() for k, v in wm.state_dict().items()},
                    "holdout128_stats": hst,
                }, best_path)
            print(
                f"  >>> [HOLDOUT128 it={it:02d}] REL_c5={hst['det_rel_c5']:3d}/128 ({hst['det_rel_pct']:5.1f}%) "
                f"STR_c5={hst['det_str_c5']:3d}/128 ({hst['det_str_pct']:5.1f}%) | qstr={hst['det_qstr']:3d} "
                f"b_rel={hst['det_b_rel']:3d} b_str={hst['det_b_str']:3d} loob={hst['det_loob']:2d} woob={hst['det_woob']:2d} "
                f"bnet={hst['det_bnet']:2d} bg={hst['det_bg']:2d} rnet={hst['det_rnet']} "
                f"land=({hst['det_med_lx']:.2f},{hst['det_med_ly']:+.2f}) vz={hst['det_med_vz']:+.1f} {'*NEW BEST*' if is_best else ''}",
                flush=True,
            )
            history.append({"iter": it, "type": "holdout128", "stats": hst})

        # Always save latest rolling checkpoint too
        torch.save({
            "schema": "clean-highjump-3head-16khz-ppo-wm-v1",
            "iter": it,
            "hj_params": hj_p.to_dict(),
            "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
            "wm_state_dict": {k: v.detach().cpu() for k, v in wm.state_dict().items()},
        }, args.output / "clean_16khz_latest.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2))

    print(f"\n[STEP 5D DONE in {time.perf_counter()-t0_all:.1f}s] best={best_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
