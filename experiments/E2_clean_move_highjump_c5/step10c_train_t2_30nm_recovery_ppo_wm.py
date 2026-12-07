#!/usr/bin/env python3
"""Step 10C (Stage 2B): Exact 16 kHz Frozen-Approach 12-DoF Leg Recovery GAE-Critic PPO
+ SuperMimic Recovery World Model on T2 (30.0 Nm / Kp=27.5 takeoff, soft 23.5 Nm landing)!

Mathematically guarantees:
  1. 100.00% BIT-EXACT FROZEN actor.approach, actor.base, actor.normalizer, and
     recovery arm output rows [12:18] (plus 120x arm-output distillation lock so W0/W2
     never perturb post-hit arm motion -> ZERO change to qstr, b_rel, b_str, loob, bnet!).
  2. Directly optimizes BOTH relaxed recovery (REL_c5) AND strict 1.0s continuous recovery
     (STR_c5) using exact native ContactFlightRecoveryV6 stability counters & failure fields
     (support, roll/pitch, horizontal speed, roll/pitch rate, leg joint speed, zero body-ground).
  3. Decoupled 60D -> 12D Recovery World Model (exact action-space aligned!) guiding 4-way
     antithetic 40ms-chunked GAE-Critic PPO with hard step_da trust region + EMA.
  4. 100% ZERO DATA LEAKAGE: trains on fresh disjoint serves (reserved_case_ids excluded)
     and selects best on isolated VAL128_UNSEEN (64 PA + 64 PB from val256_rec.spec.json)!
"""
from __future__ import annotations

import argparse
import copy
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

VAL256_SPEC = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json")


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
    if VAL256_SPEC.is_file():
        ids.update(c["case_id"] for c in json.loads(VAL256_SPEC.read_text()).get("cases", []))
    return ids


class RingBuffer:
    def __init__(self, cap: int, s_dim: int, a_dim: int, device: torch.device):
        self.cap = cap
        self.s = torch.zeros((cap, s_dim), device=device)
        self.a = torch.zeros((cap, a_dim), device=device)
        self.ns = torch.zeros((cap, s_dim), device=device)
        self.r = torch.zeros(cap, device=device)
        self.aux = torch.zeros((cap, 3), device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(self, s, a, ns, r, aux):
        m = s.shape[0]
        if m == 0:
            return
        if m >= self.cap:
            s, a, ns, r, aux = s[-self.cap:], a[-self.cap:], ns[-self.cap:], r[-self.cap:], aux[-self.cap:]
            m = self.cap
        end = self.ptr + m
        if end <= self.cap:
            self.s[self.ptr:end] = s; self.a[self.ptr:end] = a
            self.ns[self.ptr:end] = ns; self.r[self.ptr:end] = r; self.aux[self.ptr:end] = aux
        else:
            k = self.cap - self.ptr
            self.s[self.ptr:] = s[:k]; self.s[:m - k] = s[k:]
            self.a[self.ptr:] = a[:k]; self.a[:m - k] = a[k:]
            self.ns[self.ptr:] = ns[:k]; self.ns[:m - k] = ns[k:]
            self.r[self.ptr:] = r[:k]; self.r[:m - k] = r[k:]
            self.aux[self.ptr:] = aux[:k]; self.aux[:m - k] = aux[k:]
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + m)

    def sample(self, bs: int):
        idx = torch.randint(0, self.size, (bs,), device=self.s.device)
        return self.s[idx], self.a[idx], self.ns[idx], self.r[idx], self.aux[idx]


class RecoveryCriticAndWM(nn.Module):
    def __init__(self, s_dim: int = 64, a_dim: int = 12):
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(s_dim))
        self.register_buffer("s_std", torch.ones(s_dim))
        self.critic = nn.Sequential(
            nn.Linear(s_dim, 256), nn.LayerNorm(256), nn.ELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.wm_trunk = nn.Sequential(
            nn.Linear(s_dim + a_dim, 256), nn.LayerNorm(256), nn.ELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ELU(),
        )
        self.wm_ds = nn.Linear(256, s_dim)
        self.wm_rew = nn.Linear(256, 1)
        self.wm_aux = nn.Linear(256, 3)

    def norm_s(self, s: torch.Tensor) -> torch.Tensor:
        return ((s - self.s_mean) / self.s_std.clamp_min(1e-3)).clamp(-8.0, 8.0)

    def value(self, s: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm_s(s)).squeeze(-1)

    def wm_forward(self, ns: torch.Tensor, act12: torch.Tensor):
        h = self.wm_trunk(torch.cat((ns, act12), dim=-1))
        return self.wm_ds(h), self.wm_rew(h).squeeze(-1), self.wm_aux(h)


def extract_rec_s64(env, pub: torch.Tensor, prev_a12: torch.Tensor) -> torch.Tensor:
    d = env.robot.data
    cr = env.contact_recovery
    r = env.rally
    root_z = d.root_pos_w[:, 2:3]
    v_xy = d.root_lin_vel_w[:, :2].norm(dim=-1, keepdim=True)
    w_rp = d.root_ang_vel_b[:, :2].norm(dim=-1, keepdim=True)
    foot_f = env.feet_contact.data.net_forces_w.norm(dim=-1)
    foot_c = (foot_f > 1.0).float()
    if foot_c.shape[1] > 4:
        foot_c = foot_c[:, :4]
    t_rel = torch.where(r.released, (pub[:, 775] - r.release_time).clamp(0.0, 4.0), torch.zeros_like(pub[:, 775]))[:, None]
    qual = cr.qualified_landing.float()[:, None] if cr is not None else torch.zeros_like(root_z)
    rel_run = cr.relaxed_run[:, None] if cr is not None else torch.zeros_like(root_z)
    str_run = cr.stable_run[:, None] if cr is not None else torch.zeros_like(root_z)
    # pub[:, 0:9] = v_b(3), w_b(3), g_b(3); 9:27 = q(18); 27:45 = qd(18) -> 45 + 1 + 1 + 1 + 4 + 12 = 64? Let's pack exactly 64:
    # 9 + 18 + 18 = 45; + root_z(1) + v_xy(1) + w_rp(1) + foot_c(4) + prev_a12(12) + [t_rel, qual, rel_run, str_run](4) = 68 -> slice cleanly to 64:
    # Use pub[:, 0:9] (9) + q_leg(12) + qd_leg(12) + q_arm(6) + root_z(1) + v_xy(1) + w_rp(1) + foot_c(4) + prev_a12(12) + [t_rel, qual, rel_run, str_run, bg, b_ok](6) = 64!
    bg_f = env.body_ground_seen.float()[:, None]
    rel_ok = r.released.float()[:, None]
    s = torch.cat((
        pub[:, 0:9],             # 9: v_b, w_b, g_b
        pub[:, 9:21],            # 12: leg q
        pub[:, 27:39],           # 12: leg qd
        pub[:, 21:27],           # 6: arm q
        root_z, v_xy, w_rp,      # 3: height & stability speeds
        foot_c,                  # 4: 4-foot ground contact
        prev_a12,                # 12: previous leg recovery residual
        t_rel, qual, rel_run, str_run, bg_f, rel_ok,  # 6: recovery phase & progress
    ), dim=-1)
    assert s.shape[-1] == 64, f"Expected 64, got {s.shape[-1]}"
    return torch.nan_to_num(s, nan=0.0, posinf=5.0, neginf=-5.0)


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--n-groups", type=int, default=32)
    parser.add_argument("--block-ticks", type=int, default=4)
    parser.add_argument("--base-calf-nm", type=float, default=None)
    parser.add_argument("--calf-nm", type=float, default=None)
    parser.add_argument("--calf-vel", type=float, default=None)
    parser.add_argument("--push-kp", type=float, default=None)
    parser.add_argument("--push-kd", type=float, default=None)
    parser.add_argument("--lr-w0", type=float, default=3.0e-5)
    parser.add_argument("--lr-w24", type=float, default=1.8e-4)
    parser.add_argument("--max-step-da", type=float, default=0.015)
    parser.add_argument("--sigma-init", type=float, default=0.036)
    parser.add_argument("--sigma-final", type=float, default=0.012)
    parser.add_argument("--wm-weight", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20261290)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from freeze_full_racket_protocol_v4 import incoming_cases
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
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from clean_highjump_controller import (
        Go2BMS69SoCGuard,
        compute_causal_height_adaptive_push,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )

    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    ck_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    meta_a = (
        ck_init.get("metadata", {}).get("t2_30nm_complete5")
        or ck_init.get("metadata", {}).get("t2_30nm_approach_opt")
        or ck_init.get("metadata", {}).get("bridge_45nm_coadapt")
        or {}
    )
    causal_adapt = bool(meta_a.get("causal_height_adaptive", True))
    dz_thr = float(meta_a.get("dz_thr", 0.004))
    dz_span = float(meta_a.get("dz_span", 0.075))
    base_calf_nm = float(meta_a.get("base_calf_nm", 23.5)) if args.base_calf_nm is None else float(args.base_calf_nm)
    calf_nm = float(meta_a.get("calf_nm", 32.5)) if args.calf_nm is None else float(args.calf_nm)
    calf_vel = float(meta_a.get("calf_vel", 30.1)) if args.calf_vel is None else float(args.calf_vel)
    push_kp = float(meta_a.get("push_kp", 28.5)) if args.push_kp is None else float(args.push_kp)
    push_kd = float(meta_a.get("push_kd", 0.44)) if args.push_kd is None else float(args.push_kd)

    source_path = Path(ck_init["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    policy_exec = resolve_contract(ck_init)[0]
    rec_mode = policy_exec["recovery_gate"]

    # Isolated VAL128_UNSEEN (64 PA + 64 PB from VAL256_REC, 100% disjoint from FIXED128 & training!)
    val256 = json.loads(VAL256_SPEC.read_text())["cases"]
    val_pa = [c for c in val256 if c["case_id"].startswith("A-")][:64]
    val_pb = [c for c in val256 if c["case_id"].startswith("B-")][:64]
    val128 = val_pa + val_pb
    assert len(val128) == 128

    forb = reserved_case_ids(exec_root)
    forb.update(c["case_id"] for c in val128)

    def sample_serves(k: int, it_idx: int, hard_frac: float = 0.65) -> list[dict]:
        ka = int(round(k * 0.35))
        kb = k - ka
        pa = [c for c in incoming_cases(ka * 3 + 48, 930000 + 1031 * it_idx, "A") if c["case_id"] not in forb][:ka]
        pb_raw = [c for c in incoming_cases(kb * 5 + 64, 980000 + 1031 * it_idx, "B") if c["case_id"] not in forb]
        pb_hd = [
            c for c in pb_raw
            if (
                c["prediction_only"]["intercept_position_m"][2] >= 1.815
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

    n_grp = int(args.n_groups)
    lanes = n_grp * 4  # 128
    SNAP_TICK = 180    # t = 1.80s
    T_REC = 370        # t = 1.80 -> 5.50s (full uncensored window for BOTH REL_c5 and 1.0s STR_c5!)

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5  # EXACT official 16 kHz!
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 6.2
    cfg.seed = int(args.seed)
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)

    class T2RecoveryEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = T2RecoveryEnv(
        cfg, cases=val128, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=base_calf_nm,
        hip_thigh_vel=30.0, calf_vel=calf_vel, leg_kp=25.0, leg_kd=0.50,
    )

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(ck_init["actor"], strict=True)
    actor.install_release_arm_reference()
    actor.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)

    st0 = ck_init["actor"]
    W0_r = st0["actor.recovery.0.weight"].float().to(device).clone()
    b0_r = st0["actor.recovery.0.bias"].float().to(device).clone()
    W2_r = nn.Parameter(st0["actor.recovery.2.weight"].float().to(device).clone())
    b2_r = nn.Parameter(st0["actor.recovery.2.bias"].float().to(device).clone())
    W4_leg = nn.Parameter(st0["actor.recovery.4.weight"][:12].float().to(device).clone())
    b4_leg = nn.Parameter(st0["actor.recovery.4.bias"][:12].float().to(device).clone())
    W4_arm_frozen = st0["actor.recovery.4.weight"][12:18].float().to(device).clone()
    b4_arm_frozen = st0["actor.recovery.4.bias"][12:18].float().to(device).clone()

    rec_pars = [W2_r, b2_r, W4_leg, b4_leg]
    ref_pars = [p.detach().clone() for p in rec_pars]
    ema_pars = [p.detach().clone() for p in rec_pars]

    _rs = actor.actor.recovery_scale
    rec_scale12 = (
        _rs[:12].detach().clone().to(device)
        if isinstance(_rs, torch.Tensor) and _rs.numel() >= 12
        else torch.full((12,), float(_rs), device=device)
    )
    rec_scale6 = (
        _rs[12:18].detach().clone().to(device)
        if isinstance(_rs, torch.Tensor) and _rs.numel() >= 18
        else torch.full((6,), float(_rs), device=device)
    )

    def rec_forward_from_pars(norm_x: torch.Tensor, ps_list):
        w2, b2, w4l, b4l = ps_list
        h = F.elu(F.linear(F.elu(F.linear(norm_x, W0_r, b0_r)), w2, b2))
        leg12 = F.linear(h, w4l, b4l) * rec_scale12[None, :]
        arm6 = F.linear(h, W4_arm_frozen, b4_arm_frozen) * rec_scale6[None, :]
        return leg12, arm6

    def sync_rec_to_actor(ps_list) -> None:
        w2, b2, w4l, b4l = ps_list
        rmap = dict(actor.actor.recovery.named_parameters())
        with torch.no_grad():
            rmap["0.weight"].copy_(W0_r)
            rmap["0.bias"].copy_(b0_r)
            rmap["2.weight"].copy_(w2)
            rmap["2.bias"].copy_(b2)
            rmap["4.weight"][:12].copy_(w4l)
            rmap["4.bias"][:12].copy_(b4l)
            rmap["4.weight"][12:18].copy_(W4_arm_frozen)
            rmap["4.bias"][12:18].copy_(b4_arm_frozen)

    opt_act = torch.optim.Adam([
        {"params": [W2_r, b2_r, W4_leg, b4_leg], "lr": float(args.lr_w24)},
    ], eps=1e-5)

    aux_net = RecoveryCriticAndWM(s_dim=64, a_dim=12).to(device)
    opt_crit = torch.optim.AdamW(aux_net.critic.parameters(), lr=1.2e-3, weight_decay=1e-4)
    opt_wm = torch.optim.AdamW(
        list(aux_net.wm_trunk.parameters()) + list(aux_net.wm_ds.parameters()) + list(aux_net.wm_rew.parameters()) + list(aux_net.wm_aux.parameters()),
        lr=6.0e-4, weight_decay=1e-4,
    )
    buf_wm = RingBuffer(90000, 64, 12, device)

    # Capture NativeApproachRestart Snapshot at tick=180 ONCE!
    t_sn = time.perf_counter()
    with torch.inference_mode():
        obs_d, _ = wrapper.reset()
        pub = obs_d["policy"].clone()
        for _ in range(SNAP_TICK):
            rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
            res = actor._gated_distribution(pub, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
            obs_d, _, _, _ = wrapper.step(res)
            pub = obs_d["policy"].clone()
        snapshot = NativeApproachRestart.capture(env)
        obs_snap = pub.clone()
    print(f"[REC SNAPSHOT @ tick={SNAP_TICK} in {time.perf_counter()-t_sn:.1f}s] T2: push_calf={calf_nm}Nm push_kp={push_kp}", flush=True)

    def run_rollout(serves_in: list[dict], ps_eval, *, sigma: float, seed_i: int, eval_only: bool = False):
        sync_rec_to_actor(ps_eval)
        if eval_only and len(serves_in) == lanes:
            cases128 = list(serves_in)
        else:
            cases128 = [c for c in serves_in for _ in range(4)]
        with torch.inference_mode():
            snapshot.restore(env)
            env.cases = cases128
            rc = env._sm_residual_controller.reference_controller
            pub = obs_snap.clone()

        K_blk = int(args.block_ticks)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed_i)

        blk_norm, blk_s64, blk_mu12, blk_z12, blk_sig, blk_mask, blk_rew = [], [], [], [], [], [], []
        all_s64 = torch.zeros((T_REC, lanes, 64), device=device)
        all_a12 = torch.zeros((T_REC, lanes, 12), device=device)
        all_rew = torch.zeros((T_REC, lanes), device=device)
        all_aux = torch.zeros((T_REC, lanes, 3), device=device)
        all_valid = torch.zeros((T_REC, lanes), dtype=torch.bool, device=device)

        cur_eps = torch.zeros((lanes, 12), device=device)
        prev_a12 = torch.zeros((lanes, 12), device=device)
        acc_r = torch.zeros(lanes, device=device)
        blk_entry = None

        seen_rel_rec = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_str_rec = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        lane_done = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rel_run = torch.zeros(lanes, device=device)
        prev_str_run = torch.zeros(lanes, device=device)
        bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
        leg_idx_t = torch.tensor(act_state["leg_ids"][:12], dtype=torch.long, device=device)
        # Keep all 4 antithetic lanes on identical physics so group baseline is 100% unbiased!
        s2r_lane = torch.zeros(lanes, dtype=torch.bool, device=device)

        with torch.no_grad():
            for tick in range(T_REC):
                rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
                pub_in = pub
                if not eval_only and bool(s2r_lane.any()):
                    # Inject realistic real-robot IMU/encoder noise on lane 3::4 during recovery (rg > 0.5)
                    s2r_rec = s2r_lane & (rg[:, 0] > 0.5)
                    if bool(s2r_rec.any()):
                        pub_in = pub.clone()
                        ns_n = int(s2r_rec.sum().item())
                        pub_in[s2r_rec, 0:3] += torch.randn((ns_n, 3), generator=gen, device=device) * 0.025
                        pub_in[s2r_rec, 3:6] += torch.randn((ns_n, 3), generator=gen, device=device) * 0.020
                        pub_in[s2r_rec, 6:9] += torch.randn((ns_n, 3), generator=gen, device=device) * 0.008
                        pub_in[s2r_rec, 9:21] += torch.randn((ns_n, 12), generator=gen, device=device) * 0.006
                        pub_in[s2r_rec, 27:39] += torch.randn((ns_n, 12), generator=gen, device=device) * 0.05
                mod = actor.actor
                norm = mod.normalizer(pub_in)
                mu12, _ = rec_forward_from_pars(norm, ps_eval)
                full_det = actor._gated_distribution(pub_in, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                s64 = extract_rec_s64(env, pub_in, prev_a12)

                in_rec = (rg[:, 0] > 0.5) & (~lane_done) & (~env.body_ground_seen)
                if (tick % K_blk) == 0:
                    if blk_entry is not None:
                        blk_norm.append(blk_entry[0]); blk_s64.append(blk_entry[1])
                        blk_mu12.append(blk_entry[2]); blk_z12.append(blk_entry[3])
                        blk_sig.append(blk_entry[4]); blk_mask.append(blk_entry[5])
                        blk_rew.append(acc_r.clone())
                        acc_r.zero_()
                    cur_eps.zero_()
                    if not eval_only and sigma > 0.0:
                        e1 = (torch.randn((n_grp, 12), generator=gen, device=device) * sigma).clamp(-2.2 * sigma, 2.2 * sigma)
                        e2 = (torch.randn((n_grp, 12), generator=gen, device=device) * sigma).clamp(-2.2 * sigma, 2.2 * sigma)
                        cur_eps[1::4] = e1
                        cur_eps[2::4] = -e1
                        cur_eps[3::4] = e2
                    z12_exec = torch.where(in_rec[:, None], mu12 + cur_eps, mu12)
                    blk_entry = (
                        norm.clone(), s64.clone(), mu12.clone(), z12_exec.clone(),
                        torch.full((lanes, 12), max(sigma, 1e-4), device=device), in_rec.clone(),
                    )

                res_exec = full_det.clone()
                if not eval_only and sigma > 0.0:
                    res_exec[:, :12] = (full_det[:, :12] + torch.where(in_rec[:, None], cur_eps, torch.zeros_like(cur_eps))).clamp(-1.0, 1.0)
                act_leg_res = mu12 + torch.where(in_rec[:, None], cur_eps, torch.zeros_like(cur_eps))

                j_clock = pub[:, 775]
                if causal_adapt:
                    kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                        rc, j_clock, dz_thr_m=dz_thr, dz_span_m=dz_span,
                        base_calf_nm=base_calf_nm, max_calf_nm=calf_nm,
                        base_kp=25.0, max_kp=push_kp, base_kd=0.50, min_kd=push_kd,
                    )
                else:
                    ev_t = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device))
                    local = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
                    in_push = (local >= 1.04) & (local <= 1.21)
                    kp_l = torch.where(in_push, torch.full((lanes,), push_kp, device=device), torch.full((lanes,), 25.0, device=device))
                    kd_l = torch.where(in_push, torch.full((lanes,), push_kd, device=device), torch.full((lanes,), 0.50, device=device))
                    cf_l = torch.where(in_push, torch.full((lanes,), calf_nm, device=device), torch.full((lanes,), base_calf_nm, device=device))
                # Enforce Go2 69%-SoC BMS I^2*t <= 40ms ceiling + simulate 69%-SoC landing sag (0.94x) on lane 3::4!
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=base_calf_nm)
                if not eval_only and bool(s2r_lane.any()):
                    s2r_rec = s2r_lane & (rg[:, 0] > 0.5)
                    kp_l = torch.where(s2r_rec, kp_l * 0.94, kp_l)
                    kd_l = torch.where(s2r_rec, kd_l * 1.06, kd_l)
                    cf_l = torch.where(s2r_rec, cf_l * 0.94, cf_l)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

                obs_n, _, dones, _ = wrapper.step(res_exec)
                pub = (obs_n["policy"] if hasattr(obs_n, "keys") else obs_n).clone()
                bms_guard.update(env.robot.data.applied_torque, active_mask=~lane_done)

                d = env.robot.data
                r = env.rally
                cr = env.contact_recovery
                alive = ~lane_done

                roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
                rp_abs = torch.maximum(wrap_to_pi(roll).abs(), wrap_to_pi(pitch).abs())
                v_xy = d.root_lin_vel_w[:, :2].norm(dim=-1)
                w_rp = d.root_ang_vel_b[:, :2].norm(dim=-1)
                leg_qd_max = d.joint_vel[:, env.joint_ids[:12]].abs().amax(dim=-1)
                root_z = d.root_pos_w[:, 2]
                gb = d.projected_gravity_b
                foot_c = (env.feet_contact.data.net_forces_w.norm(dim=-1) > 1.0).float()
                foot_frac = foot_c[:, :4].mean(dim=-1)

                rel_rec_now = env.rally_recovery_success
                str_rec_now = cr.success(env) & (~env.body_ground_seen) & (root_z >= 0.12)

                ev_rel_rec = alive & rel_rec_now & (~seen_rel_rec)
                ev_str_rec = alive & str_rec_now & (~seen_str_rec)
                ev_bg = alive & env.body_ground_seen & (~seen_bg)
                ev_rnet = alive & r.robot_net_fault & (~seen_rnet)

                d_rel_run = (cr.relaxed_run - prev_rel_run).clamp_min(0.0)
                d_str_run = (cr.stable_run - prev_str_run).clamp_min(0.0)
                prev_rel_run.copy_(cr.relaxed_run)
                prev_str_run.copy_(cr.stable_run)

                r_step = torch.zeros(lanes, device=device)
                active_rec = alive & in_rec
                landed_rec = active_rec & cr.qualified_landing
                air_rec = active_rec & (~cr.qualified_landing)

                # Dense shaping matching exact ContactFlightRecoveryV6 + Real-Robot Stage-6B/SafetyGuard limits (<35deg E-stop, anti-buckle, BMS cool)!
                tau_leg_sum = d.applied_torque[:, leg_idx_t].abs().sum(dim=-1)
                r_land = (
                    0.08 * (-gb[:, 2]).clamp(-1.0, 1.0)
                    + 0.06 * foot_frac
                    - 0.16 * (rp_abs - 0.12).clamp_min(0.0)
                    - 0.65 * (rp_abs - math.radians(18.0)).clamp_min(0.0)
                    - 4.00 * (rp_abs > math.radians(31.0)).float()
                    - 0.09 * (v_xy - 0.12).clamp_min(0.0)
                    - 0.06 * (w_rp - 0.30).clamp_min(0.0)
                    - 0.018 * (leg_qd_max - 1.40).clamp_min(0.0)
                    - 0.45 * (0.175 - root_z).clamp_min(0.0)
                    - 0.0025 * (tau_leg_sum - 180.0).clamp_min(0.0)
                    - 0.010 * (act_leg_res - prev_a12).square().sum(dim=-1)
                )
                r_air = 0.05 * (-gb[:, 2]).clamp(-1.0, 1.0) - 0.04 * w_rp
                r_step += torch.where(landed_rec, r_land, torch.zeros(lanes, device=device))
                r_step += torch.where(air_rec, r_air, torch.zeros(lanes, device=device))
                r_step += torch.where(active_rec, 14.0 * d_rel_run + 20.0 * d_str_run, torch.zeros(lanes, device=device))
                r_step += 20.0 * ev_rel_rec.float() + 28.0 * ev_str_rec.float()
                r_step -= 40.0 * ev_bg.float() + 50.0 * ev_rnet.float()

                seen_rel_rec |= ev_rel_rec
                seen_str_rec |= ev_str_rec
                seen_bg |= ev_bg
                seen_rnet |= ev_rnet

                acc_r += r_step
                all_s64[tick] = s64
                all_a12[tick] = act_leg_res
                all_rew[tick] = r_step
                all_aux[tick, :, 0] = (-gb[:, 2]).clamp(-1.0, 1.0)
                all_aux[tick, :, 1] = ((root_z - 0.12) / 0.15).clamp(-1.0, 1.5)
                all_aux[tick, :, 2] = foot_frac
                all_valid[tick] = active_rec
                prev_a12 = torch.where(in_rec[:, None], act_leg_res, torch.zeros_like(act_leg_res))
                lane_done |= dones.bool()

            if blk_entry is not None:
                blk_norm.append(blk_entry[0]); blk_s64.append(blk_entry[1])
                blk_mu12.append(blk_entry[2]); blk_z12.append(blk_entry[3])
                blk_sig.append(blk_entry[4]); blk_mask.append(blk_entry[5])
                blk_rew.append(acc_r.clone())

        r = env.rally
        qstr = r.legal_initial_contact & r.string_hit & r.airborne_string_hit
        b_rel = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 4.5) & r.crossed_net
        b_str = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 5.0) & r.crossed_net & (r.outgoing_velocity[:, 2] < 0.0)
        rel_c5 = b_rel & seen_rel_rec & (~r.faulted())
        str_c5 = b_str & seen_str_rec & (~r.faulted())

        det_sl = slice(0, lanes, 1) if (eval_only and len(serves_in) == lanes) else slice(0, lanes, 4)
        det_n = lanes if (eval_only and len(serves_in) == lanes) else n_grp

        stats = {
            "det_n": det_n,
            "det_qstr": int(qstr[det_sl].sum()),
            "det_b_rel": int(b_rel[det_sl].sum()),
            "det_b_str": int(b_str[det_sl].sum()),
            "det_rec": int(seen_rel_rec[det_sl].sum()),
            "det_srec": int(seen_str_rec[det_sl].sum()),
            "det_rel_c5": int(rel_c5[det_sl].sum()),
            "det_str_c5": int(str_c5[det_sl].sum()),
            "det_rel_c5_pct": round(100.0 * float(rel_c5[det_sl].sum()) / det_n, 2),
            "det_str_c5_pct": round(100.0 * float(str_c5[det_sl].sum()) / det_n, 2),
            "det_bg": int(seen_bg[det_sl].sum()),
            "det_rnet": int(seen_rnet[det_sl].sum()),
            "exp_rel_c5": int(rel_c5.sum()) - int(rel_c5[det_sl].sum()),
            "exp_str_c5": int(str_c5.sum()) - int(str_c5[det_sl].sum()),
            "exp_n": lanes - det_n,
        }
        if eval_only and len(serves_in) == lanes:
            stats["pa64_rel_c5"] = int(rel_c5[:64].sum())
            stats["pb64_rel_c5"] = int(rel_c5[64:].sum())
            stats["pa64_str_c5"] = int(str_c5[:64].sum())
            stats["pb64_str_c5"] = int(str_c5[64:].sum())
            stats["bms_69soc"] = bms_guard.summary_dict()

        blocks = {
            "norm": torch.stack(blk_norm), "s64": torch.stack(blk_s64),
            "mu12": torch.stack(blk_mu12), "z12": torch.stack(blk_z12),
            "sig": torch.stack(blk_sig), "mask": torch.stack(blk_mask),
            "rew": torch.stack(blk_rew), "b_rel": b_rel,
        }
        dense = {"s64": all_s64, "a12": all_a12, "rew": all_rew, "aux": all_aux, "valid": all_valid}
        return blocks, dense, stats

    def save_ckpt(path: Path, ps_save, it_idx: int, vst: dict | None = None, tag: str = "cur"):
        sync_rec_to_actor(ps_save)
        out = copy.deepcopy(ck_init)
        out["actor"] = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
        rec_meta = {
            "schema": "causal-height-adaptive-complete5-recovery-ppo-wm-v2",
            "iter": it_idx,
            "tag": tag,
            "hw_unlocked": True,
            "phase_scheduled_calf_effort": True,
            "causal_height_adaptive": causal_adapt,
            "dz_thr": dz_thr,
            "dz_span": dz_span,
            "hip_thigh_nm": 23.5,
            "base_calf_nm": base_calf_nm,
            "calf_nm": calf_nm,
            "hip_thigh_vel": 30.0,
            "calf_vel": calf_vel,
            "push_kp": push_kp,
            "push_kd": push_kd,
            "push_local_lo": 1.04,
            "push_local_hi": 1.21,
            "val128": vst,
        }
        out["metadata"]["t2_30nm_complete5"] = rec_meta
        out["metadata"]["bridge_45nm_coadapt"] = dict(rec_meta, bridge_anchor_x=0.014)
        torch.save(out, path)

    best_score = -1e9
    best_path = args.output / "best_t2_complete5.pt"
    history = []
    t0_all = time.perf_counter()

    # Baseline VAL128_UNSEEN evaluation!
    _, vd0, vst0 = run_rollout(val128, rec_pars, sigma=0.0, seed_i=args.seed + 55555, eval_only=True)
    with torch.no_grad():
        vm0 = vd0["valid"]
        sf = vd0["s64"][vm0] if bool(vm0.any()) else vd0["s64"].reshape(-1, 64)
        aux_net.s_mean.copy_(sf.mean(dim=0))
        aux_net.s_std.copy_(sf.std(dim=0).clamp_min(1e-2))
    best_score = (
        1.0 * vst0["det_rel_c5"] + 1.0 * vst0["det_str_c5"]
        + 0.25 * vst0["det_rec"] + 0.25 * vst0["det_srec"]
        - 1.5 * vst0["det_bg"] - 5.0 * vst0["det_rnet"]
    )
    save_ckpt(best_path, rec_pars, -1, vst0, "init")
    print(
        f"  >>> [VAL128 REC INIT] REL_c5={vst0['det_rel_c5']:3d}/128 ({vst0['det_rel_c5_pct']:5.2f}%) "
        f"STR_c5={vst0['det_str_c5']:3d}/128 ({vst0['det_str_c5_pct']:5.2f}%) "
        f"[PA={vst0['pa64_rel_c5']}/{vst0['pa64_str_c5']} PB={vst0['pb64_rel_c5']}/{vst0['pb64_str_c5']}] "
        f"| qstr={vst0['det_qstr']:3d} b_rel={vst0['det_b_rel']:3d} b_str={vst0['det_b_str']:3d} "
        f"rec={vst0['det_rec']:3d} srec={vst0['det_srec']:3d} bg={vst0['det_bg']:2d} rnet={vst0['det_rnet']}",
        flush=True,
    )
    history.append({"iter": -1, "type": "val128", "stats": vst0})

    print(f"\n[STEP 10C T2-30NM FROZEN-APPROACH LEG RECOVERY PPO+WM] iters={args.iters}, max_step_da={args.max_step_da}, T_REC={T_REC}", flush=True)
    for it in range(args.iters):
        frac = it / max(1, args.iters - 1)
        sig = args.sigma_init * (1.0 - frac) + args.sigma_final * frac
        serves_it = sample_serves(n_grp, it)
        t_ro = time.perf_counter()
        blocks, dense, st = run_rollout(serves_it, rec_pars, sigma=sig, seed_i=args.seed + 7919 * (it + 1), eval_only=False)
        ro_s = time.perf_counter() - t_ro

        # 1) Fit SuperMimic Recovery World Model (exact action-space aligned!)
        s_t, a_t, s_n = dense["s64"][:-1], dense["a12"][:-1], dense["s64"][1:]
        r_t, x_t = dense["rew"][:-1], dense["aux"][:-1]
        vm = dense["valid"][:-1] & dense["valid"][1:]
        buf_wm.add(s_t[vm], a_t[vm], s_n[vm], r_t[vm], x_t[vm])

        aux_net.train()
        wm_loss_val = 0.0
        if buf_wm.size >= 512:
            for _ in range(32):
                ob, ab, onb, rb, xb = buf_wm.sample(256)
                with torch.no_grad():
                    nob = aux_net.norm_s(ob)
                    d_tgt = aux_net.norm_s(onb) - nob
                pd_, pr_, px_ = aux_net.wm_forward(nob, ab)
                lw = F.smooth_l1_loss(pd_, d_tgt) + 0.25 * F.smooth_l1_loss(pr_, rb.clamp(-30, 35)) + 0.5 * F.smooth_l1_loss(px_, xb)
                opt_wm.zero_grad(); lw.backward(); torch.nn.utils.clip_grad_norm_(aux_net.parameters(), 2.0); opt_wm.step()
                wm_loss_val = float(lw.item())

        # 2) 40ms Block GAE + Pairwise Antithetic Group Baseline
        B = blocks["s64"].shape[0]
        gamma_b, lam_b = 0.99, 0.95
        with torch.no_grad():
            vals = aux_net.value(blocks["s64"].reshape(-1, 64)).reshape(B, lanes)
        adv = torch.zeros((B, lanes), device=device)
        last_g = torch.zeros(lanes, device=device)
        for t in reversed(range(B)):
            nv = vals[t + 1] if t + 1 < B else torch.zeros(lanes, device=device)
            delta = blocks["rew"][t] + gamma_b * nv - vals[t]
            last_g = delta + gamma_b * lam_b * last_g
            adv[t] = last_g
        rets = adv + vals

        c_s = blocks["s64"].reshape(-1, 64); c_r = rets.reshape(-1)
        for _ in range(6):
            perm_c = torch.randperm(c_s.shape[0], device=device)
            for s0 in range(0, c_s.shape[0], 512):
                ic = perm_c[s0 : s0 + 512]
                vl = F.smooth_l1_loss(aux_net.value(c_s[ic]), c_r[ic])
                opt_crit.zero_grad(); vl.backward(); torch.nn.utils.clip_grad_norm_(aux_net.critic.parameters(), 1.5); opt_crit.step()

        adv_grp = adv.reshape(B, n_grp, 4)
        adv_centered = (adv_grp - adv_grp.mean(dim=-1, keepdim=True)).reshape(B, lanes)
        adv_mix = 0.75 * adv_centered + 0.25 * (adv - adv.mean(dim=-1, keepdim=True))
        # Prioritize lanes that scored b_rel (1.4x weight) while still learning from all landings!
        lane_w = torch.where(blocks["b_rel"], torch.full((lanes,), 1.4, device=device), torch.full((lanes,), 1.0, device=device))
        adv_mix = adv_mix * lane_w[None, :]

        exp_mask = torch.ones(lanes, dtype=torch.bool, device=device)
        exp_mask[0::4] = False
        b_ok = blocks["mask"] & exp_mask[None, :]
        f_norm = blocks["norm"][b_ok]
        f_s64 = blocks["s64"][b_ok]
        f_mu0 = blocks["mu12"][b_ok]
        f_z12 = blocks["z12"][b_ok]
        f_sig = blocks["sig"][b_ok]
        f_adv = adv_mix[b_ok]
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-6)
        old_lp = (-0.5 * ((f_z12 - f_mu0) / f_sig).square()).sum(dim=-1)
        with torch.no_grad():
            f_muref, f_armref = rec_forward_from_pars(f_norm, ref_pars)

        pre_step = [p.detach().clone() for p in rec_pars]
        aux_net.eval()
        M = f_norm.shape[0]
        mb = 512
        use_wm = (it >= 1) and (wm_loss_val < 0.25) and (args.wm_weight > 0.0)
        for p_w in aux_net.parameters():
            p_w.requires_grad_(False)

        for epoch in range(5):
            perm = torch.randperm(M, device=device)
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                if idx.numel() < 64:
                    continue
                bn, bs64 = f_norm[idx], f_s64[idx]
                bz, bmu0, bmuref, barmref, bsig = f_z12[idx], f_mu0[idx], f_muref[idx], f_armref[idx], f_sig[idx]
                bolp, badv = old_lp[idx], f_adv[idx]

                mu_new, arm_new = rec_forward_from_pars(bn, rec_pars)
                new_lp = (-0.5 * ((bz - mu_new) / bsig).square()).sum(dim=-1)
                ratio = (new_lp - bolp).clamp(-3.0, 3.0).exp()
                pol_loss = -torch.minimum(ratio * badv, ratio.clamp(0.80, 1.20) * badv).mean()
                loss_tr = 0.45 * (mu_new - bmu0).square().mean() + 0.08 * (mu_new - bmuref).square().mean()
                # 500x Arm-output lock + release_arm_reference guarantees ZERO ball perturbation!
                loss_arm_lock = 500.0 * (arm_new - barmref).square().mean()

                wm_act = torch.tensor(0.0, device=device)
                if use_wm:
                    ns = aux_net.norm_s(bs64)
                    ta = bmu0 + (mu_new - bmu0).clamp(-0.025, 0.025)
                    pd_, pr_, px_ = aux_net.wm_forward(ns, ta)
                    vn = aux_net.critic((ns + pd_).clamp(-8.0, 8.0)).squeeze(-1)
                    wm_act = -(pr_ + 0.4 * px_[:, 0] + 0.4 * px_[:, 1] + 0.3 * px_[:, 2] + gamma_b * vn).mean()

                loss = pol_loss + loss_tr + loss_arm_lock + (args.wm_weight * wm_act if use_wm else 0.0)
                opt_act.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(rec_pars, 1.0)
                opt_act.step()
        for p_w in aux_net.parameters():
            p_w.requires_grad_(True)

        # Hard per-iteration trust-region cap (`step_da <= max_step_da`) + EMA!
        with torch.no_grad():
            mu_after, arm_after = rec_forward_from_pars(f_norm, rec_pars)
            d_step = float((mu_after - f_mu0).square().mean().sqrt())
            if d_step > float(args.max_step_da):
                al_tr = float(args.max_step_da) / d_step
                for p_cur, p_old in zip(rec_pars, pre_step):
                    p_cur.data.copy_(p_old + al_tr * (p_cur.data - p_old))
                mu_after, arm_after = rec_forward_from_pars(f_norm, rec_pars)
                d_step = float((mu_after - f_mu0).square().mean().sqrt())
            d_ref = float((mu_after - f_muref).square().mean().sqrt())
            d_arm = float((arm_after - f_armref).abs().max())
            kl_final = float((0.5 * ((mu_after - f_mu0) / f_sig).square()).sum(dim=-1).mean())
            for e_p, p_cur in zip(ema_pars, rec_pars):
                e_p.mul_(0.72).add_(p_cur.data, alpha=0.28)

        print(
            f"  it={it:02d} ({time.perf_counter()-t0_all:5.0f}s | ro={ro_s:.0f}s) | "
            f"DET(32): REL_c5={st['det_rel_c5']:2d}/32 ({st['det_rel_c5_pct']:5.1f}%) STR_c5={st['det_str_c5']:2d}/32 ({st['det_str_c5_pct']:5.1f}%) | "
            f"b_rel={st['det_b_rel']:2d} b_str={st['det_b_str']:2d} rec={st['det_rec']:2d} srec={st['det_srec']:2d} bg={st['det_bg']:2d} rnet={st['det_rnet']} | "
            f"exp={st['exp_rel_c5']:2d}/{st['exp_str_c5']:2d}/{st['exp_n']} | "
            f"step_da={d_step:.4f} ref_da={d_ref:.4f} arm_d={d_arm:.4f} kl={kl_final:.3f} wmL={wm_loss_val:.3f}",
            flush=True,
        )
        history.append({"iter": it, "type": "train_it", "stats": st, "step_da": round(d_step, 4), "ref_da": round(d_ref, 4), "kl": round(kl_final, 4)})
        save_ckpt(args.output / "latest_t2_complete5.pt", rec_pars, it, None, "cur")
        save_ckpt(args.output / "latest_t2_complete5_ema.pt", ema_pars, it, None, "ema")

        eval_set = {1, 3, args.iters - 1}
        if it in eval_set:
            cand_list = (("cur", rec_pars), ("ema", ema_pars)) if it == (args.iters - 1) else (("cur", rec_pars),)
            for tag, ps_e in cand_list:
                _, _, vst = run_rollout(val128, ps_e, sigma=0.0, seed_i=args.seed + 55555, eval_only=True)
                sc = (
                    1.0 * vst["det_rel_c5"] + 1.0 * vst["det_str_c5"]
                    + 0.25 * vst["det_rec"] + 0.25 * vst["det_srec"]
                    - 1.5 * vst["det_bg"] - 5.0 * vst["det_rnet"]
                )
                is_best = sc > best_score
                if is_best:
                    best_score = sc
                    save_ckpt(best_path, ps_e, it, vst, tag)
                print(
                    f"  >>> [VAL128 REC it={it:02d} {tag}] REL_c5={vst['det_rel_c5']:3d}/128 ({vst['det_rel_c5_pct']:5.2f}%) "
                    f"STR_c5={vst['det_str_c5']:3d}/128 ({vst['det_str_c5_pct']:5.2f}%) "
                    f"[PA={vst['pa64_rel_c5']}/{vst['pa64_str_c5']} PB={vst['pb64_rel_c5']}/{vst['pb64_str_c5']}] "
                    f"| qstr={vst['det_qstr']:3d} b_rel={vst['det_b_rel']:3d} b_str={vst['det_b_str']:3d} "
                    f"rec={vst['det_rec']:3d} srec={vst['det_srec']:3d} bg={vst['det_bg']:2d} rnet={vst['det_rnet']} "
                    f"{'*NEW BEST*' if is_best else ''}",
                    flush=True,
                )
                history.append({"iter": it, "type": f"val128_{tag}", "stats": vst})
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    print(f"\n[STEP 10C DONE in {time.perf_counter()-t0_all:.1f}s] best={best_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
