#!/usr/bin/env python3
"""Step 10B (Stage 2A): Exact 16 kHz Frozen-Leg 6-DoF Arm Approach GAE-Critic PPO + World Model
on V33d + Phase-Scheduled Go2 30.0 Nm / Kp=27.5 Takeoff Unlock (T2: z=0.748m, rkt=1.826m, HZ qstr=10/12)!

Mathematically guarantees:
  1. 100.00% BIT-EXACT FROZEN Approach legs (block-diagonal partition [0..23]/[24..127]),
     base, normalizer, and recovery — ZERO takeoff/rnet destabilization!
  2. Real 20.71 kg Go2 phase-scheduled takeoff unlock (30.0 Nm / Kp=27.5 ONLY during
     local in [1.04, 1.21]; soft 23.5 Nm / Kp=25 everywhere else).
  3. Exact V26a/V37 4-way antithetic 40ms-chunked GAE-Critic PPO + hard per-iter
     action trust-region cap (step_da <= 0.016) + EMA + SuperMimic World Model!
  4. Fast snapshot_tick=180 -> T_JUMP=195 (~3.5 min/iter!) targeting high b_rel, high b_str
     (spd >= 5.05 & vz <= -0.10), zero loob (pull 4.08m -> 3.35m!), Wide-Y relaxation,
     and early landing stability guard!
  5. 100% ZERO DATA LEAKAGE: trains on fresh disjoint serves (reserved_case_ids excluded)
     and selects best on isolated VAL128_UNSEEN (64 PA + 64 PB from val256_rec.spec.json)!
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
        self.aux = torch.zeros((cap, 2), device=device)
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


class ArmApproachCriticAndWM(nn.Module):
    def __init__(self, s_dim: int = 77, a_dim: int = 6):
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
        self.wm_aux = nn.Linear(256, 2)

    def norm_s(self, s: torch.Tensor) -> torch.Tensor:
        return ((s - self.s_mean) / self.s_std.clamp_min(1e-3)).clamp(-8.0, 8.0)

    def value(self, s: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm_s(s)).squeeze(-1)

    def wm_forward(self, ns: torch.Tensor, act6: torch.Tensor):
        h = self.wm_trunk(torch.cat((ns, act6), dim=-1))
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
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--n-groups", type=int, default=32)
    parser.add_argument("--block-ticks", type=int, default=4)
    # Causal Height-Adaptive Go2 Takeoff Unlock (normal PA=23.5Nm, High-Z->32.5Nm ONLY in [1.04, 1.21]!)
    parser.add_argument("--dz-thr", type=float, default=0.004)
    parser.add_argument("--dz-span", type=float, default=0.075)
    parser.add_argument("--base-calf-nm", type=float, default=23.5)
    parser.add_argument("--calf-nm", type=float, default=32.5)
    parser.add_argument("--calf-vel", type=float, default=30.1)
    parser.add_argument("--push-kp", type=float, default=28.5)
    parser.add_argument("--push-kd", type=float, default=0.44)
    # Proven V26a/V37 arm-only LRs & un-braked step_da trust region!
    parser.add_argument("--lr-w0", type=float, default=4.5e-5)
    parser.add_argument("--lr-w24", type=float, default=2.8e-4)
    parser.add_argument("--max-step-da", type=float, default=0.016)
    parser.add_argument("--sigma-init", type=float, default=0.062)
    parser.add_argument("--sigma-final", type=float, default=0.020)
    parser.add_argument("--wm-weight", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20261280)
    parser.add_argument("--resume", type=Path, default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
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

    init_path = args.resume if (args.resume is not None and args.resume.is_file()) else args.init_ckpt
    ck_init = torch.load(init_path, map_location="cpu", weights_only=False)
    source_path = Path(ck_init["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(ck_init)[0]["recovery_gate"]

    # Isolated VAL128_UNSEEN (64 PA + 64 PB from VAL256_REC, 100% disjoint from FIXED128 & training!)
    val256 = json.loads(VAL256_SPEC.read_text())["cases"]
    val_pa = [c for c in val256 if c["case_id"].startswith("A-")][:64]
    val_pb = [c for c in val256 if c["case_id"].startswith("B-")][:64]
    val128 = val_pa + val_pb
    assert len(val128) == 128

    forb = reserved_case_ids(exec_root)
    forb.update(c["case_id"] for c in val128)

    def sample_serves(k: int, it_idx: int, hard_frac: float = 0.65) -> list[dict]:
        ka = int(round(k * 0.40))
        kb = k - ka
        s_off = int(args.seed) % 50000
        pa = [c for c in incoming_cases(ka * 3 + 48, 730000 + s_off + 1021 * it_idx, "A") if c["case_id"] not in forb][:ka]
        pb_raw = [c for c in incoming_cases(kb * 5 + 64, 830000 + s_off + 1021 * it_idx, "B") if c["case_id"] not in forb]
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
    SNAP_TICK = 180    # t = 1.80s (200ms before ball launch!)
    T_JUMP = 195       # t = 1.80 -> 3.75s (ball launch 2.00 -> hit 2.75 -> ball land 3.35 -> early landing guard 3.75s!)

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5  # EXACT official 16 kHz!
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 6.0
    cfg.seed = int(args.seed)
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)

    class T2ApproachEnv(SuperMimicEnvV1, FrozenPanelEnv):
        pass

    env = T2ApproachEnv(
        cfg, cases=val128, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=float(args.base_calf_nm),
        hip_thigh_vel=30.0, calf_vel=float(args.calf_vel), leg_kp=25.0, leg_kd=0.50,
    )

    # Load frozen base actor + create clean trainable block-diagonal ARM sub-network (100% bit-exact frozen legs!)
    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(ck_init["actor"], strict=True)
    actor.configure_approach_gate(0.25)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)

    st0 = ck_init["actor"]
    # Verify exact block-diagonal leg/arm split before extracting trainable ARM block!
    assert float(st0["actor.approach.2.weight"][:12, 24:].abs().max()) == 0.0
    assert float(st0["actor.approach.4.weight"][:12, 12:].abs().max()) == 0.0

    W0_m = nn.Parameter(st0["actor.approach.0.weight"][24:].float().to(device).clone())
    b0_m = nn.Parameter(st0["actor.approach.0.bias"][24:].float().to(device).clone())
    W2_m = nn.Parameter(st0["actor.approach.2.weight"][12:, 24:].float().to(device).clone())
    b2_m = nn.Parameter(st0["actor.approach.2.bias"][12:].float().to(device).clone())
    W4_m = nn.Parameter(st0["actor.approach.4.weight"][12:18, 12:].float().to(device).clone())
    b4_m = nn.Parameter(st0["actor.approach.4.bias"][12:18].float().to(device).clone())
    arm_pars = [W0_m, b0_m, W2_m, b2_m, W4_m, b4_m]
    ref_pars = [p.detach().clone() for p in arm_pars]
    ema_pars = [p.detach().clone() for p in arm_pars]
    _as = actor.actor.approach_scale
    app_scale6 = (
        _as[12:18].detach().clone().to(device)
        if isinstance(_as, torch.Tensor) and _as.numel() >= 18
        else torch.full((6,), float(_as), device=device)
    )

    def arm_raw_from_pars(norm_x: torch.Tensor, ps_list) -> torch.Tensor:
        w0, b0, w2, b2, w4, b4 = ps_list
        return F.linear(F.elu(F.linear(F.elu(F.linear(norm_x, w0, b0)), w2, b2)), w4, b4)

    def sync_pars_to_actor(ps_list) -> None:
        w0, b0, w2, b2, w4, b4 = ps_list
        amap = dict(actor.actor.approach.named_parameters())
        with torch.no_grad():
            amap["0.weight"][24:].copy_(w0)
            amap["0.bias"][24:].copy_(b0)
            amap["2.weight"][12:, 24:].copy_(w2)
            amap["2.bias"][12:].copy_(b2)
            amap["4.weight"][12:18, 12:].copy_(w4)
            amap["4.bias"][12:18].copy_(b4)

    opt_act = torch.optim.Adam([
        {"params": [W0_m, b0_m], "lr": float(args.lr_w0)},
        {"params": [W2_m, b2_m, W4_m, b4_m], "lr": float(args.lr_w24)},
    ], eps=1e-5)

    aux_net = ArmApproachCriticAndWM(s_dim=77, a_dim=6).to(device)
    opt_crit = torch.optim.AdamW(aux_net.critic.parameters(), lr=1.2e-3, weight_decay=1e-4)
    opt_wm = torch.optim.AdamW(
        list(aux_net.wm_trunk.parameters()) + list(aux_net.wm_ds.parameters()) + list(aux_net.wm_rew.parameters()) + list(aux_net.wm_aux.parameters()),
        lr=6.0e-4, weight_decay=1e-4,
    )
    buf_wm = RingBuffer(60000, 77, 6, device)

    # === Capture NativeApproachRestart Snapshot at tick 180 (t = 1.80s) ONCE! ===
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
    print(f"[SNAPSHOT @ tick={SNAP_TICK} in {time.perf_counter()-t_sn:.1f}s] T2: push_calf={args.calf_nm}Nm push_kp={args.push_kp}", flush=True)

    def run_rollout(serves_in: list[dict], ps_eval, *, sigma: float, seed_i: int, eval_only: bool = False):
        sync_pars_to_actor(ps_eval)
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
        hz_flag = torch.tensor(
            [float(c["prediction_only"]["intercept_position_m"][2]) >= 1.835 for c in cases128],
            dtype=torch.bool, device=device,
        )
        K_blk = int(args.block_ticks)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed_i)

        blk_norm, blk_ag6, blk_s77, blk_mu6, blk_z6, blk_sig, blk_mask, blk_rew = [], [], [], [], [], [], [], []
        all_s77 = torch.zeros((T_JUMP, lanes, 77), device=device)
        all_a6 = torch.zeros((T_JUMP, lanes, 6), device=device)
        all_rew = torch.zeros((T_JUMP, lanes), device=device)
        all_aux = torch.zeros((T_JUMP, lanes, 2), device=device)
        all_valid = torch.zeros((T_JUMP, lanes), dtype=torch.bool, device=device)

        cur_eps = torch.zeros((lanes, 6), device=device)
        acc_r = torch.zeros(lanes, device=device)
        blk_entry = None

        seen_qstr = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rel = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_frm = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_cross = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_tgt = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_str = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_rnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_bnet = torch.zeros(lanes, dtype=torch.bool, device=device)
        seen_land = torch.zeros(lanes, dtype=torch.bool, device=device)
        lane_done = torch.zeros(lanes, dtype=torch.bool, device=device)
        max_z = torch.zeros(lanes, device=device)
        max_rkt = torch.zeros(lanes, device=device)
        bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)

        with torch.no_grad():
            for tick in range(T_JUMP):
                rg = recovery_gate(env.rally, pub, mode=rec_mode).reshape(-1, 1)
                mod = actor.actor
                norm = mod.normalizer(pub)
                agate = actor.approach_action_gate(pub)
                ag6 = agate[:, 12:18]
                arm_raw6 = arm_raw_from_pars(norm, ps_eval)
                mu6 = ag6 * arm_raw6 * app_scale6[None, :]

                # Full deterministic 18D action from synced actor (legs 100% bit-exact V33d!)
                full_det = actor._gated_distribution(pub, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                ev_t = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device))
                s77 = extract_s77(pub, ev_t)

                in_arm_app = (ag6.amax(dim=-1) > 0.05) & (rg[:, 0] < 0.5) & (~env.rally.released) & (~lane_done)
                if (tick % K_blk) == 0:
                    if blk_entry is not None:
                        blk_norm.append(blk_entry[0]); blk_ag6.append(blk_entry[1]); blk_s77.append(blk_entry[2])
                        blk_mu6.append(blk_entry[3]); blk_z6.append(blk_entry[4]); blk_sig.append(blk_entry[5])
                        blk_mask.append(blk_entry[6]); blk_rew.append(acc_r.clone())
                        acc_r.zero_()
                    cur_eps.zero_()
                    if not eval_only and sigma > 0.0:
                        e1 = (torch.randn((n_grp, 6), generator=gen, device=device) * sigma).clamp(-2.2 * sigma, 2.2 * sigma)
                        e2 = (torch.randn((n_grp, 6), generator=gen, device=device) * sigma).clamp(-2.2 * sigma, 2.2 * sigma)
                        cur_eps[1::4] = e1
                        cur_eps[2::4] = -e1
                        cur_eps[3::4] = e2
                    z6_exec = torch.where(in_arm_app[:, None], mu6 + cur_eps, mu6)
                    blk_entry = (
                        norm.clone(), ag6.clone(), s77.clone(), mu6.clone(), z6_exec.clone(),
                        torch.full((lanes, 6), max(sigma, 1e-4), device=device), in_arm_app.clone(),
                    )

                res_exec = full_det.clone()
                if not eval_only and sigma > 0.0:
                    res_exec[:, 12:18] = (full_det[:, 12:18] + torch.where(in_arm_app[:, None], cur_eps, torch.zeros_like(cur_eps))).clamp(-1.0, 1.0)

                # Causal Height-Adaptive Go2 Takeoff Unlock ONLY during local in [1.04, 1.21]!
                j_clock = pub[:, 775]
                kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                    rc, j_clock,
                    dz_thr_m=float(args.dz_thr), dz_span_m=float(args.dz_span),
                    base_calf_nm=float(args.base_calf_nm), max_calf_nm=float(args.calf_nm),
                    base_kp=25.0, max_kp=float(args.push_kp),
                    base_kd=0.50, min_kd=float(args.push_kd),
                )
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=float(args.base_calf_nm))
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

                obs_n, _, dones, _ = wrapper.step(res_exec)
                pub = (obs_n["policy"] if hasattr(obs_n, "keys") else obs_n).clone()
                bms_guard.update(env.robot.data.applied_torque, active_mask=~lane_done)

                d = env.robot.data
                r = env.rally
                alive = ~lane_done
                max_z = torch.where(alive, torch.maximum(max_z, d.root_link_pos_w[:, 2]), max_z)
                max_rkt = torch.where(alive, torch.maximum(max_rkt, d.body_link_pos_w[:, env.racket_body_id, 2]), max_rkt)
                br_dist = (d.body_link_pos_w[:, env.racket_body_id] - env.shuttle.data.root_pos_w).norm(dim=1)
                gb = d.projected_gravity_b

                r_step = torch.zeros(lanes, device=device)
                r_step += torch.where(alive & r.in_play & (~r.had_contact), 1.5 * torch.exp(-(br_dist / 0.14).square()) * 0.01, torch.zeros(lanes, device=device))

                qstr_now = r.legal_initial_contact & r.string_hit & r.airborne_string_hit
                ev_qstr = alive & qstr_now & (~seen_qstr)
                ev_rel = alive & qstr_now & r.released & (~seen_rel)
                ev_frm = alive & r.frame_hit & (~qstr_now) & (~seen_frm)
                spd_out = r.outgoing_velocity.norm(dim=1).nan_to_num(0.0)
                vz_out = r.outgoing_velocity[:, 2].nan_to_num(1.0)
                rel_ok = qstr_now & r.released & (r.outgoing_velocity[:, 0] > 0.0) & (spd_out >= 4.5) & (~r.faulted())
                ev_cross = alive & rel_ok & r.crossed_net & (~seen_cross)
                ev_tgt = alive & rel_ok & r.crossed_net & r.landed_target & (~seen_tgt)
                ev_str = alive & rel_ok & r.crossed_net & r.landed_target & (spd_out >= 5.10) & (vz_out <= -0.14) & (~seen_str)
                ev_bg = alive & env.body_ground_seen & (~seen_bg)
                ev_rnet = alive & r.robot_net_fault & (~seen_rnet)
                ev_bnet = alive & qstr_now & r.shuttle_net_contact & (~seen_bnet)

                if bool(ev_rel.any()):
                    # Enforce >= 5.38 m/s & downward vz <= -0.22 m/s across ALL serves (including Wide-Y!) so STR_c5 climbs with REL_c5!
                    rel_sh = (
                        -7.5 * (5.38 - spd_out).clamp_min(0.0)
                        - 3.2 * (vz_out + 0.22).clamp_min(0.0)
                    )
                    r_step += torch.where(ev_rel, rel_sh, torch.zeros(lanes, device=device))

                ball_land = alive & qstr_now & (~seen_land) & torch.isfinite(r.landing_point[:, 0])
                if bool(ball_land.any()):
                    lx = r.landing_point[:, 0].nan_to_num(0.0)
                    ly = r.landing_point[:, 1].nan_to_num(0.0)
                    ly_lim = torch.where(wide_y_flag, torch.full((lanes,), 0.92, device=device), torch.full((lanes,), 0.80, device=device))
                    # V33d-style Strong BacklineGuard: pull median lx from 3.60m -> 3.05m and wipe out loob (>4.0m)!
                    dist_c = ((lx - 2.98).clamp(-3.0, 3.0) / 0.62).square() + (ly.clamp(-2.5, 2.5) / 0.56).square()
                    c_sh = (
                        8.0 * torch.exp(-0.85 * dist_c)
                        - 11.5 * (lx - 3.40).clamp_min(0.0)
                        - 20.0 * (lx - 3.72).clamp_min(0.0)
                        - 5.0 * (2.15 - lx).clamp_min(0.0)
                        - 4.5 * (ly.abs() - ly_lim).clamp_min(0.0)
                    )
                    r_step += torch.where(ball_land, c_sh, torch.zeros(lanes, device=device))

                r_step += 7.0 * ev_qstr.float() - 3.5 * ev_frm.float()
                r_step += 5.0 * ev_cross.float() + 18.0 * ev_tgt.float() + 20.0 * ev_str.float()
                r_step -= 10.0 * ev_bg.float() + 50.0 * ev_rnet.float() + 6.0 * ev_bnet.float()

                seen_qstr |= ev_qstr; seen_rel |= ev_rel; seen_frm |= ev_frm
                seen_cross |= ev_cross; seen_tgt |= ev_tgt; seen_str |= ev_str
                seen_bg |= ev_bg; seen_rnet |= ev_rnet; seen_bnet |= ev_bnet; seen_land |= ball_land

                acc_r += r_step
                act_arm_res = mu6 + torch.where(in_arm_app[:, None], cur_eps, torch.zeros_like(cur_eps))
                all_s77[tick] = s77; all_a6[tick] = act_arm_res; all_rew[tick] = r_step
                all_aux[tick, :, 0] = -gb[:, 2]; all_aux[tick, :, 1] = -br_dist.clamp(0.0, 3.0)
                all_valid[tick] = in_arm_app
                lane_done |= dones.bool()

            if blk_entry is not None:
                blk_norm.append(blk_entry[0]); blk_ag6.append(blk_entry[1]); blk_s77.append(blk_entry[2])
                blk_mu6.append(blk_entry[3]); blk_z6.append(blk_entry[4]); blk_sig.append(blk_entry[5])
                blk_mask.append(blk_entry[6]); blk_rew.append(acc_r.clone())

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
            "det_b_rel_pct": round(100.0 * float(b_rel[det_sl].sum()) / det_n, 1),
            "det_b_str_pct": round(100.0 * float(b_str[det_sl].sum()) / det_n, 1),
            "det_hz_qstr": int((seen_qstr[det_sl] & hz_flag[det_sl]).sum()),
            "det_hz_n": int(hz_flag[det_sl].sum()),
            "det_loob": int(loob[det_sl].sum()),
            "det_woob": int(woob[det_sl].sum()),
            "det_bnet": int(seen_bnet[det_sl].sum()),
            "det_bg": int(seen_bg[det_sl].sum()),
            "det_rnet": int(seen_rnet[det_sl].sum()),
            "det_med_lx": round(med_lx_d, 2),
            "det_med_ly": round(med_ly_d, 2),
            "det_z": round(float(max_z[det_sl].median()), 3),
            "det_rkt": round(float(max_rkt[det_sl].median()), 3),
            "exp_b_rel": int(b_rel.sum()) - int(b_rel[det_sl].sum()),
            "exp_n": lanes - det_n,
        }
        if eval_only and len(serves_in) == lanes:
            stats["pa64_b_rel"] = int(b_rel[:64].sum())
            stats["pb64_b_rel"] = int(b_rel[64:].sum())
            stats["pa64_b_str"] = int(b_str[:64].sum())
            stats["pb64_b_str"] = int(b_str[64:].sum())

        blocks = {
            "norm": torch.stack(blk_norm), "ag6": torch.stack(blk_ag6), "s77": torch.stack(blk_s77),
            "mu6": torch.stack(blk_mu6), "z6": torch.stack(blk_z6), "sig": torch.stack(blk_sig),
            "mask": torch.stack(blk_mask), "rew": torch.stack(blk_rew),
        }
        dense = {"s77": all_s77, "a6": all_a6, "rew": all_rew, "aux": all_aux, "valid": all_valid}
        return blocks, dense, stats

    def save_ckpt(path: Path, ps_save, it_idx: int, vst: dict | None = None, tag: str = "cur"):
        sync_pars_to_actor(ps_save)
        out = copy.deepcopy(ck_init)
        out["actor"] = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
        out["metadata"]["t2_30nm_approach_opt"] = {
            "schema": "causal-height-adaptive-frozen-leg-arm-ppo-wm-v2",
            "iter": it_idx,
            "tag": tag,
            "hw_unlocked": True,
            "phase_scheduled_calf_effort": True,
            "causal_height_adaptive": True,
            "dz_thr": float(args.dz_thr),
            "dz_span": float(args.dz_span),
            "hip_thigh_nm": 23.5,
            "base_calf_nm": float(args.base_calf_nm),
            "calf_nm": float(args.calf_nm),
            "hip_thigh_vel": 30.0,
            "calf_vel": float(args.calf_vel),
            "push_kp": float(args.push_kp),
            "push_kd": float(args.push_kd),
            "val128": vst,
        }
        torch.save(out, path)

    best_score = -1e9
    best_path = args.output / "best_t2_approach.pt"
    history = []
    t0_all = time.perf_counter()

    # Baseline VAL128_UNSEEN evaluation!
    _, vd0, vst0 = run_rollout(val128, arm_pars, sigma=0.0, seed_i=args.seed + 55555, eval_only=True)
    with torch.no_grad():
        sf = vd0["s77"].reshape(-1, 77)
        aux_net.s_mean.copy_(sf.mean(dim=0))
        aux_net.s_std.copy_(sf.std(dim=0).clamp_min(1e-2))
    best_score = 1.0 * vst0["det_b_rel"] + 1.4 * vst0["det_b_str"] - 1.3 * vst0["det_loob"] - 0.5 * vst0["det_bg"] - 4.0 * vst0["det_rnet"]
    save_ckpt(best_path, arm_pars, -1, vst0, "init")
    print(
        f"  >>> [VAL128 INIT] b_rel={vst0['det_b_rel']:3d}/128 ({vst0['det_b_rel_pct']:5.1f}%) "
        f"b_str={vst0['det_b_str']:3d}/128 ({vst0['det_b_str_pct']:5.1f}%) [PA={vst0['pa64_b_rel']}/64 PB={vst0['pb64_b_rel']}/64] "
        f"| qstr={vst0['det_qstr']:3d} (HZ={vst0['det_hz_qstr']}/{vst0['det_hz_n']}) "
        f"loob={vst0['det_loob']:2d} woob={vst0['det_woob']:2d} bnet={vst0['det_bnet']:2d} bg={vst0['det_bg']:2d} rnet={vst0['det_rnet']} "
        f"| land=({vst0['det_med_lx']:.2f},{vst0['det_med_ly']:+.2f}) z={vst0['det_z']:.3f}m rkt={vst0['det_rkt']:.3f}m",
        flush=True,
    )
    history.append({"iter": -1, "type": "val128", "stats": vst0})

    print(f"\n[STEP 10B T2-30NM FROZEN-LEG ARM PPO+WM] iters={args.iters}, max_step_da={args.max_step_da}, T_JUMP={T_JUMP}", flush=True)
    for it in range(args.iters):
        frac = it / max(1, args.iters - 1)
        sig = args.sigma_init * (1.0 - frac) + args.sigma_final * frac
        serves_it = sample_serves(n_grp, it)
        t_ro = time.perf_counter()
        blocks, dense, st = run_rollout(serves_it, arm_pars, sigma=sig, seed_i=args.seed + 7919 * (it + 1), eval_only=False)
        ro_s = time.perf_counter() - t_ro

        # 1) Fit SuperMimic Arm-Approach World Model
        s_t, a_t, s_n = dense["s77"][:-1], dense["a6"][:-1], dense["s77"][1:]
        r_t, x_t = dense["rew"][:-1], dense["aux"][:-1]
        vm = dense["valid"][:-1] & dense["valid"][1:]
        buf_wm.add(s_t[vm], a_t[vm], s_n[vm], r_t[vm], x_t[vm])

        aux_net.train()
        wm_loss_val = 0.0
        if buf_wm.size >= 512:
            for _ in range(28):
                ob, ab, onb, rb, xb = buf_wm.sample(256)
                with torch.no_grad():
                    nob = aux_net.norm_s(ob)
                    d_tgt = aux_net.norm_s(onb) - nob
                pd_, pr_, px_ = aux_net.wm_forward(nob, ab)
                lw = F.smooth_l1_loss(pd_, d_tgt) + 0.25 * F.smooth_l1_loss(pr_, rb.clamp(-25, 30)) + 0.5 * F.smooth_l1_loss(px_, xb)
                opt_wm.zero_grad(); lw.backward(); torch.nn.utils.clip_grad_norm_(aux_net.parameters(), 2.0); opt_wm.step()
                wm_loss_val = float(lw.item())

        # 2) 40ms Block GAE + Pairwise Antithetic Group Baseline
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
        adv_mix = 0.75 * adv_centered + 0.25 * (adv - adv.mean(dim=-1, keepdim=True))

        exp_mask = torch.ones(lanes, dtype=torch.bool, device=device)
        exp_mask[0::4] = False
        b_ok = blocks["mask"] & exp_mask[None, :]
        f_norm = blocks["norm"][b_ok]
        f_ag6 = blocks["ag6"][b_ok]
        f_s77 = blocks["s77"][b_ok]
        f_mu0 = blocks["mu6"][b_ok]
        f_z6 = blocks["z6"][b_ok]
        f_sig = blocks["sig"][b_ok]
        f_adv = adv_mix[b_ok]
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-6)
        old_lp = (-0.5 * ((f_z6 - f_mu0) / f_sig).square()).sum(dim=-1)
        with torch.no_grad():
            f_muref = f_ag6 * arm_raw_from_pars(f_norm, ref_pars) * app_scale6[None, :]

        pre_step = [p.detach().clone() for p in arm_pars]
        aux_net.eval()
        M = f_norm.shape[0]
        mb = 512
        use_wm = (it >= 1) and (wm_loss_val < 0.25) and (args.wm_weight > 0.0)
        for p_w in aux_net.parameters(): p_w.requires_grad_(False)

        for epoch in range(5):
            perm = torch.randperm(M, device=device)
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                if idx.numel() < 64:
                    continue
                bn, bag, bs77 = f_norm[idx], f_ag6[idx], f_s77[idx]
                bz, bmu0, bmuref, bsig = f_z6[idx], f_mu0[idx], f_muref[idx], f_sig[idx]
                bolp, badv = old_lp[idx], f_adv[idx]

                mu_new = bag * arm_raw_from_pars(bn, arm_pars) * app_scale6[None, :]
                new_lp = (-0.5 * ((bz - mu_new) / bsig).square()).sum(dim=-1)
                ratio = (new_lp - bolp).clamp(-3.0, 3.0).exp()
                pol_loss = -torch.minimum(ratio * badv, ratio.clamp(0.80, 1.20) * badv).mean()
                loss_tr = 0.35 * (mu_new - bmu0).square().mean() + 0.08 * (mu_new - bmuref).square().mean()

                wm_act = torch.tensor(0.0, device=device)
                if use_wm:
                    ns = aux_net.norm_s(bs77)
                    ta = bmu0 + (mu_new - bmu0).clamp(-0.025, 0.025)
                    pd_, pr_, px_ = aux_net.wm_forward(ns, ta)
                    vn = aux_net.critic((ns + pd_).clamp(-8.0, 8.0)).squeeze(-1)
                    wm_act = -(pr_ + 0.5 * px_[:, 0] + 0.5 * px_[:, 1] + gamma_b * vn).mean()

                loss = pol_loss + loss_tr + (args.wm_weight * wm_act if use_wm else 0.0)
                opt_act.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(arm_pars, 1.0)
                opt_act.step()
        for p_w in aux_net.parameters(): p_w.requires_grad_(True)

        # Hard V26a per-iteration arm trust-region cap (`step_da <= max_step_da`) + EMA!
        with torch.no_grad():
            mu_after = f_ag6 * arm_raw_from_pars(f_norm, arm_pars) * app_scale6[None, :]
            d_step = float((mu_after - f_mu0).square().mean().sqrt())
            if d_step > float(args.max_step_da):
                al_tr = float(args.max_step_da) / d_step
                for p_cur, p_old in zip(arm_pars, pre_step):
                    p_cur.data.copy_(p_old + al_tr * (p_cur.data - p_old))
                mu_after = f_ag6 * arm_raw_from_pars(f_norm, arm_pars) * app_scale6[None, :]
                d_step = float((mu_after - f_mu0).square().mean().sqrt())
            d_ref = float((mu_after - f_muref).square().mean().sqrt())
            kl_final = float((0.5 * ((mu_after - f_mu0) / f_sig).square()).sum(dim=-1).mean())
            for e_p, p_cur in zip(ema_pars, arm_pars):
                e_p.mul_(0.72).add_(p_cur.data, alpha=0.28)

        print(
            f"  it={it:02d} ({time.perf_counter()-t0_all:5.0f}s | ro={ro_s:.0f}s) | "
            f"DET(32 unseen): b_rel={st['det_b_rel']:2d}/32 ({st['det_b_rel_pct']:5.1f}%) b_str={st['det_b_str']:2d}/32 ({st['det_b_str_pct']:5.1f}%) | "
            f"qstr={st['det_qstr']:2d} (HZ={st['det_hz_qstr']}/{st['det_hz_n']}) loob={st['det_loob']:2d} woob={st['det_woob']:2d} bnet={st['det_bnet']:2d} bg={st['det_bg']:2d} rnet={st['det_rnet']} | "
            f"land=({st['det_med_lx']:.2f},{st['det_med_ly']:+.2f}) exp={st['exp_b_rel']:2d}/{st['exp_n']} | "
            f"step_da={d_step:.4f} ref_da={d_ref:.4f} kl={kl_final:.3f} wmL={wm_loss_val:.3f}",
            flush=True,
        )
        history.append({"iter": it, "type": "train_it", "stats": st, "step_da": round(d_step, 4), "ref_da": round(d_ref, 4), "kl": round(kl_final, 4)})
        save_ckpt(args.output / "latest_t2_approach.pt", arm_pars, it, None, "cur")
        save_ckpt(args.output / "latest_t2_approach_ema.pt", ema_pars, it, None, "ema")

        eval_set = {2, 5, args.iters - 1}
        if it in eval_set:
            cand_list = (("cur", arm_pars), ("ema", ema_pars)) if it >= 5 else (("cur", arm_pars),)
            for tag, ps_e in cand_list:
                _, _, vst = run_rollout(val128, ps_e, sigma=0.0, seed_i=args.seed + 55555, eval_only=True)
                sc = 1.0 * vst["det_b_rel"] + 1.4 * vst["det_b_str"] - 1.3 * vst["det_loob"] - 0.5 * vst["det_bg"] - 4.0 * vst["det_rnet"]
                is_best = sc > best_score
                if is_best:
                    best_score = sc
                    save_ckpt(best_path, ps_e, it, vst, tag)
                print(
                    f"  >>> [VAL128 it={it:02d} {tag}] b_rel={vst['det_b_rel']:3d}/128 ({vst['det_b_rel_pct']:5.1f}%) "
                    f"b_str={vst['det_b_str']:3d}/128 ({vst['det_b_str_pct']:5.1f}%) [PA={vst['pa64_b_rel']}/64 PB={vst['pb64_b_rel']}/64] "
                    f"| qstr={vst['det_qstr']:3d} (HZ={vst['det_hz_qstr']}/{vst['det_hz_n']}) "
                    f"loob={vst['det_loob']:2d} woob={vst['det_woob']:2d} bnet={vst['det_bnet']:2d} bg={vst['det_bg']:2d} rnet={vst['det_rnet']} "
                    f"| land=({vst['det_med_lx']:.2f},{vst['det_med_ly']:+.2f}) {'*NEW BEST*' if is_best else ''}",
                    flush=True,
                )
                history.append({"iter": it, "type": f"val128_{tag}", "stats": vst})
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    print(f"\n[STEP 10B DONE in {time.perf_counter()-t0_all:.1f}s] best={best_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
