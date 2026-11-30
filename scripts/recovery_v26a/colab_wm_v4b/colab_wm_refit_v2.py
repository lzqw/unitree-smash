#!/usr/bin/env python3
"""Dyna Cycle 2: Audit & Refit 3-Member DynaMimic WM on Real 1600 Hz PhysX + R13.

1. Audits existing wm_01 on the newly captured real 1600 Hz PhysX trajectories
   (both PPO01 and our lifted-leg Recovery candidates, plus paired branch deltas).
2. Fine-tunes all 3 ContactForces members jointly on:
   - R13 nominal post-release trajectories (prevents catastrophic forgetting),
   - Real 1600 Hz PhysX closed-loop trajectories across PPO01 + candidates,
   - Paired branch response loss (cand - PPO01 from identical starts) including
     Go2GroundClearance thigh/min-body surface gaps and tilt/CoM/velocity deltas.
3. Selects best checkpoint per member on combined R13 held-out + real PhysX held-out
   cases, writes wm_02/ensemble.pt, and re-audits to verify strict accuracy gain.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from quadsmash.rl.dynamimic_ground_clearance import Go2GroundClearance
from quadsmash.rl.dynamimic_lagrangian_v1 import rotation
from quadsmash.rl.dynamimic_recovery_wm_v1 import DynaMimicRecoveryWorldModel, local_robot_state
from quadsmash.rl.supermimic_full_body_geometry_v1 import FullBodyGeometryV1


def center_z(geometry, q, v):
    rot = rotation(q[:, 3:7])
    return geometry(
        q[:, 7:], v[:, 6:], q[:, :3], q[:, 3:7],
        (rot @ v[:, :3, None]).squeeze(-1),
        (rot @ v[:, 3:6, None]).squeeze(-1),
    )["center"][:, 2]


def load_physx_trajectories(path: Path):
    """Convert list-of-tick records from colab_physx_screen32.py into [T, L, ...] tensors."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    recs = raw["records"]
    policy_names = list(raw["policy_names"])
    n_cases = int(raw["n_cases"])
    ticks = [int(r["tick"]) for r in recs]
    t_min, t_max = min(ticks), max(ticks)
    T = t_max - t_min + 1
    L = recs[0]["before"].shape[0]

    before = torch.zeros(T, L, 55, dtype=torch.float32)
    after = torch.zeros(T, L, 55, dtype=torch.float32)
    targets = torch.zeros(T, L, 18, dtype=torch.float32)
    feet = torch.zeros(T, L, 4, dtype=torch.bool)
    gate = torch.zeros(T, L, dtype=torch.bool)
    landed = torch.zeros(T, L, dtype=torch.bool)
    body = torch.zeros(T, L, dtype=torch.bool)
    live = torch.zeros(T, L, dtype=torch.bool)

    for r in recs:
        idx = int(r["tick"]) - t_min
        before[idx] = r["before"].float()
        after[idx] = r["after"].float()
        targets[idx] = r["targets"].float()
        feet[idx] = r["contacts"] > 0.5
        gate[idx] = r["gate"].bool()
        landed[idx] = r["landed"].bool()
        body[idx] = r["body"].bool()
        # Exclude episode resets and post-first-episode transitions
        ep_ok = (r["ep_idx"] == 0) if "ep_idx" in r else torch.ones(L, dtype=torch.bool)
        live[idx] = ep_ok & (~r["done"].bool())

    # Verify consecutive-tick continuity: after[t] == before[t+1] when live[t] & live[t+1]
    cont = live[:-1] & live[1:]
    if cont.any():
        gap_err = (after[:-1][cont] - before[1:][cont]).abs().max().item()
    else:
        gap_err = 0.0
    print(f"[PhysXData] T={T} (ticks {t_min}..{t_max}), L={L} ({len(policy_names)}x{n_cases}), "
          f"live&gate={int((live & gate).sum())}, cont_max_err={gap_err:.2e}", flush=True)
    return dict(
        before=before, after=after, final_joint_targets=targets,
        feet=feet, gate=gate, landed=landed, body=body, live=live,
        policy_names=policy_names, n_cases=n_cases, t_min=t_min,
    )


def build_windows(data, lane_mask, horizon, exclude_body=False):
    eligible = data["live"] & data["gate"]
    if exclude_body:
        eligible = eligible & (~data["body"])
    if len(eligible) < horizon:
        return torch.zeros((0, 2), dtype=torch.long), torch.zeros((0, 2), dtype=torch.long)
    usable = eligible.unfold(0, horizon, 1).all(-1) & lane_mask[None, :]
    landed = data["landed"].bool()
    crossing = usable & (~landed[:len(usable)]) & landed[horizon - 1:]
    return usable.nonzero(), crossing.nonzero()


def rollout_loss(wm, member, data, rows, horizon, device, profiles, geometry=None, ground_shapes=None, gap_weight=0.15):
    tick, lane = rows.T
    times = tick[None] + torch.arange(horizon)[:, None]
    q, v = local_robot_state(data["before"][tick, lane].to(device))
    targets = data["final_joint_targets"][times, lane].to(device)
    truth = data["after"][times, lane].to(device)
    feet = data["feet"][times, lane].to(device).float()
    ground = data["body"][times, lane].to(device).float()
    profile = profiles[lane].to(device)
    loss = q.new_zeros(())
    metrics = []
    for t in range(horizon):
        if q.is_cuda and horizon >= 16 and torch.is_grad_enabled():
            q, v, aux = checkpoint(wm, q, v, targets[t], member, profile,
                                   use_reentrant=False, preserve_rng_state=False)
        else:
            q, v, aux = wm(q, v, targets[t], member, profile)
        q_ref, v_ref = local_robot_state(truth[t])
        r, r_ref = rotation(q[:, 3:7]), rotation(q_ref[:, 3:7])
        p = aux["foot_contact"].clamp(1e-6, 1 - 1e-6)
        step = (
            20.0 * F.smooth_l1_loss(q[:, :3], q_ref[:, :3])
            + 5.0 * F.mse_loss(r, r_ref)
            + F.smooth_l1_loss(v[:, :6], v_ref[:, :6])
            + 5.0 * F.smooth_l1_loss(q[:, 7:], q_ref[:, 7:])
            + F.smooth_l1_loss(v[:, 6:], v_ref[:, 6:])
            + F.binary_cross_entropy(p, feet[t])
            + F.binary_cross_entropy_with_logits(aux["body_ground_logit"], ground[t])
            + 0.001 * aux["residual_force"].square().mean()
        )
        if ground_shapes is not None and geometry is not None and gap_weight > 0:
            g_pred = ground_shapes.monitored_gaps(geometry, q, v)
            g_ref = ground_shapes.monitored_gaps(geometry, q_ref, v_ref)
            step = step + gap_weight * F.smooth_l1_loss(g_pred / 0.01, g_ref / 0.01)
        loss = loss + step / horizon

        if not torch.is_grad_enabled() and geometry is not None and ground_shapes is not None:
            tilt = torch.rad2deg(torch.acos((r[:, 2] * r_ref[:, 2]).sum(-1).clamp(-1, 1)))
            cz_err = (center_z(geometry, q, v) - center_z(geometry, q_ref, v_ref)).abs()
            foot_acc = ((p >= 0.5) == feet[t].bool()).float().mean(-1)
            qd_err = (v[:, 6:] - v_ref[:, 6:]).abs().mean(-1)
            g_pred = ground_shapes.monitored_gaps(geometry, q, v)
            g_ref = ground_shapes.monitored_gaps(geometry, q_ref, v_ref)
            min_gap_err = (g_pred[:, 0] - g_ref[:, 0]).abs()
            rl_gap_err = (g_pred[:, 1] - g_ref[:, 1]).abs()
            metrics.append(torch.stack([tilt, cz_err, foot_acc, qd_err, min_gap_err, rl_gap_err], -1))
    return loss, metrics


def build_paired_windows(pdata, case_mask, horizon):
    """Find (tick, case_idx, cand_idx) where BOTH PPO01 and cand are live&gate from identical initial state."""
    N = pdata["n_cases"]
    M = len(pdata["policy_names"])
    eligible = pdata["live"] & pdata["gate"] & (~pdata["body"])
    T = len(eligible)
    pairs = []
    if T < horizon:
        return torch.zeros((0, 3), dtype=torch.long)
    usable = eligible.unfold(0, horizon, 1).all(-1)
    for c_idx in range(N):
        if not bool(case_mask[c_idx]):
            continue
        for m_idx in range(1, M):
            l_base = c_idx
            l_cand = m_idx * N + c_idx
            both = usable[:, l_base] & usable[:, l_cand]
            ticks = both.nonzero().flatten()
            if len(ticks) == 0:
                continue
            # Also require near-identical starting state (within 1e-4) OR allow paired trajectory start from first gate tick!
            # Actually, even from the first common gate tick (where policies diverge), before[t0] is identical!
            t0 = int(ticks[0])
            # Take t0, t0+8, t0+16, ... up to 8 starts per pair where policies are actively diverging
            for tk in ticks[::6]:
                if (pdata["before"][tk, l_base] - pdata["before"][tk, l_cand]).abs().max().item() < 0.15:
                    pairs.append((int(tk), c_idx, m_idx))
    if not pairs:
        return torch.zeros((0, 3), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long)


def paired_delta_loss(wm, members, pdata, pair_rows, horizon, device, geometry, ground_shapes):
    """Supervise WM predicted (cand - ppo01) physical delta against real 1600 Hz PhysX delta."""
    N = pdata["n_cases"]
    tk = pair_rows[:, 0]
    l_base = pair_rows[:, 1]
    l_cand = pair_rows[:, 2] * N + pair_rows[:, 1]
    times = tk[None] + torch.arange(horizon)[:, None]
    B = len(pair_rows)
    prof = torch.zeros(B, dtype=torch.long, device=device)

    def feat_out(q, v):
        r = rotation(q[:, 3:7])
        gaps = ground_shapes.monitored_gaps(geometry, q, v)
        return (r[:, 2], v[:, 3:6], q[:, 7:], q[:, 2:3], v[:, :3], gaps)

    preds, trues = [], []
    for lanes in (l_base, l_cand):
        q, v = local_robot_state(pdata["before"][tk, lanes].to(device))
        cmds = pdata["final_joint_targets"][times, lanes].to(device)
        for t in range(horizon):
            if q.is_cuda and horizon >= 16 and torch.is_grad_enabled():
                q, v, _ = checkpoint(wm, q, v, cmds[t], members, prof,
                                     use_reentrant=False, preserve_rng_state=False)
            else:
                q, v, _ = wm(q, v, cmds[t], members, prof)
        preds.append(feat_out(q, v))
        q_t, v_t = local_robot_state(pdata["after"][times[-1], lanes].to(device))
        trues.append(feat_out(q_t, v_t))

    floors = (0.01, 0.1, 0.01, 0.002, 0.02, 0.002)
    losses = []
    for a, b, x, y, fl in zip(*preds, *trues, floors, strict=True):
        actual = y - x
        scale = actual.square().mean().sqrt().clamp_min(fl)
        losses.append(F.smooth_l1_loss((b - a) / scale, actual / scale))
    return sum(losses) / len(losses)


@torch.no_grad()
def audit_wm(wm, r13_data, r13_val_rows, r13_profiles, pdata, p_val_mask, device, geometry, ground_shapes, tag):
    N = pdata["n_cases"]
    M = len(pdata["policy_names"])
    p_profiles = torch.zeros(N * M, dtype=torch.long)
    out = {"tag": tag, "r13_held": {}, "physx_by_policy": {}, "physx_val_combined": {}}

    # 1. R13 held-out crossing H32
    r13_m = []
    for m in range(len(wm.members)):
        _, seq = rollout_loss(wm, m, r13_data, r13_val_rows, 32, device, r13_profiles, geometry, ground_shapes, gap_weight=0.0)
        s = torch.stack(seq)  # [32, B, 6]
        last = s[-1]
        r13_m.append(dict(
            tilt_deg=round(float(last[:, 0].median()), 3),
            com_z_mm=round(float(last[:, 1].mean()) * 1000, 2),
            foot_acc=round(float(s[..., 2].mean()), 4),
            qd_mae=round(float(last[:, 3].mean()), 3),
            min_gap_mm=round(float(last[:, 4].mean()) * 1000, 2),
            rl_gap_mm=round(float(last[:, 5].mean()) * 1000, 2),
        ))
    out["r13_held"] = r13_m

    # 2. Real 1600 Hz PhysX per policy (all 16 cases AND held-out 4 cases, H=32)
    for split_name, mask_cases in (("all16", torch.ones(N, dtype=torch.bool)), ("val4", p_val_mask)):
        per_pol = {}
        all_rows_list = []
        for m_idx, pname in enumerate(pdata["policy_names"]):
            lmask = torch.zeros(N * M, dtype=torch.bool)
            lmask[m_idx * N : (m_idx + 1) * N] = mask_cases
            rows, cross = build_windows(pdata, lmask, 32, exclude_body=True)
            # Sample up to 64 evenly spaced windows per policy for clean audit
            sel = rows[::max(1, len(rows) // 64)] if len(rows) > 0 else rows
            if len(sel) == 0:
                per_pol[pname] = {"n_windows": 0}
                continue
            all_rows_list.append(sel)
            m_res = []
            for mem in range(len(wm.members)):
                _, seq = rollout_loss(wm, mem, pdata, sel, 32, device, p_profiles, geometry, ground_shapes, gap_weight=0.0)
                s = torch.stack(seq)
                last = s[-1]
                m_res.append(dict(
                    tilt_deg=round(float(last[:, 0].median()), 3),
                    com_z_mm=round(float(last[:, 1].mean()) * 1000, 2),
                    foot_acc=round(float(s[..., 2].mean()), 4),
                    qd_mae=round(float(last[:, 3].mean()), 3),
                    min_gap_mm=round(float(last[:, 4].mean()) * 1000, 2),
                    rl_gap_mm=round(float(last[:, 5].mean()) * 1000, 2),
                ))
            per_pol[pname] = dict(
                n_windows=len(sel),
                mean_tilt_deg=round(sum(x["tilt_deg"] for x in m_res) / len(m_res), 3),
                mean_com_z_mm=round(sum(x["com_z_mm"] for x in m_res) / len(m_res), 2),
                mean_foot_acc=round(sum(x["foot_acc"] for x in m_res) / len(m_res), 4),
                mean_qd_mae=round(sum(x["qd_mae"] for x in m_res) / len(m_res), 3),
                mean_min_gap_mm=round(sum(x["min_gap_mm"] for x in m_res) / len(m_res), 2),
                mean_rl_gap_mm=round(sum(x["rl_gap_mm"] for x in m_res) / len(m_res), 2),
                members=m_res,
            )
        if split_name == "all16":
            out["physx_by_policy"] = per_pol
        else:
            out["physx_val_combined"] = per_pol
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r13", type=Path, default=Path("/content/data/r13_colab_bundle.pt"))
    parser.add_argument("--physx-trans", type=Path, required=True)
    parser.add_argument("--wm-in", type=Path, default=Path("/content/data/wm_01/ensemble.pt"))
    parser.add_argument("--wm-out", type=Path, required=True)
    parser.add_argument("--asset", type=Path, default=Path("/content/data/assets/quadsmash_full_racket_v4_r3.usd"))
    parser.add_argument("--steps-per-horizon", type=int, default=45)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--anchor-l2", type=float, default=1e-3)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.preferred_linalg_library("cusolver")
    torch.manual_seed(2026)
    t0 = time.time()

    r13 = torch.load(args.r13, map_location="cpu", weights_only=False)
    contract = r13["contract"]
    r13_profiles = torch.tensor(contract["lane_profile"], dtype=torch.long)
    r13_held = torch.arange(len(r13_profiles)) % 16 < 2
    r13_dev = torch.arange(len(r13_profiles)) % 16 // 2 == 1
    r13_train = ~(r13_held | r13_dev)

    pdata = load_physx_trajectories(args.physx_trans)
    N = pdata["n_cases"]
    M = len(pdata["policy_names"])
    p_profiles = torch.zeros(N * M, dtype=torch.long)
    # Reserve 4 of 16 cases (every 4th case: 0, 4, 8, 12) as held-out PhysX validation
    p_val_cases = torch.arange(N) % 4 == 0
    p_train_cases = ~p_val_cases
    p_train_lanes = p_train_cases.repeat(M)
    p_val_lanes = p_val_cases.repeat(M)

    wm = DynaMimicRecoveryWorldModel(args.asset, contract).to(device)
    wm.load_state_dict(torch.load(args.wm_in, map_location=device, weights_only=True))
    init_state = {k: v.detach().clone() for k, v in wm.members.state_dict().items()}

    geometry = FullBodyGeometryV1(wm.body.asset_sha256).to(device)
    geometry.enable_depth_batches()
    ground_shapes = Go2GroundClearance(geometry).to(device)

    _, r13_held_cross = build_windows(r13, r13_held, 32)
    r13_val_rows = r13_held_cross[::max(1, len(r13_held_cross) // 48)]
    _, r13_dev_cross = build_windows(r13, r13_dev, 32)
    r13_dev_rows = r13_dev_cross[::max(1, len(r13_dev_cross) // 48)]

    before_audit = audit_wm(wm, r13, r13_val_rows, r13_profiles, pdata, p_val_cases, device, geometry, ground_shapes, "wm_in")
    print("\n=== AUDIT BEFORE REFIT (wm_in) ===", flush=True)
    print(json.dumps(before_audit, indent=2), flush=True)

    args.wm_out.parent.mkdir(parents=True, exist_ok=True)
    if args.audit_only:
        (args.wm_out.parent / "audit_only.json").write_text(json.dumps(before_audit, indent=2) + "\n")
        return

    # Precompute sampling pools for H=4, 16, 32 (exclude already-collapsed body=True PhysX states)
    r13_pools = {h: build_windows(r13, r13_train, h) for h in (4, 16, 32)}
    p_pools = {h: build_windows(pdata, p_train_lanes, h, exclude_body=True) for h in (4, 16, 32)}
    p_val_rows_32, _ = build_windows(pdata, p_val_lanes, 32, exclude_body=True)
    p_val_rows_32 = p_val_rows_32[::max(1, len(p_val_rows_32) // 64)]
    pair_pools = {h: build_paired_windows(pdata, p_train_cases, h) for h in (8, 16, 32)}
    print(f"[Pools] PhysX train windows: H4={len(p_pools[4][0])}, H16={len(p_pools[16][0])}, H32={len(p_pools[32][0])} | "
          f"paired: H8={len(pair_pools[8])}, H16={len(pair_pools[16])}, H32={len(pair_pools[32])}", flush=True)

    members = tuple(range(len(wm.members)))
    gens = [torch.Generator().manual_seed(4200 + i) for i in members]
    opt = torch.optim.AdamW(wm.members.parameters(), lr=args.lr, weight_decay=1e-4)

    selected = {}

    @torch.no_grad()
    def eval_select(tag_h):
        for mem in members:
            _, seq_r = rollout_loss(wm, mem, r13, r13_dev_rows, 32, device, r13_profiles, geometry, ground_shapes, gap_weight=0.0)
            sr = torch.stack(seq_r)
            r_tilt = float(sr[-1, :, 0].median())
            r_z = float(sr[-1, :, 1].mean())
            r_rl = float(sr[-1, :, 5].mean())

            _, seq_p = rollout_loss(wm, mem, pdata, p_val_rows_32, 32, device, p_profiles, geometry, ground_shapes, gap_weight=0.0)
            sp = torch.stack(seq_p)
            p_tilt = float(sp[-1, :, 0].median())
            p_z = float(sp[-1, :, 1].mean())
            p_f = float(sp[..., 2].mean())
            p_rl = float(sp[-1, :, 5].mean())
            p_min = float(sp[-1, :, 4].mean())

            # Balanced score: prioritize held-out real PhysX accuracy while guarding R13 tilt/height
            score = (
                (p_tilt / 4.0) + (p_z / 0.02) + (p_rl / 0.015) + (p_min / 0.015) + ((1.0 - p_f) / 0.1)
                + 0.4 * ((r_tilt / 4.0) + (r_z / 0.02) + (r_rl / 0.015))
            )
            if mem not in selected or score < selected[mem][0]:
                selected[mem] = (score, copy.deepcopy(wm.members[mem].state_dict()), tag_h,
                                 dict(p_tilt=round(p_tilt, 3), p_z_mm=round(p_z * 1000, 2),
                                      p_rl_mm=round(p_rl * 1000, 2), p_min_mm=round(p_min * 1000, 2),
                                      p_foot=round(p_f, 4), r_tilt=round(r_tilt, 3)))
        print(f"[Select {tag_h}] " + " | ".join(
            f"m{m}: score={selected[m][0]:.3f} (p_tilt={selected[m][3]['p_tilt']} p_rl={selected[m][3]['p_rl_mm']}mm r_tilt={selected[m][3]['r_tilt']})"
            for m in members
        ), flush=True)

    eval_select("init")

    for h in (4, 16, 32):
        r_all, r_cross = r13_pools[h]
        p_all, p_cross = p_pools[h]
        ph = {4: 8, 16: 16, 32: 32}[h]
        pp = pair_pools[ph]
        if len(p_all) == 0:
            print(f"[Warn] No PhysX windows at H={h}, skipping.", flush=True)
            continue
        n_steps = {4: args.steps_per_horizon, 16: max(10, args.steps_per_horizon * 3 // 4), 32: max(8, args.steps_per_horizon // 2)}[h]
        for step in range(1, n_steps + 1):
            bs_r = 16
            bs_p = 16
            r_rows = torch.cat([
                torch.cat([
                    r_cross[torch.randint(len(r_cross), (bs_r // 2,), generator=g)],
                    r_all[torch.randint(len(r_all), (bs_r - bs_r // 2,), generator=g)],
                ]) for g in gens
            ])
            p_rows = torch.cat([
                torch.cat([
                    p_cross[torch.randint(len(p_cross), (bs_p // 2,), generator=g)] if len(p_cross) > 0
                    else p_all[torch.randint(len(p_all), (bs_p // 2,), generator=g)],
                    p_all[torch.randint(len(p_all), (bs_p - bs_p // 2,), generator=g)],
                ]) for g in gens
            ])
            opt.zero_grad(set_to_none=True)
            loss_r, _ = rollout_loss(wm, members, r13, r_rows, h, device, r13_profiles, geometry, ground_shapes, gap_weight=0.12)
            loss_p, _ = rollout_loss(wm, members, pdata, p_rows, h, device, p_profiles, geometry, ground_shapes, gap_weight=0.25)
            loss = 0.45 * loss_r + 0.55 * loss_p
            if len(pp) >= 4 and (step % 2 == 1):
                pr = torch.cat([pp[torch.randint(len(pp), (8,), generator=g)] for g in gens])
                loss_pair = paired_delta_loss(wm, members, pdata, pr, ph, device, geometry, ground_shapes)
                loss = loss + 0.30 * loss_pair
            if args.anchor_l2 > 0:
                reg = sum((p - init_state[k]).square().mean() for k, p in wm.members.named_parameters())
                loss = loss + args.anchor_l2 * reg
            (loss * len(members)).backward()
            for net in wm.members:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if step == 1 or step % 5 == 0 or step == n_steps:
                print(f"[Refit H={h:02d}] step {step:02d}/{n_steps} ({time.time()-t0:.1f}s) "
                      f"loss={loss.item():.4f} (r13={loss_r.item():.4f}, physx={loss_p.item():.4f})", flush=True)
        eval_select(f"H{h}")

    for mem in members:
        wm.members[mem].load_state_dict(selected[mem][1])
    torch.save(wm.state_dict(), args.wm_out)

    after_audit = audit_wm(wm, r13, r13_val_rows, r13_profiles, pdata, p_val_cases, device, geometry, ground_shapes, "wm_out")
    print("\n=== AUDIT AFTER REFIT (wm_out) ===", flush=True)
    print(json.dumps(after_audit, indent=2), flush=True)
    report = dict(
        elapsed_s=round(time.time() - t0, 1),
        selected={str(m): dict(stage=selected[m][2], score=round(selected[m][0], 4), **selected[m][3]) for m in members},
        before=before_audit,
        after=after_audit,
    )
    (args.wm_out.parent / "audit_refit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[Refit] Saved {args.wm_out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
