"""Colab L4 Accelerated WM-Assisted Post-Landing Recovery Training Pipeline (v2).

Upgrades over v1:
1. Exact GPU-accelerated G07 preview (FastGPUStanceRequester + EarlyLateral exact
   skip + JointPreparation early-exit): audited < 1e-6 rad vs exact G07 preview,
   giving 4x-6x faster WM rollouts & BPTT on NVIDIA L4.
2. 40-D Strict-Settling Post-Landing Feedback Teacher (Stage 1, H=96):
   - Breaks RL_calf -1.22 saturation dead zone AND adds right-roll counter-bracing,
     horizontal XY velocity damping (vx/vy), and pitch-rate damping (wy).
   - Differentiable continuous strict-stability duration proxy (soft_run) directly
     optimizes 0.80s continuous strict recovery alongside zero root_low & low body.
3. 2-Round Iterative DAgger Distillation (Stage 2A):
   - Round 1: Distill 40-D teacher closed-loop trajectories into the 6 RECOVERY_NAMES
     tensors with strict airborne + arm + PPO01-clean-success retention.
   - Round 2 (DAgger): Roll out the student policy in the 3-member WM, label its
     visited states with the 40-D teacher, and re-distill to eliminate covariate shift.
4. Multi-Horizon (H=80) Pessimistic 3-Member Ensemble BPTT (Stage 2B):
   - Fine-tunes the 6 RECOVERY_NAMES tensors end-to-end with soft_run strict reward,
     21-surface Go2GroundClearance, wide height lift, and strict airborne/arm locks.
"""
import argparse
import copy
import json
import math
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from quadsmash.control.g07_shared_target_residual_v1 import make_g07_residual_controller
from quadsmash.rl.dynamimic_ground_clearance import Go2GroundClearance, ground_survival
from quadsmash.rl.dynamimic_lagrangian_v1 import mv, rotation
from quadsmash.rl.dynamimic_recovery_wm_v1 import DynaMimicRecoveryWorldModel, local_robot_state
from quadsmash.rl.supermimic_compact_starts import compact_start
from quadsmash.rl.supermimic_full_body_geometry_v1 import FullBodyGeometryV1
from quadsmash.rl.supermimic_g07_memory_preview_v1 import (
    G07MemoryPreviewV1,
    clone_execution_graph,
    pack_planned_execution,
)
from quadsmash.rl.supermimic_physical_capture_v1 import restore_archive_execution
from quadsmash.rl.supermimic_physical_loop_loading_v1 import RECOVERY_NAMES, freeze_execution_modules
from quadsmash.rl.supermimic_physical_observation_v1 import PhysicalPolicyInputs, PhysicalPolicyObservationV1
from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from scripts.train_dynamimic_recovery_bptt import (
    InwardRequestClamp,
    command_context,
    mixed_request,
    released_ball_path,
    root_survival,
)


# ---------------------------------------------------------------------------
# Exact GPU-Accelerated G07 Preview (audited < 1e-6 rad vs exact G07 preview)
# ---------------------------------------------------------------------------

class FastGPUStanceRequester:
    """Exact GPU-batched replica of StanceLegRequest (3x3 box-QP via coordinate descent)."""

    def __init__(self, orig_req, device):
        self.gain = orig_req.gain
        self.horizontal = orig_req.horizontal
        model = orig_req.model
        self.feet_idx = list(orig_req.feet)
        needed = set(self.feet_idx)
        parent_of = {e["child"]: e["parent"] for e in model.edges}
        for f in list(needed):
            cur = f
            while cur in parent_of:
                cur = parent_of[cur]
                needed.add(cur)
        self.edges = []
        for e in model.edges:
            if e["child"] in needed:
                axis = torch.tensor(e["axis"], dtype=torch.float32, device=device)
                ax, ay, az = axis.unbind()
                z0 = torch.zeros_like(ax)
                sk = torch.stack((z0, -az, ay, az, z0, -ax, -ay, ax, z0)).reshape(3, 3)
                self.edges.append(dict(
                    parent=e["parent"],
                    child=e["child"],
                    coord=e["coordinate"],
                    p0=torch.tensor(e["p0"], dtype=torch.float32, device=device),
                    p1=torch.tensor(e["p1"], dtype=torch.float32, device=device),
                    r0=torch.tensor(e["r0"], dtype=torch.float32, device=device),
                    r1t=torch.tensor(e["r1"].T, dtype=torch.float32, device=device),
                    axis=axis,
                    skew=sk,
                ))
        self.eye3 = torch.eye(3, dtype=torch.float32, device=device)
        self.leg_ids = torch.tensor([[i, i + 4, i + 8] for i in range(4)], dtype=torch.long, device=device)

    @torch.no_grad()
    def foot_pos_and_jac(self, q):
        B = len(q)
        pos = {0: torch.zeros((B, 3), device=q.device, dtype=torch.float32)}
        rot = {0: self.eye3.expand(B, 3, 3)}
        j_pos, j_axis = {}, {}
        for e in self.edges:
            p_rot, p_pos = rot[e["parent"]], pos[e["parent"]]
            j_rot = p_rot @ e["r0"]
            c = e["coord"]
            if c is None:
                c_rot = j_rot @ e["r1t"]
            else:
                ang = q[:, c, None, None]
                sk = e["skew"]
                mov = self.eye3 + ang.sin() * sk + (1.0 - ang.cos()) * (sk @ sk)
                c_rot = j_rot @ mov @ e["r1t"]
            off0 = p_rot @ e["p0"]
            off1 = c_rot @ e["p1"]
            pos[e["child"]] = p_pos + off0 - off1
            rot[e["child"]] = c_rot
            if c is not None and c < 12:
                j_pos[c] = p_pos + off0
                j_axis[c] = j_rot @ e["axis"]
        f_pos = torch.stack([pos[fi] for fi in self.feet_idx], dim=1)
        jacs = []
        for f in range(4):
            pf = pos[self.feet_idx[f]]
            cols = [torch.linalg.cross(j_axis[k], pf - j_pos[k], dim=-1) for k in (f, f + 4, f + 8)]
            jacs.append(torch.stack(cols, dim=-1))
        return f_pos, torch.stack(jacs, dim=1)

    @torch.no_grad()
    def request_torch(self, public, defaults, limits, base_target, hit_seen):
        B = len(public)
        up = -public[:, 6:9]
        height = 1.80 - (up * public[:, 760:763]).sum(dim=1)
        contacts = public[:, 57:61] > 0.5
        active = hit_seen & contacts.any(1) & (height >= 0.14) & (up[:, 2] > 0.25) & (self.gain > 0.0)
        result = torch.zeros((B, 12), device=public.device, dtype=torch.float32)
        if not bool(active.any()):
            return result
        u = up / up.norm(dim=1, keepdim=True).clamp_min(1e-8)
        omega = public[:, 3:6].clone()
        omega[:, 2] = 0.0
        fwd = public[:, 763:766]
        fwd = fwd / fwd.norm(dim=1, keepdim=True).clamp_min(1e-12)
        left = torch.linalg.cross(u, fwd, dim=-1)
        left = left / left.norm(dim=1, keepdim=True).clamp_min(1e-12)
        root_R = torch.stack((fwd, left, u), dim=1)
        root_v_world = (root_R @ public[:, :3, None]).squeeze(-1)

        z_unit = torch.tensor([0.0, 0.0, 1.0], device=public.device, dtype=torch.float32).expand(B, 3)
        cross_zu = torch.linalg.cross(z_unit, u, dim=-1)
        settled = (
            (cross_zu.norm(dim=1) <= math.sin(math.radians(5.0)))
            & (omega.norm(dim=1) <= 0.5)
            & (root_v_world[:, :2].norm(dim=1) <= 0.15)
        )
        active = active & (~settled)
        if not bool(active.any()):
            return result

        angle = self.gain * (0.20 * cross_zu - 0.02 * omega)
        angle = angle * (0.08 / angle.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
        trans_w = torch.zeros((B, 3), device=public.device, dtype=torch.float32)
        if self.horizontal:
            trans_w[:, :2] = -self.gain * 0.025 * root_v_world[:, :2]
            trans_w = trans_w * (0.02 / trans_w.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
        trans = (root_R.transpose(1, 2) @ trans_w[:, :, None]).squeeze(-1)

        q = defaults[None] + public[:, 9:27]
        f_pos, J = self.foot_pos_and_jac(q)
        desired = -trans[:, None, :] - torch.linalg.cross(angle[:, None, :].expand(-1, 4, -1), f_pos, dim=-1)

        ids = self.leg_ids
        measured = public[:, 27:39][:, ids]
        base_leg = base_target[:, :12][:, ids]
        lim_lo = limits[:12, 0][ids][None]
        lim_hi = limits[:12, 1][ids][None]
        lower = torch.maximum(
            torch.full_like(measured, -0.15),
            torch.maximum(lim_lo - base_leg, 0.03 * (-30.0 - measured)),
        )
        upper = torch.minimum(
            torch.full_like(measured, 0.15),
            torch.minimum(lim_hi - base_leg, 0.03 * (30.0 - measured)),
        )
        feasible = (lower < upper).all(dim=-1) & contacts & active[:, None]

        H = J.transpose(-1, -2) @ J + (0.03 ** 2) * self.eye3
        g = (J.transpose(-1, -2) @ desired.unsqueeze(-1)).squeeze(-1)
        x = torch.linalg.solve(H, g.unsqueeze(-1)).squeeze(-1).clamp(lower, upper)
        H00, H11, H22 = H[..., 0, 0], H[..., 1, 1], H[..., 2, 2]
        H01, H02, H12 = H[..., 0, 1], H[..., 0, 2], H[..., 1, 2]
        x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
        g0, g1, g2 = g[..., 0], g[..., 1], g[..., 2]
        l0, l1, l2 = lower[..., 0], lower[..., 1], lower[..., 2]
        u0, u1, u2 = upper[..., 0], upper[..., 1], upper[..., 2]
        for _ in range(28):
            x0 = ((g0 - H01 * x1 - H02 * x2) / H00).clamp(l0, u0)
            x1 = ((g1 - H01 * x0 - H12 * x2) / H11).clamp(l1, u1)
            x2 = ((g2 - H02 * x0 - H12 * x1) / H22).clamp(l2, u2)
        x = torch.stack((x0, x1, x2), dim=-1)

        before = desired.norm(dim=-1)
        after = ((J @ x.unsqueeze(-1)).squeeze(-1) - desired).norm(dim=-1)
        ok = feasible & (after <= before + 1e-6)
        x = torch.where(ok.unsqueeze(-1), x, torch.zeros_like(x))
        result[:, 0:4] = x[:, :, 0]
        result[:, 4:8] = x[:, :, 1]
        result[:, 8:12] = x[:, :, 2]
        return result


def patch_g07_branch_fast(branch, fast_req):
    """Patch a cloned execution branch with exact GPU Stance + exact EarlyLateral skip + JointPrep early-exit."""
    cur = branch.base
    while cur is not None:
        nm = type(cur).__name__
        if "StanceRecoveryController" in nm:
            def fast_stance_action(self, observation, default, limits, _freq=fast_req):
                public = observation["policy"]
                base = self.source.action(observation, default, limits)
                if _freq.gain == 0.0:
                    return base
                self.hit_seen = self.hit_seen | (public[:, 773] > 0.5)
                base_target = limits[:, 0] + 0.5 * (base + 1.0) * (limits[:, 1] - limits[:, 0])
                delta = _freq.request_torch(public, default, limits, base_target, self.hit_seen)
                result = base.clone()
                result[:, :12] = (base[:, :12] + 2.0 * delta / (limits[:12, 1] - limits[:12, 0])).clamp(-1.0, 1.0)
                return result
            cur.action = types.MethodType(fast_stance_action, cur)
        elif "EarlyLateralController" in nm:
            orig_el_fn = cur.action.__func__
            def fast_el_action(self, observation, default, limits, _orig_fn=orig_el_fn):
                obs = observation["policy"]
                if self.gain == 0.0:
                    return self.source.action(observation, default, limits)
                tm, ev = obs[:, 775], self.reference.event_time
                env_w = ((tm - self.start) / 0.12).clamp(0.0, 1.0) * ((ev + 0.05 - tm) / 0.10).clamp(0.0, 1.0)
                active = self.valid_plan & (obs[:, 67] > 0.5) & (obs[:, 773] < 0.5) & (env_w > 0.0)
                if not bool(active.any()) and self.plan_cursor >= len(self.reference.logs):
                    base = self.source.action(observation, default, limits)
                    arm_limits = limits[12:]
                    desired = arm_limits[:, 0] + 0.5 * (base[:, 12:] + 1.0) * (arm_limits[:, 1] - arm_limits[:, 0])
                    actual = (default[12:][None] + obs[:, 21:27]).clamp(arm_limits[:, 0], arm_limits[:, 1])
                    bounded = self.rate(desired, actual, tm)
                    result = base.clone()
                    arm_action = (
                        2.0 * (bounded - arm_limits[:, 0]) / (arm_limits[:, 1] - arm_limits[:, 0]) - 1.0
                    ).clamp(-1.0, 1.0)
                    result[:, 12:] = torch.where(self.ever_active[:, None], arm_action, base[:, 12:])
                    return result
                return _orig_fn(self, observation, default, limits)
            cur.action = types.MethodType(fast_el_action, cur)
        cur = getattr(cur, "source", getattr(cur, "base", None))
        if isinstance(cur, torch.Tensor):
            break

    # Patch FullRacketJointPreparation early exit when excess == 0 (bit-exact!)
    jp = branch.base.reference_controller.teacher.joint_preparation
    if jp is not None and not getattr(jp, "_fast_patched", False):
        def fast_jp_forward(self, arm, observation, limits, kinematics, actual_joints=None, post_stroke_mask=None):
            if self.config is None:
                return arm
            lower, upper = limits[:, 0], limits[:, 1]
            original = arm.clamp(lower, upper)
            joints = original.clone()
            forward = observation[:, 763:766]
            observed_hit = observation[:, 773] > 0.5
            post_hit_mask = observed_hit if self.config["protect_post_hit_net_volume"] else None
            maximum_x = self.config["maximum_x_m"]
            lookahead = self.config["lookahead_s"]
            prediction_seconds = None
            if post_stroke_mask is not None and (
                self.config["post_stroke_maximum_x_m"] != maximum_x
                or self.config["post_stroke_lookahead_s"] != lookahead
            ):
                maximum_x = torch.where(
                    post_stroke_mask,
                    original.new_full((len(arm),), self.config["post_stroke_maximum_x_m"]),
                    original.new_full((len(arm),), maximum_x),
                )
                lookahead = torch.where(
                    post_stroke_mask,
                    original.new_full((len(arm),), self.config["post_stroke_lookahead_s"]),
                    original.new_full((len(arm),), lookahead),
                )
                prediction_seconds = lookahead
            observed_x = observed_vx = original_x = None
            if self.config["anticipate_measured_motion"]:
                observed_x, _, _, _, observed_point = self.support_state(
                    actual_joints, observation, kinematics, post_hit_mask, True, prediction_seconds
                )
                observed_velocity = observation[:, :3] + torch.linalg.cross(observation[:, 3:6], observed_point)
                observed_velocity = observed_velocity + observation[:, 51:54] + torch.linalg.cross(
                    observation[:, 54:57], observed_point - observation[:, 45:48]
                )
                observed_vx = (observed_velocity * forward).sum(1)
                original_x = self.support_state(
                    original, observation, kinematics, post_hit_mask, prediction_seconds=prediction_seconds
                )[0]
            for _ in range(self.config["iterations"]):
                x, g, _, _, point = self.support_state(
                    joints, observation, kinematics, post_hit_mask, prediction_seconds=prediction_seconds
                )
                point_velocity = observation[:, :3] + torch.linalg.cross(observation[:, 3:6], point)
                vx = (point_velocity * forward).sum(1)
                if observed_vx is not None:
                    vx = torch.maximum(vx, observed_vx)
                margin = (lookahead * vx.clamp_min(0.0)).clamp_max(self.config["maximum_predictive_margin_m"])
                excess = (x - maximum_x + margin).clamp_min(0.0)
                if observed_x is not None:
                    observed_margin = (lookahead * observed_vx.clamp_min(0.0)).clamp_max(
                        self.config["maximum_predictive_margin_m"]
                    )
                    actual_demand = (observed_x + observed_margin - maximum_x + x - original_x).clamp_min(0.0)
                    excess = torch.maximum(excess, actual_demand)
                if not self.config["protect_post_hit_net_volume"]:
                    excess = torch.where(observed_hit, torch.zeros_like(excess), excess)
                if not bool((excess > 0.0).any()):
                    break
                delta = (-excess[:, None] * g / (g.square().sum(1, keepdim=True) + self.config["damping"] ** 2)).clamp(
                    -0.15, 0.15
                )
                bound = self.config["maximum_joint_delta_rad"]
                candidate = (joints + delta).clamp(torch.maximum(lower, original - bound), torch.minimum(upper, original + bound))
                joints = torch.where((excess > 0.0)[:, None], candidate, joints)
            if not self.config["protect_post_hit_net_volume"]:
                return torch.where(observed_hit[:, None], arm, joints)
            return joints
        jp.forward = types.MethodType(fast_jp_forward, jp)
        jp._fast_patched = True
    return branch


class FastG07PreviewWrapper:
    """Drop-in accelerated G07MemoryPreviewV1 wrapper (zero side effects on native code)."""

    def __init__(self, preview, fast_req):
        self.preview = preview
        self.fast_req = fast_req

    def make_branch(self, memory):
        b = clone_execution_graph(memory, learning=True)
        patch_g07_branch_fast(b, self.fast_req)
        return b

    def step_inplace(self, obs, residual, default, limits, branch):
        return self.preview._advance(obs, residual, default, limits, branch)

    def step_grad(self, obs, residual, default, limits, branch):
        b = clone_execution_graph(branch, learning=True)
        return self.preview._advance(obs, residual, default, limits, b)


# ---------------------------------------------------------------------------
# 40-D Strict-Settling Post-Landing Feedback Teacher
# ---------------------------------------------------------------------------

def post_landing_feedback_40d(obs, height, theta):
    """40-D strictly post-landing, leg-only feedback delta added to raw request.

    Zero modification to arm joints [12:18]; zero modification when airborne.
    theta: (..., 40) reshaped to (..., 10, 4).
    """
    gains = theta.reshape(-1, 10, 4)
    roll = torch.atan2(-obs[:, 7], -obs[:, 8].clamp_max(-1e-4))
    left_roll = ((-roll).relu() / 0.30).clamp_max(1.0)
    right_roll = (roll.relu() / 0.30).clamp_max(1.0)
    left_wx = ((-obs[:, 3]).relu() / 2.0).clamp_max(1.0)
    right_wx = (obs[:, 3].relu() / 2.0).clamp_max(1.0)
    low_h = ((0.28 - height) / 0.16).clamp(0.0, 1.0)
    pitch = (obs[:, 6] / 0.45).clamp(-1.0, 1.0)
    vx = (obs[:, 0] / 0.80).clamp(-1.0, 1.0)
    vy = (obs[:, 1] / 0.80).clamp(-1.0, 1.0)
    wy = (obs[:, 4] / 2.0).clamp(-1.0, 1.0)

    delta = obs.new_zeros((len(obs), 18))
    # 0: constant post-landing desaturation bias [RL_calf, RL_thigh, FR_thigh, FL_calf]
    delta[:, [10, 6, 5, 8]] += gains[:, 0]
    # 1: anti-left-roll bracing [RL_calf, FL_calf, RL_hip, FL_hip]
    delta[:, [10, 8, 2, 0]] += left_roll[:, None] * gains[:, 1]
    # 2: anti-left-roll damping [RL_calf, FL_calf, RL_hip, FL_hip]
    delta[:, [10, 8, 2, 0]] += left_wx[:, None] * gains[:, 2]
    # 3: 4-calf height lift when low [FL_calf, FR_calf, RL_calf, RR_calf]
    delta[:, [8, 9, 10, 11]] += low_h[:, None] * gains[:, 3]
    # 4: 4-thigh height lift when low [FL_thigh, FR_thigh, RL_thigh, RR_thigh]
    delta[:, [4, 5, 6, 7]] += low_h[:, None] * gains[:, 4]
    # 5: pitch balance [RL_thigh, RR_thigh, FL_thigh, FR_thigh]
    delta[:, [6, 7, 4, 5]] += pitch[:, None] * gains[:, 5]
    # 6: right-roll + right-wx counter-bracing [RR_calf, FR_calf, RR_hip, FR_hip]
    delta[:, [11, 9, 3, 1]] += (right_roll + 0.5 * right_wx)[:, None] * gains[:, 6]
    # 7: forward/backward velocity damping (vx -> 4 thighs)
    delta[:, [4, 5, 6, 7]] += vx[:, None] * gains[:, 7]
    # 8: lateral velocity damping (vy -> 4 hips)
    delta[:, [0, 1, 2, 3]] += vy[:, None] * gains[:, 8]
    # 9: pitch-rate damping (wy -> 4 calves)
    delta[:, [8, 9, 10, 11]] += wy[:, None] * gains[:, 9]
    return delta.clamp(-2.5, 2.5)


def build_g07_context(bundle, ctrl, rows_tl, device):
    t0 = bundle["t0"]
    ls = bundle["lane_summary"]
    profiles = torch.tensor(bundle["contract"]["lane_profile"], dtype=torch.long)
    origins_z = bundle["origins"][:, 2]
    branches, sizes, ordered = [], [], []
    unique_ticks = sorted(set(int(r[0]) for r in rows_tl))
    for tk in unique_ticks:
        ids = torch.tensor(sorted(int(r[1]) for r in rows_tl if int(r[0]) == tk), dtype=torch.long)
        mask = torch.zeros(256, dtype=torch.bool)
        mask[ids] = True
        row, _ = compact_start(
            dict(before={}, observation=bundle["g07_obs"][tk], executor_before=bundle["g07"][tk]),
            mask,
            torch.zeros(256, 6),
        )
        branches.append(
            restore_archive_execution(ctrl, row["executor_before"], device=device, array_plan_observations=True)
        )
        sizes.append(len(ids))
        ordered.append(torch.stack((torch.full_like(ids, tk), ids), dim=1))
    tl = torch.cat(ordered, dim=0)
    t_abs, l = tl[:, 0], tl[:, 1]
    t_rel = t_abs - t0
    obs = torch.stack([bundle["g07_obs"][int(tk)][int(ln)] for tk, ln in zip(t_abs.tolist(), l.tolist())], dim=0).to(
        device
    )
    memory = pack_planned_execution(tuple(branches), tuple(sizes))
    return dict(
        rows_tl=tl,
        lanes=l.to(device),
        ticks=t_abs.to(device),
        memory=memory,
        obs=obs,
        physical=bundle["before"][t_rel, l].to(device),
        audit_target=bundle["final_joint_targets"][t_rel, l].to(device),
        release_time=bundle["release_time"][t_rel, l].to(device),
        profile=profiles[l].to(device),
        origin_z=origins_z[l].to(device),
        companion=(l % 2 == 1).to(device),
        held=((l % 16) < 2).to(device),
        clean_relaxed_gt=ls["clean_relaxed"][l].to(device),
        clean_strict_gt=ls["clean_strict"][l].to(device),
        has_body_gt=ls["has_body"][l].to(device),
        root_low_gt=ls["root_low"][l].to(device),
    )


def select_post_landing_rows(bundle):
    t0 = bundle["t0"]
    ls = bundle["lane_summary"]
    g07_ticks = sorted(bundle["g07"].keys())
    has_active = ls["has_active"]
    first_landed = ls["first_landed"]
    first_body = ls["first_body"]
    has_body = ls["has_body"]
    rows = []
    for lane in range(256):
        if not has_active[lane]:
            continue
        fl = int(first_landed[lane])
        cand = [tk for tk in g07_ticks if tk >= fl + 2]
        if not cand:
            continue
        tk = cand[0]
        if has_body[lane] and tk >= int(first_body[lane]):
            earlier = [t for t in g07_ticks if t >= fl and t < int(first_body[lane])]
            if earlier:
                tk = earlier[-1]
            else:
                continue
        if not bool(bundle["active"][tk - t0, lane]):
            continue
        rows.append((tk, lane))
    return rows


def select_mid_recovery_rows(bundle):
    """Additional starts ~0.35s-0.65s after touchdown specifically for strict-hold training."""
    t0 = bundle["t0"]
    ls = bundle["lane_summary"]
    g07_ticks = sorted(bundle["g07"].keys())
    rows = []
    for lane in range(256):
        if not ls["has_active"][lane] or (lane % 16) < 2:
            continue
        fl = int(ls["first_landed"][lane])
        fb = int(ls["first_body"][lane]) if ls["has_body"][lane] else 999999
        cands = [tk for tk in g07_ticks if fl + 28 <= tk <= fl + 75 and tk < fb - 4 and bool(bundle["active"][tk - t0, lane])]
        if cands:
            rows.append((cands[0], lane))
    return rows


@torch.no_grad()
def evaluate_closed_loop_wm(
    starts,
    primary,
    secondary,
    fast_prev,
    wm,
    geometry,
    ground_shapes,
    observer,
    limits,
    horizon=180,
    theta=None,
    record_trajectories=False,
    teacher_label_theta=None,
    ppo_frozen=None,
):
    """Run full 140-tick closed-loop rollout across all 3 WM members using FastG07Preview."""
    obs0 = starts["obs"]
    phys0 = starts["physical"]
    rel0 = starts["release_time"]
    prof0 = starts["profile"]
    oz0 = starts["origin_z"]
    comp0 = starts["companion"]
    mem0 = starts["memory"]

    B = len(obs0)
    q0, v0 = local_robot_state(phys0)
    joint_default = q0[:, 7:] - obs0[:, 9:27]
    default = joint_default[0]
    context0 = command_context(obs0, q0, v0)
    context3 = {
        k: (val.repeat(3, *([1] * (val.ndim - 1))) if torch.is_tensor(val) else val) for k, val in context0.items()
    }
    path = released_ball_path(phys0[:, 49:], horizon)
    present3 = obs0[:, 67].bool().repeat(3)
    all_active3 = torch.ones_like(present3)
    jd3 = joint_default.repeat(3, 1)
    prof3 = prof0.repeat(3)
    oz3 = oz0.repeat(3)
    comp3 = comp0.repeat(3)
    rel3 = rel0.repeat(3)
    rad15 = math.radians(15.0)
    rad25 = math.radians(25.0)
    rl_idx = ground_shapes.left_rear_thigh

    obs3 = obs0.repeat(3, 1)
    q3 = q0.repeat(3, 1)
    v3 = v0.repeat(3, 1)
    elapsed3 = obs3[:, 775].clone()
    history3 = obs3[:, :759].reshape(-1, 11, 69).clone()
    branches = [fast_prev.make_branch(mem0) for _ in range(3)]

    body_fault = torch.zeros(3 * B, dtype=torch.bool, device=obs0.device)
    root_low = torch.zeros(3 * B, dtype=torch.bool, device=obs0.device)
    stable_run = torch.zeros(3 * B, device=obs0.device)
    longest_stable = torch.zeros(3 * B, device=obs0.device)
    relaxed_run = torch.zeros(3 * B, device=obs0.device)
    longest_relaxed = torch.zeros(3 * B, device=obs0.device)
    tail_rp_sum = torch.zeros(3 * B, device=obs0.device)
    tail_qd_sum = torch.zeros(3 * B, device=obs0.device)
    tail_dt1_sum = torch.zeros(3 * B, device=obs0.device)
    tail_dt2_sum = torch.zeros(3 * B, device=obs0.device)
    prev_tgt1_ev = None
    prev_tgt2_ev = None
    tail_count = 0
    min_gap_all = torch.full((3 * B,), 1.0, device=obs0.device)
    min_rl_thigh = torch.full((3 * B,), 1.0, device=obs0.device)
    min_z = torch.full((3 * B,), 1.0, device=obs0.device)
    max_z_post = torch.zeros(3 * B, device=obs0.device)
    rl_calf_unclipped_ticks = torch.zeros(3 * B, device=obs0.device)

    saved_obs, saved_raw_tgt, saved_comp, saved_rel, saved_alive = [], [], [], [], []
    theta3 = theta.expand(3 * B, -1) if theta is not None else None
    label_theta_b = teacher_label_theta.expand(B, -1) if teacher_label_theta is not None else None

    for step in range(horizon):
        raw_req3 = mixed_request(primary, secondary, obs3, comp3, rel3)
        if theta3 is not None:
            z_cur3 = q3[:, 2] + oz3
            raw_req3 = raw_req3 + post_landing_feedback_40d(obs3, z_cur3, theta3)

        if record_trajectories and step < 120 and (step % 2 == 0):
            alive0 = (~body_fault[:B]) & (~root_low[:B])
            saved_obs.append(obs3[:B].cpu())
            if label_theta_b is not None and ppo_frozen is not None:
                # DAgger labeling: query frozen PPO01 + 40D teacher on student's visited states!
                base_p = mixed_request(ppo_frozen, secondary, obs3[:B], comp0, rel0)
                t_raw = base_p + post_landing_feedback_40d(obs3[:B], q3[:B, 2] + oz0, label_theta_b)
                saved_raw_tgt.append(t_raw.cpu())
            else:
                saved_raw_tgt.append(raw_req3[:B].cpu())
            saved_comp.append(comp0.cpu())
            saved_rel.append(rel0.cpu())
            saved_alive.append(alive0.cpu())

        rl_calf_unclipped_ticks += (raw_req3[:, 10] > -1.0).float()
        clipped3 = raw_req3.clamp(-1.0, 1.0)
        tgts, norms = [], []
        for m in range(3):
            sl = slice(m * B, (m + 1) * B)
            cmd, _, _ = fast_prev.step_inplace(obs3[sl], clipped3[sl], default, limits, branches[m])
            tgts.append(cmd.final_joint_targets)
            norms.append(cmd.final_normalized)
        tgt3 = torch.cat(tgts, dim=0)
        norm3 = torch.cat(norms, dim=0)

        q3, v3, aux3 = wm(q3, v3, tgt3, (0, 1, 2), prof3)
        contacts3 = aux3["foot_contact"]

        rot3 = rotation(q3[:, 3:7])
        linear3, angular3 = mv(rot3, v3[:, :3]), mv(rot3, v3[:, 3:6])
        fk3 = geometry(q3[:, 7:], v3[:, 6:], q3[:, :3], q3[:, 3:7], linear3, angular3)
        gaps3 = ground_shapes(fk3["position"], fk3["rotation"])
        step_min_gap = gaps3.amin(dim=-1)
        step_rl_gap = gaps3[:, rl_idx]
        z_world = q3[:, 2] + oz3

        still_clean = (~body_fault) & (~root_low)
        min_gap_all = torch.where(still_clean, torch.minimum(min_gap_all, step_min_gap), min_gap_all)
        min_rl_thigh = torch.where(still_clean, torch.minimum(min_rl_thigh, step_rl_gap), min_rl_thigh)
        min_z = torch.where(still_clean, torch.minimum(min_z, z_world), min_z)
        max_z_post = torch.where(still_clean, torch.maximum(max_z_post, z_world), max_z_post)

        body_fault |= step_min_gap <= 0.001
        root_low |= (z_world < 0.12) & (~body_fault)

        g_b = -rot3[:, 2]
        roll_a = torch.atan2(g_b[:, 1], -g_b[:, 2].clamp_max(-1e-6)).abs()
        pitch_a = torch.asin(g_b[:, 0].clamp(-1.0, 1.0)).abs()
        rp_max3 = torch.maximum(roll_a, pitch_a)
        xy_spd3 = linear3[:, :2].norm(dim=-1)
        ang_spd3 = angular3.norm(dim=-1)
        rp_ang3 = angular3[:, :2].norm(dim=-1)
        all_qd3 = v3[:, 6:].abs().amax(dim=-1)
        leg_qd3 = v3[:, 6:18].abs().amax(dim=-1)

        tilt_ok = rp_max3 <= rad15
        xy_ok = xy_spd3 <= 0.30
        ang_ok = ang_spd3 <= 1.0
        jvel_ok = all_qd3 <= 1.0
        sup_ok = contacts3.amax(dim=-1) >= 0.5
        step_stable = tilt_ok & xy_ok & ang_ok & jvel_ok & sup_ok & (~body_fault) & (~root_low)
        stable_run = torch.where(step_stable, stable_run + 0.01, torch.zeros_like(stable_run))
        longest_stable = torch.maximum(longest_stable, stable_run)

        rel_ok = (
            (rp_max3 <= rad25) & (xy_spd3 <= 0.50) & (rp_ang3 <= 1.5)
            & (leg_qd3 <= 3.0) & ((contacts3 >= 0.5).sum(dim=-1) >= 2)
            & (~body_fault) & (~root_low)
        )
        relaxed_run = torch.where(rel_ok, relaxed_run + 0.01, torch.zeros_like(relaxed_run))
        longest_relaxed = torch.maximum(longest_relaxed, relaxed_run)

        if step >= horizon - 60:
            tail_rp_sum += rp_max3 * (180.0 / math.pi)
            tail_qd_sum += all_qd3
            if prev_tgt1_ev is not None:
                tail_dt1_sum += (tgt3[:, :12] - prev_tgt1_ev).abs().mean(dim=-1) * 1000.0
            if prev_tgt2_ev is not None:
                tail_dt2_sum += (tgt3[:, :12] - 2.0 * prev_tgt1_ev + prev_tgt2_ev).abs().mean(dim=-1) * 1000.0
            tail_count += 1
        prev_tgt2_ev = prev_tgt1_ev
        prev_tgt1_ev = tgt3[:, :12].detach()

        elapsed3 = elapsed3 + 0.01
        ball_p, ball_v = path[step]
        physical3 = PhysicalPolicyInputs(
            root_position_w=q3[:, :3],
            root_quaternion_w=q3[:, 3:7],
            root_link_velocity_w=linear3,
            root_angular_velocity_w=angular3,
            joint_position=q3[:, 7:],
            joint_velocity=v3[:, 6:],
            joint_default=jd3,
            foot_contact=contacts3,
            ball_position_w=ball_p.repeat(3, 1),
            ball_velocity_w=ball_v.repeat(3, 1),
            ball_present=present3,
            airborne=contacts3.amax(-1) < 0.5,
            airborne_seen=all_active3,
            hit_seen=all_active3,
            elapsed_s=elapsed3,
            final_action=norm3,
            **context3,
        )
        obs3, history3 = observer(physical3, history3)

    q_stack = q3[:, :3].unflatten(0, (3, B))
    disagreement = q_stack.var(dim=0, unbiased=False).mean().item()
    member_stats = []
    tail_div = max(1, tail_count)
    for m in range(3):
        sl = slice(m * B, (m + 1) * B)
        clean = (~body_fault[sl]) & (~root_low[sl])
        relaxed = clean & (longest_relaxed[sl] >= 0.40)
        strict = clean & (longest_stable[sl] >= 0.80)
        member_stats.append(dict(
            body=body_fault[sl],
            root_low=root_low[sl],
            clean=clean,
            relaxed=relaxed,
            strict=strict,
            longest_stable=longest_stable[sl],
            tail_rp_deg=tail_rp_sum[sl] / tail_div,
            tail_qd=tail_qd_sum[sl] / tail_div,
            tail_dt1_mrad=tail_dt1_sum[sl] / tail_div,
            tail_dt2_mrad=tail_dt2_sum[sl] / tail_div,
            min_gap_mm=min_gap_all[sl] * 1000.0,
            min_rl_thigh_mm=min_rl_thigh[sl] * 1000.0,
            min_z=min_z[sl],
            max_z=max_z_post[sl],
            rl_unclipped_frac=rl_calf_unclipped_ticks[sl] / horizon,
        ))
    out = dict(members=member_stats, disagreement=disagreement)
    if record_trajectories:
        out["traj"] = dict(
            obs=torch.stack(saved_obs, dim=0),
            raw_tgt=torch.stack(saved_raw_tgt, dim=0),
            comp=torch.stack(saved_comp, dim=0),
            rel=torch.stack(saved_rel, dim=0),
            alive=torch.stack(saved_alive, dim=0),
        )
    return out


def summarize_eval(res, mask, ref_clean=None):
    n = int(mask.sum().item())
    per_m = []
    for st in res["members"]:
        d = dict(
            n=n,
            body=int(st["body"][mask].sum().item()),
            root_low=int(st["root_low"][mask].sum().item()),
            clean=int(st["clean"][mask].sum().item()),
            relaxed=int(st["relaxed"][mask].sum().item()),
            strict=int(st["strict"][mask].sum().item()),
            med_rl_mm=float(st["min_rl_thigh_mm"][mask].median().item()),
            med_min_all_mm=float(st["min_gap_mm"][mask].median().item()),
            med_tail_rp=float(st["tail_rp_deg"][mask].median().item()),
            med_tail_qd=float(st["tail_qd"][mask].median().item()),
            med_tail_dt1=float(st["tail_dt1_mrad"][mask].median().item()),
            med_tail_dt2=float(st["tail_dt2_mrad"][mask].median().item()),
            med_min_z=float(st["min_z"][mask].median().item()),
            med_max_z=float(st["max_z"][mask].median().item()),
            rl_unclipped=float(st["rl_unclipped_frac"][mask].mean().item()),
        )
        if ref_clean is not None:
            ref_m = mask & ref_clean
            d["lost_clean"] = int((ref_m & (~st["clean"])).sum().item())
        per_m.append(d)
    all_clean = (res["members"][0]["clean"] & res["members"][1]["clean"] & res["members"][2]["clean"])[mask]
    all_rel = (res["members"][0]["relaxed"] & res["members"][1]["relaxed"] & res["members"][2]["relaxed"])[mask]
    all_str = (res["members"][0]["strict"] & res["members"][1]["strict"] & res["members"][2]["strict"])[mask]
    return dict(
        n=n,
        worst_body=max(m["body"] for m in per_m),
        worst_root_low=max(m["root_low"] for m in per_m),
        worst_clean=min(m["clean"] for m in per_m),
        worst_relaxed=min(m["relaxed"] for m in per_m),
        worst_strict=min(m["strict"] for m in per_m),
        worst_lost_clean=max(m.get("lost_clean", 0) for m in per_m),
        unanimous_clean=int(all_clean.sum().item()),
        unanimous_relaxed=int(all_rel.sum().item()),
        unanimous_strict=int(all_str.sum().item()),
        mean_med_rl_mm=sum(m["med_rl_mm"] for m in per_m) / 3.0,
        mean_med_min_all_mm=sum(m["med_min_all_mm"] for m in per_m) / 3.0,
        mean_med_tail_rp=sum(m["med_tail_rp"] for m in per_m) / 3.0,
        mean_med_tail_qd=sum(m["med_tail_qd"] for m in per_m) / 3.0,
        mean_med_tail_dt1=sum(m["med_tail_dt1"] for m in per_m) / 3.0,
        mean_med_tail_dt2=sum(m["med_tail_dt2"] for m in per_m) / 3.0,
        mean_med_max_z=sum(m["med_max_z"] for m in per_m) / 3.0,
        rl_unclipped=sum(m["rl_unclipped"] for m in per_m) / 3.0,
        disagreement=res["disagreement"],
        members=per_m,
    )


def wm_fitness(res, train_mask, base_clean_per_m):
    scores = []
    for m_idx, st in enumerate(res["members"]):
        m = train_mask
        body_rate = st["body"][m].float().mean().item()
        low_rate = st["root_low"][m].float().mean().item()
        rel_rate = st["relaxed"][m].float().mean().item()
        str_rate = st["strict"][m].float().mean().item()
        run_mean = st["longest_stable"][m].mean().item()
        rl_margin = (st["min_rl_thigh_mm"][m].clamp(0.0, 90.0) / 90.0).mean().item()
        all_margin = (st["min_gap_mm"][m].clamp(0.0, 45.0) / 45.0).mean().item()
        z_margin = ((st["min_z"][m] - 0.13).clamp(0.0, 0.08) / 0.08).mean().item()
        tail_rp_pen = (st["tail_rp_deg"][m] - 4.0).clamp(0.0, 20.0).mean().item() / 12.0
        tail_qd_pen = (st["tail_qd"][m] - 0.65).clamp(0.0, 2.0).mean().item() / 2.0
        tail_dt2_pen = (st["tail_dt2_mrad"][m] - 5.0).clamp(0.0, 60.0).mean().item() / 35.0
        lost_rate = (m & base_clean_per_m[m_idx] & (~st["clean"])).float().sum().item() / max(
            1, int((m & base_clean_per_m[m_idx]).sum().item())
        )
        s = (
            5.0 * str_rate
            + 2.6 * rel_rate
            + 2.0 * run_mean
            - 4.2 * body_rate
            - 6.0 * low_rate
            - 6.0 * lost_rate
            - 1.4 * tail_rp_pen
            - 0.6 * tail_qd_pen
            - 1.5 * tail_dt2_pen
            + 0.45 * rl_margin
            + 0.90 * all_margin
            + 0.50 * z_margin
        )
        scores.append(s)
    return 0.7 * min(scores) + 0.3 * (sum(scores) / 3.0) - 2.0 * min(res["disagreement"], 0.5)


def compute_strict_step_reward(rot, linear, angular, v, contacts, gaps, z_w, rl_idx, soft_run, rad15_sq, rad12_sq, rad30_sq, fl_mask=None, rl_mask=None):
    """v4 High-Stand FL/RL Knee-Clearance + Strict-Margin Leveling Reward.

    Directly fixes the exact real-PhysX failure discovered in screen48_v3:
    v3 leveled roll by crouching right/front-left legs 10-20mm, causing FL_calf/FL_thigh
    to graze the ground by -0.3 to -0.7mm on otherwise strictly-stable episodes!
    v4 enforces hard clearance floors on ALL 21 colliders (>=32mm), FL knee (>=45mm),
    RL knee (>=65mm), and root height z_w (>=0.19m), forcing the policy to level roll
    by PUSHING LEFT LEGS UP rather than squatting down!
    """
    g_b = -rot[:, 2]
    roll_s = torch.atan2(g_b[:, 1], -g_b[:, 2].clamp_max(-1e-6))
    pitch_s = torch.asin(g_b[:, 0].clamp(-0.9999, 0.9999))
    roll_abs = roll_s.abs()
    pitch_abs = pitch_s.abs()
    rp_max = torch.maximum(roll_abs, pitch_abs)
    # Exact StanceLegRequest total tilt angle arccos(up_z) — shutoff cliff is at <= 5.0 deg!
    tilt_total = torch.acos((-g_b[:, 2]).clamp(-0.99999, 0.99999))

    xy_spd = linear[:, :2].norm(dim=-1)
    omg = angular.norm(dim=-1)
    j_abs = v[:, 6:].abs()
    soft_max_j_spd = torch.logsumexp(j_abs * 6.0, dim=-1) / 6.0
    sup = contacts.mean(dim=-1)

    all_min_gap = gaps.amin(dim=-1)
    rl_gap = gaps[:, rl_mask].amin(dim=-1) if rl_mask is not None else gaps[:, rl_idx]
    fl_gap = gaps[:, fl_mask].amin(dim=-1) if fl_mask is not None else all_min_gap

    height_ramp = ((z_w - 0.14) / 0.16).clamp(0.0, 1.0)
    rl_gap_term = (rl_gap / 0.085).clamp(0.0, 1.0)
    fl_gap_term = (fl_gap / 0.065).clamp(0.0, 1.0)
    min_gap_term = (all_min_gap / 0.045).clamp(0.0, 1.0)
    still_gate = ((z_w - 0.16) / 0.06).clamp(0.25, 1.0)

    # Physically achievable anti-crouch & thigh clearance walls (force leveling UP, never crouching!)
    z_floor_wall = (0.160 - z_w).relu() / 0.035
    all_gap_wall = (0.015 - all_min_gap).relu() / 0.015
    fl_gap_wall = (0.036 - fl_gap).relu() / 0.036
    rl_gap_wall = (0.056 - rl_gap).relu() / 0.056

    rad9_5 = math.radians(9.5)
    rad8_5 = math.radians(8.5)
    rad13 = math.radians(13.0)
    rad20 = math.radians(20.0)
    rad5 = math.radians(5.0)
    rad4_2 = math.radians(4.2)
    rad3_5 = math.radians(3.5)

    # Strict-margin continuous stability gate (requires safe clearance >= 10mm)
    safe_clear = torch.sigmoid((all_min_gap - 0.010) / 0.004)
    stable = (
        safe_clear
        * torch.sigmoid((rad13 - rp_max) / math.radians(1.6))
        * torch.sigmoid((0.26 - xy_spd) / 0.04)
        * torch.sigmoid((0.88 - omg) / 0.12)
        * torch.sigmoid((0.85 - soft_max_j_spd) / 0.12)
        * (1.0 - (1.0 - contacts).prod(dim=-1))
    )
    next_soft_run = stable * (soft_run + 0.01)

    # Pull total tilt ALL THE WAY BELOW 5.0 deg to shut off StanceLegRequest's 50 Hz sawtooth!
    # Also directly suppress the measured V26a nose-down (+9.2 deg) & left-down (-10.1 deg) static bias!
    rp_wall = (rp_max - rad9_5).relu() / math.radians(5.5)
    roll_wall = (roll_abs - rad8_5).relu() / math.radians(6.5)
    tilt5_wall = (tilt_total - rad4_2).relu() / rad5
    nose_down_wall = (pitch_s - rad3_5).relu() / rad5
    left_down_wall = (-roll_s - rad3_5).relu() / rad5
    stance_shutoff_bonus = safe_clear * torch.sigmoid((math.radians(4.8) - tilt_total) / math.radians(1.6))
    qd_wall = (soft_max_j_spd - 0.65).relu()

    step_r = (
        0.05
        + 0.10 * torch.exp(-(rp_max / rad20).square())
        + 0.24 * torch.exp(-(rp_max / rad9_5).square())
        + 0.38 * torch.exp(-(tilt_total / rad5).square())
        + 0.45 * stance_shutoff_bonus
        - 0.40 * rp_wall
        - 0.26 * roll_wall
        - 0.65 * tilt5_wall
        - 0.30 * nose_down_wall
        - 0.30 * left_down_wall
        + 0.15 * height_ramp
        + 0.13 * rl_gap_term
        + 0.12 * fl_gap_term
        + 0.12 * min_gap_term
        - 0.50 * z_floor_wall
        - 0.70 * all_gap_wall
        - 0.48 * fl_gap_wall
        - 0.38 * rl_gap_wall
        + 0.04 * sup
        + 0.14 * still_gate * torch.exp(-(soft_max_j_spd / 0.68).square())
        - 0.22 * still_gate * qd_wall
        + 0.08 * torch.exp(-(xy_spd / 0.25).square())
        + 0.08 * torch.exp(-(omg / 0.85).square())
        + 0.35 * stable
        + 0.68 * stable * (next_soft_run / 0.80).clamp_max(1.5)
    )
    return step_r, next_soft_run


def run_stage1_diff40d(
    bundle,
    ctrl,
    starts,
    primary,
    secondary,
    fast_prev,
    wm,
    geometry,
    ground_shapes,
    observer,
    limits,
    base_res,
    updates=36,
    horizon=96,
    batch_size=64,
    lr=0.05,
    output_dir=None,
):
    """Optimize 40-D strict-settling leg-only feedback gains via accelerated 3-member BPTT."""
    device = starts["obs"].device
    train_idx = (~starts["held"]).nonzero().flatten()
    train_mask = ~starts["held"]
    held_mask = starts["held"]
    base_clean_per_m = [st["clean"].clone() for st in base_res["members"]]
    base_fit = wm_fitness(base_res, train_mask, base_clean_per_m)
    print(f"[Stage1-Diff40D] Baseline PPO01 WM fitness={base_fit:.4f}", flush=True)

    # Smart physically motivated init (informed by Run02 upd12: RL_calf bias ~0.45-0.55)
    theta = torch.zeros(40, device=device)
    theta[0] = 0.50   # RL_calf constant lift (breaks -1.22 clip without over-tipping!)
    theta[1] = 0.10   # RL_thigh slight extension
    theta[4] = 0.30   # RL_calf when rolling left
    theta[14] = 0.30  # RL_calf when low height
    theta = nn.Parameter(theta)
    opt = torch.optim.Adam([theta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=lr * 0.12)

    best_theta = theta.detach().clone()
    best_res = evaluate_closed_loop_wm(
        starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits,
        horizon=180, theta=best_theta,
    )
    best_fit = wm_fitness(best_res, train_mask, base_clean_per_m)
    tr0 = summarize_eval(best_res, train_mask, starts["clean_relaxed_gt"])
    he0 = summarize_eval(best_res, held_mask, starts["clean_relaxed_gt"])
    print(
        f"[Stage1-Diff40D] Init seed fit={best_fit:.4f} | "
        f"TRAIN worst(body={tr0['worst_body']}, low={tr0['worst_root_low']}, rel={tr0['worst_relaxed']}, str={tr0['worst_strict']}, lost={tr0['worst_lost_clean']}, rl_mm={tr0['mean_med_rl_mm']:.0f}) | "
        f"HELD worst(body={he0['worst_body']}/{he0['n']}, rel={he0['worst_relaxed']}, str={he0['worst_strict']}, rl_mm={he0['mean_med_rl_mm']:.0f})",
        flush=True,
    )
    if base_fit > best_fit:
        best_fit = base_fit
        best_theta = torch.zeros(40, device=device)
        best_res = base_res

    rng = torch.Generator(device=device).manual_seed(20261129)
    fail_tr = train_idx[(starts["has_body_gt"][train_idx] | starts["root_low_gt"][train_idx])]
    clean_tr = train_idx[~(starts["has_body_gt"][train_idx] | starts["root_low_gt"][train_idx])]
    rad15_sq = math.radians(15.0) ** 2
    rad12_sq = math.radians(12.0) ** 2
    rad30_sq = math.radians(30.0) ** 2
    rl_idx = ground_shapes.left_rear_thigh
    fl_mask = torch.tensor([n == "FL_thigh" for n in ground_shapes.names], device=device)
    rl_mask = torch.tensor([n == "RL_thigh" for n in ground_shapes.names], device=device)

    for p in primary.parameters():
        p.requires_grad_(False)

    for upd in range(1, updates + 1):
        t_u = time.time()
        n_fail = min(int(batch_size * 0.70), len(fail_tr))
        n_clean = min(batch_size - n_fail, len(clean_tr))
        s_f = fail_tr[torch.randperm(len(fail_tr), device=device, generator=rng)[:n_fail]]
        s_c = clean_tr[torch.randperm(len(clean_tr), device=device, generator=rng)[:n_clean]]
        sub = torch.cat((s_f, s_c), dim=0)
        sub_rows = [tuple(starts["rows_tl"][int(i)].tolist()) for i in sub.cpu().tolist()]
        sub_ctx = build_g07_context(bundle, ctrl, sub_rows, device)
        branch = fast_prev.make_branch(sub_ctx["memory"])

        obs = sub_ctx["obs"].clone()
        phys = sub_ctx["physical"]
        rel = sub_ctx["release_time"]
        prof = sub_ctx["profile"]
        oz = sub_ctx["origin_z"]
        comp = sub_ctx["companion"]
        is_clean_gt = sub_ctx["clean_relaxed_gt"]

        q, v = local_robot_state(phys)
        joint_default = q[:, 7:] - obs[:, 9:27]
        default = joint_default[0]
        ctx = command_context(obs, q, v)
        path = released_ball_path(phys[:, 49:], horizon)
        present = obs[:, 67].bool()
        all_active = torch.ones_like(present)
        elapsed = obs[:, 775].clone()
        history = obs[:, :759].reshape(-1, 11, 69).clone()

        member = (upd - 1) % 3
        root_alive = q.new_ones(len(sub))
        body_alive = q.new_ones(len(sub))
        survival = q.new_ones(len(sub))
        soft_run = q.new_zeros(len(sub))
        total_rew = q.new_zeros(len(sub))
        disagree = q.new_zeros(())
        discount = 1.0

        def body_step(q_in, v_in, cmd_tgt):
            idx3 = (member, (member + 1) % 3, (member + 2) % 3)
            aq, av, aux = wm(
                q_in.repeat(3, 1), v_in.repeat(3, 1), cmd_tgt.repeat(3, 1),
                idx3, prof.repeat(3),
            )
            ens = torch.cat((aq, av), dim=-1).unflatten(0, (3, len(q_in)))
            var = ens.var(dim=0, unbiased=False).mean()
            return aq[:len(q_in)], av[:len(q_in)], aux["foot_contact"][:len(q_in)], var

        for step in range(horizon):
            with torch.no_grad():
                base_raw = mixed_request(primary, secondary, obs, comp, rel)
            z_cur = q[:, 2] + oz
            delta = post_landing_feedback_40d(obs, z_cur, theta.expand(len(sub), -1))
            raw_req = base_raw + delta
            clipped = InwardRequestClamp.apply(raw_req)
            cmd, branch, _ = fast_prev.step_grad(obs, clipped, default, limits, branch)
            q, v, contacts, var = checkpoint(body_step, q, v, cmd.final_joint_targets, use_reentrant=False)
            disagree = disagree + var / horizon

            rot = rotation(q[:, 3:7])
            linear, angular = mv(rot, v[:, :3]), mv(rot, v[:, 3:6])
            fk = geometry(q[:, 7:], v[:, 6:], q[:, :3], q[:, 3:7], linear, angular)
            gaps = ground_shapes(fk["position"], fk["rotation"])
            z_w = q[:, 2] + oz

            root_alive = root_survival(root_alive, z_w)
            body_alive = ground_survival(body_alive, gaps)
            next_surv = root_alive * body_alive

            step_r, soft_run = compute_strict_step_reward(
                rot, linear, angular, v, contacts, gaps, z_w, rl_idx, soft_run, rad15_sq, rad12_sq, rad30_sq,
                fl_mask=fl_mask, rl_mask=rl_mask,
            )
            fall_w = torch.where(is_clean_gt, 28.0, 12.0)
            fall_drop = (survival - next_surv).clamp_min(0.0)
            total_rew = total_rew + discount * (next_surv * step_r - fall_w * fall_drop)
            survival = next_surv
            discount *= 0.996

            elapsed = elapsed + 0.01
            ball_p, ball_v = path[step]
            physical = PhysicalPolicyInputs(
                root_position_w=q[:, :3],
                root_quaternion_w=q[:, 3:7],
                root_link_velocity_w=linear,
                root_angular_velocity_w=angular,
                joint_position=q[:, 7:],
                joint_velocity=v[:, 6:],
                joint_default=joint_default,
                foot_contact=contacts,
                ball_position_w=ball_p,
                ball_velocity_w=ball_v,
                ball_present=present,
                airborne=contacts.amax(-1) < 0.5,
                airborne_seen=all_active,
                hit_seen=all_active,
                elapsed_s=elapsed,
                final_action=cmd.final_normalized,
                **ctx,
            )
            obs, history = observer(physical, history)

        reg = 0.015 * theta.square().mean()
        loss = -total_rew.mean() + 1.5 * disagree + reg
        opt.zero_grad()
        loss.backward()
        gn = nn.utils.clip_grad_norm_([theta], 2.0).item()
        opt.step()
        with torch.no_grad():
            theta.clamp_(-2.5, 2.5)
        sched.step()

        if upd % 6 == 0 or upd == updates:
            ev = evaluate_closed_loop_wm(
                starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits,
                horizon=180, theta=theta.detach(),
            )
            fit = wm_fitness(ev, train_mask, base_clean_per_m)
            tr = summarize_eval(ev, train_mask, starts["clean_relaxed_gt"])
            he = summarize_eval(ev, held_mask, starts["clean_relaxed_gt"])
            mark = ""
            if fit > best_fit:
                best_fit = fit
                best_theta = theta.detach().clone()
                best_res = ev
                mark = " *BEST*"
                if output_dir is not None:
                    torch.save({"theta": best_theta.cpu(), "fitness": best_fit, "upd": upd}, output_dir / "stage1_diff40d_theta.pt")
            print(
                f"[Stage1-Diff40D] upd {upd:02d}/{updates} ({time.time()-t_u:.1f}s) gn={gn:.2f} fit={fit:.4f}{mark} | "
                f"TRAIN worst(body={tr['worst_body']}, low={tr['worst_root_low']}, rel={tr['worst_relaxed']}, str={tr['worst_strict']}, lost={tr['worst_lost_clean']}, rl_mm={tr['mean_med_rl_mm']:.0f}) | "
                f"HELD worst(body={he['worst_body']}/{he['n']}, rel={he['worst_relaxed']}, str={he['worst_strict']}, rl_mm={he['mean_med_rl_mm']:.0f})",
                flush=True,
            )
        else:
            print(
                f"[Stage1-Diff40D] upd {upd:02d}/{updates} ({time.time()-t_u:.1f}s) loss={loss.item():.2f} gn={gn:.2f} "
                f"run={soft_run.mean().item():.2f}s th0={theta[0].item():+.2f}",
                flush=True,
            )

    return best_theta, best_fit, best_res


def build_retention_tensors(bundle, primary, secondary, device):
    with torch.no_grad():
        def encode(obs_h, lane_s, rel_t):
            obs = obs_h.float().to(device)
            comp = (lane_s.to(device) % 2 == 1)
            rel = rel_t.to(device)
            raw = []
            for idx in torch.arange(len(obs), device=device).split(1024):
                raw.append(mixed_request(primary, secondary, obs[idx], comp[idx], rel[idx]))
            return obs, comp, rel, torch.cat(raw, dim=0)

        air_tr = (bundle["air_lane"] % 16) >= 2
        succ_tr = (bundle["succ_lane"] % 16) >= 2
        air = encode(bundle["air_obs"][air_tr], bundle["air_lane"][air_tr], bundle["air_rel"][air_tr])
        succ = encode(bundle["succ_obs"][succ_tr], bundle["succ_lane"][succ_tr], bundle["succ_rel"][succ_tr])
        air_he = encode(bundle["air_obs"][~air_tr], bundle["air_lane"][~air_tr], bundle["air_rel"][~air_tr])
    return dict(air=air, succ=succ, air_held=air_he)


def distill_dagger_to_head(
    starts,
    primary,
    secondary,
    fast_prev,
    wm,
    geometry,
    ground_shapes,
    observer,
    limits,
    ret_data,
    best_theta,
    base_res,
    ppo01_state,
    steps_r1=900,
    steps_r2=700,
    lr=3e-4,
):
    """2-Round Iterative DAgger Distillation into the 6 RECOVERY_NAMES tensors."""
    device = starts["obs"].device
    train_mask = ~starts["held"]
    held_mask = starts["held"]

    for p in primary.parameters():
        p.requires_grad_(False)
    ppo_frozen = copy.deepcopy(primary).eval()
    ppo_frozen.load_state_dict(ppo01_state, strict=True)

    print("[Stage2A-DAgger R1] Recording 40-D teacher closed-loop trajectories...", flush=True)
    teach_res = evaluate_closed_loop_wm(
        starts, ppo_frozen, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits,
        horizon=180, theta=best_theta, record_trajectories=True,
    )
    m0, m1, m2 = teach_res["members"]
    teach_good = ((m0["clean"].int() + m1["clean"].int() + m2["clean"].int()) >= 2) & train_mask
    teach_str = ((m0["strict"].int() + m1["strict"].int() + m2["strict"].int()) >= 2) & train_mask
    base_bad = (~(base_res["members"][0]["clean"] & base_res["members"][1]["clean"])) & train_mask
    rescued = teach_good & base_bad
    print(
        f"[Stage2A-DAgger R1] teach_good={int(teach_good.sum())}/{int(train_mask.sum())}, "
        f"newly_rescued={int(rescued.sum())}, strict_lanes={int(teach_str.sum())}",
        flush=True,
    )

    def extract_samples(traj, lane_mask, resc_mask, str_mask):
        T, B = traj["alive"].shape
        sel = lane_mask.cpu()[None, :].expand(T, B) & traj["alive"]
        st_idx, sb_idx = sel.nonzero().T
        o = traj["obs"][st_idx, sb_idx].to(device)
        t = traj["raw_tgt"][st_idx, sb_idx].to(device)
        c = traj["comp"][st_idx, sb_idx].to(device)
        r = traj["rel"][st_idx, sb_idx].to(device)
        w = torch.ones(len(o), device=device)
        w = torch.where(resc_mask.cpu()[sb_idx].to(device), w * 2.5, w)
        w = torch.where(str_mask.cpu()[sb_idx].to(device), w * 2.0, w)
        with torch.no_grad():
            arm = []
            for ix in torch.arange(len(o), device=device).split(1024):
                arm.append(mixed_request(ppo_frozen, secondary, o[ix], c[ix], r[ix])[:, 12:])
            arm = torch.cat(arm, dim=0)
        return o, t, c, r, w, arm

    obs_t, tgt_t, comp_t, rel_t, w_t, arm_t = extract_samples(teach_res["traj"], teach_good, rescued, teach_str)
    print(f"[Stage2A-DAgger R1] Samples={len(obs_t)}", flush=True)

    params = [p for n, p in primary.named_parameters() if n in RECOVERY_NAMES]
    for n, p in primary.named_parameters():
        p.requires_grad_(n in RECOVERY_NAMES)
    air_obs, air_comp, air_rel, air_raw = ret_data["air"]
    succ_obs, succ_comp, succ_rel, succ_raw = ret_data["succ"]

    def train_supervised(o, t, c, r, w, arm_ref, n_steps, cur_lr, tag):
        opt = torch.optim.AdamW(params, lr=cur_lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=cur_lr * 0.1)
        for step in range(1, n_steps + 1):
            i_t = torch.randint(len(o), (256,), device=device)
            i_a = torch.randint(len(air_obs), (256,), device=device)
            i_s = torch.randint(len(succ_obs), (256,), device=device)
            pred_t = mixed_request(primary, secondary, o[i_t], c[i_t], r[i_t])
            pred_a = mixed_request(primary, secondary, air_obs[i_a], air_comp[i_a], air_rel[i_a])
            pred_s = mixed_request(primary, secondary, succ_obs[i_s], succ_comp[i_s], succ_rel[i_s])
            loss_teach = ((pred_t[:, :12] - t[i_t, :12]).square().mean(dim=-1) * w[i_t]).mean()
            loss_arm = (pred_t[:, 12:] - arm_ref[i_t]).square().mean()
            loss_air = (pred_a - air_raw[i_a]).square().mean()
            loss_succ = (pred_s - succ_raw[i_s]).square().mean()
            loss = 3.0 * loss_teach + 15.0 * loss_air + 6.5 * loss_succ + 20.0 * loss_arm
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step % max(1, n_steps // 3) == 0 or step == n_steps:
                print(
                    f"[{tag}] step {step:03d}/{n_steps}: teach={loss_teach.item():.5f} "
                    f"air={loss_air.item():.6f} succ={loss_succ.item():.5f} arm={loss_arm.item():.6f}",
                    flush=True,
                )

    train_supervised(obs_t, tgt_t, comp_t, rel_t, w_t, arm_t, steps_r1, lr, "Stage2A-R1")

    # Round 2 (DAgger!): Roll out student policy in WM and query 40-D teacher on student's states!
    print("[Stage2A-DAgger R2] Rolling out Round-1 student in 3-member WM & labeling with 40-D teacher...", flush=True)
    r1_res = evaluate_closed_loop_wm(
        starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits,
        horizon=180, record_trajectories=True, teacher_label_theta=best_theta, ppo_frozen=ppo_frozen,
    )
    r1_tr = summarize_eval(r1_res, train_mask, starts["clean_relaxed_gt"])
    r1_he = summarize_eval(r1_res, held_mask, starts["clean_relaxed_gt"])
    print(
        f"[Stage2A-R1 Eval] TRAIN worst(body={r1_tr['worst_body']}, low={r1_tr['worst_root_low']}, rel={r1_tr['worst_relaxed']}, str={r1_tr['worst_strict']}, lost={r1_tr['worst_lost_clean']}, rl_mm={r1_tr['mean_med_rl_mm']:.0f}) | "
        f"HELD worst(body={r1_he['worst_body']}/{r1_he['n']}, rel={r1_he['worst_relaxed']}, str={r1_he['worst_strict']}, rl_mm={r1_he['mean_med_rl_mm']:.0f})",
        flush=True,
    )
    o2, t2, c2, r2, w2, arm2 = extract_samples(r1_res["traj"], teach_good, rescued, teach_str)
    obs_all = torch.cat((obs_t, o2), dim=0)
    tgt_all = torch.cat((tgt_t, t2), dim=0)
    comp_all = torch.cat((comp_t, c2), dim=0)
    rel_all = torch.cat((rel_t, r2), dim=0)
    w_all = torch.cat((w_t, w2 * 1.5), dim=0)
    arm_all = torch.cat((arm_t, arm2), dim=0)
    print(f"[Stage2A-DAgger R2] Aggregated samples={len(obs_all)} (R1={len(obs_t)}, R2={len(o2)})", flush=True)
    train_supervised(obs_all, tgt_all, comp_all, rel_all, w_all, arm_all, steps_r2, lr * 0.6, "Stage2A-R2")

    with torch.no_grad():
        ah_o, ah_c, ah_r, ah_raw = ret_data["air_held"]
        pred_ah = mixed_request(primary, secondary, ah_o, ah_c, ah_r)
        air_drift_rms = (pred_ah.clamp(-1, 1) - ah_raw.clamp(-1, 1)).square().mean().sqrt().item()
        arm_drift_rms = (pred_ah[:, 12:].clamp(-1, 1) - ah_raw[:, 12:].clamp(-1, 1)).square().mean().sqrt().item()
        print(f"[Stage2A-DAgger] Held airborne clipped drift RMS={air_drift_rms:.5f}, arm={arm_drift_rms:.5f}", flush=True)


def run_stage2b_pessimistic_bptt(
    bundle,
    ctrl,
    starts,
    primary,
    secondary,
    fast_prev,
    wm,
    geometry,
    ground_shapes,
    observer,
    limits,
    ret_data,
    base_res,
    ppo01_state,
    updates=36,
    horizon=80,
    batch_size=64,
    lr=5e-5,
    base_ckpt_path=None,
    output_dir=None,
    ppo_frozen=None,
    sawtooth_w2=32.0,
    sawtooth_w1=10.0,
):
    """Multi-Horizon (H=80) Post-Landing Pessimistic 3-Member Ensemble BPTT with soft_run strict reward."""
    device = starts["obs"].device
    train_idx = (~starts["held"]).nonzero().flatten()
    train_mask = ~starts["held"]
    held_mask = starts["held"]
    base_clean_per_m = [st["clean"].clone() for st in base_res["members"]]

    params = [p for n, p in primary.named_parameters() if n in RECOVERY_NAMES]
    for n, p in primary.named_parameters():
        p.requires_grad_(n in RECOVERY_NAMES)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=lr * 0.2)

    air_obs, air_comp, air_rel, air_raw = ret_data["air"]
    succ_obs, succ_comp, succ_rel, succ_raw = ret_data["succ"]

    best_state = copy.deepcopy(primary.state_dict())
    cur_res = evaluate_closed_loop_wm(
        starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits, horizon=180
    )
    best_fit = wm_fitness(cur_res, train_mask, base_clean_per_m)
    best_res = cur_res
    tr0 = summarize_eval(cur_res, train_mask, starts["clean_relaxed_gt"])
    he0 = summarize_eval(cur_res, held_mask, starts["clean_relaxed_gt"])
    print(
        f"[Stage2B-BPTT] Start (post-DAgger) fit={best_fit:.4f} | "
        f"TRAIN worst(body={tr0['worst_body']}, low={tr0['worst_root_low']}, rel={tr0['worst_relaxed']}, str={tr0['worst_strict']}, lost={tr0['worst_lost_clean']}, rl_mm={tr0['mean_med_rl_mm']:.0f}) | "
        f"HELD worst(body={he0['worst_body']}/{he0['n']}, rel={he0['worst_relaxed']}, str={he0['worst_strict']}, rl_mm={he0['mean_med_rl_mm']:.0f})",
        flush=True,
    )

    for p in primary.parameters():
        p.requires_grad_(False)
    assert ppo_frozen is not None
    ppo_frozen.load_state_dict(ppo01_state, strict=True)
    ppo_frozen.requires_grad_(False).eval()
    for n, p in primary.named_parameters():
        p.requires_grad_(n in RECOVERY_NAMES)
    params = [p for n, p in primary.named_parameters() if n in RECOVERY_NAMES]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=lr * 0.2)
    leg_saw_w = torch.tensor([1.0]*8 + [1.6]*4, dtype=torch.float32, device=device)

    rng = torch.Generator(device=device).manual_seed(9921)
    rad15_sq = math.radians(15.0) ** 2
    rad12_sq = math.radians(12.0) ** 2
    rad30_sq = math.radians(30.0) ** 2
    rl_idx = ground_shapes.left_rear_thigh
    fl_mask = torch.tensor([n == "FL_thigh" for n in ground_shapes.names], device=device)
    rl_mask = torch.tensor([n == "RL_thigh" for n in ground_shapes.names], device=device)

    fail_tr = train_idx[(starts["has_body_gt"][train_idx] | starts["root_low_gt"][train_idx])]
    clean_tr = train_idx[~(starts["has_body_gt"][train_idx] | starts["root_low_gt"][train_idx])]

    for upd in range(1, updates + 1):
        t_u = time.time()
        n_fail = min(int(batch_size * 0.70), len(fail_tr))
        n_clean = min(batch_size - n_fail, len(clean_tr))
        s_f = fail_tr[torch.randperm(len(fail_tr), device=device, generator=rng)[:n_fail]]
        s_c = clean_tr[torch.randperm(len(clean_tr), device=device, generator=rng)[:n_clean]]
        sub = torch.cat((s_f, s_c), dim=0)
        sub_rows = [tuple(starts["rows_tl"][int(i)].tolist()) for i in sub.cpu().tolist()]
        sub_ctx = build_g07_context(bundle, ctrl, sub_rows, device)
        branch = fast_prev.make_branch(sub_ctx["memory"])

        obs = sub_ctx["obs"].clone()
        phys = sub_ctx["physical"]
        rel = sub_ctx["release_time"]
        prof = sub_ctx["profile"]
        oz = sub_ctx["origin_z"]
        comp = sub_ctx["companion"]
        is_clean_gt = sub_ctx["clean_relaxed_gt"]

        q, v = local_robot_state(phys)
        joint_default = q[:, 7:] - obs[:, 9:27]
        default = joint_default[0]
        ctx = command_context(obs, q, v)
        path = released_ball_path(phys[:, 49:], horizon)
        present = obs[:, 67].bool()
        all_active = torch.ones_like(present)
        elapsed = obs[:, 775].clone()
        history = obs[:, :759].reshape(-1, 11, 69).clone()

        member = (upd - 1) % 3
        root_alive = q.new_ones(len(sub))
        body_alive = q.new_ones(len(sub))
        survival = q.new_ones(len(sub))
        soft_run = q.new_zeros(len(sub))
        total_rew = q.new_zeros(len(sub))
        disagree = q.new_zeros(())
        arm_pen = q.new_zeros(())
        sat_pen = q.new_zeros(())
        prev_tgt1 = None
        prev_tgt2 = None
        discount = 1.0

        def body_step(q_in, v_in, cmd_tgt):
            idx3 = (member, (member + 1) % 3, (member + 2) % 3)
            aq, av, aux = wm(
                q_in.repeat(3, 1), v_in.repeat(3, 1), cmd_tgt.repeat(3, 1),
                idx3, prof.repeat(3),
            )
            ens = torch.cat((aq, av), dim=-1).unflatten(0, (3, len(q_in)))
            var = ens.var(dim=0, unbiased=False).mean()
            return aq[:len(q_in)], av[:len(q_in)], aux["foot_contact"][:len(q_in)], var

        for step in range(horizon):
            raw_req = mixed_request(primary, secondary, obs, comp, rel)
            with torch.no_grad():
                ref_arm = mixed_request(ppo_frozen, secondary, obs, comp, rel)[:, 12:]
            arm_pen = arm_pen + (raw_req[:, 12:] - ref_arm).square().mean() / horizon
            sat_pen = sat_pen + 0.04 * (raw_req[:, :12].abs() - 0.92).relu().square().mean() / horizon
            clipped = InwardRequestClamp.apply(raw_req)
            cmd, branch, _ = fast_prev.step_grad(obs, clipped, default, limits, branch)
            cur_tgt_leg = cmd.final_joint_targets[:, :12]
            saw_step_pen = q.new_zeros(len(sub))
            if step >= 18 and prev_tgt1 is not None:
                dt1 = cur_tgt_leg - prev_tgt1
                saw_step_pen = saw_step_pen + sawtooth_w1 * (dt1.square() * leg_saw_w).mean(dim=-1)
                if prev_tgt2 is not None:
                    dt2 = cur_tgt_leg - 2.0 * prev_tgt1 + prev_tgt2
                    saw_step_pen = saw_step_pen + sawtooth_w2 * (dt2.square() * leg_saw_w).mean(dim=-1)
            prev_tgt2 = prev_tgt1
            prev_tgt1 = cur_tgt_leg
            q, v, contacts, var = checkpoint(body_step, q, v, cmd.final_joint_targets, use_reentrant=False)
            disagree = disagree + var / horizon

            rot = rotation(q[:, 3:7])
            linear, angular = mv(rot, v[:, :3]), mv(rot, v[:, 3:6])
            fk = geometry(q[:, 7:], v[:, 6:], q[:, :3], q[:, 3:7], linear, angular)
            gaps = ground_shapes(fk["position"], fk["rotation"])
            z_w = q[:, 2] + oz

            root_alive = root_survival(root_alive, z_w)
            body_alive = ground_survival(body_alive, gaps)
            next_surv = root_alive * body_alive

            step_r, soft_run = compute_strict_step_reward(
                rot, linear, angular, v, contacts, gaps, z_w, rl_idx, soft_run, rad15_sq, rad12_sq, rad30_sq,
                fl_mask=fl_mask, rl_mask=rl_mask,
            )
            fall_w = torch.where(is_clean_gt, 26.0, 12.0)
            fall_drop = (survival - next_surv).clamp_min(0.0)
            total_rew = total_rew + discount * (next_surv * (step_r - saw_step_pen) - fall_w * fall_drop)
            survival = next_surv
            discount *= 0.996

            elapsed = elapsed + 0.01
            ball_p, ball_v = path[step]
            physical = PhysicalPolicyInputs(
                root_position_w=q[:, :3],
                root_quaternion_w=q[:, 3:7],
                root_link_velocity_w=linear,
                root_angular_velocity_w=angular,
                joint_position=q[:, 7:],
                joint_velocity=v[:, 6:],
                joint_default=joint_default,
                foot_contact=contacts,
                ball_position_w=ball_p,
                ball_velocity_w=ball_v,
                ball_present=present,
                airborne=contacts.amax(-1) < 0.5,
                airborne_seen=all_active,
                hit_seen=all_active,
                elapsed_s=elapsed,
                final_action=cmd.final_normalized,
                **ctx,
            )
            obs, history = observer(physical, history)

        i_a = torch.randint(len(air_obs), (256,), device=device)
        i_s = torch.randint(len(succ_obs), (256,), device=device)
        loss_air = (mixed_request(primary, secondary, air_obs[i_a], air_comp[i_a], air_rel[i_a]) - air_raw[i_a]).square().mean()
        loss_succ = (mixed_request(primary, secondary, succ_obs[i_s], succ_comp[i_s], succ_rel[i_s]) - succ_raw[i_s]).square().mean()

        loss = -total_rew.mean() + 1.5 * disagree + sat_pen + 30.0 * loss_air + 12.0 * loss_succ + 35.0 * arm_pen
        opt.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        sched.step()

        if upd % 4 == 0 or upd == updates:
            ev = evaluate_closed_loop_wm(
                starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits, horizon=180
            )
            fit = wm_fitness(ev, train_mask, base_clean_per_m)
            tr = summarize_eval(ev, train_mask, starts["clean_relaxed_gt"])
            he = summarize_eval(ev, held_mask, starts["clean_relaxed_gt"])
            marker = ""
            if fit > best_fit:
                best_fit = fit
                best_state = copy.deepcopy(primary.state_dict())
                best_res = ev
                marker = " *BEST*"
                if base_ckpt_path is not None and output_dir is not None:
                    export_verified_checkpoint(
                        base_ckpt_path, primary, output_dir / "cand_v4_bptt_best.pt",
                        dict(stage="v4_bptt_best", upd=upd, bptt_fit=best_fit, train=tr, held=he),
                    )
            if upd == updates // 2 and base_ckpt_path is not None and output_dir is not None:
                export_verified_checkpoint(
                    base_ckpt_path, primary, output_dir / "cand_v4_bptt_mid.pt",
                    dict(stage="v4_bptt_mid", upd=upd, bptt_fit=fit, train=tr, held=he),
                )
            print(
                f"[Stage2B-v5] upd {upd:02d}/{updates} ({time.time()-t_u:.1f}s) gn={grad_norm:.2f} "
                f"air={loss_air.item():.5f} succ={loss_succ.item():.5f} fit={fit:.4f}{marker} | "
                f"TRAIN worst(body={tr['worst_body']}, low={tr['worst_root_low']}, rel={tr['worst_relaxed']}, str={tr['worst_strict']}, lost={tr['worst_lost_clean']}, all_mm={tr['mean_med_min_all_mm']:.0f}, rp={tr['mean_med_tail_rp']:.1f}°, qd={tr['mean_med_tail_qd']:.2f}, dt1={tr['mean_med_tail_dt1']:.1f}, dt2={tr['mean_med_tail_dt2']:.1f}) | "
                f"HELD worst(body={he['worst_body']}/{he['n']}, rel={he['worst_relaxed']}, str={he['worst_strict']}, all_mm={he['mean_med_min_all_mm']:.0f}, rp={he['mean_med_tail_rp']:.1f}°, qd={he['mean_med_tail_qd']:.2f}, dt1={he['mean_med_tail_dt1']:.1f}, dt2={he['mean_med_tail_dt2']:.1f})",
                flush=True,
            )
        else:
            print(
                f"[Stage2B-BPTT] upd {upd:02d}/{updates} ({time.time()-t_u:.1f}s) loss={loss.item():.2f} gn={grad_norm:.2f} "
                f"run={soft_run.mean().item():.2f}s air={loss_air.item():.5f}",
                flush=True,
            )

    primary.load_state_dict(best_state)
    return best_fit, best_res


def export_verified_checkpoint(base_ckpt_path, primary, out_path, extra_meta):
    base_payload = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    new_payload = copy.deepcopy(base_payload)
    new_sd = {k: v.detach().cpu().clone() for k, v in primary.state_dict().items()}
    changed = sorted(k for k in base_payload["actor"] if not torch.equal(base_payload["actor"][k], new_sd[k]))
    if not set(changed).issubset(set(RECOVERY_NAMES)):
        raise ValueError(f"Non-recovery parameters modified: {set(changed) - set(RECOVERY_NAMES)}")
    new_payload["actor"] = new_sd
    new_payload["metadata"] = dict(new_payload["metadata"], colab_wm_recovery_v2=extra_meta)
    torch.save(new_payload, out_path)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("/content/data/r13_colab_bundle.pt"))
    parser.add_argument("--checkpoint", type=Path, default=Path("/content/data/weights/ppo01_policy.pt"))
    parser.add_argument("--companion", type=Path, default=Path("/content/data/weights/h8d_pureret_rw55.pt"))
    parser.add_argument("--wm", type=Path, default=Path("/content/data/wm_01/ensemble.pt"))
    parser.add_argument("--asset", type=Path, default=Path("/content/data/assets/quadsmash_full_racket_v4_r3.usd"))
    parser.add_argument("--output", type=Path, default=Path("/content/work/wm_recovery_v2_run01"))
    parser.add_argument("--stage1-updates", type=int, default=36)
    parser.add_argument("--stage1-horizon", type=int, default=96)
    parser.add_argument("--distill-r1", type=int, default=900)
    parser.add_argument("--distill-r2", type=int, default=700)
    parser.add_argument("--bptt-updates", type=int, default=36)
    parser.add_argument("--bptt-horizon", type=int, default=80)
    parser.add_argument("--bptt-lr", type=float, default=7e-5)
    parser.add_argument("--resume-stage2b", type=Path, default=None)
    parser.add_argument("--graft-v26a", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/final_optimal_80plus.pt"))
    parser.add_argument("--sawtooth-w2", type=float, default=32.0)
    parser.add_argument("--sawtooth-w1", type=float, default=10.0)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.preferred_linalg_library("cusolver")
    args.output.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print(f"Loading bundle & models on {torch.cuda.get_device_name(0)} (v2 accelerated)...", flush=True)
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    contract = bundle["contract"]
    limits = torch.tensor(contract["profiles"][0]["position_limits"], device=device)

    wm = DynaMimicRecoveryWorldModel(args.asset, contract).to(device)
    wm.load_state_dict(torch.load(args.wm, map_location=device, weights_only=True))
    wm.requires_grad_(False).eval()
    geometry = FullBodyGeometryV1(wm.body.asset_sha256).to(device)
    geometry.enable_depth_batches()
    ground_shapes = Go2GroundClearance(geometry).to(device)
    observer = PhysicalPolicyObservationV1().to(device=device, dtype=wm.kp.dtype)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    meta = ckpt["metadata"]["init_policy_checkpoint"]
    src = Path(meta["path"])
    primary, _ = load_ppo_initialized_actor(src, device)
    primary.load_state_dict(ckpt["actor"], strict=True)
    primary.configure_approach_gate(resolve_contract(ckpt)[0].get("arm_preparation_seconds"))
    primary.eval()

    ppo_frozen, _ = load_ppo_initialized_actor(src, device)
    ppo_frozen.load_state_dict(ckpt["actor"], strict=True)
    ppo_frozen.configure_approach_gate(resolve_contract(ckpt)[0].get("arm_preparation_seconds"))
    ppo_frozen.requires_grad_(False).eval()

    comp_ckpt = torch.load(args.companion, map_location="cpu", weights_only=False)
    secondary, _ = load_ppo_initialized_actor(src, device)
    secondary.load_state_dict(comp_ckpt["actor"], strict=True)
    secondary.configure_approach_gate(resolve_contract(comp_ckpt)[0].get("arm_preparation_seconds"))
    secondary.requires_grad_(False).eval()

    ctrl = make_g07_residual_controller(
        torch.load(src, map_location="cpu", weights_only=False), 256, device, meta["g07_execution_root"]
    )
    freeze_execution_modules(ctrl)
    preview = G07MemoryPreviewV1(ctrl)
    preview.mixer.to(device)

    post_rows = select_post_landing_rows(bundle)
    starts = build_g07_context(bundle, ctrl, post_rows, device)

    # Build FastG07PreviewWrapper & audit exact equivalence against native archive targets!
    fast_req = FastGPUStanceRequester(starts["memory"].base.source.source.requester, device)
    fast_prev = FastG07PreviewWrapper(preview, fast_req)
    with torch.no_grad():
        q_chk, _ = local_robot_state(starts["physical"])
        jd_chk = (q_chk[:, 7:] - starts["obs"][:, 9:27])[0]
        req_chk = mixed_request(primary, secondary, starts["obs"], starts["companion"], starts["release_time"]).clamp(-1, 1)
        br_chk = fast_prev.make_branch(starts["memory"])
        cmd_fast, _, _ = fast_prev.step_inplace(starts["obs"], req_chk, jd_chk, limits, br_chk)
        g07_err = (cmd_fast.final_joint_targets - starts["audit_target"]).abs().max().item()
        print(f"FastG07 start replay audit max_err={g07_err:.2e} rad (must be <1e-5)", flush=True)
        if g07_err > 1e-5:
            raise RuntimeError(f"FastG07 audit failed: {g07_err}")

    train_mask = ~starts["held"]
    held_mask = starts["held"]
    print(f"Selected {len(starts['lanes'])} post-landing starts (train={int(train_mask.sum())}, held={int(held_mask.sum())})", flush=True)

    # 0. Baseline PPO01 180-tick closed-loop 3-member WM evaluation
    t0 = time.time()
    base_res = evaluate_closed_loop_wm(
        starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits, horizon=180
    )
    base_tr = summarize_eval(base_res, train_mask, starts["clean_relaxed_gt"])
    base_he = summarize_eval(base_res, held_mask, starts["clean_relaxed_gt"])
    gt_fail = starts["has_body_gt"] | starts["root_low_gt"]
    wm_fail0 = base_res["members"][0]["body"] | base_res["members"][0]["root_low"]
    agree_all = float((gt_fail == wm_fail0).float().mean().item())
    agree_held = float((gt_fail[held_mask] == wm_fail0[held_mask]).float().mean().item())
    print(
        f"[Baseline PPO01] ({time.time()-t0:.1f}s) WM-vs-PhysX fail agreement: all={agree_all*100:.1f}%, held={agree_held*100:.1f}%\n"
        f"  TRAIN worst: body={base_tr['worst_body']}/{base_tr['n']}, low={base_tr['worst_root_low']}, rel={base_tr['worst_relaxed']}, str={base_tr['worst_strict']}, rl_mm={base_tr['mean_med_rl_mm']:.1f}, rl_unclip={base_tr['rl_unclipped']*100:.1f}%\n"
        f"  HELD  worst: body={base_he['worst_body']}/{base_he['n']}, low={base_he['worst_root_low']}, rel={base_he['worst_relaxed']}, str={base_he['worst_strict']}, rl_mm={base_he['mean_med_rl_mm']:.1f}",
        flush=True,
    )

    ret_data = build_retention_tensors(bundle, primary, secondary, device)
    ppo01_state = copy.deepcopy(primary.state_dict())

    if args.resume_stage2b is not None:
        print(f"[Resume] Loading Stage 2A checkpoint {args.resume_stage2b} directly into Stage 2B...", flush=True)
        r_ckpt = torch.load(args.resume_stage2b, map_location=device, weights_only=False)
        primary.load_state_dict(r_ckpt["actor"], strict=True)
        best_theta = torch.zeros(40)
        s1_res = base_res
        dist_res = evaluate_closed_loop_wm(
            starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits, horizon=180
        )
        dist_tr = summarize_eval(dist_res, train_mask, starts["clean_relaxed_gt"])
        dist_he = summarize_eval(dist_res, held_mask, starts["clean_relaxed_gt"])
        print(
            f"[Resume Baseline on WM] "
            f"TRAIN worst(body={dist_tr['worst_body']}, low={dist_tr['worst_root_low']}, rel={dist_tr['worst_relaxed']}, str={dist_tr['worst_strict']}, lost={dist_tr['worst_lost_clean']}, rp={dist_tr['mean_med_tail_rp']:.1f}°, qd={dist_tr['mean_med_tail_qd']:.2f}, dt1={dist_tr['mean_med_tail_dt1']:.1f}, dt2={dist_tr['mean_med_tail_dt2']:.1f}) | "
            f"HELD worst(body={dist_he['worst_body']}/{dist_he['n']}, rel={dist_he['worst_relaxed']}, str={dist_he['worst_strict']}, rp={dist_he['mean_med_tail_rp']:.1f}°, qd={dist_he['mean_med_tail_qd']:.2f}, dt1={dist_he['mean_med_tail_dt1']:.1f}, dt2={dist_he['mean_med_tail_dt2']:.1f})",
            flush=True,
        )
        if not (args.output / "cand_stage2a_dagger.pt").exists():
            export_verified_checkpoint(args.checkpoint, primary, args.output / "cand_stage2a_dagger.pt", dict(stage="stage2a_dagger_resumed"))
    else:
        # 1. Stage 1: Accelerated 40-D Strict-Settling Teacher (H=96)
        best_theta, s1_fit, s1_res = run_stage1_diff40d(
            bundle, ctrl, starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits,
            base_res, updates=args.stage1_updates, horizon=args.stage1_horizon, batch_size=64, output_dir=args.output,
        )
        torch.save({"theta": best_theta.cpu(), "fitness": s1_fit}, args.output / "stage1_diff40d_theta.pt")
        print(f"[Stage1-Diff40D] Winning 40-D theta (10x4):\n{best_theta.reshape(10, 4).detach().cpu().numpy().round(3)}", flush=True)

        # 2A. Stage 2A: 2-Round Iterative DAgger Distillation into the 6 RECOVERY_NAMES tensors
        distill_dagger_to_head(
            starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits,
            ret_data, best_theta, base_res, ppo01_state, steps_r1=args.distill_r1, steps_r2=args.distill_r2,
        )
        dist_res = evaluate_closed_loop_wm(
            starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits, horizon=180
        )
        dist_tr = summarize_eval(dist_res, train_mask, starts["clean_relaxed_gt"])
        dist_he = summarize_eval(dist_res, held_mask, starts["clean_relaxed_gt"])
        changed_a = export_verified_checkpoint(
            args.checkpoint, primary, args.output / "cand_stage2a_dagger.pt",
            dict(stage="stage2a_dagger", train=dist_tr, held=dist_he, theta=best_theta.cpu().tolist()),
        )
        print(
            f"[Export] cand_stage2a_dagger.pt (changed={len(changed_a)}) | "
            f"TRAIN worst(body={dist_tr['worst_body']}, low={dist_tr['worst_root_low']}, rel={dist_tr['worst_relaxed']}, str={dist_tr['worst_strict']}, lost={dist_tr['worst_lost_clean']}, rl_mm={dist_tr['mean_med_rl_mm']:.0f}) | "
            f"HELD worst(body={dist_he['worst_body']}/{dist_he['n']}, rel={dist_he['worst_relaxed']}, str={dist_he['worst_strict']}, rl_mm={dist_he['mean_med_rl_mm']:.0f})",
            flush=True,
        )

    # 2B. Stage 2B: Multi-Horizon Pessimistic 3-Member Ensemble BPTT + Analytical G07 Sawtooth Cancellation
    resume_state = copy.deepcopy(primary.state_dict())
    bptt_fit, bptt_res = run_stage2b_pessimistic_bptt(
        bundle, ctrl, starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits,
        ret_data, base_res, ppo01_state, updates=args.bptt_updates, horizon=args.bptt_horizon, lr=args.bptt_lr,
        base_ckpt_path=args.checkpoint, output_dir=args.output,
        ppo_frozen=ppo_frozen, sawtooth_w2=args.sawtooth_w2, sawtooth_w1=args.sawtooth_w1,
    )
    bptt_tr = summarize_eval(bptt_res, train_mask, starts["clean_relaxed_gt"])
    bptt_he = summarize_eval(bptt_res, held_mask, starts["clean_relaxed_gt"])
    changed_b = export_verified_checkpoint(
        args.checkpoint, primary, args.output / "cand_stage2b_bptt.pt",
        dict(stage="stage2b_bptt", train=bptt_tr, held=bptt_he, bptt_fit=bptt_fit),
    )
    print(f"[Export] cand_stage2b_bptt.pt saved (changed={len(changed_b)})", flush=True)

    # 2C. Export 0.7x and 0.5x Pareto blends with resume_state (v4b)
    bptt_state = copy.deepcopy(primary.state_dict())
    blends = {}
    for alpha, name in [(0.7, "cand_stage2c_blend07.pt"), (0.5, "cand_stage2d_blend05.pt")]:
        bs = copy.deepcopy(resume_state)
        for k in RECOVERY_NAMES:
            bs[k] = (1.0 - alpha) * resume_state[k] + alpha * bptt_state[k]
        primary.load_state_dict(bs)
        bres = evaluate_closed_loop_wm(
            starts, primary, secondary, fast_prev, wm, geometry, ground_shapes, observer, limits, horizon=180
        )
        btr = summarize_eval(bres, train_mask, starts["clean_relaxed_gt"])
        bhe = summarize_eval(bres, held_mask, starts["clean_relaxed_gt"])
        export_verified_checkpoint(args.checkpoint, primary, args.output / name, dict(stage=name, alpha=alpha, train=btr, held=bhe))
        blends[name] = dict(train=btr, held=bhe)
        print(
            f"[Export] {name} | TRAIN worst(body={btr['worst_body']}, low={btr['worst_root_low']}, rel={btr['worst_relaxed']}, str={btr['worst_strict']}, lost={btr['worst_lost_clean']}, dt2={btr['mean_med_tail_dt2']:.1f}) | "
            f"HELD worst(body={bhe['worst_body']}/{bhe['n']}, rel={bhe['worst_relaxed']}, str={bhe['worst_strict']}, dt2={bhe['mean_med_tail_dt2']:.1f})",
            flush=True,
        )

    # 2D. Auto-graft onto V26a (clean 25-key layout, bit-level frozen verified!)
    if args.graft_v26a is not None and args.graft_v26a.exists():
        v26_base = torch.load(args.graft_v26a, map_location="cpu", weights_only=False)
        for src_name, dst_name in [
            ("cand_stage2b_bptt.pt", "v6_on_v26a_best.pt"),
            ("cand_stage2c_blend07.pt", "v6_on_v26a_blend07.pt"),
            ("cand_stage2d_blend05.pt", "v6_on_v26a_blend05.pt"),
        ]:
            sp = args.output / src_name
            if not sp.exists():
                continue
            r_ck = torch.load(sp, map_location="cpu", weights_only=False)
            g_sd = {k: v.clone() for k, v in v26_base["actor"].items()}
            for k in RECOVERY_NAMES:
                g_sd[k] = r_ck["actor"][k].clone()
            for k in v26_base["actor"]:
                if k not in RECOVERY_NAMES:
                    assert torch.equal(g_sd[k], v26_base["actor"][k])
            g_ck = dict(v26_base, actor=g_sd, metadata=dict(v26_base["metadata"], v5_antisawtooth_graft=src_name))
            torch.save(g_ck, args.output / dst_name)
            print(f"[Graft V26a] Exported verified 25-key {dst_name}", flush=True)

    # Audit RL_calf desaturation & zero airborne drift across all candidates
    pf_obs = bundle["pf_obs"].float().to(device)
    pf_comp = (bundle["pf_lane"].to(device) % 2 == 1)
    pf_rel = bundle["pf_rel"].to(device)
    ah_o, ah_c, ah_r, ah_raw = ret_data["air_held"]
    audit = {}
    for label, path in [
        ("ppo01", args.checkpoint),
        ("stage2a_dagger", args.output / "cand_stage2a_dagger.pt"),
        ("stage2b_bptt", args.output / "cand_stage2b_bptt.pt"),
        ("stage2c_blend07", args.output / "cand_stage2c_blend07.pt"),
        ("stage2d_blend05", args.output / "cand_stage2d_blend05.pt"),
    ]:
        sd = torch.load(path, map_location=device, weights_only=False)["actor"]
        primary.load_state_dict(sd, strict=True)
        with torch.no_grad():
            pf_req = []
            for ix in torch.arange(len(pf_obs), device=device).split(1024):
                pf_req.append(mixed_request(primary, secondary, pf_obs[ix], pf_comp[ix], pf_rel[ix]))
            pf_req = torch.cat(pf_req, dim=0)
            ah_pred = mixed_request(primary, secondary, ah_o, ah_c, ah_r)
            audit[label] = dict(
                pf_rl_calf_med=float(pf_req[:, 10].median().item()),
                pf_rl_calf_sat_frac=float((pf_req[:, 10] <= -1.0).float().mean().item()),
                held_air_clipped_rms=float((ah_pred.clamp(-1, 1) - ah_raw.clamp(-1, 1)).square().mean().sqrt().item()),
                held_air_arm_rms=float((ah_pred[:, 12:].clamp(-1, 1) - ah_raw[:, 12:].clamp(-1, 1)).square().mean().sqrt().item()),
            )

    summary = dict(
        elapsed_s=time.time() - t_all,
        wm_physx_agreement=dict(all=agree_all, held=agree_held),
        baseline=dict(train=base_tr, held=base_he),
        stage1_diff40d=dict(
            train=summarize_eval(s1_res, train_mask, starts["clean_relaxed_gt"]),
            held=summarize_eval(s1_res, held_mask, starts["clean_relaxed_gt"]),
            theta=best_theta.cpu().tolist(),
        ),
        stage2a_dagger=dict(train=dist_tr, held=dist_he),
        stage2b_bptt=dict(train=bptt_tr, held=bptt_he),
        blends=blends,
        audit=audit,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL DONE in {time.time()-t_all:.1f}s! Audit:\n{json.dumps(audit, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
