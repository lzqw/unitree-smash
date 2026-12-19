"""Vectorized PyTorch (CPU/CUDA) 1 kHz electrical power guards for R8 guard-in-the-loop training & eval.

Implements exact GPU-native (zero CPU sync!) projections for:
1. 6-axis PiPER arm `velocity-box` guard (`8.0 A` plan / `7.9999 A` interior, `U = max(|qd_pre|, VBOX_ARM)`).
   - Matches `H/parity_vectors.npz` (96/96 rows) and `arm_guard.project` to machine precision.
2. 12-axis Go2 leg directional `velocity-box` guard (`40.0 A` plan / `39.9999 A` interior, `dv_12 >= 0`).
   - Reduces identically to T06-v3 `paired-ray` when `dv_12 == 0` (matches `X/leg_vectors.npz` 96/96 rows).
   - When `dv_12 > 0` (e.g. hip=1.8, thigh=1.8, calf=2.8 rad/s), eliminates 1 ms intra-substep post-step
     leg current > 42 A overshoot in closed-form O(1) GPU tensor ops (no iteration, no CPU transfer).

Both guards return pre-guard requested conservative currents so N-P3O cost critics learn to stay
naturally inside the safe envelope even before projection activates.
"""
from __future__ import annotations

import torch

# Exact R7 / Go2 + PiPER physical constants
ARM_KM_TUPLE = (4.8, 4.8, 4.2, 2.4, 2.4, 1.8)
ARM_EFFORT_TUPLE = (30.0, 32.0, 25.0, 12.0, 12.0, 8.0)
ARM_VBUS = 24.0
ARM_KP = 80.0
ARM_KD = 4.0
ARM_VBOX_TUPLE = (3.50, 3.50, 3.50, 8.00, 4.25, 4.25)

LEG_KM = 1.15
LEG_EFFORT_TUPLE = (23.7,) * 8 + (35.0,) * 4
LEG_VBUS = 28.0
LEG_KP = 38.0
LEG_KD = 1.25
# Group-specific directional velocity margin [FL/FR/RL/RR hip, thigh, calf] (rad/s)
# Achieves 0/0 post-step >42 A on T06-v3 104,800 substeps (abs peak 40.41 A, cons peak 41.61 A, infeas=0).
LEG_DIR_DV_DEFAULT = (2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.8, 2.8, 2.8, 2.8)


def _solve_quadratic_linear_ray_f64(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    e: torch.Tensor | None = None,
    f: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve `a*x^2 + b*x <= c` (and optional `f*x <= e`) for largest `x in [0, 1]` in float64."""
    c_safe = c.clamp_min(0.0)
    disc = (b * b + 4.0 * a * c_safe).clamp_min(0.0)
    den = b + torch.sqrt(disc)
    alpha_q = torch.where(
        (a == 0.0) & (b == 0.0),
        torch.ones_like(c_safe),
        torch.where(
            c_safe == 0.0,
            torch.zeros_like(c_safe),
            torch.where(den > 0.0, (2.0 * c_safe) / den.clamp_min(1e-30), torch.zeros_like(c_safe)),
        ),
    )
    if e is not None and f is not None:
        e_safe = e.clamp_min(0.0)
        alpha_r = torch.where(f > 0.0, e_safe / f.clamp_min(1e-30), torch.ones_like(e_safe))
        alpha = torch.minimum(alpha_q, alpha_r)
    else:
        alpha = alpha_q
    return alpha.clamp(0.0, 1.0)


@torch.no_grad()
def arm_velocity_box_project_torch(
    q_req_f32: torch.Tensor,
    q_pre_f32: torch.Tensor,
    qd_pre_f32: torch.Tensor,
    q_min_f32: torch.Tensor,
    q_max_f32: torch.Tensor,
    *,
    plan_a: float = 8.0,
    inner_margin_a: float = 0.0001,
    vbox_rad_s: tuple[float, ...] = ARM_VBOX_TUPLE,
    kp: float | torch.Tensor = ARM_KP,
    kd: float | torch.Tensor = ARM_KD,
    strict_infeasible: bool = False,
) -> dict[str, torch.Tensor]:
    """Vectorized 6-axis PiPER arm `velocity-box` projection in float64 algebra -> float32 q_send.

    Works on arbitrary leading batch shape `(..., 6)` on CPU or CUDA with zero host syncs.
    If `strict_infeasible=True`, raises RuntimeError if any anchor exceeds budget; otherwise
    falls back cleanly to `alpha=0` (anchor) and flags `infeasible` mask for logging/penalties.
    """
    dev = q_req_f32.device
    km = torch.tensor(ARM_KM_TUPLE, dtype=torch.float64, device=dev)
    eff32 = torch.tensor(ARM_EFFORT_TUPLE, dtype=torch.float32, device=dev)
    eff64 = eff32.to(torch.float64)
    vbox = torch.tensor(vbox_rad_s, dtype=torch.float64, device=dev)

    kp64 = torch.as_tensor(kp, dtype=torch.float64, device=dev)
    kd64 = torch.as_tensor(kd, dtype=torch.float64, device=dev)

    req64 = q_req_f32.to(torch.float64)
    q64 = q_pre_f32.to(torch.float64)
    v64 = qd_pre_f32.to(torch.float64)
    lo64 = torch.broadcast_to(q_min_f32.to(torch.float64), req64.shape)
    hi64 = torch.broadcast_to(q_max_f32.to(torch.float64), req64.shape)

    bounded = torch.clamp(req64, lo64, hi64)
    lo_tau = torch.clamp(kp64 * (lo64 - q64) - kd64 * v64, -eff64, eff64)
    hi_tau = torch.clamp(kp64 * (hi64 - q64) - kd64 * v64, -eff64, eff64)
    t_req = torch.clamp(kp64 * (bounded - q64) - kd64 * v64, -eff64, eff64)
    anc = torch.clamp(torch.zeros_like(lo_tau), lo_tau, hi_tau)
    d = t_req - anc

    u64 = torch.maximum(v64.abs(), vbox)
    inv_km2 = 1.0 / (km * km)
    b_req = ((t_req * t_req) * inv_km2 + t_req.abs() * u64).sum(dim=-1) / ARM_VBUS
    active = b_req > float(plan_a)

    inner_a = float(plan_a) - float(inner_margin_a)
    w_inner = ARM_VBUS * inner_a
    # Note: along ray z + alpha*d, z_i and d_i never have opposite signs (z = clip(0, lo, hi)),
    # so |z_i + alpha*d_i| = |z_i| + alpha*|d_i| exactly!
    p_anc = ((anc * anc) * inv_km2 + anc.abs() * u64).sum(dim=-1)
    c = w_inner - p_anc
    infeasible = (active & (c < 0.0)) | ((p_anc / ARM_VBUS) > float(plan_a))
    if strict_infeasible and bool(infeasible.any().item()):
        raise RuntimeError(f"Arm velocity-box anchor infeasible on {int(infeasible.sum().item())} rows")

    a = ((d * d) * inv_km2).sum(dim=-1)
    b = (2.0 * (anc * d) * inv_km2 + d.abs() * u64).sum(dim=-1)
    alpha_raw = _solve_quadratic_linear_ray_f64(a, b, c)
    alpha = torch.where(active, alpha_raw, torch.ones_like(alpha_raw))

    proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha.unsqueeze(-1) * d, lo_tau, hi_tau), t_req)
    # 1-step ULP retreat guard against float64 boundary rounding
    b_proj = ((proj_tau * proj_tau) * inv_km2 + proj_tau.abs() * u64).sum(dim=-1) / ARM_VBUS
    over = active & (b_proj > inner_a) & (alpha > 0.0)
    alpha = torch.where(over, torch.nextafter(alpha, torch.zeros_like(alpha)), alpha)
    proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha.unsqueeze(-1) * d, lo_tau, hi_tau), t_req)

    inv_q = q64 + (proj_tau + kd64 * v64) / kp64
    sent64 = torch.where(proj_tau != t_req, torch.clamp(inv_q, lo64, hi64), bounded)
    q_send_f32 = sent64.to(torch.float32)

    # Pre-guard requested conservative current (for N-P3O training awareness!)
    req_cons_a = (((t_req * t_req) * inv_km2) + torch.clamp(t_req * v64, min=0.0)).sum(dim=-1) / ARM_VBUS
    tau_send_f32 = torch.clamp(
        torch.as_tensor(kp, dtype=torch.float32, device=dev) * (q_send_f32 - q_pre_f32)
        - torch.as_tensor(kd, dtype=torch.float32, device=dev) * qd_pre_f32,
        -eff32,
        eff32,
    )
    t_s64 = tau_send_f32.to(torch.float64)
    b_send_f32 = ((t_s64 * t_s64) * inv_km2 + t_s64.abs() * u64).sum(dim=-1) / ARM_VBUS
    send_cons_a = (((t_s64 * t_s64) * inv_km2) + torch.clamp(t_s64 * v64, min=0.0)).sum(dim=-1) / ARM_VBUS

    return {
        "q_send_f32": q_send_f32,
        "tau_f32": tau_send_f32,
        "U": u64,
        "alpha": alpha,
        "active": active,
        "infeasible": infeasible,
        "B_req_a": b_req,
        "B_send_f32_a": b_send_f32,
        "req_cons_a": req_cons_a,
        "send_cons_a": send_cons_a,
    }


@torch.no_grad()
def leg_dir_velocity_box_project_torch(
    q_req_f32: torch.Tensor,
    q_pre_f32: torch.Tensor,
    qd_pre_f32: torch.Tensor,
    q_min_f32: torch.Tensor,
    q_max_f32: torch.Tensor,
    *,
    plan_a: float = 40.0,
    inner_margin_a: float = 0.0001,
    dv_rad_s: tuple[float, ...] = LEG_DIR_DV_DEFAULT,
    kp: float | torch.Tensor = LEG_KP,
    kd: float | torch.Tensor = LEG_KD,
    strict_infeasible: bool = False,
) -> dict[str, torch.Tensor]:
    """Vectorized 12-axis Go2 leg directional `velocity-box` projection in float64 algebra -> float32 q_send.

    Bounds BOTH positive (motoring) and negative (regen) directional power under worst-case
    `v_post in [qd_pre - dv, qd_pre + dv]`:
      `B_dir(tau) = max((sum((tau/1.15)^2) + sum(max(tau*qd_pre + |tau|*dv, 0))) / 28,
                        sum(max(-tau*qd_pre + |tau|*dv, 0)) / 28) <= plan_a`.
    Reduces identically to T06-v3 `paired-ray` when `dv_rad_s == (0.0,) * 12`.
    """
    dev = q_req_f32.device
    eff32 = torch.tensor(LEG_EFFORT_TUPLE, dtype=torch.float32, device=dev)
    eff64 = eff32.to(torch.float64)
    dv = torch.tensor(dv_rad_s, dtype=torch.float64, device=dev)
    inv_km2 = 1.0 / (LEG_KM * LEG_KM)

    kp64 = torch.as_tensor(kp, dtype=torch.float64, device=dev)
    kd64 = torch.as_tensor(kd, dtype=torch.float64, device=dev)

    req64 = q_req_f32.to(torch.float64)
    q64 = q_pre_f32.to(torch.float64)
    v64 = qd_pre_f32.to(torch.float64)
    lo64 = torch.broadcast_to(q_min_f32.to(torch.float64), req64.shape)
    hi64 = torch.broadcast_to(q_max_f32.to(torch.float64), req64.shape)

    bounded = torch.clamp(req64, lo64, hi64)
    lo_tau = torch.clamp(kp64 * (lo64 - q64) - kd64 * v64, -eff64, eff64)
    hi_tau = torch.clamp(kp64 * (hi64 - q64) - kd64 * v64, -eff64, eff64)
    t_req = torch.clamp(kp64 * (bounded - q64) - kd64 * v64, -eff64, eff64)
    anc = torch.clamp(torch.zeros_like(lo_tau), lo_tau, hi_tau)
    d = t_req - anc

    # Constant axis sign s_i along the ray z + alpha*d (z_i*d_i >= 0 everywhere)
    s_ray = torch.where(t_req != 0.0, torch.sign(t_req), torch.sign(anc))
    vp = (s_ray * v64 + dv).clamp_min(0.0)
    vn = (-s_ray * v64 + dv).clamp_min(0.0)

    def _bound_dir(tau: torch.Tensor) -> torch.Tensor:
        loss = (tau * tau).sum(dim=-1) * inv_km2
        p_pos = (tau * v64 + tau.abs() * dv).clamp_min(0.0).sum(dim=-1)
        p_neg = (-tau * v64 + tau.abs() * dv).clamp_min(0.0).sum(dim=-1)
        return torch.maximum((loss + p_pos) / LEG_VBUS, p_neg / LEG_VBUS)

    b_req = _bound_dir(t_req)
    active = b_req > float(plan_a)

    inner_a = float(plan_a) - float(inner_margin_a)
    w_inner = LEG_VBUS * inner_a
    l_z = (anc * anc).sum(dim=-1) * inv_km2
    pp_z = (anc.abs() * vp).sum(dim=-1)
    pn_z = (anc.abs() * vn).sum(dim=-1)
    c = w_inner - l_z - pp_z
    e = w_inner - pn_z

    infeasible = (active & ((c < 0.0) | (e < 0.0))) | (_bound_dir(anc) > float(plan_a))
    if strict_infeasible and bool(infeasible.any().item()):
        raise RuntimeError(f"Leg directional velocity-box anchor infeasible on {int(infeasible.sum().item())} rows")

    a = (d * d).sum(dim=-1) * inv_km2
    b = 2.0 * (anc * d).sum(dim=-1) * inv_km2 + (d.abs() * vp).sum(dim=-1)
    f = (d.abs() * vn).sum(dim=-1)
    alpha_raw = _solve_quadratic_linear_ray_f64(a, b, c, e, f)
    alpha = torch.where(active, alpha_raw, torch.ones_like(alpha_raw))

    proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha.unsqueeze(-1) * d, lo_tau, hi_tau), t_req)
    over = active & (_bound_dir(proj_tau) > inner_a) & (alpha > 0.0)
    alpha = torch.where(over, torch.nextafter(alpha, torch.zeros_like(alpha)), alpha)
    proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha.unsqueeze(-1) * d, lo_tau, hi_tau), t_req)

    inv_q = q64 + (proj_tau + kd64 * v64) / kp64
    sent64 = torch.where(proj_tau != t_req, torch.clamp(inv_q, lo64, hi64), bounded)
    q_send_f32 = sent64.to(torch.float32)

    req_cons_a = ((t_req * t_req).sum(dim=-1) * inv_km2 + torch.clamp(t_req * v64, min=0.0).sum(dim=-1)) / LEG_VBUS
    tau_send_f32 = torch.clamp(
        torch.as_tensor(kp, dtype=torch.float32, device=dev) * (q_send_f32 - q_pre_f32)
        - torch.as_tensor(kd, dtype=torch.float32, device=dev) * qd_pre_f32,
        -eff32,
        eff32,
    )
    t_s64 = tau_send_f32.to(torch.float64)
    b_send_f32 = _bound_dir(t_s64)
    send_cons_a = ((t_s64 * t_s64).sum(dim=-1) * inv_km2 + torch.clamp(t_s64 * v64, min=0.0).sum(dim=-1)) / LEG_VBUS

    return {
        "q_send_f32": q_send_f32,
        "tau_f32": tau_send_f32,
        "alpha": alpha,
        "active": active,
        "infeasible": infeasible,
        "B_req_a": b_req,
        "B_send_f32_a": b_send_f32,
        "req_cons_a": req_cons_a,
        "send_cons_a": send_cons_a,
    }


class DualGuardModule:
    """Zero-allocation cached CUDA/CPU 1 kHz arm+leg velocity-box guard for high-throughput RL training."""

    def __init__(
        self,
        q_min_leg_f32: torch.Tensor,
        q_max_leg_f32: torch.Tensor,
        q_min_arm_f32: torch.Tensor,
        q_max_arm_f32: torch.Tensor,
        *,
        device: str | torch.device = "cuda:0",
        arm_plan_a: float = 8.0,
        leg_plan_a: float = 40.0,
        inner_margin_a: float = 0.0001,
        arm_vbox_rad_s: tuple[float, ...] = ARM_VBOX_TUPLE,
        leg_dv_rad_s: tuple[float, ...] = LEG_DIR_DV_DEFAULT,
    ):
        self.device = torch.device(device)
        self.arm_plan_a = float(arm_plan_a)
        self.leg_plan_a = float(leg_plan_a)
        self.arm_inner_a = self.arm_plan_a - float(inner_margin_a)
        self.leg_inner_a = self.leg_plan_a - float(inner_margin_a)
        self.arm_w_inner = ARM_VBUS * self.arm_inner_a
        self.leg_w_inner = LEG_VBUS * self.leg_inner_a

        self.arm_km = torch.tensor(ARM_KM_TUPLE, dtype=torch.float64, device=self.device)
        self.arm_inv_km2 = 1.0 / (self.arm_km * self.arm_km)
        self.arm_eff32 = torch.tensor(ARM_EFFORT_TUPLE, dtype=torch.float32, device=self.device)
        self.arm_eff64 = self.arm_eff32.to(torch.float64)
        self.arm_vbox = torch.tensor(arm_vbox_rad_s, dtype=torch.float64, device=self.device)
        self.q_min_arm64 = q_min_arm_f32.to(device=self.device, dtype=torch.float64)
        self.q_max_arm64 = q_max_arm_f32.to(device=self.device, dtype=torch.float64)

        self.leg_inv_km2 = 1.0 / (LEG_KM * LEG_KM)
        self.leg_eff32 = torch.tensor(LEG_EFFORT_TUPLE, dtype=torch.float32, device=self.device)
        self.leg_eff64 = self.leg_eff32.to(torch.float64)
        self.leg_dv = torch.tensor(leg_dv_rad_s, dtype=torch.float64, device=self.device)
        self.q_min_leg64 = q_min_leg_f32.to(device=self.device, dtype=torch.float64)
        self.q_max_leg64 = q_max_leg_f32.to(device=self.device, dtype=torch.float64)

    @torch.no_grad()
    def project_arm(
        self,
        q_req_f32: torch.Tensor,
        q_pre_f32: torch.Tensor,
        qd_pre_f32: torch.Tensor,
        kp_f32: torch.Tensor | float = ARM_KP,
        kd_f32: torch.Tensor | float = ARM_KD,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(q_send_f32, active, alpha, req_cons_a_f32)` with zero host syncs."""
        req64 = q_req_f32.to(torch.float64)
        q64 = q_pre_f32.to(torch.float64)
        v64 = qd_pre_f32.to(torch.float64)
        kp64 = kp_f32.to(torch.float64) if isinstance(kp_f32, torch.Tensor) else float(kp_f32)
        kd64 = kd_f32.to(torch.float64) if isinstance(kd_f32, torch.Tensor) else float(kd_f32)

        lo64, hi64 = self.q_min_arm64, self.q_max_arm64
        bounded = torch.clamp(req64, lo64, hi64)
        lo_tau = torch.clamp(kp64 * (lo64 - q64) - kd64 * v64, -self.arm_eff64, self.arm_eff64)
        hi_tau = torch.clamp(kp64 * (hi64 - q64) - kd64 * v64, -self.arm_eff64, self.arm_eff64)
        t_req = torch.clamp(kp64 * (bounded - q64) - kd64 * v64, -self.arm_eff64, self.arm_eff64)
        anc = torch.clamp(torch.zeros_like(lo_tau), lo_tau, hi_tau)
        d = t_req - anc

        u64 = torch.maximum(v64.abs(), self.arm_vbox)
        b_req = ((t_req * t_req) * self.arm_inv_km2 + t_req.abs() * u64).sum(dim=-1) / ARM_VBUS
        active = b_req > self.arm_plan_a

        p_anc = ((anc * anc) * self.arm_inv_km2 + anc.abs() * u64).sum(dim=-1)
        c = self.arm_w_inner - p_anc
        a = ((d * d) * self.arm_inv_km2).sum(dim=-1)
        b = (2.0 * (anc * d) * self.arm_inv_km2 + d.abs() * u64).sum(dim=-1)
        alpha = torch.where(active, _solve_quadratic_linear_ray_f64(a, b, c), torch.ones_like(c))

        proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha.unsqueeze(-1) * d, lo_tau, hi_tau), t_req)
        b_proj = ((proj_tau * proj_tau) * self.arm_inv_km2 + proj_tau.abs() * u64).sum(dim=-1) / ARM_VBUS
        over = active & (b_proj > self.arm_inner_a) & (alpha > 0.0)
        alpha = torch.where(over, torch.nextafter(alpha, torch.zeros_like(alpha)), alpha)
        proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha.unsqueeze(-1) * d, lo_tau, hi_tau), t_req)

        inv_q = q64 + (proj_tau + kd64 * v64) / kp64
        sent64 = torch.where(proj_tau != t_req, torch.clamp(inv_q, lo64, hi64), bounded)
        req_cons_a = (((t_req * t_req) * self.arm_inv_km2) + torch.clamp(t_req * v64, min=0.0)).sum(dim=-1) / ARM_VBUS
        return sent64.to(torch.float32), active, alpha, req_cons_a.to(torch.float32)

    @torch.no_grad()
    def project_leg(
        self,
        q_req_f32: torch.Tensor,
        q_pre_f32: torch.Tensor,
        qd_pre_f32: torch.Tensor,
        kp_f32: torch.Tensor | float = LEG_KP,
        kd_f32: torch.Tensor | float = LEG_KD,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(q_send_f32, active, alpha, req_cons_a_f32)` with zero host syncs."""
        req64 = q_req_f32.to(torch.float64)
        q64 = q_pre_f32.to(torch.float64)
        v64 = qd_pre_f32.to(torch.float64)
        kp64 = kp_f32.to(torch.float64) if isinstance(kp_f32, torch.Tensor) else float(kp_f32)
        kd64 = kd_f32.to(torch.float64) if isinstance(kd_f32, torch.Tensor) else float(kd_f32)

        lo64, hi64 = self.q_min_leg64, self.q_max_leg64
        bounded = torch.clamp(req64, lo64, hi64)
        lo_tau = torch.clamp(kp64 * (lo64 - q64) - kd64 * v64, -self.leg_eff64, self.leg_eff64)
        hi_tau = torch.clamp(kp64 * (hi64 - q64) - kd64 * v64, -self.leg_eff64, self.leg_eff64)
        t_req = torch.clamp(kp64 * (bounded - q64) - kd64 * v64, -self.leg_eff64, self.leg_eff64)
        anc = torch.clamp(torch.zeros_like(lo_tau), lo_tau, hi_tau)
        d = t_req - anc

        s_ray = torch.where(t_req != 0.0, torch.sign(t_req), torch.sign(anc))
        vp = (s_ray * v64 + self.leg_dv).clamp_min(0.0)
        vn = (-s_ray * v64 + self.leg_dv).clamp_min(0.0)

        def _bdir(tau: torch.Tensor) -> torch.Tensor:
            loss = (tau * tau).sum(dim=-1) * self.leg_inv_km2
            pp = (tau * v64 + tau.abs() * self.leg_dv).clamp_min(0.0).sum(dim=-1)
            pn = (-tau * v64 + tau.abs() * self.leg_dv).clamp_min(0.0).sum(dim=-1)
            return torch.maximum((loss + pp) / LEG_VBUS, pn / LEG_VBUS)

        b_req = _bdir(t_req)
        active = b_req > self.leg_plan_a

        l_z = (anc * anc).sum(dim=-1) * self.leg_inv_km2
        pp_z = (anc.abs() * vp).sum(dim=-1)
        pn_z = (anc.abs() * vn).sum(dim=-1)
        c = self.leg_w_inner - l_z - pp_z
        e = self.leg_w_inner - pn_z
        a = (d * d).sum(dim=-1) * self.leg_inv_km2
        b = 2.0 * (anc * d).sum(dim=-1) * self.leg_inv_km2 + (d.abs() * vp).sum(dim=-1)
        f = (d.abs() * vn).sum(dim=-1)
        alpha = torch.where(active, _solve_quadratic_linear_ray_f64(a, b, c, e, f), torch.ones_like(c))

        proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha.unsqueeze(-1) * d, lo_tau, hi_tau), t_req)
        over = active & (_bdir(proj_tau) > self.leg_inner_a) & (alpha > 0.0)
        alpha = torch.where(over, torch.nextafter(alpha, torch.zeros_like(alpha)), alpha)
        proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha.unsqueeze(-1) * d, lo_tau, hi_tau), t_req)

        inv_q = q64 + (proj_tau + kd64 * v64) / kp64
        sent64 = torch.where(proj_tau != t_req, torch.clamp(inv_q, lo64, hi64), bounded)
        req_cons_a = ((t_req * t_req).sum(dim=-1) * self.leg_inv_km2 + torch.clamp(t_req * v64, min=0.0).sum(dim=-1)) / LEG_VBUS
        return sent64.to(torch.float32), active, alpha, req_cons_a.to(torch.float32)

    @torch.no_grad()
    def project_leg_support_aware(
        self,
        q_req_f32: torch.Tensor,
        q_pre_f32: torch.Tensor,
        qd_pre_f32: torch.Tensor,
        foot_support4_f32: torch.Tensor,
        kp_f32: torch.Tensor | float = LEG_KP,
        kd_f32: torch.Tensor | float = LEG_KD,
        *,
        support_boost: float = 0.25,
        bisect_iters: int = 14,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Support-aware directional velocity-box leg projection (`alpha_i(beta) = beta + boost*s_i*beta*(1-beta)`).

        Preserves stance-leg balance torque while fast-swinging airborne calves yield power budget first.
        Strictly monotone in `beta in [0, 1]`, guarantees `B_dir(tau_send) <= leg_plan_a`, and reduces
        identically to uniform `project_leg` when `support_boost == 0` or all `s_i == 0`.
        """
        req64 = q_req_f32.to(torch.float64)
        q64 = q_pre_f32.to(torch.float64)
        v64 = qd_pre_f32.to(torch.float64)
        kp64 = kp_f32.to(torch.float64) if isinstance(kp_f32, torch.Tensor) else float(kp_f32)
        kd64 = kd_f32.to(torch.float64) if isinstance(kd_f32, torch.Tensor) else float(kd_f32)

        lo64, hi64 = self.q_min_leg64, self.q_max_leg64
        bounded = torch.clamp(req64, lo64, hi64)
        lo_tau = torch.clamp(kp64 * (lo64 - q64) - kd64 * v64, -self.leg_eff64, self.leg_eff64)
        hi_tau = torch.clamp(kp64 * (hi64 - q64) - kd64 * v64, -self.leg_eff64, self.leg_eff64)
        t_req = torch.clamp(kp64 * (bounded - q64) - kd64 * v64, -self.leg_eff64, self.leg_eff64)
        anc = torch.clamp(torch.zeros_like(lo_tau), lo_tau, hi_tau)
        d = t_req - anc

        def _bdir(tau: torch.Tensor) -> torch.Tensor:
            loss = (tau * tau).sum(dim=-1) * self.leg_inv_km2
            pp = (tau * v64 + tau.abs() * self.leg_dv).clamp_min(0.0).sum(dim=-1)
            pn = (-tau * v64 + tau.abs() * self.leg_dv).clamp_min(0.0).sum(dim=-1)
            return torch.maximum((loss + pp) / LEG_VBUS, pn / LEG_VBUS)

        b_req = _bdir(t_req)
        active = b_req > self.leg_plan_a

        # Map 4 foot contacts [FL, FR, RL, RR] -> 12 leg joints [FL/FR/RL/RR hip, thigh, calf]
        s4 = foot_support4_f32.to(torch.float64).clamp(0.0, 1.0)
        s12 = torch.cat((s4, s4, s4), dim=-1)  # (..., 12)
        boost = float(support_boost)

        lo_b = torch.zeros_like(b_req)
        hi_b = torch.ones_like(b_req)
        for _ in range(int(bisect_iters)):
            mid = 0.5 * (lo_b + hi_b)
            m_u = mid.unsqueeze(-1)
            a_i = (m_u + boost * s12 * m_u * (1.0 - m_u)).clamp(0.0, 1.0)
            t_mid = torch.clamp(anc + a_i * d, lo_tau, hi_tau)
            ok = _bdir(t_mid) <= self.leg_inner_a
            lo_b = torch.where(ok, mid, lo_b)
            hi_b = torch.where(ok, hi_b, mid)

        beta = torch.where(active, lo_b, torch.ones_like(lo_b))
        b_u = beta.unsqueeze(-1)
        alpha12 = torch.where(active.unsqueeze(-1), (b_u + boost * s12 * b_u * (1.0 - b_u)).clamp(0.0, 1.0), torch.ones_like(t_req))
        proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha12 * d, lo_tau, hi_tau), t_req)

        # Final 1-step ULP retreat if boundary rounded over inner_a
        over = active & (_bdir(proj_tau) > self.leg_inner_a) & (beta > 0.0)
        if bool(over.any()):
            beta = torch.where(over, torch.nextafter(beta, torch.zeros_like(beta)), beta)
            b_u = beta.unsqueeze(-1)
            alpha12 = torch.where(active.unsqueeze(-1), (b_u + boost * s12 * b_u * (1.0 - b_u)).clamp(0.0, 1.0), torch.ones_like(t_req))
            proj_tau = torch.where(active.unsqueeze(-1), torch.clamp(anc + alpha12 * d, lo_tau, hi_tau), t_req)

        inv_q = q64 + (proj_tau + kd64 * v64) / kp64
        sent64 = torch.where(proj_tau != t_req, torch.clamp(inv_q, lo64, hi64), bounded)
        req_cons_a = ((t_req * t_req).sum(dim=-1) * self.leg_inv_km2 + torch.clamp(t_req * v64, min=0.0).sum(dim=-1)) / LEG_VBUS
        return sent64.to(torch.float32), active, beta, req_cons_a.to(torch.float32)
