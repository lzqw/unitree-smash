"""Real-Time Pure-NumPy Vectorized D2/D3 Embodied Stochastic MCTS (`P0-6`, target P99 <= 8 ms CPU).

Eliminates every bottleneck measured in `ETH-20261215-T00-v1` (`p50=16.60 ms, p95=26.61 ms`):
1. Pure-NumPy `solve_ballistic_return_command_np` (zero PyTorch tensor overhead, fused RK4,
   and true `shooting_iters=0` skip at depth-1+ child expansions).
2. Pre-baked pure-NumPy float32 weight kernel (`NumpyAZKernel`) for `DualTowerAlphaZeroNet`,
   `TransitionPhysicalChanceModel`, and `NaturalTransitionPrior` (pre-cached static action
   embeddings, skips unused `q_head`, vectorized `M_phys` anchor + residual MLP).
3. Zero-duplication batched opponent trajectory + summary generator (`batch_generate_opp_trajs_np`)
   keyed properly by `(skill_id, zone_id, recovery_id)` (fixes `(skill, zone)` sharing bug across
   different `ready_xy_m`!) and cached so depth-1 child creation takes ~0.005 ms instead of 2.68 ms.
4. Lazy leaf evaluation at terminal depth (`depth + 1 >= max_depth`): avoids computing unused
   opponent rollouts for unvisited depth-1 edges.
5. Supports both `exact_legacy` (drop-in parity vs `EmbodiedStochasticMCTS`) and `progressive_d2`
   (guarantees high executed-action D2 coverage >= 95% with strict deadline guard & D3 support).
"""
from __future__ import annotations

import ctypes
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eth_normal_hit.embodied_alphazero.esmsg import (
    ActionCatalog,
    ESMSGConfig,
    MacroGameState,
    OPP_BELIEF_DIM,
    OPP_STATE_DIM,
    SELF_STATE_DIM,
    ShuttleTrajectoryCluster,
    TacticalAction,
)
from eth_normal_hit.embodied_alphazero.models_and_mcts import (
    DualTowerAlphaZeroNet,
    GMMInitiationOODBarrier,
    MAX_REC_SLOTS,
    MAX_SKILL_SLOTS,
    MAX_ZONE_SLOTS,
    NaturalTransitionPrior,
    OpponentReachabilityModel,
    PhysicalChancePrediction,
    TransitionPhysicalChanceModel,
    encode_macro_state_vector,
)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy + Optional C++ (`libfast_rk4.so`) Fused RK4 & Ballistic Batch Solver
# ---------------------------------------------------------------------------

def _load_fast_rk4_clib():
    so_path = Path(__file__).resolve().parent / "libfast_rk4.so"
    if not so_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_flt_p = ctypes.POINTER(ctypes.c_float)
        lib.rollout_flight_batch_c.argtypes = [
            ctypes.c_int, c_dbl_p, c_dbl_p, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        lib.rollout_flight_batch_c.restype = None
        lib.opp_trajs_batch_c.argtypes = [
            ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_int, c_flt_p, c_flt_p, c_flt_p,
        ]
        lib.opp_trajs_batch_c.restype = None
        return lib
    except Exception:
        return None


_FAST_RK4_CLIB = _load_fast_rk4_clib()
_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_FLT_P = ctypes.POINTER(ctypes.c_float)

def _rk4_step_fused_f64(
    px: np.ndarray, py: np.ndarray, pz: np.ndarray,
    vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
    dt: float | np.ndarray,
    dk: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-allocation component-wise RK4 step in float64 (3-4x faster than `(B,3)` linalg.norm)."""
    hdt = 0.5 * dt
    dt6 = dt / 6.0

    s1 = np.sqrt(vx * vx + vy * vy + vz * vz)
    k1 = -dk * s1
    a1x, a1y, a1z = k1 * vx, k1 * vy, -9.81 + k1 * vz

    v2x, v2y, v2z = vx + hdt * a1x, vy + hdt * a1y, vz + hdt * a1z
    s2 = np.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    k2 = -dk * s2
    a2x, a2y, a2z = k2 * v2x, k2 * v2y, -9.81 + k2 * v2z

    v3x, v3y, v3z = vx + hdt * a2x, vy + hdt * a2y, vz + hdt * a2z
    s3 = np.sqrt(v3x * v3x + v3y * v3y + v3z * v3z)
    k3 = -dk * s3
    a3x, a3y, a3z = k3 * v3x, k3 * v3y, -9.81 + k3 * v3z

    v4x, v4y, v4z = vx + dt * a3x, vy + dt * a3y, vz + dt * a3z
    s4 = np.sqrt(v4x * v4x + v4y * v4y + v4z * v4z)
    k4 = -dk * s4
    a4x, a4y, a4z = k4 * v4x, k4 * v4y, -9.81 + k4 * v4z

    npx = px + dt6 * (vx + 2.0 * v2x + 2.0 * v3x + v4x)
    npy = py + dt6 * (vy + 2.0 * v2y + 2.0 * v3y + v4y)
    npz = pz + dt6 * (vz + 2.0 * v2z + 2.0 * v3z + v4z)
    nvx = vx + dt6 * (a1x + 2.0 * a2x + 2.0 * a3x + a4x)
    nvy = vy + dt6 * (a1y + 2.0 * a2y + 2.0 * a3y + a4y)
    nvz = vz + dt6 * (a1z + 2.0 * a2z + 2.0 * a3z + a4z)
    return npx, npy, npz, nvx, nvy, nvz


def _rollout_shuttle_flight_fast_np(
    p0: np.ndarray,
    v0: np.ndarray,
    *,
    drag_k: float,
    net_x_m: float,
    dt: float = 0.030,
    n_steps: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Component-wise RK4 flight rollout returning `(land_x, land_y, net_z)` (C++ accelerated with NumPy fallback)."""
    if _FAST_RK4_CLIB is not None:
        p_c = np.ascontiguousarray(p0, dtype=np.float64)
        v_c = np.ascontiguousarray(v0, dtype=np.float64)
        n = int(p_c.shape[0])
        lx = np.empty(n, dtype=np.float64)
        ly = np.empty(n, dtype=np.float64)
        nz = np.empty(n, dtype=np.float64)
        _FAST_RK4_CLIB.rollout_flight_batch_c(
            n,
            p_c.ctypes.data_as(_C_DBL_P),
            v_c.ctypes.data_as(_C_DBL_P),
            float(drag_k),
            float(net_x_m),
            float(dt),
            int(n_steps),
            lx.ctypes.data_as(_C_DBL_P),
            ly.ctypes.data_as(_C_DBL_P),
            nz.ctypes.data_as(_C_DBL_P),
        )
        return lx, ly, nz
    px = p0[:, 0].astype(np.float64, copy=True)
    py = p0[:, 1].astype(np.float64, copy=True)
    pz = p0[:, 2].astype(np.float64, copy=True)
    vx = v0[:, 0].astype(np.float64, copy=True)
    vy = v0[:, 1].astype(np.float64, copy=True)
    vz = v0[:, 2].astype(np.float64, copy=True)

    n = px.shape[0]
    landed = np.zeros(n, dtype=bool)
    crossed = np.zeros(n, dtype=bool)
    lx = px.copy()
    ly = py.copy()
    nz = np.full(n, -10.0, dtype=np.float64)
    dk = float(drag_k)

    for _ in range(n_steps):
        npx, npy, npz, nvx, nvy, nvz = _rk4_step_fused_f64(px, py, pz, vx, vy, vz, dt, dk)

        c_now = (~crossed) & (~landed) & (px <= net_x_m) & (npx > net_x_m)
        if c_now.any():
            frac = np.clip((net_x_m - px[c_now]) / np.maximum(npx[c_now] - px[c_now], 1e-6), 0.0, 1.0)
            nz[c_now] = pz[c_now] + frac * (npz[c_now] - pz[c_now])
            crossed[c_now] = True

        l_now = (~landed) & (npz <= 0.0)
        if l_now.any():
            frac = np.clip(pz[l_now] / np.maximum(pz[l_now] - npz[l_now], 1e-6), 0.0, 1.0)
            lx[l_now] = px[l_now] + frac * (npx[l_now] - px[l_now])
            ly[l_now] = py[l_now] + frac * (npy[l_now] - py[l_now])
            landed[l_now] = True

        alive = ~landed
        if not alive.any():
            break
        px = np.where(alive, npx, px)
        py = np.where(alive, npy, py)
        pz = np.where(alive, npz, pz)
        vx = np.where(alive, nvx, vx)
        vy = np.where(alive, nvy, vy)
        vz = np.where(alive, nvz, vz)

    if not landed.all():
        not_l = ~landed
        lx[not_l] = px[not_l]
        ly[not_l] = py[not_l]
    return lx, ly, nz


def solve_ballistic_return_command_np(
    p_hit: np.ndarray,
    v_in: np.ndarray,
    aim_xy: np.ndarray,
    *,
    net_x_m: float = 1.50,
    net_clearance_z_m: float = 1.824,
    drag_k: float = 1.0 / 4.1,
    restitution: float = 0.584,
    tangential_retention: float = 0.730,
    speed_bounds: tuple[float, float] = (-0.8, 4.35),
    elev_deg_bounds: tuple[float, float] = (6.0, 62.0),
    yaw_deg_bounds: tuple[float, float] = (-42.0, 42.0),
    shooting_iters: int = 2,
    pd_lag_comp_mps: float = 0.0,
    allow_zero_shooting: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy drop-in equivalent of `shuttle_perception.solve_ballistic_return_command` (<0.15 ms)."""
    ph = np.asarray(p_hit, dtype=np.float64).reshape(-1, 3)
    vi = np.asarray(v_in, dtype=np.float64).reshape(-1, 3)
    aim = np.asarray(aim_xy, dtype=np.float64).reshape(-1, 2)

    dk = float(drag_k)
    high_drag = dk > 0.10
    dx = np.maximum(aim[:, 0] - ph[:, 0], 0.85 if high_drag else 1.0)
    dy = aim[:, 1] - ph[:, 1]
    z0 = ph[:, 2]
    is_drop = aim[:, 0] < (2.70 if high_drag else 3.45)

    if high_drag:
        d_to_net = np.maximum(float(net_x_m) - ph[:, 0], 0.35)
        lag_c = max(0.0, float(pd_lag_comp_mps))
        drop_nc = np.full_like(z0, max(1.85 + 0.35 * lag_c, float(net_clearance_z_m) + 0.02 + 0.35 * lag_c))
        deep_nc = np.clip(1.85 + 0.65 * lag_c + 0.32 * d_to_net, 2.06 + 0.50 * lag_c, 2.38 + 0.60 * lag_c)
        net_clear = np.where(is_drop, drop_nc, deep_nc)
        z_apex = np.where(is_drop, np.maximum(z0 + 0.35, net_clear + 0.25), np.maximum(z0 + 0.42, net_clear + 0.32))
        t_flight = np.clip(
            np.sqrt(2.0 * np.maximum(z_apex - z0, 0.12) / 9.81) + np.sqrt(2.0 * np.maximum(z_apex, 0.50) / 9.81),
            0.55,
            2.20,
        )
        aero_l = 1.0 / max(1e-3, dk)
        vx = (aero_l / t_flight) * (np.exp(np.minimum(dx / aero_l, 2.20)) - 1.0)
        vy = (aero_l / t_flight) * np.sign(dy) * (np.exp(np.minimum(np.abs(dy) / aero_l, 1.50)) - 1.0)
        vz = ((-z0 + 0.5 * 9.81 * t_flight * t_flight) / t_flight) * 1.25
        v_des = np.stack((vx, vy, vz), axis=-1)

        if allow_zero_shooting:
            n_shoot = 7 if int(shooting_iters) == 5 else max(0, int(shooting_iters))
        else:
            n_shoot = 7 if int(shooting_iters) == 5 else max(1, int(shooting_iters))
        for _ in range(n_shoot):
            lx, ly, nz = _rollout_shuttle_flight_fast_np(ph, v_des, drag_k=dk, net_x_m=net_x_m, dt=0.030, n_steps=100)
            crossed = nz > -5.0
            act_dx = np.maximum(lx - ph[:, 0], 0.40)
            sx = np.clip(dx / act_dx, 0.60, 1.60)
            v_des[:, 0] *= (0.10 + 0.90 * sx)
            act_dy = ly - ph[:, 1]
            v_des[:, 1] += 1.15 * (dy - act_dy) / np.maximum(t_flight, 0.45)
            low_net = (~crossed) | (nz < net_clear)
            too_high = crossed & (nz > net_clear + 0.35)
            v_des[:, 2] = np.where(low_net, v_des[:, 2] + np.clip(net_clear - np.maximum(nz, 0.0), 0.05, 1.8) * 1.8, v_des[:, 2])
            v_des[:, 2] = np.where(too_high, np.maximum(v_des[:, 2] - 0.35, 2.0), v_des[:, 2])
    else:
        net_clear = np.where(
            is_drop,
            np.full_like(z0, max(2.10, float(net_clearance_z_m) + 0.28)),
            np.full_like(z0, max(2.55, float(net_clearance_z_m) + 0.73)),
        )
        z_apex = np.where(is_drop, np.maximum(z0 + 0.35, net_clear + 0.18), np.maximum(z0 + 0.50, net_clear + 0.35))
        t_flight = np.clip(
            np.sqrt(2.0 * np.maximum(z_apex - z0, 0.12) / 9.81) + np.sqrt(2.0 * np.maximum(z_apex, 0.50) / 9.81),
            0.45,
            2.00,
        )
        v_des = np.stack((dx / t_flight, dy / t_flight, (-z0 + 0.5 * 9.81 * t_flight * t_flight) / t_flight), axis=-1)
        n_shoot = max(0 if allow_zero_shooting else 1, int(shooting_iters))
        for _ in range(n_shoot):
            lx, ly, nz = _rollout_shuttle_flight_fast_np(ph, v_des, drag_k=dk, net_x_m=net_x_m, dt=0.035, n_steps=80)
            crossed = nz > -5.0
            act_dx = np.maximum(lx - ph[:, 0], 0.50)
            sx = np.clip(dx / act_dx, 0.65, 1.45)
            v_des[:, 0] *= (0.15 + 0.85 * sx)
            act_dy = ly - ph[:, 1]
            v_des[:, 1] += 0.80 * (dy - act_dy) / np.maximum(t_flight, 0.45)
            low_net = (~crossed) | (nz < net_clear)
            too_high = crossed & (nz > net_clear + 0.35)
            v_des[:, 2] = np.where(low_net, v_des[:, 2] + np.clip(net_clear - np.maximum(nz, 0.0), 0.05, 1.5) * 1.4, v_des[:, 2])
            v_des[:, 2] = np.where(too_high, np.maximum(v_des[:, 2] - 0.30, 1.8), v_des[:, 2])

    a_t = float(tangential_retention)
    delta_v = v_des - a_t * vi
    dn = np.maximum(np.sqrt(np.sum(delta_v * delta_v, axis=-1, keepdims=True)), 1e-6)
    n_raw = delta_v / dn

    yaw_lo = math.radians(min(float(yaw_deg_bounds[0]), -42.0))
    yaw_hi = math.radians(max(float(yaw_deg_bounds[1]), 42.0))
    elev_lo = math.radians(min(float(elev_deg_bounds[0]), 6.0))
    elev_hi = math.radians(max(float(elev_deg_bounds[1]), 62.0))

    nx_pos = np.maximum(n_raw[:, 0], 1e-4)
    yaw = np.clip(np.arctan2(n_raw[:, 1], nx_pos), yaw_lo, yaw_hi)
    horiz = np.hypot(nx_pos, n_raw[:, 1])
    elev = np.clip(np.arctan2(n_raw[:, 2], horiz), elev_lo, elev_hi)

    ce, se = np.cos(elev), np.sin(elev)
    cy, sy = np.cos(yaw), np.sin(yaw)
    n_cmd = np.stack((ce * cy, ce * sy, se), axis=-1)
    n_cmd /= np.maximum(np.sqrt(np.sum(n_cmd * n_cmd, axis=-1, keepdims=True)), 1e-8)

    dv_n = np.sum((v_des - a_t * vi) * n_cmd, axis=-1)
    vin_n = np.sum(vi * n_cmd, axis=-1)
    spd_lo = np.where(is_drop, min(float(speed_bounds[0]), -1.2), min(float(speed_bounds[0]), 0.2))
    spd_hi = float(speed_bounds[1])
    raw_speed = (dv_n + (a_t + float(restitution)) * vin_n) / (1.0 + float(restitution))

    if high_drag:
        lag_c = max(0.0, float(pd_lag_comp_mps))
        if lag_c > 0.0:
            raw_speed = raw_speed + np.where(is_drop, 0.45 * lag_c, lag_c)
        over_frac = np.clip((raw_speed - spd_hi), 0.0, 1.0)
        if np.any(over_frac > 0.0):
            opt_elev = math.radians(46.0)
            elev_adj = np.where(over_frac > 0.0, (1.0 - 0.65 * over_frac) * elev + 0.65 * over_frac * np.maximum(elev, opt_elev), elev)
            ce2, se2 = np.cos(elev_adj), np.sin(elev_adj)
            n_cmd = np.stack((ce2 * cy, ce2 * sy, se2), axis=-1)
            n_cmd /= np.maximum(np.sqrt(np.sum(n_cmd * n_cmd, axis=-1, keepdims=True)), 1e-8)
            dv_n = np.sum((v_des - a_t * vi) * n_cmd, axis=-1)
            vin_n = np.sum(vi * n_cmd, axis=-1)
            raw_speed = (dv_n + (a_t + float(restitution)) * vin_n) / (1.0 + float(restitution))
            if lag_c > 0.0:
                raw_speed = raw_speed + np.where(is_drop, 0.45 * lag_c, lag_c)

    v_rkt_speed = np.clip(raw_speed, spd_lo, spd_hi)
    v_cmd = v_rkt_speed[:, None] * n_cmd
    return n_cmd.astype(np.float32), v_cmd.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Pre-Baked Pure-NumPy Neural Weight Kernel (`NumpyAZKernel`)
# ---------------------------------------------------------------------------

def _ln_silu_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    y = (x - mean) / np.sqrt(var + eps) * w + b
    return y / (1.0 + np.exp(-np.clip(y, -30.0, 30.0)))


def _extract_seq_mlp_np(seq: torch.nn.Sequential) -> list[tuple[str, Any]]:
    ops: list[tuple[str, Any]] = []
    for mod in seq:
        if isinstance(mod, torch.nn.Linear):
            ops.append(("linear", (mod.weight.detach().cpu().numpy().T.copy(), mod.bias.detach().cpu().numpy().copy())))
        elif isinstance(mod, torch.nn.LayerNorm):
            ops.append(("ln", (mod.weight.detach().cpu().numpy().copy(), mod.bias.detach().cpu().numpy().copy(), float(mod.eps))))
        elif isinstance(mod, torch.nn.SiLU):
            ops.append(("silu", None))
    # Fuse adjacent (ln, silu) pairs
    fused: list[tuple[str, Any]] = []
    i = 0
    while i < len(ops):
        if i + 1 < len(ops) and ops[i][0] == "ln" and ops[i + 1][0] == "silu":
            fused.append(("ln_silu", ops[i][1]))
            i += 2
        else:
            fused.append(ops[i])
            i += 1
    return fused


def _run_mlp_np(x: np.ndarray, ops: list[tuple[str, Any]]) -> np.ndarray:
    h = x
    for kind, params in ops:
        if kind == "linear":
            wt, b = params
            h = h @ wt + b
        elif kind == "ln_silu":
            w, b, eps = params
            h = _ln_silu_np(h, w, b, eps)
        elif kind == "ln":
            w, b, eps = params
            mean = h.mean(axis=-1, keepdims=True)
            var = np.mean((h - mean) ** 2, axis=-1, keepdims=True)
            h = (h - mean) / np.sqrt(var + eps) * w + b
        elif kind == "silu":
            h = h / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))
    return h


class NumpyAZKernel:
    """Zero-PyTorch-overhead float32 NumPy mirror of frozen `(DualTowerNet, M_phys, P_nat)`."""

    def __init__(
        self,
        catalog: ActionCatalog,
        net: DualTowerAlphaZeroNet,
        m_phys: TransitionPhysicalChanceModel,
        p_nat: NaturalTransitionPrior,
    ):
        self.catalog = catalog
        self.n_a = len(catalog)
        self.state_ops = _extract_seq_mlp_np(net.state_tower)
        self.action_ops = _extract_seq_mlp_np(net.action_tower)
        self.policy_ops = _extract_seq_mlp_np(net.policy_head)
        self.value_ops = _extract_seq_mlp_np(net.value_head)

        # Pre-bake static action embeddings `(N_A, 40)` + `defer_col (N_A, 1)` once!
        sk_w = net.skill_emb.weight.detach().cpu().numpy()
        zn_w = net.zone_emb.weight.detach().cpu().numpy()
        rc_w = net.rec_emb.weight.detach().cpu().numpy()
        s_ids = [min(MAX_SKILL_SLOTS - 1, max(0, a.skill_id)) for a in catalog.actions]
        z_ids = [min(MAX_ZONE_SLOTS - 1, max(0, a.zone_id + 1)) for a in catalog.actions]
        r_ids = [min(MAX_REC_SLOTS - 1, max(0, a.recovery_id + 1)) for a in catalog.actions]
        self.static_act_emb = np.concatenate((sk_w[s_ids], zn_w[z_ids], rc_w[r_ids]), axis=-1).astype(np.float32)  # (N_A, 40)
        self.defer_col = np.array([[1.0 if a.is_defer else 0.0] for a in catalog.actions], dtype=np.float32)  # (N_A, 1)
        self.act_x_buf = np.zeros((self.n_a, 52), dtype=np.float32)
        self.act_x_buf[:, :40] = self.static_act_emb
        self.act_x_buf[:, 51:52] = self.defer_col

        self.m_phys_calibrated = bool(m_phys.is_calibrated)
        self.m_phys_ops = _extract_seq_mlp_np(m_phys.net) if self.m_phys_calibrated else []
        self.p_nat_trained = bool(p_nat.is_trained)
        self.p_nat_ops = _extract_seq_mlp_np(p_nat.net) if self.p_nat_trained else []

    def eval_node(
        self,
        state_vec_57: np.ndarray,
        c_mat: np.ndarray,
        ood_vec: np.ndarray,
        valid_mask: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Return `(probs (N_A,), v_net float)` without computing unused `q_head`."""
        e_s = _run_mlp_np(state_vec_57.reshape(1, 57).astype(np.float32), self.state_ops)  # (1, 128)
        self.act_x_buf[:, 40:50] = c_mat
        self.act_x_buf[:, 50] = ood_vec
        e_a = _run_mlp_np(self.act_x_buf, self.action_ops)  # (N_A, 64)
        fused = np.concatenate((np.broadcast_to(e_s, (self.n_a, e_s.shape[1])), e_a), axis=-1)  # (N_A, 192)
        logits = _run_mlp_np(fused, self.policy_ops).reshape(self.n_a)
        masked = np.where(valid_mask > 0.5, logits, -1e9)
        m_max = float(np.max(masked))
        ex = np.exp(np.clip(masked - m_max, -60.0, 0.0))
        probs = (ex / max(1e-12, float(ex.sum()))).astype(np.float32)
        v_val = float(np.tanh(_run_mlp_np(e_s, self.value_ops).reshape(-1)[0]))
        return probs, v_val

    def eval_nodes_batch(
        self,
        state_vecs_b57: np.ndarray,
        c_mats_bna10: np.ndarray,
        ood_vecs_bna: np.ndarray,
        valid_masks_bna: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single-BLAS batched node eval for `B` child nodes simultaneously -> `(probs (B, N_A), v (B,))`."""
        bsz = state_vecs_b57.shape[0]
        e_s = _run_mlp_np(state_vecs_b57.astype(np.float32), self.state_ops)  # (B, 128)
        x_act = np.empty((bsz, self.n_a, 52), dtype=np.float32)
        x_act[:, :, :40] = self.static_act_emb[None, :, :]
        x_act[:, :, 40:50] = c_mats_bna10
        x_act[:, :, 50] = ood_vecs_bna
        x_act[:, :, 51:52] = self.defer_col[None, :, :]
        e_a = _run_mlp_np(x_act.reshape(bsz * self.n_a, 52), self.action_ops).reshape(bsz, self.n_a, -1)
        e_s_exp = np.broadcast_to(e_s[:, None, :], (bsz, self.n_a, e_s.shape[1]))
        fused = np.concatenate((e_s_exp, e_a), axis=-1).reshape(bsz * self.n_a, -1)
        logits = _run_mlp_np(fused, self.policy_ops).reshape(bsz, self.n_a)
        masked = np.where(valid_masks_bna > 0.5, logits, -1e9)
        m_max = np.max(masked, axis=-1, keepdims=True)
        ex = np.exp(np.clip(masked - m_max, -60.0, 0.0))
        probs = (ex / np.maximum(1e-12, np.sum(ex, axis=-1, keepdims=True))).astype(np.float32)
        vals = np.tanh(_run_mlp_np(e_s, self.value_ops).reshape(bsz)).astype(np.float32)
        return probs, vals

    def eval_values_batch(self, state_vecs_b57: np.ndarray) -> np.ndarray:
        e_s = _run_mlp_np(state_vecs_b57.astype(np.float32), self.state_ops)
        return np.tanh(_run_mlp_np(e_s, self.value_ops).reshape(-1)).astype(np.float32)

    def eval_m_phys_residual(self, feats_b60: np.ndarray) -> np.ndarray:
        return _run_mlp_np(feats_b60.astype(np.float32), self.m_phys_ops).astype(np.float32)

    def eval_p_nat(self, s_self: np.ndarray, k_prev: int, skill_ids: list[int]) -> dict[int, float]:
        if not self.p_nat_trained:
            v_xy = float(math.hypot(float(s_self[3]), float(s_self[4])))
            raw = {}
            for sid in skill_ids:
                w = 1.15 if (int(k_prev) == int(sid) and int(k_prev) != 0) else 1.0
                if int(sid) == 2 and v_xy > 0.75:
                    w *= 0.65
                raw[int(sid)] = w
            tot = max(1e-8, sum(raw.values()))
            return {sid: val / tot for sid, val in raw.items()}
        x = np.zeros((1, SELF_STATE_DIM + MAX_SKILL_SLOTS), dtype=np.float32)
        x[0, :SELF_STATE_DIM] = s_self
        x[0, SELF_STATE_DIM + min(MAX_SKILL_SLOTS - 1, max(0, int(k_prev)))] = 1.0
        logits = _run_mlp_np(x, self.p_nat_ops)[0]
        vals = {int(sid): math.exp(float(np.clip(logits[min(MAX_SKILL_SLOTS - 1, int(sid))], -10.0, 10.0))) for sid in skill_ids}
        tot = max(1e-8, sum(vals.values()))
        return {sid: v / tot for sid, v in vals.items()}


# ---------------------------------------------------------------------------
# 3. Zero-Duplication Opponent Trajectory + Summary Generator
# ---------------------------------------------------------------------------

def batch_generate_opp_trajs_and_summaries_np(
    state: MacroGameState,
    cps: list[PhysicalChancePrediction],
    t_opp: OpponentReachabilityModel,
    *,
    store_full_trajs: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[ShuttleTrajectoryCluster, ShuttleTrajectoryCluster]] | None]:
    """Single vectorized inline RK4 pass producing BOTH 17D leaf summaries AND full CausalTrajectoryClusters.

    Eliminates the 2.68 ms `generate_opponent_responses` duplication at every D2 expansion!
    """
    u_cnt = len(cps)
    pressures = np.zeros(u_cnt, dtype=np.float32)
    s_opp_pairs = np.zeros((u_cnt, 2, 5), dtype=np.float32)
    p0_arr = np.zeros((2 * u_cnt, 3), dtype=np.float64)
    tgt_arr = np.zeros((2 * u_cnt, 3), dtype=np.float64)
    tf_arr = np.zeros(2 * u_cnt, dtype=np.float64)

    p_opp_prev = state.s_opp[0:2]
    is_eth_real = t_opp.cfg.shuttle_physics_mode == "eth_real"
    back_open_x = -0.02 if is_eth_real else -0.92
    front_pivot_x = 0.46 if is_eth_real else 0.25

    for idx, cp in enumerate(cps):
        _pm, t_reach = t_opp.forced_miss_prob(state.s_opp, cp.p_land_xy, cp.t_flight_s, state.theta_opp)
        pressures[idx] = float(np.clip((t_reach - cp.t_flight_s + 0.34) / 0.42, 0.06, 0.92))
        p_land = cp.p_land_xy
        dp0, dp1 = float(p_land[0] - p_opp_prev[0]), float(p_land[1] - p_opp_prev[1])
        d_norm = math.hypot(dp0, dp1)
        spd_arr = min(float(state.theta_opp[0]) * 0.55, d_norm / max(0.30, cp.t_flight_s))
        inv_d = spd_arr / max(1e-4, d_norm)
        s_opp_pairs[idx, 0] = (p_land[0], p_land[1], dp0 * inv_d * 0.45, dp1 * inv_d * 0.45, 1.0)
        s_opp_pairs[idx, 1] = (p_land[0], p_land[1], -0.5, -0.35 * (1.0 if p_land[1] > 0 else (-1.0 if p_land[1] < 0 else 0.0)), 2.0)

        our_xy = cp.s_next_self[0:2]
        open_y = (-1.24 if float(our_xy[1]) >= 0.0 else +1.24) if is_eth_real else (-1.45 if float(our_xy[1]) >= 0.0 else +1.45)
        open_x = back_open_x if float(our_xy[0]) > front_pivot_x else +0.76
        p0_x = min(7.60, max(1.80, float(p_land[0])))
        p0_y = min(2.20, max(-2.20, float(p_land[1])))

        p0_arr[2 * idx] = (p0_x, p0_y, 1.15)
        tgt_arr[2 * idx] = (1.00, 0.16 * (-1.0 if p_land[1] > 0 else (1.0 if p_land[1] < 0 else 0.0)), 1.74)
        tf_arr[2 * idx] = 1.16

        p0_arr[2 * idx + 1] = (p0_x, p0_y, 1.15)
        tgt_arr[2 * idx + 1] = (open_x, open_y, 1.04)
        tf_arr[2 * idx + 1] = 0.96

    dk = float(t_opp.cfg.drag_k)
    n_steps = 38
    dt_f = 0.04
    b_tot = 2 * u_cnt

    if _FAST_RK4_CLIB is not None:
        p0_c = np.ascontiguousarray(p0_arr, dtype=np.float64)
        tgt_c = np.ascontiguousarray(tgt_arr, dtype=np.float64)
        tf_c = np.ascontiguousarray(tf_arr, dtype=np.float64)
        summaries = np.empty((b_tot, 17), dtype=np.float32)
        if store_full_trajs:
            pos_hist = np.empty((b_tot, n_steps, 3), dtype=np.float32)
            vel_hist = np.empty((b_tot, n_steps, 3), dtype=np.float32)
            ph_ptr = pos_hist.ctypes.data_as(_C_FLT_P)
            vh_ptr = vel_hist.ctypes.data_as(_C_FLT_P)
        else:
            pos_hist = vel_hist = None
            ph_ptr = _C_FLT_P()
            vh_ptr = _C_FLT_P()
        _FAST_RK4_CLIB.opp_trajs_batch_c(
            b_tot,
            p0_c.ctypes.data_as(_C_DBL_P),
            tgt_c.ctypes.data_as(_C_DBL_P),
            tf_c.ctypes.data_as(_C_DBL_P),
            dk,
            n_steps,
            dt_f,
            1 if store_full_trajs else 0,
            summaries.ctypes.data_as(_C_FLT_P),
            ph_ptr,
            vh_ptr,
        )
        trajs_out = None
        if store_full_trajs:
            times_f32 = (np.arange(1, n_steps + 1, dtype=np.float32) * np.float32(dt_f))
            cov_mat = np.diag(np.array([0.000933, 0.000933, 0.001214], dtype=np.float32))
            trajs_out = []
            for idx in range(u_cnt):
                r0, r1 = 2 * idx, 2 * idx + 1
                c0 = ShuttleTrajectoryCluster(times_s=times_f32, positions_m=pos_hist[r0], velocities_mps=vel_hist[r0], cov_pos_m2=cov_mat, obs_frames=10)
                c1 = ShuttleTrajectoryCluster(times_s=times_f32, positions_m=pos_hist[r1], velocities_mps=vel_hist[r1], cov_pos_m2=cov_mat, obs_frames=10)
                trajs_out.append((c0, c1))
        return pressures, s_opp_pairs, summaries.reshape(u_cnt, 2, 17), trajs_out

    dpx = tgt_arr[:, 0] - p0_arr[:, 0]
    dpy = tgt_arr[:, 1] - p0_arr[:, 1]
    dpz = tgt_arr[:, 2] - p0_arr[:, 2]
    if dk > 0.10:
        l_aero = 1.0 / dk
        v0x = np.sign(dpx) * (l_aero / tf_arr) * (np.exp(np.minimum(2.3, np.abs(dpx) / l_aero)) - 1.0)
        v0y = np.sign(dpy) * (l_aero / tf_arr) * (np.exp(np.minimum(1.6, np.abs(dpy) / l_aero)) - 1.0)
        v0z = ((dpz + 0.5 * 9.81 * tf_arr * tf_arr) / tf_arr) * 1.32
    else:
        v0x = dpx / tf_arr
        v0y = dpy / tf_arr
        v0z = (dpz + 0.5 * 9.81 * tf_arr * tf_arr) / tf_arr

    scale = 1.45 if dk > 0.10 else 0.95
    dt_shoot = tf_arr / 12.0
    for _ in range(2):
        px, py, pz = p0_arr[:, 0].copy(), p0_arr[:, 1].copy(), p0_arr[:, 2].copy()
        vx, vy, vz = v0x.copy(), v0y.copy(), v0z.copy()
        for _st in range(12):
            px, py, pz, vx, vy, vz = _rk4_step_fused_f64(px, py, pz, vx, vy, vz, dt_shoot, dk)
        v0x += scale * (tgt_arr[:, 0] - px) / tf_arr
        v0y += scale * (tgt_arr[:, 1] - py) / tf_arr
        v0z += scale * (tgt_arr[:, 2] - pz) / tf_arr
    if dk > 0.10:
        v0z = np.where(v0z < 5.5, np.maximum(v0z, 7.2), v0z)

    # Forward RK4 (38 steps @ dt=0.04s -> horizon 1.52s)
    n_steps = 38
    dt_f = 0.04
    i_early = n_steps // 4
    i_mid = n_steps // 2
    t_mid = float((i_mid + 1) * dt_f)

    px, py, pz = p0_arr[:, 0].copy(), p0_arr[:, 1].copy(), p0_arr[:, 2].copy()
    vx, vy, vz = v0x.copy(), v0y.copy(), v0z.copy()
    b_tot = 2 * u_cnt

    if store_full_trajs:
        pos_hist = np.empty((b_tot, n_steps, 3), dtype=np.float32)
        vel_hist = np.empty((b_tot, n_steps, 3), dtype=np.float32)
        times_f32 = (np.arange(1, n_steps + 1, dtype=np.float32) * np.float32(dt_f))
    else:
        pos_hist = vel_hist = times_f32 = None

    pe = np.empty((b_tot, 3), dtype=np.float32)
    ve = np.empty((b_tot, 3), dtype=np.float32)
    pm = np.empty((b_tot, 3), dtype=np.float32)
    vm = np.empty((b_tot, 3), dtype=np.float32)

    for st_i in range(n_steps):
        alive = pz > 0.02
        npx, npy, npz, nvx, nvy, nvz = _rk4_step_fused_f64(px, py, pz, vx, vy, vz, dt_f, dk)
        px = np.where(alive, npx, px)
        py = np.where(alive, npy, py)
        pz = np.where(alive, npz, pz)
        vx = np.where(alive, nvx, 0.0)
        vy = np.where(alive, nvy, 0.0)
        vz = np.where(alive, nvz, 0.0)

        if store_full_trajs:
            pos_hist[:, st_i, 0] = px
            pos_hist[:, st_i, 1] = py
            pos_hist[:, st_i, 2] = pz
            vel_hist[:, st_i, 0] = vx
            vel_hist[:, st_i, 1] = vy
            vel_hist[:, st_i, 2] = vz

        if st_i == i_early:
            pe[:, 0], pe[:, 1], pe[:, 2] = px, py, pz
            ve[:, 0], ve[:, 1], ve[:, 2] = vx, vy, vz
        elif st_i == i_mid:
            pm[:, 0], pm[:, 1], pm[:, 2] = px, py, pz
            vm[:, 0], vm[:, 1], vm[:, 2] = vx, vy, vz

    summaries = np.empty((b_tot, 17), dtype=np.float32)
    summaries[:, 0:3] = pe
    summaries[:, 3:6] = ve
    summaries[:, 6:9] = pm
    summaries[:, 9:12] = vm
    summaries[:, 12] = px
    summaries[:, 13] = py
    summaries[:, 14] = pz
    summaries[:, 15] = t_mid
    summaries[:, 16] = 0.00308

    trajs_out = None
    if store_full_trajs:
        cov_mat = np.diag(np.array([0.000933, 0.000933, 0.001214], dtype=np.float32))
        trajs_out = []
        for idx in range(u_cnt):
            r0, r1 = 2 * idx, 2 * idx + 1
            c0 = ShuttleTrajectoryCluster(times_s=times_f32, positions_m=pos_hist[r0], velocities_mps=vel_hist[r0], cov_pos_m2=cov_mat, obs_frames=10)
            c1 = ShuttleTrajectoryCluster(times_s=times_f32, positions_m=pos_hist[r1], velocities_mps=vel_hist[r1], cov_pos_m2=cov_mat, obs_frames=10)
            trajs_out.append((c0, c1))

    return pressures, s_opp_pairs, summaries.reshape(u_cnt, 2, 17), trajs_out


# ---------------------------------------------------------------------------
# 4. Fast Real-Time Embodied Stochastic MCTS (D2/D3 <= 4 ms CPU P99!)
# ---------------------------------------------------------------------------

@dataclass
class _FastEdge:
    visits: int = 0
    q_sum: float = 0.0
    prior_tilde: float = 0.0
    chance_pred: PhysicalChancePrediction | None = None
    leaf_neg_v_opp: float | None = None
    p_miss: float = 0.0
    p_opp_kill: float = 0.0
    opp_branches: list[tuple[float, MacroGameState]] | None = None
    opp_children: list["_FastNode | None"] | None = None
    cached_traj_pair: tuple[ShuttleTrajectoryCluster, ShuttleTrajectoryCluster] | None = None
    cached_s_opp_pair: np.ndarray | None = None
    cached_pressure: float = 0.5
    child_visits_d2: int = 0

    @property
    def q_mean(self) -> float:
        return self.q_sum / self.visits if self.visits > 0 else 0.0


@dataclass
class _FastNode:
    state: MacroGameState
    valid_mask: np.ndarray
    c_mat: np.ndarray
    ood_vec: np.ndarray
    v_net: float
    edges: dict[int, _FastEdge] = field(default_factory=dict)


class FastEmbodiedStochasticMCTS:
    """Drop-in high-speed pure-NumPy D2/D3 MCTS with exact depth & deadline instrumentation."""

    def __init__(
        self,
        catalog: ActionCatalog,
        cfg: ESMSGConfig,
        net: DualTowerAlphaZeroNet,
        ood_barrier: GMMInitiationOODBarrier,
        m_phys: TransitionPhysicalChanceModel,
        p_nat: NaturalTransitionPrior,
        t_opp: OpponentReachabilityModel,
        *,
        speed_cap_eth_real: float = 4.35,
        allow_zero_shooting: bool = True,
    ):
        self.catalog = catalog
        self.cfg = cfg
        self.ood_barrier = ood_barrier
        self.m_phys = m_phys
        self.t_opp = t_opp
        self.kernel = NumpyAZKernel(catalog, net, m_phys, p_nat)
        self.speed_cap_eth_real = float(speed_cap_eth_real)
        self.allow_zero_shooting = bool(allow_zero_shooting)
        self._skill_ids = sorted(catalog.skills.keys())
        # Pre-baked contiguous action catalog arrays for zero-loop vectorized M_phys & geometry
        n_a = len(catalog)
        self._act_is_defer = np.array([a.is_defer for a in catalog.actions], dtype=bool)
        self._act_is_smash = np.array([a.skill_name == "jump_smash" for a in catalog.actions], dtype=bool)
        self._act_is_drop = np.array([(not a.is_defer) and (a.skill_name != "jump_smash") and (a.zone_name == "front_drop") for a in catalog.actions], dtype=bool)
        self._act_skill_id = np.array([a.skill_id for a in catalog.actions], dtype=np.int32)
        self._act_aim_xy = np.array([a.aim_xy_m for a in catalog.actions], dtype=np.float32)
        self._act_ready_xy = np.array([a.ready_xy_m for a in catalog.actions], dtype=np.float32)
        self._is_eth_real = (cfg.shuttle_physics_mode == "eth_real")

    def _compute_legality_and_geometry_np(
        self,
        state: MacroGameState,
        *,
        shooting_iters: int,
        precomputed_skill_oods: dict[int, float] | None = None,
        allow_safe_abort: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_a = len(self.catalog)
        mask = np.zeros(n_a, dtype=np.float32)
        c_mat = np.zeros((n_a, 10), dtype=np.float32)
        ood_vec = np.zeros(n_a, dtype=np.float32)

        x_base = float(state.s_self[0])
        vx_base = float(state.s_self[3])
        ee_nom_x = x_base + 0.20 * vx_base + 0.24
        ee_nom_y = float(state.s_self[1]) + 0.20 * float(state.s_self[4])

        ts = state.traj_ball.times_s
        ps = state.traj_ball.positions_m
        vs = state.traj_ball.velocities_mps

        skill_oods: dict[int, float] = {}
        skill_hits: dict[int, tuple[bool, np.ndarray, np.ndarray, float, float]] = {}
        for sid, sk in self.catalog.skills.items():
            skill_oods[sid] = (
                precomputed_skill_oods[sid]
                if (precomputed_skill_oods is not None and sid in precomputed_skill_oods)
                else self.ood_barrier.ood_distance(sid, state.s_self)
            )
            m_sk = (
                (ts >= sk.min_time_to_hit_s)
                & (ps[:, 2] >= sk.z_range_m[0])
                & (ps[:, 2] <= sk.z_range_m[1])
                & (vs[:, 2] < -0.35)
                & (ps[:, 0] >= sk.x_range_m[0])
                & (ps[:, 0] <= sk.x_range_m[1])
                & (np.abs(ps[:, 1]) <= sk.y_abs_max_m)
            )
            if not np.any(m_sk):
                skill_hits[sid] = (False, np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), -1.0, -1.0)
                continue
            idxs = np.flatnonzero(m_sk)
            cand_p = ps[idxs]
            cand_t = ts[idxs]
            dist_xy = np.hypot(cand_p[:, 0] - ee_nom_x, cand_p[:, 1] - ee_nom_y)
            denom = np.maximum(0.10, 1.65 * np.maximum(0.08, cand_t - 0.22))
            cost = (dist_xy / denom) ** 2 + 2.2 * (cand_p[:, 2] - sk.z_sweet_m) ** 2
            bl = int(np.argmin(cost))
            t_hit = float(cand_t[bl])
            reach_margin = t_hit - (float(dist_xy[bl]) / 1.65 + 0.22)
            skill_hits[sid] = (reach_margin >= -0.22, cand_p[bl].astype(np.float32), vs[idxs[bl]].astype(np.float32), t_hit, reach_margin)

        zone_cmd_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        nh_keys: list[tuple[int, int]] = []
        nh_p, nh_v, nh_aim = [], [], []
        for sid, sk in self.catalog.skills.items():
            feas, p_hit, v_in, _th, _rm = skill_hits[sid]
            if not feas and sk.name != "eth_normal_hit":
                continue
            for zid, (_zname, aim_tup) in sk.landing_zones.items():
                ax, ay = float(aim_tup[0]), float(aim_tup[1])
                if sk.name == "jump_smash":
                    dx = max(1.0, ax - float(p_hit[0]))
                    dy = ay - float(p_hit[1])
                    dz = -float(p_hit[2]) * 0.85
                    nrm = max(1e-6, math.sqrt(dx * dx + dy * dy + dz * dz))
                    n_c = np.array([dx / nrm, dy / nrm, dz / nrm], dtype=np.float32)
                    zone_cmd_cache[(sid, zid)] = (n_c, (4.60 * n_c).astype(np.float32))
                else:
                    if self.cfg.shuttle_physics_mode == "eth_real":
                        is_drop = ax < 2.70
                        max_x = min(2.65, max(1.98, float(p_hit[0]) + 3.05)) if is_drop else max(2.75, float(p_hit[0]) + 3.55)
                        ax = min(ax, max_x)
                    nh_keys.append((sid, zid))
                    nh_p.append(p_hit)
                    nh_v.append(v_in)
                    nh_aim.append((ax, ay))

        if nh_keys:
            spd_hi = self.speed_cap_eth_real if self.cfg.shuttle_physics_mode == "eth_real" else 6.20
            n_np, v_np = solve_ballistic_return_command_np(
                np.asarray(nh_p, dtype=np.float64),
                np.asarray(nh_v, dtype=np.float64),
                np.asarray(nh_aim, dtype=np.float64),
                net_x_m=self.cfg.net_x_m,
                net_clearance_z_m=self.cfg.net_top_z_m + 0.30,
                drag_k=self.cfg.drag_k,
                restitution=self.cfg.restitution,
                tangential_retention=self.cfg.tangential_retention,
                speed_bounds=(-0.8, spd_hi),
                shooting_iters=int(shooting_iters),
                allow_zero_shooting=self.allow_zero_shooting,
            )
            for i_k, key in enumerate(nh_keys):
                zone_cmd_cache[key] = (n_np[i_k], v_np[i_k])

        best_fb_id = 1
        best_fb_score = 1e9
        for aid, act in enumerate(self.catalog.actions):
            if act.is_defer:
                ood_vec[aid] = 0.0
                defer_ok = (
                    state.allow_defer
                    and state.traj_ball.cov_trace >= self.cfg.defer_cov_trace_min
                    and float(ts[-1]) >= self.cfg.defer_min_time_to_hit_s
                )
                mask[aid] = 1.0 if defer_ok else 0.0
                continue
            sk = self.catalog.skills[act.skill_id]
            d_ood = skill_oods[act.skill_id]
            ood_vec[aid] = d_ood
            feas, p_hit, _vin, t_hit, reach_margin = skill_hits[act.skill_id]
            n_c, v_c = zone_cmd_cache.get((act.skill_id, act.zone_id), (np.array([1.0, 0.0, 0.0], dtype=np.float32), np.zeros(3, dtype=np.float32)))
            c_mat[aid, 0:3] = p_hit
            c_mat[aid, 3:6] = n_c
            c_mat[aid, 6:9] = v_c
            c_mat[aid, 9] = max(0.0, t_hit)

            pred_front_x = x_base + max(0.0, vx_base) * sk.t_approach_s + sk.dx_drift_m
            net_safe = pred_front_x <= sk.x_safe_net_m
            ood_safe = d_ood <= sk.ood_threshold_eta
            if net_safe and ood_safe and feas:
                mask[aid] = 1.0
            if sk.name == "eth_normal_hit" and act.zone_id == 1 and act.recovery_id == 0:
                fb_score = d_ood + (0.0 if net_safe else 5.0) - reach_margin
                if fb_score < best_fb_score:
                    best_fb_score = fb_score
                    best_fb_id = aid

        if float(mask.sum()) < 0.5 and not allow_safe_abort:
            mask[best_fb_id] = 1.0
        return mask, c_mat, ood_vec

    def _predict_m_phys_batch_np(
        self,
        s_self: np.ndarray,
        k_prev: int,
        valid_aids: list[int],
        c_rows: np.ndarray,
        ood_vals: np.ndarray,
    ) -> list[PhysicalChancePrediction]:
        """Fully vectorized NumPy analytical anchor + residual MLP (~0.07 ms for 14 actions, 5x faster)."""
        m = len(valid_aids)
        idx_arr = np.asarray(valid_aids, dtype=np.int32)
        is_defer = self._act_is_defer[idx_arr]
        is_smash = self._act_is_smash[idx_arr]
        is_drop = self._act_is_drop[idx_arr]
        sk_ids = self._act_skill_id[idx_arr]
        aim_xy = self._act_aim_xy[idx_arr]
        rdy_xy = self._act_ready_xy[idx_arr]

        p_hit = c_rows[:, 0:3]
        t_hit = np.maximum(0.15, c_rows[:, 9])
        eff_xy = s_self[0:2] + 0.18 * s_self[3:5]
        dist_to_hit = np.hypot(p_hit[:, 0] - eff_xy[0], p_hit[:, 1] - eff_xy[1])
        req_v = dist_to_hit / np.maximum(0.20, t_hit)
        switched = (int(k_prev) != 0) & (sk_ids != int(k_prev))
        ood = ood_vals

        # Vectorized smash vs normal analytical logits & kinematics
        sm_base_logit = 2.25 - 1.25 * np.maximum(0.0, dist_to_hit - 0.36) - 0.40 * np.maximum(0.0, ood - 2.4) - np.where(switched, 0.12, 0.0)
        sm_fall_logit = -5.4 + 0.75 * np.maximum(0.0, ood - 3.4) + 0.85 * np.maximum(0.0, req_v - 1.55)
        sm_t_fl = 0.418 + 0.02 * np.maximum(0.0, aim_xy[:, 0] - 3.30)
        sm_t_rec = np.full(m, 0.68, dtype=np.float32)
        sm_c_tr = np.where(switched, 0.34, 0.20) + 0.05 * ood
        sm_lx = aim_xy[:, 0]

        nh_base_logit = 1.95 - 0.95 * np.maximum(0.0, req_v - 1.35) - 0.28 * np.maximum(0.0, ood - 2.6) - np.where(p_hit[:, 2] > 1.32, 0.25, 0.0) - np.where(is_drop, 0.16, 0.0)
        nh_fall_logit = -6.0 + 0.55 * np.maximum(0.0, ood - 4.0)
        if self._is_eth_real:
            max_x = np.where(is_drop, np.minimum(2.75, np.maximum(2.05, p_hit[:, 0] + 3.25)), np.maximum(2.85, p_hit[:, 0] + 3.85))
            nh_lx = np.minimum(aim_xy[:, 0], max_x)
            nh_t_fl = np.where(is_drop, 0.86, 0.98 + 0.08 * np.maximum(0.0, nh_lx - 3.40))
        else:
            nh_lx = aim_xy[:, 0]
            nh_t_fl = np.where(is_drop, 0.88, 1.18)
        rec_dist = np.hypot(p_hit[:, 0] - rdy_xy[:, 0], p_hit[:, 1] - rdy_xy[:, 1])
        nh_t_rec = 0.36 + 0.24 * rec_dist
        nh_c_tr = np.where(switched, 0.20, 0.06) + 0.04 * ood + 0.04 * rec_dist

        base_logit = np.where(is_smash, sm_base_logit, nh_base_logit)
        fall_logit = np.where(is_smash, sm_fall_logit, nh_fall_logit)
        t_fl = np.where(is_smash, sm_t_fl, nh_t_fl)
        t_rec = np.where(is_smash, sm_t_rec, nh_t_rec)
        c_tr = np.where(is_smash, sm_c_tr, nh_c_tr)
        lx = np.where(is_smash, sm_lx, nh_lx)
        ly = aim_xy[:, 1].copy()

        # Vectorized calibrated MLP residual pass (single BLAS call!)
        if self.kernel.m_phys_calibrated:
            non_def = ~is_defer
            if np.any(non_def):
                nd_idx = np.flatnonzero(non_def)
                feats = np.zeros((nd_idx.size, 60), dtype=np.float32)
                feats[:, 0:SELF_STATE_DIM] = s_self
                feats[:, SELF_STATE_DIM + min(MAX_SKILL_SLOTS - 1, max(0, int(k_prev)))] = 1.0
                feats[np.arange(nd_idx.size), SELF_STATE_DIM + MAX_SKILL_SLOTS + np.clip(sk_ids[nd_idx], 0, MAX_SKILL_SLOTS - 1)] = 1.0
                feats[:, 45:47] = aim_xy[nd_idx]
                feats[:, 47:49] = rdy_xy[nd_idx]
                feats[:, 49:59] = c_rows[nd_idx]
                feats[:, 59] = ood[nd_idx]
                res_all = self.kernel.eval_m_phys_residual(feats)
                base_logit[nd_idx] = np.clip(base_logit[nd_idx], -8.0, 8.0) + res_all[:, 0]
                fall_logit[nd_idx] = np.clip(fall_logit[nd_idx], -9.0, 6.0) + res_all[:, 1]
                lx[nd_idx] = np.clip(lx[nd_idx] + 0.50 * res_all[:, 2], 1.55, 8.10)
                ly[nd_idx] = np.clip(ly[nd_idx] + 0.50 * res_all[:, 3], -2.55, 2.55)
                t_fl[nd_idx] = np.clip(t_fl[nd_idx] + 0.25 * res_all[:, 4], 0.26, 1.85)
                t_rec[nd_idx] = np.clip(t_rec[nd_idx] + 0.25 * res_all[:, 5], 0.20, 1.50)
                c_tr[nd_idx] = np.maximum(0.0, c_tr[nd_idx] + 0.25 * res_all[:, 6])

        p_leg = 1.0 / (1.0 + np.exp(-np.clip(base_logit, -8.0, 8.0)))
        p_fl = 1.0 / (1.0 + np.exp(-np.clip(fall_logit, -9.0, 6.0)))

        # Vectorized post-hit S_hub state template
        s_next_all = np.broadcast_to(s_self.astype(np.float32), (m, SELF_STATE_DIM)).copy()
        alpha_rec = np.clip(t_fl / np.maximum(0.35, t_rec + 0.25), 0.35, 0.92)
        st_x = np.minimum(1.06, p_hit[:, 0] - 0.24)
        st_y = p_hit[:, 1]
        s_next_all[:, 0] = (1.0 - alpha_rec) * st_x + alpha_rec * rdy_xy[:, 0]
        s_next_all[:, 1] = (1.0 - alpha_rec) * st_y + alpha_rec * rdy_xy[:, 1]
        s_next_all[:, 2] = 0.315
        rem_x = rdy_xy[:, 0] - s_next_all[:, 0]
        rem_y = rdy_xy[:, 1] - s_next_all[:, 1]
        rem_n = np.hypot(rem_x, rem_y)
        spd = np.where(rem_n > 0.03, np.minimum(0.24, rem_n * 0.8) / np.maximum(1e-4, rem_n), 0.0)
        s_next_all[:, 3] = rem_x * spd
        s_next_all[:, 4] = rem_y * spd
        s_next_all[:, 5:9] = 0.0
        s_next_all[:, 9:11] = 0.0
        s_next_all[:, 11] = -1.0
        s_next_all[:, 12] = 0.0
        s_next_all[:, 13:17] = 1.0
        s_next_all[:, 23:29] = 0.0

        out: list[PhysicalChancePrediction] = []
        for i in range(m):
            if is_defer[i]:
                out.append(PhysicalChancePrediction(1.0, 0.0, np.zeros(2, dtype=np.float32), 0.10, s_self.copy().astype(np.float32), 0.10, 0.01))
            else:
                out.append(
                    PhysicalChancePrediction(
                        p_legal=float(p_leg[i]),
                        p_fall=float(p_fl[i]),
                        p_land_xy=np.array([float(lx[i]), float(ly[i])], dtype=np.float32),
                        t_flight_s=float(t_fl[i]),
                        s_next_self=s_next_all[i],
                        t_recovery_s=float(t_rec[i]),
                        c_trans=float(max(0.0, c_tr[i])),
                    )
                )
        return out

    def _expand_node(
        self,
        state: MacroGameState,
        *,
        lambda_p: float,
        shooting_iters: int,
        eager_leaves: bool,
        store_full_trajs: bool,
    ) -> _FastNode:
        mask, c_mat, ood_vec = self._compute_legality_and_geometry_np(state, shooting_iters=shooting_iters)
        s_vec = encode_macro_state_vector(state)
        p_pol, v_val = self.kernel.eval_node(s_vec, c_mat, ood_vec, mask)

        nat_map = self.kernel.eval_p_nat(state.s_self, state.k_prev, self._skill_ids) if lambda_p > 1e-6 else {}
        raw_tilde = np.zeros(len(self.catalog), dtype=np.float64)
        for aid, act in enumerate(self.catalog.actions):
            if mask[aid] < 0.5:
                continue
            p_base = max(1e-6, float(p_pol[aid]))
            if lambda_p > 1e-6 and not act.is_defer:
                pn = nat_map.get(act.skill_id, 1.0 / max(1, len(self._skill_ids)))
                raw_tilde[aid] = p_base * ((pn + 1e-3) ** float(lambda_p))
            else:
                raw_tilde[aid] = p_base
        tot = float(raw_tilde.sum())
        if tot <= 1e-12:
            raw_tilde = mask.astype(np.float64) / max(1.0, float(mask.sum()))
        else:
            raw_tilde /= tot

        valid_aids = [aid for aid in range(len(self.catalog)) if mask[aid] > 0.5]
        valid_acts = [self.catalog[aid] for aid in valid_aids]
        batch_cp = self._predict_m_phys_batch_np(state.s_self, state.k_prev, valid_aids, c_mat[valid_aids], ood_vec[valid_aids])

        edges: dict[int, _FastEdge] = {}
        phys_indices = [idx for idx, act in enumerate(valid_acts) if not act.is_defer]

        leaf_vals_map: dict[int, float] = {}
        edge_traj_map: dict[int, tuple[ShuttleTrajectoryCluster, ShuttleTrajectoryCluster]] = {}
        edge_sopp_map: dict[int, np.ndarray] = {}
        edge_press_map: dict[int, float] = {}

        if eager_leaves and phys_indices:
            # Key by (skill_id, zone_id, recovery_id) to preserve distinct opponent attack corners per ready_xy!
            unique_cps: list[PhysicalChancePrediction] = []
            key_to_uidx: dict[tuple[int, int, int], int] = {}
            for idx in phys_indices:
                act = valid_acts[idx]
                k3 = (act.skill_id, act.zone_id, act.recovery_id)
                if k3 not in key_to_uidx:
                    key_to_uidx[k3] = len(unique_cps)
                    unique_cps.append(batch_cp[idx])

            pressures, s_opp_pairs, traj_sums, trajs_opt = batch_generate_opp_trajs_and_summaries_np(
                state, unique_cps, self.t_opp, store_full_trajs=store_full_trajs
            )
            leaf_s_batch = np.zeros((2 * len(phys_indices), 57), dtype=np.float32)
            theta_f = np.asarray(state.theta_opp, dtype=np.float32).reshape(OPP_BELIEF_DIM)
            for pair_i, idx in enumerate(phys_indices):
                act = valid_acts[idx]
                cp_i = batch_cp[idx]
                uidx = key_to_uidx[(act.skill_id, act.zone_id, act.recovery_id)]
                r0, r1 = 2 * pair_i, 2 * pair_i + 1
                kp_i = min(2, max(0, int(act.skill_id)))
                leaf_s_batch[r0, 0:29] = cp_i.s_next_self
                leaf_s_batch[r0, 29:34] = s_opp_pairs[uidx, 0]
                leaf_s_batch[r0, 34:37] = theta_f
                leaf_s_batch[r0, 37 + kp_i] = 1.0
                leaf_s_batch[r0, 40:57] = traj_sums[uidx, 0]

                leaf_s_batch[r1, 0:29] = cp_i.s_next_self
                leaf_s_batch[r1, 29:34] = s_opp_pairs[uidx, 1]
                leaf_s_batch[r1, 34:37] = theta_f
                leaf_s_batch[r1, 37 + kp_i] = 1.0
                leaf_s_batch[r1, 40:57] = traj_sums[uidx, 1]

                edge_press_map[idx] = float(pressures[uidx])
                edge_sopp_map[idx] = s_opp_pairs[uidx]
                if trajs_opt is not None:
                    edge_traj_map[idx] = trajs_opt[uidx]

            v_all = self.kernel.eval_values_batch(leaf_s_batch)
            for pair_i, idx in enumerate(phys_indices):
                p0 = edge_press_map[idx]
                leaf_vals_map[idx] = p0 * float(v_all[2 * pair_i]) + (1.0 - p0) * float(v_all[2 * pair_i + 1])

        for idx, aid in enumerate(valid_aids):
            act = valid_acts[idx]
            cp_i = batch_cp[idx]
            if not act.is_defer:
                pm, _ = self.t_opp.forced_miss_prob(state.s_opp, cp_i.p_land_xy, cp_i.t_flight_s, state.theta_opp)
                pk = self.t_opp.opponent_counter_kill_prob(state, cp_i)
            else:
                pm, pk = 0.0, 0.0
            edges[aid] = _FastEdge(
                prior_tilde=float(raw_tilde[aid]),
                chance_pred=cp_i,
                leaf_neg_v_opp=leaf_vals_map.get(idx),
                p_miss=pm,
                p_opp_kill=pk,
                cached_traj_pair=edge_traj_map.get(idx),
                cached_s_opp_pair=edge_sopp_map.get(idx),
                cached_pressure=edge_press_map.get(idx, 0.5),
            )

        return _FastNode(state=state, valid_mask=mask, c_mat=c_mat, ood_vec=ood_vec, v_net=v_val, edges=edges)

    def _lazy_eval_leaf(self, state: MacroGameState, act: TacticalAction, edge: _FastEdge) -> float:
        if edge.leaf_neg_v_opp is not None:
            return edge.leaf_neg_v_opp
        assert edge.chance_pred is not None
        pressures, s_opp_pairs, traj_sums, trajs_opt = batch_generate_opp_trajs_and_summaries_np(
            state, [edge.chance_pred], self.t_opp, store_full_trajs=False
        )
        s_b = np.zeros((2, 57), dtype=np.float32)
        theta_f = np.asarray(state.theta_opp, dtype=np.float32).reshape(OPP_BELIEF_DIM)
        kp_i = min(2, max(0, int(act.skill_id)))
        for b in (0, 1):
            s_b[b, 0:29] = edge.chance_pred.s_next_self
            s_b[b, 29:34] = s_opp_pairs[0, b]
            s_b[b, 34:37] = theta_f
            s_b[b, 37 + kp_i] = 1.0
            s_b[b, 40:57] = traj_sums[0, b]
        v2 = self.kernel.eval_values_batch(s_b)
        p0 = float(pressures[0])
        edge.leaf_neg_v_opp = p0 * float(v2[0]) + (1.0 - p0) * float(v2[1])
        return edge.leaf_neg_v_opp

    def _materialize_opp_branches(self, state: MacroGameState, act: TacticalAction, edge: _FastEdge) -> None:
        if edge.opp_branches is not None:
            return
        assert edge.chance_pred is not None
        if edge.cached_traj_pair is not None and edge.cached_s_opp_pair is not None:
            p0 = edge.cached_pressure
            t0, t1 = edge.cached_traj_pair
            st0 = MacroGameState(
                s_self=edge.chance_pred.s_next_self.copy(),
                s_opp=edge.cached_s_opp_pair[0].copy(),
                traj_ball=t0,
                k_prev=int(act.skill_id),
                theta_opp=state.theta_opp.copy(),
                shot_index=state.shot_index + 1,
                allow_defer=False,
            )
            st1 = MacroGameState(
                s_self=edge.chance_pred.s_next_self.copy(),
                s_opp=edge.cached_s_opp_pair[1].copy(),
                traj_ball=t1,
                k_prev=int(act.skill_id),
                theta_opp=state.theta_opp.copy(),
                shot_index=state.shot_index + 1,
                allow_defer=False,
            )
            edge.opp_branches = [(p0, st0), (1.0 - p0, st1)]
        else:
            pressures, s_opp_pairs, _sums, trajs_opt = batch_generate_opp_trajs_and_summaries_np(
                state, [edge.chance_pred], self.t_opp, store_full_trajs=True
            )
            assert trajs_opt is not None
            p0 = float(pressures[0])
            t0, t1 = trajs_opt[0]
            st0 = MacroGameState(s_self=edge.chance_pred.s_next_self.copy(), s_opp=s_opp_pairs[0, 0].copy(), traj_ball=t0, k_prev=int(act.skill_id), theta_opp=state.theta_opp.copy(), shot_index=state.shot_index + 1, allow_defer=False)
            st1 = MacroGameState(s_self=edge.chance_pred.s_next_self.copy(), s_opp=s_opp_pairs[0, 1].copy(), traj_ball=t1, k_prev=int(act.skill_id), theta_opp=state.theta_opp.copy(), shot_index=state.shot_index + 1, allow_defer=False)
            edge.opp_branches = [(p0, st0), (1.0 - p0, st1)]
        edge.opp_children = [None, None]

    def _select_puct_action(self, node: _FastNode) -> int:
        total_n = sum(e.visits for e in node.edges.values())
        sqrt_tot = math.sqrt(max(1.0, float(total_n)))
        c_p = float(self.cfg.c_puct)
        best_aid = -1
        best_ucb = -1e18
        for aid, edge in node.edges.items():
            ucb = edge.q_mean + c_p * edge.prior_tilde * (sqrt_tot / (1.0 + edge.visits))
            if ucb > best_ucb:
                best_ucb = ucb
                best_aid = aid
        return best_aid

    def _simulate(
        self,
        node: _FastNode,
        *,
        depth: int,
        max_depth: int,
        expand_visit_thresh: int,
        lambda_style: float,
        lambda_p: float,
        deadline_s: float | None,
    ) -> float:
        if depth >= max_depth:
            return node.v_net

        aid = self._select_puct_action(node)
        edge = node.edges[aid]
        act = self.catalog[aid]

        if act.is_defer:
            q_exp = float(np.clip(node.v_net + 0.02 * node.state.traj_ball.cov_trace - 0.01, -1.0, 1.0))
            edge.visits += 1
            edge.q_sum += q_exp
            return q_exp

        cp = edge.chance_pred
        assert cp is not None
        out_of_time = (deadline_s is not None) and (time.perf_counter() >= deadline_s)

        if (
            depth + 1 >= max_depth
            or edge.visits < expand_visit_thresh
            or node.state.shot_index + 1 >= self.cfg.max_rally_shots
            or out_of_time
        ):
            neg_v_opp = self._lazy_eval_leaf(node.state, act, edge)
        else:
            self._materialize_opp_branches(node.state, act, edge)
            assert edge.opp_branches is not None and edge.opp_children is not None
            u = (edge.visits * 0.61803398875) % 1.0
            chosen_idx = 0 if u <= edge.opp_branches[0][0] else 1
            if edge.opp_children[chosen_idx] is None:
                edge.opp_children[chosen_idx] = self._expand_node(
                    edge.opp_branches[chosen_idx][1],
                    lambda_p=lambda_p,
                    shooting_iters=0,
                    eager_leaves=(depth + 2 < max_depth),
                    store_full_trajs=(depth + 2 < max_depth),
                )
            chosen_child = edge.opp_children[chosen_idx]
            assert chosen_child is not None
            neg_v_opp = self._simulate(
                chosen_child,
                depth=depth + 1,
                max_depth=max_depth,
                expand_visit_thresh=expand_visit_thresh,
                lambda_style=lambda_style,
                lambda_p=lambda_p,
                deadline_s=deadline_s,
            )
            if depth == 0:
                edge.child_visits_d2 += 1

        fault_term = (1.0 - cp.p_legal) * (-1.0 - float(self.cfg.beta_fall) * cp.p_fall)
        opp_save_cont = edge.p_opp_kill * (-1.0) + (1.0 - edge.p_opp_kill) * (float(self.cfg.gamma) * neg_v_opp)
        legal_term = cp.p_legal * (edge.p_miss + (1.0 - edge.p_miss) * opp_save_cont - float(lambda_style) * cp.c_trans)
        q_exp = float(max(-2.5, min(1.2, fault_term + legal_term)))
        edge.visits += 1
        edge.q_sum += q_exp
        return q_exp

    def search(
        self,
        state: MacroGameState,
        *,
        n_sims: int | None = None,
        temperature: float = 0.0,
        lambda_style: float | None = None,
        lambda_p: float | None = None,
        current_committed_action_id: int | None = None,
        max_depth: int = 2,
        expand_visit_thresh: int = 4,
        budget_ms: float | None = None,
    ) -> dict[str, Any]:
        """Run fast real-time D2/D3 MCTS with exact depth telemetry."""
        t0 = time.perf_counter()
        deadline_s = (t0 + float(budget_ms) * 1e-3) if budget_ms is not None else None
        sims = int(self.cfg.n_mcts_sims if n_sims is None else n_sims)
        lam_s = float(self.cfg.lambda_style if lambda_style is None else lambda_style)
        lam_p = float(self.cfg.lambda_prior_nat if lambda_p is None else lambda_p)

        root = self._expand_node(
            state,
            lambda_p=lam_p,
            shooting_iters=2,
            eager_leaves=True,
            store_full_trajs=(max_depth >= 2),
        )
        for _ in range(max(1, sims)):
            self._simulate(
                root,
                depth=0,
                max_depth=max_depth,
                expand_visit_thresh=int(expand_visit_thresh),
                lambda_style=lam_s,
                lambda_p=lam_p,
                deadline_s=deadline_s,
            )

        n_a = len(self.catalog)
        counts = np.zeros(n_a, dtype=np.float64)
        q_vals = np.full(n_a, -2.0, dtype=np.float32)
        d2_visits_per_edge = np.zeros(n_a, dtype=np.int32)
        for aid, edge in root.edges.items():
            counts[aid] = float(edge.visits)
            q_vals[aid] = float(edge.q_mean)
            d2_visits_per_edge[aid] = int(edge.child_visits_d2)

        if temperature <= 1e-3:
            best_aid = int(np.argmax(counts))
            pi_mcts = np.zeros(n_a, dtype=np.float32)
            pi_mcts[best_aid] = 1.0
        else:
            inv_t = 1.0 / float(temperature)
            powered = np.power(counts, inv_t)
            pi_mcts = (powered / max(1e-12, float(powered.sum()))).astype(np.float32)
            best_aid = int(np.argmax(pi_mcts))

        if (
            current_committed_action_id is not None
            and int(current_committed_action_id) in root.edges
            and int(current_committed_action_id) != best_aid
        ):
            if float(root.edges[best_aid].q_mean) <= float(root.edges[int(current_committed_action_id)].q_mean) + float(self.cfg.hysteresis_delta_q):
                best_aid = int(current_committed_action_id)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        exec_edge = root.edges[best_aid]
        both_br = bool(exec_edge.opp_children is not None and all(c is not None for c in exec_edge.opp_children))
        return {
            "action_id": best_aid,
            "action": self.catalog[best_aid],
            "pi_mcts": pi_mcts,
            "visit_counts": counts.astype(np.int32),
            "q_values": q_vals,
            "valid_mask": root.valid_mask,
            "root_value": float(root.v_net),
            "c_a": root.c_mat[best_aid],
            "ood_dist": float(root.ood_vec[best_aid]),
            "latency_ms": round(float(elapsed_ms), 3),
            "any_d2": bool(d2_visits_per_edge.sum() > 0),
            "executed_d2": bool(exec_edge.child_visits_d2 > 0),
            "executed_both_branches": both_br,
            "total_d2_child_visits": int(d2_visits_per_edge.sum()),
            "executed_d2_child_visits": int(exec_edge.child_visits_d2),
        }

    def _bellman_q_expectation(
        self,
        cp: PhysicalChancePrediction,
        p_miss: float,
        p_opp_kill: float,
        next_v: float,
        lam_s: float,
        *,
        unconditional_fall_penalty: bool = True,
    ) -> float:
        """Exact `02_SEARCH_AND_MATCH.md` §2.1 chance-node Bellman expectation."""
        opp_cont = p_opp_kill * (-1.0) + (1.0 - p_opp_kill) * (float(self.cfg.gamma) * next_v)
        if unconditional_fall_penalty:
            # Safety failure risk is deducted unconditionally (even if the shot is legal + falls!)
            q = (
                -(1.0 - cp.p_legal)
                + cp.p_legal * (p_miss + (1.0 - p_miss) * opp_cont)
                - float(lam_s) * cp.c_trans
                - float(self.cfg.beta_fall) * cp.p_fall
            )
        else:
            fault_term = (1.0 - cp.p_legal) * (-1.0 - float(self.cfg.beta_fall) * cp.p_fall)
            legal_term = cp.p_legal * (p_miss + (1.0 - p_miss) * opp_cont - float(lam_s) * cp.c_trans)
            q = fault_term + legal_term
        return float(max(-2.5, min(1.2, q)))

    def search_progressive_d2(
        self,
        state: MacroGameState,
        *,
        top_k: int = 3,
        child_actions_per_branch: int = 4,
        child_sims_per_branch: int | None = None,
        n_post_sims: int = 0,
        temperature: float = 0.0,
        lambda_style: float | None = None,
        lambda_p: float | None = None,
        current_committed_action_id: int | None = None,
        budget_ms: float = 6.8,
        enable_d3: bool = False,
        unconditional_fall_penalty: bool = True,
        allow_safe_abort: bool = False,
    ) -> dict[str, Any]:
        """Exact `02_SEARCH_AND_MATCH.md` §2.1 Progressive Deepening D2 (and optional D3) MCTS.

        Guarantees:
          1. Full D1 root evaluation of all legal actions (~1.0 ms) — valid fallback on tight deadlines.
          2. Safe-abort support (`allow_safe_abort=True`): if zero actions pass hard safety filters,
             immediately hands off to safety hold/brake (`action_id=-1, safe_abort=True`).
          3. Selects Top-K (`K=3`) promising contenders (preserving current feasible plan & cross-skill
             diversity) and expands BOTH opponent branches `[high_lift, corner_atk]` in ONE batched
             NN forward + ONE batched C++ RK4 + ONE batched leaf-V pass (~2.5 ms total!).
          4. Replaces each contender's D1 leaf estimate with exact probability-weighted D2 Bellman
             expectation (never mixing stale D1 visits into D2 counts!).
          5. If `enable_d3=True` and budget permits, expands genuine D3 on top-contender critical
             child edges and backs up exact D3 -> D2 -> root values.
        """
        t0 = time.perf_counter()
        deadline_s = t0 + float(budget_ms) * 1e-3
        lam_s = float(self.cfg.lambda_style if lambda_style is None else lambda_style)
        lam_p = float(self.cfg.lambda_prior_nat if lambda_p is None else lambda_p)
        top_c = max(2, int(child_actions_per_branch if child_sims_per_branch is None else max(child_actions_per_branch, child_sims_per_branch)))

        nn_batches = 0
        rk4_batches = 0
        n_unique_child_states = 0
        n_child_edges_eval = 0
        d3_visits_total = 0
        d2_degraded_reason = "none"

        # Stage 1: Full D1 Root Expansion (checking hard safety first)
        mask, c_mat, ood_vec = self._compute_legality_and_geometry_np(
            state, shooting_iters=2, allow_safe_abort=allow_safe_abort
        )
        if allow_safe_abort and float(mask.sum()) < 0.5:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "action_id": -1,
                "action": None,
                "safe_abort": True,
                "pi_mcts": np.zeros(len(self.catalog), dtype=np.float32),
                "visit_counts": np.zeros(len(self.catalog), dtype=np.int32),
                "q_values": np.full(len(self.catalog), -2.5, dtype=np.float32),
                "valid_mask": mask,
                "root_value": -1.0,
                "c_a": np.zeros(10, dtype=np.float32),
                "ood_dist": 99.0,
                "latency_ms": round(float(elapsed_ms), 3),
                "any_d2": False,
                "executed_d2": False,
                "executed_both_branches": False,
                "d2_contenders_completed": 0,
                "total_d2_child_visits": 0,
                "executed_d2_child_visits": 0,
                "d3_visits_total": 0,
                "n_root_valid": 0,
                "n_unique_child_states": 0,
                "n_child_edges_eval": 0,
                "nn_batches": 0,
                "rk4_batches": 0,
                "hysteresis_kept": False,
                "d2_degraded_reason": "safe_abort_empty_valid",
            }

        s_vec = encode_macro_state_vector(state)
        p_pol_root, v_val_root = self.kernel.eval_node(s_vec, c_mat, ood_vec, mask)
        nn_batches += 1

        nat_map = self.kernel.eval_p_nat(state.s_self, state.k_prev, self._skill_ids) if lam_p > 1e-6 else {}
        n_a = len(self.catalog)
        raw_tilde = np.zeros(n_a, dtype=np.float64)
        for aid, act in enumerate(self.catalog.actions):
            if mask[aid] < 0.5:
                continue
            p_base = max(1e-6, float(p_pol_root[aid]))
            if lam_p > 1e-6 and not act.is_defer:
                pn = nat_map.get(act.skill_id, 1.0 / max(1, len(self._skill_ids)))
                raw_tilde[aid] = p_base * ((pn + 1e-3) ** float(lam_p))
            else:
                raw_tilde[aid] = p_base
        tot_rt = float(raw_tilde.sum())
        raw_tilde = (mask.astype(np.float64) / max(1.0, float(mask.sum()))) if tot_rt <= 1e-12 else (raw_tilde / tot_rt)

        valid_aids = [aid for aid in range(n_a) if mask[aid] > 0.5]
        valid_acts = [self.catalog[aid] for aid in valid_aids]
        batch_cp = self._predict_m_phys_batch_np(state.s_self, state.k_prev, valid_aids, c_mat[valid_aids], ood_vec[valid_aids])
        if self.kernel.m_phys_calibrated:
            nn_batches += 1

        phys_indices = [idx for idx, act in enumerate(valid_acts) if not act.is_defer]
        leaf_vals_map: dict[int, float] = {}
        edge_traj_map: dict[int, tuple[ShuttleTrajectoryCluster, ShuttleTrajectoryCluster]] = {}
        edge_sopp_map: dict[int, np.ndarray] = {}
        edge_press_map: dict[int, float] = {}

        if phys_indices:
            unique_cps: list[PhysicalChancePrediction] = []
            key_to_uidx: dict[tuple[int, int, int], int] = {}
            for idx in phys_indices:
                act = valid_acts[idx]
                k3 = (act.skill_id, act.zone_id, act.recovery_id)
                if k3 not in key_to_uidx:
                    key_to_uidx[k3] = len(unique_cps)
                    unique_cps.append(batch_cp[idx])
            pressures, s_opp_pairs, traj_sums, trajs_opt = batch_generate_opp_trajs_and_summaries_np(
                state, unique_cps, self.t_opp, store_full_trajs=True
            )
            rk4_batches += 1
            leaf_s_batch = np.zeros((2 * len(phys_indices), 57), dtype=np.float32)
            theta_f = np.asarray(state.theta_opp, dtype=np.float32).reshape(OPP_BELIEF_DIM)
            for pair_i, idx in enumerate(phys_indices):
                act = valid_acts[idx]
                cp_i = batch_cp[idx]
                uidx = key_to_uidx[(act.skill_id, act.zone_id, act.recovery_id)]
                r0, r1 = 2 * pair_i, 2 * pair_i + 1
                kp_i = min(2, max(0, int(act.skill_id)))
                leaf_s_batch[r0, 0:29] = cp_i.s_next_self
                leaf_s_batch[r0, 29:34] = s_opp_pairs[uidx, 0]
                leaf_s_batch[r0, 34:37] = theta_f
                leaf_s_batch[r0, 37 + kp_i] = 1.0
                leaf_s_batch[r0, 40:57] = traj_sums[uidx, 0]

                leaf_s_batch[r1, 0:29] = cp_i.s_next_self
                leaf_s_batch[r1, 29:34] = s_opp_pairs[uidx, 1]
                leaf_s_batch[r1, 34:37] = theta_f
                leaf_s_batch[r1, 37 + kp_i] = 1.0
                leaf_s_batch[r1, 40:57] = traj_sums[uidx, 1]

                edge_press_map[idx] = float(pressures[uidx])
                edge_sopp_map[idx] = s_opp_pairs[uidx]
                if trajs_opt is not None:
                    edge_traj_map[idx] = trajs_opt[uidx]
            v_all = self.kernel.eval_values_batch(leaf_s_batch)
            nn_batches += 1
            for pair_i, idx in enumerate(phys_indices):
                p0 = edge_press_map[idx]
                leaf_vals_map[idx] = p0 * float(v_all[2 * pair_i]) + (1.0 - p0) * float(v_all[2 * pair_i + 1])

        edges: dict[int, _FastEdge] = {}
        d1_scores: dict[int, float] = {}
        for idx, aid in enumerate(valid_aids):
            act = valid_acts[idx]
            cp_i = batch_cp[idx]
            if not act.is_defer:
                pm, _ = self.t_opp.forced_miss_prob(state.s_opp, cp_i.p_land_xy, cp_i.t_flight_s, state.theta_opp)
                pk = self.t_opp.opponent_counter_kill_prob(state, cp_i)
                nv = leaf_vals_map.get(idx, 0.0)
                q1 = self._bellman_q_expectation(cp_i, pm, pk, nv, lam_s, unconditional_fall_penalty=unconditional_fall_penalty)
            else:
                pm, pk = 0.0, 0.0
                q1 = float(np.clip(v_val_root + 0.02 * state.traj_ball.cov_trace - 0.01, -1.0, 1.0))
            edge = _FastEdge(
                visits=1,
                q_sum=q1,
                prior_tilde=float(raw_tilde[aid]),
                chance_pred=cp_i,
                leaf_neg_v_opp=leaf_vals_map.get(idx),
                p_miss=pm,
                p_opp_kill=pk,
                cached_traj_pair=edge_traj_map.get(idx),
                cached_s_opp_pair=edge_sopp_map.get(idx),
                cached_pressure=edge_press_map.get(idx, 0.5),
            )
            edges[aid] = edge
            d1_scores[aid] = q1 + 0.35 * edge.prior_tilde

        root = _FastNode(state=state, valid_mask=mask, c_mat=c_mat, ood_vec=ood_vec, v_net=v_val_root, edges=edges)

        # Stage 2: Select Top-K physical contenders (current feasible plan + cross-skill diversity)
        phys_aids = [aid for aid in root.edges if not self.catalog[aid].is_defer]
        ranked = sorted(phys_aids, key=lambda a: d1_scores[a], reverse=True)
        contenders: list[int] = []
        if current_committed_action_id is not None and int(current_committed_action_id) in root.edges and not self.catalog[int(current_committed_action_id)].is_defer:
            contenders.append(int(current_committed_action_id))
        if ranked:
            lead_skill = self.catalog[ranked[0]].skill_id
            for a in ranked:
                if a not in contenders:
                    contenders.append(a)
                    break
            for a in ranked:
                if self.catalog[a].skill_id != lead_skill and a not in contenders:
                    contenders.append(a)
                    break
        for a in ranked:
            if len(contenders) >= int(top_k):
                break
            if a not in contenders:
                contenders.append(a)

        # Stage 3: Single-Batch Dual-Branch D2 Expansion & Exact Expectation Backup on ALL Top-K contenders!
        d2_completed_aids: set[int] = set()
        if not contenders:
            d2_degraded_reason = "no_physical_contenders"
        elif state.shot_index + 1 >= self.cfg.max_rally_shots:
            d2_degraded_reason = "terminal_max_rally_shots"
        elif time.perf_counter() >= deadline_s:
            d2_degraded_reason = "deadline_before_d2"
        else:
            child_states: list[MacroGameState] = []
            child_owners: list[tuple[int, int]] = []
            child_pre_oods: list[dict[int, float]] = []
            for aid in contenders:
                edge = root.edges[aid]
                self._materialize_opp_branches(state, self.catalog[aid], edge)
                assert edge.opp_branches is not None and edge.opp_children is not None
                # Both opponent branches share the EXACT same post-hit `s_self` -> compute GMM OOD once!
                s_next_self = edge.opp_branches[0][1].s_self
                shared_oods = {sid: self.ood_barrier.ood_distance(sid, s_next_self) for sid in self._skill_ids}
                for b_i in (0, 1):
                    child_states.append(edge.opp_branches[b_i][1])
                    child_owners.append((aid, b_i))
                    child_pre_oods.append(shared_oods)

            n_ch = len(child_states)
            n_unique_child_states = n_ch
            ch_svecs = np.empty((n_ch, 57), dtype=np.float32)
            ch_masks = np.empty((n_ch, n_a), dtype=np.float32)
            ch_cmats = np.empty((n_ch, n_a, 10), dtype=np.float32)
            ch_oods = np.empty((n_ch, n_a), dtype=np.float32)
            for ci, cst in enumerate(child_states):
                mk, cm, od = self._compute_legality_and_geometry_np(
                    cst, shooting_iters=0, precomputed_skill_oods=child_pre_oods[ci], allow_safe_abort=allow_safe_abort
                )
                ch_masks[ci] = mk
                ch_cmats[ci] = cm
                ch_oods[ci] = od
                ch_svecs[ci] = encode_macro_state_vector(cst)

            # ONE batched NN forward across all 2*K depth-1 children!
            ch_probs, ch_vals = self.kernel.eval_nodes_batch(ch_svecs, ch_cmats, ch_oods, ch_masks)
            nn_batches += 1

            # For each child, take top-C highest-prior legal physical actions (always including best second skill if feasible!)
            sel_meta: list[tuple[int, int]] = []  # (ci, aid_c)
            sel_cps: list[PhysicalChancePrediction] = []
            sel_states_ref: list[MacroGameState] = []
            child_nodes: list[_FastNode] = []

            for ci, cst in enumerate(child_states):
                mk = ch_masks[ci]
                p_pol = ch_probs[ci]
                valid_c = [a for a in range(n_a) if mk[a] > 0.5 and not self.catalog[a].is_defer]
                if not valid_c and not allow_safe_abort:
                    valid_c = [a for a in range(n_a) if mk[a] > 0.5]
                valid_c.sort(key=lambda a: float(p_pol[a]), reverse=True)
                keep_c: list[int] = []
                if valid_c:
                    keep_c.append(valid_c[0])
                    lead_sk = self.catalog[valid_c[0]].skill_id
                    # Ensure cross-skill candidate (e.g., jump_smash on passive lift!) is ALWAYS evaluated at D2!
                    for a in valid_c[1:]:
                        if self.catalog[a].skill_id != lead_sk:
                            keep_c.append(a)
                            break
                    for a in valid_c[1:]:
                        if len(keep_c) >= top_c:
                            break
                        if a not in keep_c:
                            keep_c.append(a)

                c_edges: dict[int, _FastEdge] = {}
                if keep_c:
                    cps_c = self._predict_m_phys_batch_np(cst.s_self, cst.k_prev, keep_c, ch_cmats[ci, keep_c], ch_oods[ci, keep_c])
                    p_sum = max(1e-12, sum(max(1e-6, float(p_pol[a])) for a in keep_c))
                    for j_k, aid_c in enumerate(keep_c):
                        cp_j = cps_c[j_k]
                        pm_j, _ = self.t_opp.forced_miss_prob(cst.s_opp, cp_j.p_land_xy, cp_j.t_flight_s, cst.theta_opp)
                        pk_j = self.t_opp.opponent_counter_kill_prob(cst, cp_j)
                        pr_j = max(1e-6, float(p_pol[aid_c])) / p_sum
                        c_edges[aid_c] = _FastEdge(prior_tilde=pr_j, chance_pred=cp_j, p_miss=pm_j, p_opp_kill=pk_j)
                        sel_meta.append((ci, aid_c))
                        sel_cps.append(cp_j)
                        sel_states_ref.append(cst)
                child_nodes.append(_FastNode(state=cst, valid_mask=mk, c_mat=ch_cmats[ci], ood_vec=ch_oods[ci], v_net=float(ch_vals[ci]), edges=c_edges))

            # ONE batched C++ RK4 + ONE batched value-head eval across ALL depth-1 child edges!
            n_child_edges_eval = len(sel_cps)
            if sel_cps:
                u_tot = len(sel_cps)
                p0_arr = np.empty((2 * u_tot, 3), dtype=np.float64)
                tgt_arr = np.empty((2 * u_tot, 3), dtype=np.float64)
                tf_arr = np.empty(2 * u_tot, dtype=np.float64)
                press_arr = np.empty(u_tot, dtype=np.float32)
                s_opp_arr = np.empty((u_tot, 2, 5), dtype=np.float32)
                back_open_x = -0.02 if self._is_eth_real else -0.92
                front_pivot_x = 0.46 if self._is_eth_real else 0.25
                for ui, (cp_u, cst_u) in enumerate(zip(sel_cps, sel_states_ref)):
                    _pm, tr_u = self.t_opp.forced_miss_prob(cst_u.s_opp, cp_u.p_land_xy, cp_u.t_flight_s, cst_u.theta_opp)
                    press_arr[ui] = float(np.clip((tr_u - cp_u.t_flight_s + 0.34) / 0.42, 0.06, 0.92))
                    pl = cp_u.p_land_xy
                    dp0, dp1 = float(pl[0] - cst_u.s_opp[0]), float(pl[1] - cst_u.s_opp[1])
                    dn = math.hypot(dp0, dp1)
                    sp = min(float(cst_u.theta_opp[0]) * 0.55, dn / max(0.30, cp_u.t_flight_s)) / max(1e-4, dn)
                    s_opp_arr[ui, 0] = (pl[0], pl[1], dp0 * sp * 0.45, dp1 * sp * 0.45, 1.0)
                    sgn_y = 1.0 if pl[1] > 0 else (-1.0 if pl[1] < 0 else 0.0)
                    s_opp_arr[ui, 1] = (pl[0], pl[1], -0.5, -0.35 * sgn_y, 2.0)
                    ox = back_open_x if float(cp_u.s_next_self[0]) > front_pivot_x else +0.76
                    oy = (-1.24 if float(cp_u.s_next_self[1]) >= 0.0 else +1.24) if self._is_eth_real else (-1.45 if float(cp_u.s_next_self[1]) >= 0.0 else +1.45)
                    p0x, p0y = min(7.60, max(1.80, float(pl[0]))), min(2.20, max(-2.20, float(pl[1])))
                    p0_arr[2 * ui] = (p0x, p0y, 1.15)
                    tgt_arr[2 * ui] = (1.00, -0.16 * sgn_y, 1.74)
                    tf_arr[2 * ui] = 1.16
                    p0_arr[2 * ui + 1] = (p0x, p0y, 1.15)
                    tgt_arr[2 * ui + 1] = (ox, oy, 1.04)
                    tf_arr[2 * ui + 1] = 0.96

                summaries = np.empty((2 * u_tot, 17), dtype=np.float32)
                if _FAST_RK4_CLIB is not None:
                    _FAST_RK4_CLIB.opp_trajs_batch_c(
                        2 * u_tot,
                        p0_arr.ctypes.data_as(_C_DBL_P),
                        tgt_arr.ctypes.data_as(_C_DBL_P),
                        tf_arr.ctypes.data_as(_C_DBL_P),
                        float(self.cfg.drag_k),
                        38,
                        0.04,
                        0,
                        summaries.ctypes.data_as(_C_FLT_P),
                        _C_FLT_P(),
                        _C_FLT_P(),
                    )
                else:
                    for ui, (cp_u, cst_u) in enumerate(zip(sel_cps, sel_states_ref)):
                        _pr, _so, sm_u, _ = batch_generate_opp_trajs_and_summaries_np(cst_u, [cp_u], self.t_opp, store_full_trajs=False)
                        summaries[2 * ui] = sm_u[0, 0]
                        summaries[2 * ui + 1] = sm_u[0, 1]
                rk4_batches += 1

                leaf_s = np.zeros((2 * u_tot, 57), dtype=np.float32)
                for ui, ((ci, aid_c), cp_u, cst_u) in enumerate(zip(sel_meta, sel_cps, sel_states_ref)):
                    kp_i = min(2, max(0, int(self.catalog[aid_c].skill_id)))
                    for b in (0, 1):
                        rr = 2 * ui + b
                        leaf_s[rr, 0:29] = cp_u.s_next_self
                        leaf_s[rr, 29:34] = s_opp_arr[ui, b]
                        leaf_s[rr, 34:37] = cst_u.theta_opp
                        leaf_s[rr, 37 + kp_i] = 1.0
                        leaf_s[rr, 40:57] = summaries[rr]
                v_leaves = self.kernel.eval_values_batch(leaf_s)
                nn_batches += 1

                # Exact 1-pass D2 Bellman evaluation for every unique child edge (zero redundant loops!)
                for ui, (ci, aid_c) in enumerate(sel_meta):
                    p0_u = float(press_arr[ui])
                    ce = child_nodes[ci].edges[aid_c]
                    ce.leaf_neg_v_opp = p0_u * float(v_leaves[2 * ui]) + (1.0 - p0_u) * float(v_leaves[2 * ui + 1])
                    assert ce.chance_pred is not None
                    q_c = self._bellman_q_expectation(
                        ce.chance_pred, ce.p_miss, ce.p_opp_kill, ce.leaf_neg_v_opp, lam_s,
                        unconditional_fall_penalty=unconditional_fall_penalty,
                    )
                    ce.visits = 1
                    ce.q_sum = q_c

            # Attach children and replace each contender's D1 leaf estimate with exact D2 expectation!
            for ci, (aid, b_i) in enumerate(child_owners):
                edge = root.edges[aid]
                assert edge.opp_children is not None
                child = child_nodes[ci]
                edge.opp_children[b_i] = child
                edge.child_visits_d2 += len(child.edges)

            for aid in contenders:
                edge = root.edges[aid]
                assert edge.opp_branches is not None and edge.opp_children is not None and edge.chance_pred is not None
                c0, c1 = edge.opp_children[0], edge.opp_children[1]
                assert c0 is not None and c1 is not None
                bv0 = max((ce.q_mean for ce in c0.edges.values() if ce.visits > 0), default=(-1.0 if allow_safe_abort else c0.v_net))
                bv1 = max((ce.q_mean for ce in c1.edges.values() if ce.visits > 0), default=(-1.0 if allow_safe_abort else c1.v_net))
                p0 = float(edge.opp_branches[0][0])
                d2_neg_v = p0 * bv0 + (1.0 - p0) * bv1
                q_d2 = self._bellman_q_expectation(
                    edge.chance_pred, edge.p_miss, edge.p_opp_kill, d2_neg_v, lam_s,
                    unconditional_fall_penalty=unconditional_fall_penalty,
                )
                # Replace stale D1 count with honest D2 evidence count (unique evaluated child edges)
                edge.visits = max(1, edge.child_visits_d2)
                edge.q_sum = q_d2 * edge.visits
                d2_completed_aids.add(aid)

        # Stage 4 (Optional): Genuine D3 deepening on the leading contender(s) if `enable_d3=True` and budget permits
        if enable_d3 and d2_completed_aids and state.shot_index + 2 < self.cfg.max_rally_shots and time.perf_counter() < deadline_s:
            max_d3_steps = max(2, int(n_post_sims)) if n_post_sims > 0 else 4
            ranked_d2 = sorted(d2_completed_aids, key=lambda a: root.edges[a].q_mean, reverse=True)
            for aid in ranked_d2[:2]:
                if time.perf_counter() >= deadline_s or d3_visits_total >= max_d3_steps:
                    break
                edge = root.edges[aid]
                assert edge.opp_branches is not None and edge.opp_children is not None and edge.chance_pred is not None
                for b_i in (0, 1):
                    if time.perf_counter() >= deadline_s or d3_visits_total >= max_d3_steps:
                        break
                    child = edge.opp_children[b_i]
                    if child is None or not child.edges:
                        continue
                    # Pick highest-Q child action to deepen to D3
                    best_cid = max(child.edges.keys(), key=lambda ca: child.edges[ca].q_mean)
                    ce = child.edges[best_cid]
                    self._materialize_opp_branches(child.state, self.catalog[best_cid], ce)
                    assert ce.opp_branches is not None and ce.opp_children is not None
                    g_vals = []
                    for gb_i in (0, 1):
                        g_state = ce.opp_branches[gb_i][1]
                        g_node = self._expand_node(
                            g_state, lambda_p=lam_p, shooting_iters=0, eager_leaves=True, store_full_trajs=False
                        )
                        nn_batches += 2
                        rk4_batches += 1
                        ce.opp_children[gb_i] = g_node
                        best_gq = max(
                            (
                                self._bellman_q_expectation(
                                    ge.chance_pred, ge.p_miss, ge.p_opp_kill,
                                    ge.leaf_neg_v_opp if ge.leaf_neg_v_opp is not None else 0.0,
                                    lam_s, unconditional_fall_penalty=unconditional_fall_penalty,
                                )
                                for ge in g_node.edges.values()
                                if ge.chance_pred is not None
                            ),
                            default=g_node.v_net,
                        )
                        g_vals.append(best_gq)
                        d3_visits_total += 1
                    gp0 = float(ce.opp_branches[0][0])
                    d3_neg_v = gp0 * g_vals[0] + (1.0 - gp0) * g_vals[1]
                    assert ce.chance_pred is not None
                    q_c_d3 = self._bellman_q_expectation(
                        ce.chance_pred, ce.p_miss, ce.p_opp_kill, d3_neg_v, lam_s,
                        unconditional_fall_penalty=unconditional_fall_penalty,
                    )
                    ce.visits += 1
                    ce.q_sum = q_c_d3 * ce.visits
                # Re-sync root contender Q with updated D3-backed child values
                p0 = float(edge.opp_branches[0][0])
                bv0 = max((ce.q_mean for ce in edge.opp_children[0].edges.values() if ce.visits > 0), default=edge.opp_children[0].v_net)
                bv1 = max((ce.q_mean for ce in edge.opp_children[1].edges.values() if ce.visits > 0), default=edge.opp_children[1].v_net)
                q_d2 = self._bellman_q_expectation(
                    edge.chance_pred, edge.p_miss, edge.p_opp_kill, p0 * bv0 + (1.0 - p0) * bv1, lam_s,
                    unconditional_fall_penalty=unconditional_fall_penalty,
                )
                edge.visits = max(1, edge.child_visits_d2 + d3_visits_total)
                edge.q_sum = q_d2 * edge.visits

        counts = np.zeros(n_a, dtype=np.float64)
        q_vals = np.full(n_a, -2.0, dtype=np.float32)
        d2_visits_per_edge = np.zeros(n_a, dtype=np.int32)
        for aid, edge in root.edges.items():
            counts[aid] = float(edge.visits)
            q_vals[aid] = float(edge.q_mean)
            d2_visits_per_edge[aid] = int(edge.child_visits_d2)

        pool = list(d2_completed_aids) if d2_completed_aids else list(root.edges.keys())
        if temperature <= 1e-3:
            best_aid = max(pool, key=lambda a: (root.edges[a].q_mean, root.edges[a].visits))
            pi_mcts = np.zeros(n_a, dtype=np.float32)
            pi_mcts[best_aid] = 1.0
        else:
            qs = np.array([root.edges[a].q_mean for a in pool], dtype=np.float64)
            ex = np.exp((qs - qs.max()) / max(1e-3, float(temperature)))
            ex /= max(1e-12, float(ex.sum()))
            pi_mcts = np.zeros(n_a, dtype=np.float32)
            for a, p in zip(pool, ex):
                pi_mcts[a] = float(p)
            best_aid = pool[int(np.argmax(ex))]

        hysteresis_kept = False
        if (
            current_committed_action_id is not None
            and int(current_committed_action_id) in root.edges
            and int(current_committed_action_id) != best_aid
        ):
            if float(root.edges[best_aid].q_mean) <= float(root.edges[int(current_committed_action_id)].q_mean) + float(self.cfg.hysteresis_delta_q):
                best_aid = int(current_committed_action_id)
                hysteresis_kept = True

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        exec_edge = root.edges[best_aid]
        both_br = bool(exec_edge.opp_children is not None and all(c is not None for c in exec_edge.opp_children))
        return {
            "action_id": best_aid,
            "action": self.catalog[best_aid],
            "safe_abort": False,
            "pi_mcts": pi_mcts,
            "visit_counts": counts.astype(np.int32),
            "q_values": q_vals,
            "valid_mask": root.valid_mask,
            "root_value": float(root.v_net),
            "c_a": root.c_mat[best_aid],
            "ood_dist": float(root.ood_vec[best_aid]),
            "latency_ms": round(float(elapsed_ms), 3),
            "any_d2": bool(len(d2_completed_aids) > 0),
            "executed_d2": bool(best_aid in d2_completed_aids),
            "executed_both_branches": both_br,
            "d2_contenders_completed": len(d2_completed_aids),
            "total_d2_child_visits": int(d2_visits_per_edge.sum()),
            "executed_d2_child_visits": int(exec_edge.child_visits_d2),
            "d3_visits_total": int(d3_visits_total),
            "n_root_valid": len(valid_aids),
            "n_unique_child_states": int(n_unique_child_states),
            "n_child_edges_eval": int(n_child_edges_eval),
            "nn_batches": int(nn_batches),
            "rk4_batches": int(rk4_batches),
            "hysteresis_kept": bool(hysteresis_kept),
            "d2_degraded_reason": d2_degraded_reason if best_aid not in d2_completed_aids else "none",
        }
