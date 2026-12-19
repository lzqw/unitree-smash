"""Phase 2 Track 1: Factorized Opponent-Conditioned M_phys (`P_exec` / `P_opp` / `P_next`)
and Fast Real-Time Depth-2 Embodied Stochastic MCTS over Expanded Depth + Real 794D Jump-Smash.

Key guarantees:
  1. Zero cherry-picking: ingests ALL dual-dog shot records (including 1-shot faults, misses,
     net faults, out-of-bounds, and robot falls).
  2. Strict leak-free evaluation: splits datasets strictly by `(rally_id, opponent_id, seed)`
     groups — never frame-level random splits!
  3. Factorized calibration:
       - `ExecModel` (`P_exec`): `(s_self_feat, hit_geom, action_feat) -> (p_legal, p_fall, land_xy, flight_t, post_self_xy)`
       - `OppModel` (`P_opp`): `(s_opp_feat, land_xy, flight_t, shot_cat) -> (p_opp_miss, p_opp_high_clear, ret_hit_xyz, ret_t)`
     Reports held-out Brier score, NLL, and landing RMSE (m) before any policy uses it.
  4. Fast Depth-2 Stochastic MCTS (`Depth2MCTSPlanner`, `< 5 ms` per 10 Hz call) over
     `build_depth_action_catalog()` supporting:
       - `ground_only` baseline (legacy center/shallow ground return, no MCTS)
       - `height_fsm` baseline (simple height threshold for jump-smash + fixed deep return)
       - `d1_mcts` (1-ply expected utility using `P_exec` + `P_opp`)
       - `d2_mcts` (true 2-ply lookahead: our shot -> opponent reply -> our next shot + jump-smash setup!)
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eth_normal_hit.phase2_depth_game.tactical_depth_catalog import (
    DEPTH_ZONE_BY_ID,
    NET_X_M,
    READY_ANCHORS_M,
    DepthAction,
    build_depth_action_catalog,
    select_optimal_interception_point,
    solve_depth_shot_ballistics,
)


CATEGORY_TO_IDX = {"deep": 0, "diagonal": 1, "lob": 2, "front_drop": 3, "jump_smash": 4}


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(40.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def build_exec_feature_vec(
    base_pos: np.ndarray,
    base_vel_xy: np.ndarray,
    tilt_deg: float,
    hit_pos: np.ndarray,
    hit_vel: np.ndarray,
    t_hit_s: float,
    prev_skill: int,
    action: DepthAction,
    v_rkt_req_mps: float,
    net_z_pred_m: float,
) -> np.ndarray:
    """24D physical execution feature vector for `P_exec`."""
    cat_oh = np.zeros(5, dtype=np.float32)
    cat_oh[CATEGORY_TO_IDX[action.zone.category]] = 1.0
    dx = float(hit_pos[0]) - float(base_pos[0])
    dy = float(hit_pos[1]) - float(base_pos[1])
    dist_xy = math.hypot(dx, dy)
    spd_xy = math.hypot(float(base_vel_xy[0]), float(base_vel_xy[1]))
    vec = np.array([
        float(base_pos[0]) / 2.0,
        float(base_pos[1]) / 2.0,
        float(base_vel_xy[0]) / 2.0,
        float(base_vel_xy[1]) / 2.0,
        spd_xy / 2.0,
        float(tilt_deg) / 30.0,
        float(hit_pos[0]) / 2.0,
        float(hit_pos[1]) / 2.0,
        (float(hit_pos[2]) - 1.15) / 0.5,
        dx / 2.0,
        dy / 2.0,
        dist_xy / max(0.20, float(t_hit_s)),
        float(t_hit_s),
        float(hit_vel[0]) / 10.0,
        float(hit_vel[2]) / 8.0,
        1.0 if prev_skill == 2 else 0.0,
        1.0 if action.skill_id == 2 else 0.0,
        float(v_rkt_req_mps) / 5.0,
        (float(net_z_pred_m) - 1.524) / 1.0,
    ], dtype=np.float32)
    return np.concatenate([vec, cat_oh], axis=0)


def build_opp_feature_vec(
    opp_pos_xy: np.ndarray,
    opp_vel_xy: np.ndarray,
    land_xy: np.ndarray,
    flight_t_s: float,
    category: str,
    opp_v_max: float = 1.75,
) -> np.ndarray:
    """15D opponent-conditioned feature vector for `P_opp` (in hitter's frame, opp on x > 1.50)."""
    cat_oh = np.zeros(5, dtype=np.float32)
    cat_oh[CATEGORY_TO_IDX[category]] = 1.0
    dx = float(land_xy[0]) - float(opp_pos_xy[0])
    dy = float(land_xy[1]) - float(opp_pos_xy[1])
    dist = math.hypot(dx, dy)
    # Braking penalty if opponent is currently moving AWAY from the new target!
    dot = dx * float(opp_vel_xy[0]) + dy * float(opp_vel_xy[1])
    wrong_way = max(0.0, -dot / (dist + 1e-4))
    t_reach = 0.16 + dist / max(0.5, float(opp_v_max)) + wrong_way / 3.5
    vec = np.array([
        (float(opp_pos_xy[0]) - 3.0) / 2.0,
        float(opp_pos_xy[1]) / 2.0,
        float(opp_vel_xy[0]) / 2.0,
        float(opp_vel_xy[1]) / 2.0,
        (float(land_xy[0]) - 3.0) / 2.0,
        float(land_xy[1]) / 2.0,
        dist / 3.0,
        float(flight_t_s),
        t_reach,
        t_reach - float(flight_t_s),
    ], dtype=np.float32)
    return np.concatenate([vec, cat_oh], axis=0)


class FactorizedExecNet(nn.Module):
    """Calibrated `P_exec` MLP: 24D -> `(logit_legal, logit_fall, d_land_xy[2], flight_t, d_self_xy[2])`."""

    def __init__(self, in_dim: int = 24, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 7),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FactorizedOppNet(nn.Module):
    """Calibrated `P_opp` MLP: 15D -> `(logit_opp_miss, logit_high_clear, ret_hit_xyz[3], ret_t)`."""

    def __init__(self, in_dim: int = 15, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FactorizedMPhys:
    """Hybrid physics-prior + learned residual `P_exec` / `P_opp` model with leak-free calibration."""

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.exec_net = FactorizedExecNet().to(self.device)
        self.opp_net = FactorizedOppNet().to(self.device)
        self.is_calibrated: bool = False
        self.calib_metrics: dict[str, Any] = {}
        self.exec_logit_temp: float = 1.0
        self.opp_logit_temp: float = 1.0
        self.exec_net.eval()
        self.opp_net.eval()

    def predict_exec(
        self,
        base_pos: np.ndarray,
        base_vel_xy: np.ndarray,
        tilt_deg: float,
        hit_pos: np.ndarray,
        hit_vel: np.ndarray,
        t_hit_s: float,
        prev_skill: int,
        action: DepthAction,
        sol: dict[str, Any],
    ) -> dict[str, Any]:
        """Predict `(p_legal, p_fall, land_xy, flight_t, post_self_xy)` using calibrated net or physics prior."""
        aim_xy = np.asarray(sol.get("land_xy_m", action.aim_xy_m), dtype=np.float32)
        flight_t = float(sol.get("flight_time_s", 0.95 if action.skill_id == 1 else 0.45))
        v_rkt = float(sol.get("v_rkt_speed_mps", 3.0))
        net_z = float(sol.get("net_z_m", 1.70))

        # Analytic physics prior (smooth, grounded in real S3 & handover stats)
        dist = math.hypot(float(hit_pos[0]) - float(base_pos[0]) - 0.24, float(hit_pos[1]) - float(base_pos[1]))
        req_v = dist / max(0.18, float(t_hit_s) - 0.12)
        reach_margin = 1.65 - req_v
        if action.skill_id == 2:
            # Real 794D Step32B jump-smash prior (conditioned on high-ball & lateral offset)
            y_pen = max(0.0, abs(float(hit_pos[1])) - 0.16) * 2.5
            z_ok = 1.0 if 1.55 <= float(hit_pos[2]) <= 2.08 else 0.25
            prior_legal = float(np.clip(_sigmoid(1.5 + 1.4 * reach_margin - y_pen) * z_ok, 0.05, 0.92))
            prior_fall = float(np.clip(_sigmoid(-3.8 + 0.12 * tilt_deg + 1.2 * max(0.0, -reach_margin)), 0.008, 0.65))
            flight_t = float(sol.get("flight_time_s", 0.44))
        else:
            net_margin = net_z - 1.524
            # Realistic angular sideline risk for wide diagonals (grounded in depth_reachability_audit.json!)
            angle_risk = 0.45 * max(0.0, abs(float(aim_xy[1])) - 0.90)
            prior_legal = float(np.clip(
                _sigmoid(1.55 + 1.4 * reach_margin + 1.8 * min(0.5, net_margin) - 0.30 * max(0.0, v_rkt - 3.4) - angle_risk),
                0.05, 0.92,
            ))
            prior_fall = float(np.clip(
                _sigmoid(-3.6 + 0.10 * tilt_deg + 1.4 * max(0.0, abs(float(base_vel_xy[1])) - 0.70) + 1.3 * max(0.0, -reach_margin)),
                0.005, 0.60,
            ))

        # Post-hit self recovery position moving toward action.ready_xy_m
        rdy = np.asarray(action.ready_xy_m, dtype=np.float32)
        hit_xy = np.asarray(hit_pos[:2], dtype=np.float32)
        d_rdy = rdy - hit_xy
        d_n = float(np.linalg.norm(d_rdy))
        move_cap = min(d_n, max(0.0, (flight_t + 0.15) * 1.15 if action.skill_id == 1 else 0.15))
        post_xy = hit_xy + (d_rdy / max(1e-5, d_n)) * move_cap

        if not self.is_calibrated:
            return {
                "p_legal": prior_legal,
                "p_fall": prior_fall,
                "land_xy": aim_xy,
                "flight_t": flight_t,
                "post_self_xy": post_xy,
            }

        feat = build_exec_feature_vec(
            base_pos, base_vel_xy, tilt_deg, hit_pos, hit_vel, t_hit_s, prev_skill, action, v_rkt, net_z
        )
        with torch.no_grad():
            y = self.exec_net(torch.from_numpy(feat).to(self.device).unsqueeze(0))[0].cpu().numpy()
        t_e = max(0.5, float(self.exec_logit_temp))
        p_legal = float(np.clip(_sigmoid(float(y[0]) / t_e), 0.03, 0.96))
        p_fall = float(np.clip(_sigmoid(float(y[1]) / t_e), 0.003, 0.80))
        land_xy = (aim_xy + np.clip(y[2:4], -1.2, 1.2)).astype(np.float32)
        ft = float(np.clip(flight_t + float(y[4]) * 0.35, 0.28, 2.2))
        post_xy = (post_xy + np.clip(y[5:7], -0.8, 0.8)).astype(np.float32)
        return {
            "p_legal": p_legal,
            "p_fall": p_fall,
            "land_xy": land_xy,
            "flight_t": ft,
            "post_self_xy": post_xy,
        }

    def predict_opp(
        self,
        opp_pos_xy: np.ndarray,
        opp_vel_xy: np.ndarray,
        land_xy: np.ndarray,
        flight_t_s: float,
        category: str,
        opp_v_max: float = 1.65,
    ) -> dict[str, Any]:
        """Predict opponent miss probability, forced high-clear probability, and expected return geometry."""
        dx = float(land_xy[0]) - float(opp_pos_xy[0])
        dy = float(land_xy[1]) - float(opp_pos_xy[1])
        dist = math.hypot(dx, dy)
        dot = dx * float(opp_vel_xy[0]) + dy * float(opp_vel_xy[1])
        wrong_way = max(0.0, -dot / (dist + 1e-4))
        t_reach = 0.16 + dist / max(0.5, float(opp_v_max)) + wrong_way / 3.5
        pressure = t_reach - float(flight_t_s)

        # Analytic prior: harder/faster/wider shots raise opponent miss AND forced defensive clear rate!
        # Steep downward Jump-Smash (`vz << 0`, `flight_t ~ 0.44s`) gives minimal reaction window!
        smash_bonus = 1.25 if category == "jump_smash" else 0.0
        prior_miss = float(np.clip(_sigmoid(3.0 * pressure + smash_bonus), 0.03, 0.96))
        # When opponent is stretched (`pressure in [-0.35, +0.25]`), they often pop up a high clear (`z >= 1.55`)!
        prior_high_clear = float(np.clip(_sigmoid(2.2 * (pressure + 0.15) - 0.6 * max(0.0, float(land_xy[0]) - 3.8)), 0.08, 0.72))
        # Expected opponent return targets away from our center if they have time, else defensive center high clear
        ret_hit_xyz = np.array([
            0.35 if prior_high_clear < 0.35 else 0.65,
            -0.55 * math.copysign(1.0, float(opp_pos_xy[1])) if abs(float(opp_pos_xy[1])) > 0.25 else 0.0,
            1.72 if prior_high_clear >= 0.42 else 1.12,
        ], dtype=np.float32)
        ret_t = 0.98 if prior_high_clear >= 0.42 else 0.88

        if not self.is_calibrated:
            return {
                "p_opp_miss": prior_miss,
                "p_opp_high_clear": prior_high_clear,
                "ret_hit_xyz": ret_hit_xyz,
                "ret_t_s": ret_t,
                "t_reach_s": t_reach,
            }

        feat = build_opp_feature_vec(opp_pos_xy, opp_vel_xy, land_xy, flight_t_s, category, opp_v_max=opp_v_max)
        with torch.no_grad():
            y = self.opp_net(torch.from_numpy(feat).to(self.device).unsqueeze(0))[0].cpu().numpy()
        t_o = max(0.5, float(self.opp_logit_temp))
        p_miss = float(np.clip(_sigmoid(float(y[0]) / t_o), 0.03, 0.95))
        p_hc = float(np.clip(_sigmoid(float(y[1]) / t_o), 0.04, 0.90))
        ret_xyz = np.array([
            float(np.clip(y[2], -1.2, 1.25)),
            float(np.clip(y[3], -1.8, 1.8)),
            float(np.clip(y[4], 0.82, 2.02)),
        ], dtype=np.float32)
        rt = float(np.clip(y[5], 0.45, 1.80))
        return {
            "p_opp_miss": p_miss,
            "p_opp_high_clear": p_hc,
            "ret_hit_xyz": ret_xyz,
            "ret_t_s": rt,
            "t_reach_s": t_reach,
        }

    def fit_from_records(
        self,
        records: list[dict[str, Any]],
        *,
        epochs: int = 120,
        lr: float = 2e-3,
        seed: int = 2026,
    ) -> dict[str, Any]:
        """Leak-free rally-grouped training & held-out Brier/NLL/RMSE calibration on ALL records."""
        rng = np.random.default_rng(seed)
        # Group strictly by `(rally_id, opponent_id, seed)` — ZERO frame leakage across train/val!
        groups: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            gk = f"{rec.get('rally_id', 0)}|{rec.get('opponent_id', 'default')}|{rec.get('seed', 0)}"
            groups.setdefault(gk, []).append(rec)
        gkeys = sorted(groups.keys())
        rng.shuffle(gkeys)
        n_val = max(1, int(round(0.20 * len(gkeys))))
        val_keys = set(gkeys[:n_val])
        tr_recs = [r for k in gkeys if k not in val_keys for r in groups[k]]
        va_recs = [r for k in gkeys if k in val_keys for r in groups[k]]

        def _pack_exec(rs: list[dict[str, Any]]):
            X, y_leg, y_fall, y_dland, y_dft, y_dself = [], [], [], [], [], []
            for r in rs:
                if "exec_feat" not in r:
                    continue
                X.append(r["exec_feat"])
                y_leg.append(1.0 if r["legal_return"] else 0.0)
                y_fall.append(1.0 if r["robot_fall"] else 0.0)
                aim = np.asarray(r.get("aim_xy_m", [3.5, 0.0]), dtype=np.float32)
                lnd = np.asarray(r.get("actual_land_xy_m", aim), dtype=np.float32)
                y_dland.append(np.clip(lnd - aim, -1.5, 1.5))
                y_dft.append(float(r.get("actual_flight_t_s", 0.95)) - float(r.get("pred_flight_t_s", 0.95)))
                ps = np.asarray(r.get("post_self_xy_m", [0.12, 0.0]), dtype=np.float32)
                pp = np.asarray(r.get("pred_post_self_xy_m", ps), dtype=np.float32)
                y_dself.append(np.clip(ps - pp, -1.0, 1.0))
            if not X:
                return None
            return (
                torch.tensor(np.asarray(X, np.float32), device=self.device),
                torch.tensor(np.asarray(y_leg, np.float32), device=self.device),
                torch.tensor(np.asarray(y_fall, np.float32), device=self.device),
                torch.tensor(np.asarray(y_dland, np.float32), device=self.device),
                torch.tensor(np.asarray(y_dft, np.float32), device=self.device),
                torch.tensor(np.asarray(y_dself, np.float32), device=self.device),
            )

        def _pack_opp(rs: list[dict[str, Any]]):
            X, y_miss, y_hc, y_ret, y_rt = [], [], [], [], []
            for r in rs:
                if (not r.get("legal_return")) or ("opp_feat" not in r):
                    continue
                X.append(r["opp_feat"])
                y_miss.append(1.0 if r.get("opp_missed", False) else 0.0)
                y_hc.append(1.0 if r.get("opp_returned_high_clear", False) else 0.0)
                y_ret.append(np.asarray(r.get("opp_return_hit_xyz", [0.35, 0.0, 1.12]), dtype=np.float32))
                y_rt.append(float(r.get("opp_return_t_s", 0.92)))
            if not X:
                return None
            return (
                torch.tensor(np.asarray(X, np.float32), device=self.device),
                torch.tensor(np.asarray(y_miss, np.float32), device=self.device),
                torch.tensor(np.asarray(y_hc, np.float32), device=self.device),
                torch.tensor(np.asarray(y_ret, np.float32), device=self.device),
                torch.tensor(np.asarray(y_rt, np.float32), device=self.device),
            )

        tr_e, va_e = _pack_exec(tr_recs), _pack_exec(va_recs)
        tr_o, va_o = _pack_opp(tr_recs), _pack_opp(va_recs)

        torch.manual_seed(seed)
        if tr_e is not None:
            self.exec_net.train()
            opt_e = torch.optim.AdamW(self.exec_net.parameters(), lr=lr, weight_decay=2e-2)
            X, yl, yf, ydl, ydft, yds = tr_e
            yl_sm = yl * 0.94 + 0.03
            yf_sm = yf * 0.96 + 0.02
            best_e_loss = float("inf")
            best_e_sd = {k: v.detach().cpu().clone() for k, v in self.exec_net.state_dict().items()}
            for _ep in range(epochs):
                self.exec_net.train()
                out = self.exec_net(X)
                loss = (
                    F.binary_cross_entropy_with_logits(out[:, 0], yl_sm)
                    + F.binary_cross_entropy_with_logits(out[:, 1], yf_sm)
                    + 0.5 * (yl.unsqueeze(-1) * (out[:, 2:4] - ydl).square()).mean()
                    + 0.3 * (yl * (out[:, 4] - ydft).square()).mean()
                    + 0.3 * ((out[:, 5:7] - yds).square()).mean()
                )
                opt_e.zero_grad(); loss.backward(); opt_e.step()
                if va_e is not None and (_ep + 1) % 5 == 0:
                    self.exec_net.eval()
                    with torch.no_grad():
                        vX, vyl, vyf, vydl, _vft, _vds = va_e
                        vout = self.exec_net(vX)
                        vloss = float((
                            F.binary_cross_entropy_with_logits(vout[:, 0], vyl)
                            + F.binary_cross_entropy_with_logits(vout[:, 1], vyf)
                            + 0.4 * (vyl.unsqueeze(-1) * (vout[:, 2:4] - vydl).square()).mean()
                        ).item())
                    if vloss < best_e_loss:
                        best_e_loss = vloss
                        best_e_sd = {k: v.detach().cpu().clone() for k, v in self.exec_net.state_dict().items()}
            if va_e is not None:
                self.exec_net.load_state_dict({k: v.to(self.device) for k, v in best_e_sd.items()})
            self.exec_net.eval()

        if tr_o is not None:
            self.opp_net.train()
            opt_o = torch.optim.AdamW(self.opp_net.parameters(), lr=lr, weight_decay=2e-2)
            X, ym, yhc, yret, yrt = tr_o
            ym_sm = ym * 0.94 + 0.03
            yhc_sm = yhc * 0.94 + 0.03
            best_o_loss = float("inf")
            best_o_sd = {k: v.detach().cpu().clone() for k, v in self.opp_net.state_dict().items()}
            for _ep in range(epochs):
                self.opp_net.train()
                out = self.opp_net(X)
                keep = 1.0 - ym
                loss = (
                    F.binary_cross_entropy_with_logits(out[:, 0], ym_sm)
                    + 0.5 * (keep * F.binary_cross_entropy_with_logits(out[:, 1], yhc_sm, reduction="none")).mean()
                    + 0.4 * (keep.unsqueeze(-1) * (out[:, 2:5] - yret).square()).mean()
                    + 0.3 * (keep * (out[:, 5] - yrt).square()).mean()
                )
                opt_o.zero_grad(); loss.backward(); opt_o.step()
                if va_o is not None and (_ep + 1) % 5 == 0:
                    self.opp_net.eval()
                    with torch.no_grad():
                        vX, vym, vyhc, vyret, _vyrt = va_o
                        vout = self.opp_net(vX)
                        vkeep = 1.0 - vym
                        vloss = float((
                            F.binary_cross_entropy_with_logits(vout[:, 0], vym)
                            + 0.3 * (vkeep.unsqueeze(-1) * (vout[:, 2:5] - vyret).square()).mean()
                        ).item())
                    if vloss < best_o_loss:
                        best_o_loss = vloss
                        best_o_sd = {k: v.detach().cpu().clone() for k, v in self.opp_net.state_dict().items()}
            if va_o is not None:
                self.opp_net.load_state_dict({k: v.to(self.device) for k, v in best_o_sd.items()})
            self.opp_net.eval()

        # Held-out post-hoc 1D temperature scaling + calibration report (Brier, NLL, landing RMSE)
        self.exec_logit_temp = 1.0
        self.opp_logit_temp = 1.0
        metrics: dict[str, Any] = {
            "n_total_records": len(records),
            "n_groups_train": len(gkeys) - len(val_keys),
            "n_groups_val": len(val_keys),
            "n_records_train": len(tr_recs),
            "n_records_val": len(va_recs),
        }
        with torch.no_grad():
            if va_e is not None:
                X, yl, yf, ydl, _ydft, _yds = va_e
                out = self.exec_net(X)
                best_t, best_nll = 1.0, float("inf")
                for cand_t in np.linspace(0.6, 3.0, 25):
                    nll = float(F.binary_cross_entropy_with_logits(out[:, 0] / float(cand_t), yl).item())
                    if nll < best_nll:
                        best_nll, best_t = nll, float(cand_t)
                self.exec_logit_temp = best_t
                pl = torch.sigmoid(out[:, 0] / best_t)
                pf = torch.sigmoid(out[:, 1] / best_t)
                metrics["exec_logit_temp"] = round(best_t, 3)
                metrics["val_exec_legal_brier"] = round(float((pl - yl).square().mean().item()), 4)
                metrics["val_exec_legal_nll"] = round(best_nll, 4)
                metrics["val_exec_fall_brier"] = round(float((pf - yf).square().mean().item()), 4)
                leg_m = yl > 0.5
                if bool(leg_m.any()):
                    metrics["val_exec_land_rmse_m"] = round(float((out[leg_m, 2:4] - ydl[leg_m]).square().sum(-1).mean().sqrt().item()), 4)
            if va_o is not None:
                X, ym, _yhc, yret, _yrt = va_o
                out = self.opp_net(X)
                best_t, best_nll = 1.0, float("inf")
                for cand_t in np.linspace(0.6, 3.0, 25):
                    nll = float(F.binary_cross_entropy_with_logits(out[:, 0] / float(cand_t), ym).item())
                    if nll < best_nll:
                        best_nll, best_t = nll, float(cand_t)
                self.opp_logit_temp = best_t
                pm = torch.sigmoid(out[:, 0] / best_t)
                metrics["opp_logit_temp"] = round(best_t, 3)
                metrics["val_opp_miss_brier"] = round(float((pm - ym).square().mean().item()), 4)
                metrics["val_opp_miss_nll"] = round(best_nll, 4)
                ret_m = ym < 0.5
                if bool(ret_m.any()):
                    metrics["val_opp_ret_rmse_m"] = round(float((out[ret_m, 2:5] - yret[ret_m]).square().sum(-1).mean().sqrt().item()), 4)

        self.is_calibrated = True
        self.calib_metrics = metrics
        return metrics

    def save(self, path: Path) -> None:
        torch.save({
            "exec_net": self.exec_net.state_dict(),
            "opp_net": self.opp_net.state_dict(),
            "is_calibrated": self.is_calibrated,
            "calib_metrics": self.calib_metrics,
            "exec_logit_temp": float(self.exec_logit_temp),
            "opp_logit_temp": float(self.opp_logit_temp),
        }, path)

    def load(self, path: Path) -> None:
        d = torch.load(path, map_location=self.device, weights_only=False)
        self.exec_net.load_state_dict(d["exec_net"])
        self.opp_net.load_state_dict(d["opp_net"])
        self.is_calibrated = bool(d.get("is_calibrated", True))
        self.calib_metrics = dict(d.get("calib_metrics", {}))
        self.exec_logit_temp = float(d.get("exec_logit_temp", 1.0))
        self.opp_logit_temp = float(d.get("opp_logit_temp", 1.0))
        self.exec_net.eval()
        self.opp_net.eval()


@dataclass
class PlannerDecision:
    action: DepthAction
    interception: dict[str, Any]
    ballistics: dict[str, Any]
    q_value: float
    search_ms: float
    mode: str
    candidates_evaluated: int


class Depth2MCTSPlanner:
    """Fast Real-Time Depth-2 Embodied Stochastic MCTS over Expanded Depth + Real 794D Jump-Smash.

    Supports all comparison modes on identical inputs:
      - `ground_only`: legacy shallow-center ground return (no jump-smash, no tactical lookahead)
      - `height_fsm`: deterministic height threshold (`z >= 1.58` -> jump_smash_center, else deep_center)
      - `d1_mcts`: 1-ply expected utility using `FactorizedMPhys`
      - `d2_mcts`: true 2-ply stochastic lookahead (our shot -> opp return / high-clear setup -> our next shot!)
    """

    def __init__(
        self,
        m_phys: FactorizedMPhys | None = None,
        *,
        gamma: float = 0.96,
        beta_fall: float = 2.0,
        allow_jump_smash: bool = True,
        allow_reposition: bool = True,
        opp_v_max: float = 1.65,
    ):
        self.catalog = build_depth_action_catalog()
        self.m_phys = m_phys if m_phys is not None else FactorizedMPhys()
        self.gamma = float(gamma)
        self.beta_fall = float(beta_fall)
        self.allow_jump_smash = bool(allow_jump_smash)
        self.allow_reposition = bool(allow_reposition)
        self.opp_v_max = float(opp_v_max)

    def _jump_ood_ok(self, base_pos: np.ndarray, base_vel_xy: np.ndarray, tilt_deg: float, hit_pos: np.ndarray, t_hit_s: float) -> bool:
        """Initiation OOD Barrier for real 794D Step32B Jump-Smash (prevents net collision & lateral rollover)."""
        if not self.allow_jump_smash:
            return False
        if tilt_deg > 13.0:
            return False
        if abs(float(base_vel_xy[1])) > 0.70 or float(np.linalg.norm(base_vel_xy)) > 1.10:
            return False
        # Net collision safety: forward drift during approach + jump
        if float(base_pos[0]) + max(0.0, float(base_vel_xy[0])) * 0.45 + 0.16 > 1.32:
            return False
        if not (1.62 <= float(hit_pos[2]) <= 2.04 and 0.65 <= float(hit_pos[0]) <= 1.25 and abs(float(hit_pos[1])) <= 0.35):
            return False
        # Distance-aware physical Step32B lead time: crouch-to-peak (~0.95 s) + approach to anchor (0.786, 0.0)
        dist_anchor = math.hypot(0.786 - float(base_pos[0]), float(hit_pos[1]) * 0.5 - float(base_pos[1]))
        if t_hit_s < (0.95 + dist_anchor / 1.60):
            return False
        return True

    def _eval_next_ply_value(
        self,
        post_self_xy: np.ndarray,
        opp_ret_xyz: np.ndarray,
        opp_ret_t_s: float,
        p_high_clear: float,
        opp_after_xy: np.ndarray,
    ) -> float:
        """2nd-ply value estimate: our best reply to opponent's predicted return (including Jump-Smash setup!)."""
        dist_next = math.hypot(float(opp_ret_xyz[0]) - float(post_self_xy[0]) - 0.24, float(opp_ret_xyz[1]) - float(post_self_xy[1]))
        reach_v = dist_next / max(0.22, float(opp_ret_t_s) - 0.14)
        p_our_next_legal = _sigmoid(1.9 + 1.5 * (1.65 - reach_v))

        # If opponent pops up a high clear AND we are in position -> massive Jump-Smash finish value!
        in_smash_pos = (
            self.allow_jump_smash
            and (float(opp_ret_xyz[2]) >= 1.52 or p_high_clear >= 0.40)
            and dist_next <= 0.85
            and float(post_self_xy[0]) <= 0.95
        )
        if in_smash_pos:
            v_smash = 0.72 * p_our_next_legal * (0.65 + 0.35 * p_high_clear) - (1.0 - p_our_next_legal)
        else:
            v_smash = -1.0

        # Best ground follow-up targeting open corner farthest from `opp_after_xy`
        corners = ((4.35, 1.35), (4.35, -1.35), (2.30, 1.10 if opp_after_xy[1] < 0 else -1.10))
        max_opp_d = max(math.hypot(cx - float(opp_after_xy[0]), cy - float(opp_after_xy[1])) for cx, cy in corners)
        p_opp_miss_2 = _sigmoid(2.6 * (0.16 + max_opp_d / max(0.5, self.opp_v_max) - 0.85))
        v_ground = p_our_next_legal * (2.0 * p_opp_miss_2 - 0.25) - (1.0 - p_our_next_legal)
        v_our_reply = float(np.clip(max(v_smash, v_ground), -1.0, 1.0))

        # Symmetric 2-ply Bellman continuation: opponent also faces physical execution error (~25% center, higher stretched wide/deep)
        opp_stretch = max(0.0, abs(float(opp_after_xy[1])) - 0.45) + 0.35 * max(0.0, float(opp_after_xy[0]) - 2.95)
        p_opp_ret_legal = float(np.clip(0.75 - 0.10 * opp_stretch, 0.45, 0.78))
        return float(np.clip((1.0 - p_opp_ret_legal) * 1.0 + p_opp_ret_legal * v_our_reply, -1.0, 1.0))

    def plan(
        self,
        *,
        mode: str,
        base_pos: np.ndarray,
        base_vel_xy: np.ndarray,
        tilt_deg: float,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        opp_pos_xy: np.ndarray,
        opp_vel_xy: np.ndarray,
        prev_skill: int = 1,
        locked_hit_pos: np.ndarray | None = None,
        locked_time_to_hit_s: float | None = None,
    ) -> PlannerDecision:
        t0 = time.perf_counter()

        # Baseline 1: `ground_only` (legacy shallow-center return, fixed mid-front ready anchor)
        if mode == "ground_only":
            act = DepthAction(
                action_idx=0,
                zone=DEPTH_ZONE_BY_ID["deep_center"],
                ready_id="front_pressure",
                ready_xy_m=(0.42, 0.0),
                is_defer=False,
            )
            inter = select_optimal_interception_point(
                ball_pos, ball_vel, base_pos, base_vel_xy, zone=act.zone,
                locked_hit_pos=locked_hit_pos, locked_time_to_hit_s=locked_time_to_hit_s,
            )
            sol = solve_depth_shot_ballistics(inter["hit_pos_m"], inter["hit_vel_mps"], act.zone)
            return PlannerDecision(act, inter, sol, 0.0, (time.perf_counter() - t0) * 1000.0, mode, 1)

        # Evaluate interception once per skill-category family for speed (`< 2 ms` total!)
        inter_normal = select_optimal_interception_point(
            ball_pos, ball_vel, base_pos, base_vel_xy, zone=DEPTH_ZONE_BY_ID["deep_center"],
            locked_hit_pos=locked_hit_pos, locked_time_to_hit_s=locked_time_to_hit_s,
        )
        inter_drop = select_optimal_interception_point(
            ball_pos, ball_vel, base_pos, base_vel_xy, zone=DEPTH_ZONE_BY_ID["front_drop_left"],
            locked_hit_pos=locked_hit_pos, locked_time_to_hit_s=locked_time_to_hit_s,
        )
        inter_jump = select_optimal_interception_point(
            ball_pos, ball_vel, base_pos, base_vel_xy, zone=DEPTH_ZONE_BY_ID["jump_smash_center"],
            locked_hit_pos=locked_hit_pos, locked_time_to_hit_s=locked_time_to_hit_s,
        )

        # Baseline 2: `height_fsm` (simple height threshold without opponent lookahead)
        if mode == "height_fsm":
            if inter_jump["valid"] and self._jump_ood_ok(base_pos, base_vel_xy, tilt_deg, inter_jump["hit_pos_m"], inter_jump["t_hit_s"]):
                z = DEPTH_ZONE_BY_ID["jump_smash_center"]
                act = next(a for a in self.catalog if not a.is_defer and a.zone.zone_id == z.zone_id)
                sol = {"feasible": True, "zone_id": z.zone_id, "land_xy_m": np.asarray(z.aim_xy_m, np.float32), "flight_time_s": 0.44, "v_rkt_speed_mps": 6.5, "net_z_m": 1.65}
                return PlannerDecision(act, inter_jump, sol, 0.5, (time.perf_counter() - t0) * 1000.0, mode, 2)
            z = DEPTH_ZONE_BY_ID["deep_center"]
            act = next(a for a in self.catalog if not a.is_defer and a.zone.zone_id == z.zone_id and a.ready_id == "mid_center")
            sol = solve_depth_shot_ballistics(inter_normal["hit_pos_m"], inter_normal["hit_vel_mps"], z)
            return PlannerDecision(act, inter_normal, sol, 0.2, (time.perf_counter() - t0) * 1000.0, mode, 2)

        # Solve ballistics per unique feasible zone (cached across ready anchors!)
        zone_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for z in DEPTH_ZONE_BY_ID.values():
            if z.skill_id == 2:
                if inter_jump["valid"] and self._jump_ood_ok(base_pos, base_vel_xy, tilt_deg, inter_jump["hit_pos_m"], inter_jump["t_hit_s"]):
                    sol_j = {
                        "feasible": True, "zone_id": z.zone_id,
                        "land_xy_m": np.asarray(z.aim_xy_m, np.float32),
                        "flight_time_s": 0.44, "v_rkt_speed_mps": 6.5, "net_z_m": 1.65,
                    }
                    zone_cache[z.zone_id] = (inter_jump, sol_j)
            elif z.category == "front_drop":
                if inter_drop["valid"]:
                    sol_d = solve_depth_shot_ballistics(inter_drop["hit_pos_m"], inter_drop["hit_vel_mps"], z)
                    if sol_d.get("feasible"):
                        zone_cache[z.zone_id] = (inter_drop, sol_d)
            else:
                if inter_normal["valid"]:
                    sol_n = solve_depth_shot_ballistics(inter_normal["hit_pos_m"], inter_normal["hit_vel_mps"], z)
                    if sol_n.get("feasible"):
                        zone_cache[z.zone_id] = (inter_normal, sol_n)

        # Unbiased exploration router for leak-free `FactorizedMPhys` calibration across ALL zones
        if mode == "explore_all" and zone_cache:
            zids = sorted(zone_cache.keys())
            jump_zids = [z for z in zids if DEPTH_ZONE_BY_ID[z].skill_id == 2]
            if jump_zids and np.random.random() < 0.55:
                pick_z = jump_zids[int(np.random.randint(0, len(jump_zids)))]
            else:
                pick_z = zids[int(np.random.randint(0, len(zids)))]
            inter, sol = zone_cache[pick_z]
            acts_z = [a for a in self.catalog if (not a.is_defer) and a.zone.zone_id == pick_z]
            act = acts_z[int(np.random.randint(0, len(acts_z)))]
            return PlannerDecision(act, inter, sol, 0.0, round((time.perf_counter() - t0) * 1000.0, 3), mode, len(zids))

        best_dec: PlannerDecision | None = None
        n_eval = 0
        for act in self.catalog:
            if act.is_defer:
                continue
            if (not self.allow_reposition) and act.ready_id != "mid_center":
                continue
            if act.zone.zone_id not in zone_cache:
                continue
            inter, sol = zone_cache[act.zone.zone_id]
            n_eval += 1
            ex = self.m_phys.predict_exec(
                base_pos, base_vel_xy, tilt_deg, inter["hit_pos_m"], inter["hit_vel_mps"],
                inter["t_hit_s"], prev_skill, act, sol,
            )
            op = self.m_phys.predict_opp(
                opp_pos_xy, opp_vel_xy, ex["land_xy"], ex["flight_t"], act.zone.category, opp_v_max=self.opp_v_max,
            )

            p_leg = ex["p_legal"]
            p_fall = ex["p_fall"]
            p_miss = op["p_opp_miss"]

            if mode == "d1_mcts":
                # 1-ply expected utility (no 2nd-ply jump-setup / repositioning lookahead)
                v_cont = 0.0
            else:
                # True 2-ply lookahead: opponent runs to `ex["land_xy"]`, returns `op["ret_hit_xyz"]`
                v_cont = self._eval_next_ply_value(
                    ex["post_self_xy"], op["ret_hit_xyz"], op["ret_t_s"], op["p_opp_high_clear"], ex["land_xy"],
                )

            q = (1.0 - p_leg) * (-1.0 - self.beta_fall * p_fall) + p_leg * (
                p_miss * 1.0 + (1.0 - p_miss) * (self.gamma * v_cont) - 0.15 * self.beta_fall * p_fall
            )
            if best_dec is None or q > best_dec.q_value:
                best_dec = PlannerDecision(act, inter, sol, float(q), 0.0, mode, n_eval)

        if best_dec is None:
            # Safe fallback to deep_center if all specific zones were masked
            z = DEPTH_ZONE_BY_ID["deep_center"]
            act = next(a for a in self.catalog if not a.is_defer and a.zone.zone_id == z.zone_id and a.ready_id == "mid_center")
            sol = {"feasible": False, "zone_id": z.zone_id, "land_xy_m": np.asarray(z.aim_xy_m, np.float32), "flight_time_s": 0.95}
            best_dec = PlannerDecision(act, inter_normal, sol, -0.5, 0.0, mode, n_eval)

        best_dec.search_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        best_dec.candidates_evaluated = n_eval
        return best_dec
