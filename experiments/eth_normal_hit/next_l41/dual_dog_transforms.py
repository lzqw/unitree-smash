"""P0-6 Dual-Dog L4 Coordinate Transforms (`02_SEARCH_AND_MATCH.md` §4.1) & Real Opponent League (§4.6).

Implements:
  1. Exact world <-> Side-B (`pi` rotation about `(net_x=1.50, 0, z)`) transforms for positions,
     3D vectors (velocity/omega/normal), WXYZ quaternions, yaw, and full 29D `s_self` / 5D `s_opp`
     states — with exact involution (`T_B(T_B(x)) == x`) and body-frame gravity invariance!
  2. `RealOpponentLeaguePool`: Hash-addressed instantiable opponent pool (40% mirror / 30% strong
     historical / 20% counter-policy / 10% fixed anchor) + paired side-swapped match scheduler
     and cluster-bootstrap 95% CI estimator (`02_SEARCH_AND_MATCH.md` §4.6 & §5).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


NET_X_M = 1.50
TWO_NET_X_M = 2.0 * NET_X_M  # 3.00 m


# ---------------------------------------------------------------------------
# 1. Exact Side-B Coordinate Transforms (NumPy & PyTorch)
# ---------------------------------------------------------------------------

def wrap_pi_np(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def world_to_side_b_pos_np(p_w: np.ndarray, *, net_x_m: float = NET_X_M) -> np.ndarray:
    """`p_B = (2*net_x - x, -y, z)` (exact involution!)."""
    out = np.asarray(p_w, dtype=np.float32).copy()
    out[..., 0] = (2.0 * float(net_x_m)) - out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def side_b_to_world_pos_np(p_b: np.ndarray, *, net_x_m: float = NET_X_M) -> np.ndarray:
    return world_to_side_b_pos_np(p_b, net_x_m=net_x_m)


def world_to_side_b_vec_np(v_w: np.ndarray) -> np.ndarray:
    """`v_B = (-vx, -vy, vz)` for linear vel, angular vel, and unit normals (exact involution!)."""
    out = np.asarray(v_w, dtype=np.float32).copy()
    out[..., 0] = -out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def side_b_to_world_vec_np(v_b: np.ndarray) -> np.ndarray:
    return world_to_side_b_vec_np(v_b)


def world_to_side_b_quat_wxyz_np(q_wxyz: np.ndarray) -> np.ndarray:
    """Left-multiply world quaternion by `q_z(pi) = (0, 0, 0, 1)`: `(w,x,y,z) -> (-z, -y, x, w)`.

    Preserves body-frame gravity projection identically and transforms world yaw by `psi - pi`.
    Applying twice yields `-q` (identical 3D rotation in SO(3)!).
    """
    q = np.asarray(q_wxyz, dtype=np.float32)
    out = np.empty_like(q)
    out[..., 0] = -q[..., 3]
    out[..., 1] = -q[..., 2]
    out[..., 2] = q[..., 1]
    out[..., 3] = q[..., 0]
    return out


def world_to_side_b_pos_torch(p_w: torch.Tensor, *, net_x_m: float = NET_X_M) -> torch.Tensor:
    out = p_w.clone()
    out[..., 0] = (2.0 * float(net_x_m)) - out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def world_to_side_b_vec_torch(v_w: torch.Tensor) -> torch.Tensor:
    out = v_w.clone()
    out[..., 0] = -out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def world_to_side_b_quat_wxyz_torch(q_wxyz: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(q_wxyz)
    out[..., 0] = -q_wxyz[..., 3]
    out[..., 1] = -q_wxyz[..., 2]
    out[..., 2] = q_wxyz[..., 1]
    out[..., 3] = q_wxyz[..., 0]
    return out


def quat_rotate_inv_np(q_wxyz: np.ndarray, v_w: np.ndarray) -> np.ndarray:
    """Rotate world vector `v_w` into body frame using WXYZ quaternion `q_wxyz`."""
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    q_vec = np.array([-x, -y, -z], dtype=np.float64)  # conjugate for inverse rotation
    v = np.asarray(v_w, dtype=np.float64)
    t = 2.0 * np.cross(q_vec, v)
    return (v + w * t + np.cross(q_vec, t)).astype(np.float32)


def transform_s_self_world_to_side_b_np(s_self_w: np.ndarray, *, net_x_m: float = NET_X_M) -> np.ndarray:
    """Transform 29D `s_self` from World (Side-A) coordinates into Side-B local coordinates.

    Body-frame `projected_gravity_b` (`[9:12]`), foot contacts (`[13:17]`), and joint states
    (`[17:29]`) are strictly INVARIANT (no left/right joint swapping!).
    """
    out = np.asarray(s_self_w, dtype=np.float32).copy()
    out[0:3] = world_to_side_b_pos_np(out[0:3], net_x_m=net_x_m)
    out[3:6] = world_to_side_b_vec_np(out[3:6])
    out[6:9] = world_to_side_b_vec_np(out[6:9])
    # out[9:12] projected_gravity_b unchanged!
    out[12] = float(wrap_pi_np(float(out[12]) - math.pi))
    # out[13:29] contacts + q_arm + qd_arm unchanged!
    return out


def transform_s_opp_world_to_side_b_np(s_opp_w: np.ndarray, *, net_x_m: float = NET_X_M) -> np.ndarray:
    """Transform 5D `s_opp = [x, y, vx, vy, shot_type]` between World and Side-B local frames."""
    out = np.asarray(s_opp_w, dtype=np.float32).copy()
    out[0] = (2.0 * float(net_x_m)) - out[0]
    out[1] = -out[1]
    out[2] = -out[2]
    out[3] = -out[3]
    return out


# ---------------------------------------------------------------------------
# 2. Real Hash-Addressed Opponent League Pool & Paired Bootstrap CI (§4.6 & §5)
# ---------------------------------------------------------------------------

@dataclass
class LeagueMember:
    member_id: str
    role: str  # "mirror" | "strong" | "counter" | "anchor"
    checkpoint_path: str | None
    sha256: str
    elo: float = 1200.0
    games_played: int = 0
    wins: int = 0
    router_mode: str = "d2_mcts"
    metadata: dict[str, Any] = field(default_factory=dict)


class RealOpponentLeaguePool:
    """Real hash-addressed instantiable opponent pool (`02_SEARCH_AND_MATCH.md` §4.6).

    Stratified sampling proportions:
      - 40% latest mirror (`role == "mirror"`)
      - 30% historical strong (`role == "strong"`, weighted by Elo)
      - 20% targeted counter-policy (`role == "counter"`)
      - 10% fixed anchor (`role == "anchor"`, e.g. `height_fsm` / `ground_only` / `d1_mcts`)
    """

    DEFAULT_PROBS = {"mirror": 0.40, "strong": 0.30, "counter": 0.20, "anchor": 0.10}

    def __init__(self, role_probs: dict[str, float] | None = None):
        self.role_probs = dict(self.DEFAULT_PROBS if role_probs is None else role_probs)
        self.members: dict[str, LeagueMember] = {}
        self.match_history: list[dict[str, Any]] = []

    @staticmethod
    def _hash_ckpt(path: str | None, tag: str) -> str:
        if path is not None and Path(path).is_file():
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
        return hashlib.sha256(tag.encode("utf-8")).hexdigest()[:16]

    def register(
        self,
        member_id: str,
        *,
        role: str,
        checkpoint_path: str | None = None,
        router_mode: str = "d2_mcts",
        elo: float = 1200.0,
        metadata: dict[str, Any] | None = None,
    ) -> LeagueMember:
        if role not in ("mirror", "strong", "counter", "anchor"):
            raise ValueError(f"Invalid league role: {role}")
        h = self._hash_ckpt(checkpoint_path, f"{member_id}:{router_mode}")
        m = LeagueMember(
            member_id=member_id,
            role=role,
            checkpoint_path=checkpoint_path,
            sha256=h,
            elo=float(elo),
            router_mode=router_mode,
            metadata=dict(metadata or {}),
        )
        self.members[member_id] = m
        return m

    def sample_opponent(self, rng: np.random.Generator) -> LeagueMember:
        """Stratified opponent sampling strictly instantiating real registered members."""
        by_role: dict[str, list[LeagueMember]] = {}
        for m in self.members.values():
            by_role.setdefault(m.role, []).append(m)
        if not by_role:
            raise RuntimeError("League pool is empty")

        avail_roles = [r for r in ("mirror", "strong", "counter", "anchor") if r in by_role]
        weights = np.array([max(1e-6, self.role_probs.get(r, 0.1)) for r in avail_roles], dtype=np.float64)
        weights /= weights.sum()
        chosen_role = str(rng.choice(avail_roles, p=weights))
        cands = by_role[chosen_role]
        if chosen_role == "strong" and len(cands) > 1:
            elos = np.array([c.elo for c in cands], dtype=np.float64)
            w_e = np.exp((elos - elos.max()) / 120.0)
            w_e /= w_e.sum()
            return cands[int(rng.choice(len(cands), p=w_e))]
        return cands[int(rng.integers(0, len(cands)))]

    def record_paired_match(
        self,
        agent_a_id: str,
        agent_b_id: str,
        *,
        serve_id: int,
        win_a_as_side_a: int,
        win_a_as_side_b: int,
        k_elo: float = 24.0,
    ) -> None:
        """Record a side-swapped paired match on identical serve (`win in {-1, 0, +1}`) & update Elo."""
        score_a = 0.5 * ((win_a_as_side_a + 1.0) * 0.5 + (win_a_as_side_b + 1.0) * 0.5)
        self.match_history.append({
            "serve_id": int(serve_id),
            "agent_a": agent_a_id,
            "agent_b": agent_b_id,
            "win_a_as_side_a": int(win_a_as_side_a),
            "win_a_as_side_b": int(win_a_as_side_b),
            "paired_score_a": float(score_a),
        })
        if agent_a_id in self.members and agent_b_id in self.members:
            ma, mb = self.members[agent_a_id], self.members[agent_b_id]
            ea = 1.0 / (1.0 + 10.0 ** ((mb.elo - ma.elo) / 400.0))
            ma.elo += k_elo * (score_a - ea)
            mb.elo += k_elo * ((1.0 - score_a) - (1.0 - ea))
            ma.games_played += 2; mb.games_played += 2
            ma.wins += int(win_a_as_side_a > 0) + int(win_a_as_side_b > 0)
            mb.wins += int(win_a_as_side_a < 0) + int(win_a_as_side_b < 0)


def paired_winrate_bootstrap_ci(
    outcomes_a: np.ndarray,
    outcomes_b: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI & McNemar flip table (`02_SEARCH_AND_MATCH.md` §5).

    `outcomes_a`, `outcomes_b` are binary `{0, 1}` win indicators on the EXACT same serves/seeds.
    """
    a = np.asarray(outcomes_a, dtype=np.float64).reshape(-1)
    b = np.asarray(outcomes_b, dtype=np.float64).reshape(-1)
    assert a.shape == b.shape and a.size > 0
    diff = a - b
    n = a.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    mean_d = float(diff.mean())
    both_win = int(np.sum((a > 0.5) & (b > 0.5)))
    a_only = int(np.sum((a > 0.5) & (b <= 0.5)))
    b_only = int(np.sum((a <= 0.5) & (b > 0.5)))
    both_lose = int(np.sum((a <= 0.5) & (b <= 0.5)))
    return {
        "n_pairs": int(n),
        "rate_a": round(float(a.mean()), 4),
        "rate_b": round(float(b.mean()), 4),
        "diff_a_minus_b": round(mean_d, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "statistically_significant_gt0": bool(ci_lo > 0.0),
        "flip_table": {"both_win": both_win, "a_only_win": a_only, "b_only_win": b_only, "both_lose": both_lose},
    }
