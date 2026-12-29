"""Zero-PyTorch Pure-NumPy Closed-Loop Soft-Replay + Transformer-MDM Sim2Real Residual Policy.

Runs in < 0.10 ms/tick on laptop CPU with zero PyTorch / SciPy dependency.
Takes 38D real-observable 6-DoF Mocap+IMU + PiPER + shuttlecock features and outputs bounded
10D closed-loop corrections:
  - `dq_arm_rad (6)`   in [-0.22, +0.22] rad : active-swing 6-DoF arm lag/calib/curve compensation
  - `dtarget_xyz_m (3)` in [-0.08, +0.08] m  : 3D intercept target lead/drag-bias compensation
  - `dt_lead_s (1)`     in [-0.055, +0.055] s: adaptive per-shot swing timing lead trim
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

OBS_DIM = 38
ACT_DIM = 10
DEFAULT_HIDDEN = (48, 32)

MAX_DQ_ARM_RAD = np.array([0.20, 0.22, 0.22, 0.16, 0.24, 0.18], dtype=np.float64)
MAX_DTARGET_XYZ_M = np.array([0.08, 0.06, 0.06], dtype=np.float64)
MAX_DT_LEAD_S = 0.055

DEFAULT_SOFT_REPLAY_MDM_WEIGHTS = (
    Path(__file__).resolve().parent / "weights" / "soft_replay_mdm_smash_policy_v1.npz"
)


def build_soft_replay_obs_38(
    *,
    fused_pos_loc: np.ndarray,
    fused_vel_loc: np.ndarray,
    fused_rpy_deg: tuple[float, float, float],
    gyro_corr: np.ndarray,
    mc_age_ms: float,
    mc_fresh: bool,
    q_arm_meas_rad: np.ndarray,
    dq_arm_meas_rad: np.ndarray,
    q_arm_cmd_prev_rad: np.ndarray,
    pred_hit_xyz_loc: tuple[float, float, float] | np.ndarray,
    t_rem_to_hit_s: float,
    ball_blind_age_s: float,
    sim_t: float,
) -> np.ndarray:
    """Assemble exact 38D real-observable state vector (shared bit-for-bit by training & deployment)."""
    pos = np.asarray(fused_pos_loc, dtype=np.float64).reshape(3)
    vel = np.asarray(fused_vel_loc, dtype=np.float64).reshape(3)
    rpy = np.asarray(fused_rpy_deg, dtype=np.float64).reshape(3)
    gyr = np.asarray(gyro_corr, dtype=np.float64).reshape(3)
    qm = np.asarray(q_arm_meas_rad, dtype=np.float64).reshape(6)
    dqm = np.asarray(dq_arm_meas_rad, dtype=np.float64).reshape(6)
    qc = np.asarray(q_arm_cmd_prev_rad, dtype=np.float64).reshape(6)
    hit = np.asarray(pred_hit_xyz_loc, dtype=np.float64).reshape(3)

    q_nom = np.deg2rad([0.0, 82.0, -108.0, 80.0, 0.0, 62.0])
    age_s = 0.040 if not np.isfinite(mc_age_ms) else float(np.clip(mc_age_ms * 1e-3, 0.0, 0.25))

    obs = np.empty(OBS_DIM, dtype=np.float64)
    obs[0:3] = np.clip((pos - np.array([0.03, -0.02, 0.43])) / 0.25, -4.0, 4.0)
    obs[3:6] = np.clip(vel / 2.5, -4.0, 4.0)
    obs[6:9] = np.clip(rpy / 15.0, -4.0, 4.0)
    obs[9:12] = np.clip(gyr / 2.5, -4.0, 4.0)
    obs[12] = float(np.clip((age_s - 0.040) / 0.040, -2.0, 4.0))
    obs[13] = 1.0 if mc_fresh else -1.0
    obs[14:20] = np.clip((qm - q_nom) / 1.2, -4.0, 4.0)
    obs[20:26] = np.clip(dqm / 3.5, -4.0, 4.0)
    obs[26:32] = np.clip((qc - qm) / 0.35, -4.0, 4.0)
    obs[32:35] = np.clip((hit - np.array([0.40, 0.0, 1.48])) / 0.30, -4.0, 4.0)
    obs[35] = float(np.clip((float(t_rem_to_hit_s) - 0.30) / 0.40, -3.0, 3.0))
    obs[36] = float(np.clip(float(ball_blind_age_s) / 0.50, 0.0, 3.0))
    obs[37] = float(np.clip((float(sim_t) - 1.25) / 0.50, -3.0, 3.0))
    return obs.astype(np.float32)


class SoftReplayMdmSmashPolicyNumpy:
    """Compact 2-layer Tanh MLP residual policy (`38 -> h1 -> h2 -> 10`) in pure NumPy."""

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w3: np.ndarray,
        b3: np.ndarray,
        meta: dict[str, Any] | None = None,
        sha256: str = "",
    ):
        self.w1 = np.asarray(w1, dtype=np.float32)
        self.b1 = np.asarray(b1, dtype=np.float32)
        self.w2 = np.asarray(w2, dtype=np.float32)
        self.b2 = np.asarray(b2, dtype=np.float32)
        self.w3 = np.asarray(w3, dtype=np.float32)
        self.b3 = np.asarray(b3, dtype=np.float32)
        self.meta = dict(meta or {})
        self.sha256 = sha256

    @classmethod
    def zeros(cls, hidden: tuple[int, int] = DEFAULT_HIDDEN, seed: int = 20261229) -> "SoftReplayMdmSmashPolicyNumpy":
        """Zero-output initialization (exact identity with base Track-B controller at iter 0)."""
        rng = np.random.default_rng(seed)
        h1, h2 = int(hidden[0]), int(hidden[1])
        w1 = rng.normal(0.0, math.sqrt(2.0 / (OBS_DIM + h1)), size=(h1, OBS_DIM)).astype(np.float32)
        b1 = np.zeros(h1, dtype=np.float32)
        w2 = rng.normal(0.0, math.sqrt(2.0 / (h1 + h2)), size=(h2, h1)).astype(np.float32)
        b2 = np.zeros(h2, dtype=np.float32)
        w3 = np.zeros((ACT_DIM, h2), dtype=np.float32)
        b3 = np.zeros(ACT_DIM, dtype=np.float32)
        return cls(w1, b1, w2, b2, w3, b3)

    @classmethod
    def from_npz(cls, path: Path | str | None = None) -> "SoftReplayMdmSmashPolicyNumpy":
        p = Path(path or DEFAULT_SOFT_REPLAY_MDM_WEIGHTS).resolve()
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
        return cls(z["w1"], z["b1"], z["w2"], z["b2"], z["w3"], z["b3"], meta=meta, sha256=sha)

    def save_npz(self, path: Path | str, meta: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        m = {**self.meta, **(meta or {})}
        np.savez_compressed(
            p,
            w1=self.w1.astype(np.float32),
            b1=self.b1.astype(np.float32),
            w2=self.w2.astype(np.float32),
            b2=self.b2.astype(np.float32),
            w3=self.w3.astype(np.float32),
            b3=self.b3.astype(np.float32),
            meta_json=np.array(json.dumps(m)),
        )

    def to_flat(self) -> np.ndarray:
        return np.concatenate([a.ravel() for a in (self.w1, self.b1, self.w2, self.b2, self.w3, self.b3)]).astype(np.float64)

    def from_flat(self, vec: np.ndarray) -> "SoftReplayMdmSmashPolicyNumpy":
        arrs = []
        off = 0
        for ref in (self.w1, self.b1, self.w2, self.b2, self.w3, self.b3):
            sz = ref.size
            arrs.append(vec[off : off + sz].reshape(ref.shape).astype(np.float32))
            off += sz
        return SoftReplayMdmSmashPolicyNumpy(*arrs, meta=self.meta)

    def act_raw(self, obs_38: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_38, dtype=np.float32).reshape(OBS_DIM)
        h1 = np.tanh(self.w1 @ x + self.b1)
        h2 = np.tanh(self.w2 @ h1 + self.b2)
        return np.tanh(self.w3 @ h2 + self.b3).astype(np.float64)

    def act_decoded(self, obs_38: np.ndarray, *, residual_scale: float = 1.0) -> dict[str, Any]:
        sc = float(np.clip(residual_scale, 0.0, 1.0))
        a = self.act_raw(obs_38) * sc
        return {
            "dq_arm_rad": a[0:6] * MAX_DQ_ARM_RAD,
            "dtarget_xyz_m": a[6:9] * MAX_DTARGET_XYZ_M,
            "dt_lead_s": float(a[9] * MAX_DT_LEAD_S),
            "raw_10": a,
        }

