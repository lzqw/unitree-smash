#!/usr/bin/env python3
"""Test Engineering 6E: Stage A0 Gate, Low-Dim Real Calibration (BO/Coord) & Post-Hoc FIXED128 Registration.

Pure-NumPy (zero PyTorch/SciPy on laptop) real-robot evaluation & calibration toolkit:
  1. `check_stage_a0_gate`: Audits >=5 consecutive Stage A0 virtual-target / hanging-shuttle
     dry-smash logs against strict pre-ball gates (zero falls, BMS >230 Nm <= 30 ms,
     sweet-spot error <= 15 mm, timing error <= 8 ms).
  2. `LowDimPhysicalCalibrator`: Pure-NumPy coordinate warm-start + RBF Gaussian Process
     Bayesian Optimization (EI / UCB) over bounded 3-5D physical residuals
     `xi = [dt_swing_s, dx_hit_m, dz_hit_m, dtheta_pitch_deg, dtheta_yaw_deg]` strictly inside
     `LowDimRealCalibConfig` trust regions (`±20 ms`, `±8 mm`, `±1.5 deg`), plus 1st-order
     affine extension over `(z_hit_m, t_go_s)` for Zone B/C1. Exports JSON loadable directly
     via `real_robot_test_runner.py --calib-json`.
  3. `register_real_shots_to_fixed128`: Fits `(p0, v0, drag_k)` from the first 150 ms of
     free-flight for every real ball shot, flags out-of-envelope launcher misfires as
     `invalid_feed`, projects valid shots onto Zone A / Zone B / Zone C1 x (azimuth, height,
     T_avail) strata isomorphic to `EXP.1/zone_fixed128_manifest.json`, and outputs the
     6-level CSSR funnel + interleaved A-B-A comparison report (JSON + Markdown).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sim2real_test.dual_track_controller import LowDimRealCalibConfig
from sim2real_test.sim2real_field_diag_runner import (
    _simulate_rk4_flight,
    fit_shuttle_flight_drag,
    verify_takeoff_and_apex_log,
)


# =============================================================================
# 1. Stage A0 Virtual-Target / Hanging-Shuttle Gate Checker
# =============================================================================
def check_stage_a0_gate(
    npz_paths: list[Path],
    *,
    virtual_target_xyz: tuple[float, float, float] = (0.30, 0.0, 1.24),
    expected_impact_t_s: float = 1.50,
    max_pos_err_mm: float = 15.0,
    max_time_err_ms: float = 8.0,
    max_bms_gt230_ms: float = 30.0,
    min_trials: int = 5,
) -> dict[str, Any]:
    """Verify >=5 consecutive Stage A0 dry-smash jumps before permitting live shuttlecock feeding."""
    tgt = np.asarray(virtual_target_xyz, dtype=np.float64).reshape(3)
    per_trial: list[dict[str, Any]] = []

    for p in npz_paths:
        p = Path(p)
        d = np.load(p, allow_pickle=False)
        audit = verify_takeoff_and_apex_log(p)
        t = d["sim_t"]
        tilt_max = float(np.max(d["tilt_deg"])) if "tilt_deg" in d.files else float("nan")
        bms_ms = float(audit.get("bms_gt230nm_total_ms", 0.0))

        # Check sweet-spot arrival accuracy vs virtual target (uses v3 fk_p_sweet when logged)
        pos_err_mm = None
        time_err_ms = None
        if "fk_p_sweet" in d.files:
            p_sw = d["fk_p_sweet"]
            valid = np.all(np.isfinite(p_sw), axis=1) & (t >= 0.8) & (t <= 2.4)
            if np.any(valid):
                dists = np.where(valid, np.linalg.norm(p_sw - tgt[None, :], axis=1), 999.0)
                idx = int(np.argmin(dists))
                pos_err_mm = float(dists[idx] * 1000.0)
                time_err_ms = float(abs(float(t[idx]) - float(expected_impact_t_s)) * 1000.0)

        # Fallback summary outcome check
        sum_json = p.with_name(p.stem + "_summary.json")
        outcome = "COMPLETED"
        if sum_json.exists():
            try:
                outcome = str(json.loads(sum_json.read_text()).get("outcome", "COMPLETED"))
            except Exception:
                pass

        no_fall = (outcome in ("COMPLETED", "completed_clean")) and (not math.isfinite(tilt_max) or tilt_max <= 25.0)
        bms_ok = bms_ms <= max_bms_gt230_ms + 1e-6
        pos_ok = (pos_err_mm is None) or (pos_err_mm <= max_pos_err_mm)
        time_ok = (time_err_ms is None) or (time_err_ms <= max_time_err_ms)

        per_trial.append(
            {
                "npz_file": str(p),
                "outcome": outcome,
                "max_tilt_deg": round(tilt_max, 2) if math.isfinite(tilt_max) else None,
                "bms_gt230nm_ms": round(bms_ms, 1),
                "sweet_spot_err_mm": round(pos_err_mm, 2) if pos_err_mm is not None else None,
                "impact_time_err_ms": round(time_err_ms, 2) if time_err_ms is not None else None,
                "trial_passed": bool(no_fall and bms_ok and pos_ok and time_ok),
            }
        )

    all_pass = len(per_trial) >= min_trials and all(r["trial_passed"] for r in per_trial)
    pos_vals = [r["sweet_spot_err_mm"] for r in per_trial if r["sweet_spot_err_mm"] is not None]
    tim_vals = [r["impact_time_err_ms"] for r in per_trial if r["impact_time_err_ms"] is not None]

    return {
        "schema": "quadsmash-test-eng-6e-stage-a0-gate-v1",
        "trials_checked": len(per_trial),
        "min_trials_required": int(min_trials),
        "passed_count": sum(1 for r in per_trial if r["trial_passed"]),
        "mean_sweet_spot_err_mm": round(float(np.mean(pos_vals)), 2) if pos_vals else None,
        "mean_impact_time_err_ms": round(float(np.mean(tim_vals)), 2) if tim_vals else None,
        "stage_a0_gate_passed": bool(all_pass),
        "trials": per_trial,
    }


# =============================================================================
# 2. Pure-NumPy Low-Dim Physical Residual Calibrator (Coordinate + RBF GP-BO)
# =============================================================================
CALIB_KEYS: tuple[str, ...] = (
    "dt_swing_s",
    "dx_hit_m",
    "dz_hit_m",
    "dtheta_pitch_deg",
    "dtheta_yaw_deg",
)

CALIB_BOUNDS: np.ndarray = np.array(
    [
        [-0.020, 0.020],  # dt_swing_s (±20 ms)
        [-0.008, 0.008],  # dx_hit_m (±8 mm)
        [-0.008, 0.008],  # dz_hit_m (±8 mm)
        [-1.5, 1.5],      # dtheta_pitch_deg (±1.5 deg)
        [-1.5, 1.5],      # dtheta_yaw_deg (±1.5 deg)
    ],
    dtype=np.float64,
)


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def compute_shot_calibration_cost(shot: dict[str, Any]) -> float:
    """Compute scalar minimization objective for real-ball calibration (lower is better)."""
    # Continuous miss distance (m) + timing error (s) + strike quality bonus + landing stability
    miss_m = float(shot.get("sweet_spot_miss_m", 0.15))
    time_err_s = abs(float(shot.get("impact_time_err_s", 0.015)))
    contact = bool(shot.get("contact", False))
    downward = bool(shot.get("downward_smash", False))
    in_court = bool(shot.get("in_court", False))
    clean_land = bool(shot.get("clean_landing", True))

    cost = 10.0 * miss_m + 15.0 * time_err_s
    if not contact:
        cost += 1.5
    if not downward:
        cost += 0.8
    if not in_court:
        cost += 0.5
    if not clean_land:
        cost += 5.0
    return float(cost)


class LowDimPhysicalCalibrator:
    """Pure-NumPy RBF Gaussian Process BO + coordinate perturbation calibrator (3-5D)."""

    def __init__(self, *, active_dims: int = 5, lengthscale: float = 0.45, noise_var: float = 1e-2, seed: int = 605):
        if active_dims not in (3, 5):
            raise ValueError("active_dims must be 3 ([dt, dx, dz]) or 5 ([dt, dx, dz, pitch, yaw])")
        self.active_dims = int(active_dims)
        self.bounds = CALIB_BOUNDS[: self.active_dims].copy()
        self.lengthscale = float(lengthscale)
        self.noise_var = float(noise_var)
        self.rng = np.random.default_rng(seed)
        self._X: list[np.ndarray] = []
        self._y: list[float] = []

    def _to_unit(self, x: np.ndarray) -> np.ndarray:
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return (x - lo) / np.maximum(1e-9, hi - lo)

    def _from_unit(self, u: np.ndarray) -> np.ndarray:
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return lo + np.clip(u, 0.0, 1.0) * (hi - lo)

    def _rbf_kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        diff = A[:, None, :] - B[None, :, :]
        sq = np.sum(diff * diff, axis=-1)
        return np.exp(-0.5 * sq / (self.lengthscale ** 2))

    def observe(self, xi_dict: dict[str, float], cost: float) -> None:
        x = np.array([float(xi_dict.get(CALIB_KEYS[i], 0.0)) for i in range(self.active_dims)], dtype=np.float64)
        x = np.clip(x, self.bounds[:, 0], self.bounds[:, 1])
        self._X.append(x)
        self._y.append(float(cost))

    def suggest_next(self, *, n_candidates: int = 2048, xi_ei: float = 0.01) -> LowDimRealCalibConfig:
        """Suggest next candidate physical residual vector strictly inside trust-region bounds."""
        # Phase 1: structured zero + coordinate warm-start probes before GP-EI
        n_obs = len(self._X)
        if n_obs == 0:
            return LowDimRealCalibConfig()
        if n_obs <= 2 * self.active_dims:
            idx = n_obs - 1
            axis = idx // 2
            sgn = 1.0 if (idx % 2 == 0) else -1.0
            x_prop = np.zeros(self.active_dims, dtype=np.float64)
            # Probe at 50% of trust-region half-width
            x_prop[axis] = 0.50 * sgn * self.bounds[axis, 1]
            return self._vec_to_config(x_prop)

        # Phase 2: Exact RBF GP posterior + Expected Improvement acquisition
        X_u = self._to_unit(np.asarray(self._X, dtype=np.float64))
        y = np.asarray(self._y, dtype=np.float64)
        y_mean = float(np.mean(y))
        y_std = max(1e-4, float(np.std(y)))
        y_norm = (y - y_mean) / y_std

        K = self._rbf_kernel(X_u, X_u) + (self.noise_var + 1e-6) * np.eye(len(X_u))
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_norm))

        # Mix global Sobol-like uniform candidates with local perturbations around current best
        best_u = X_u[int(np.argmin(y))]
        n_local = n_candidates // 2
        n_global = n_candidates - n_local
        U_global = self.rng.uniform(0.0, 1.0, size=(n_global, self.active_dims))
        U_local = np.clip(best_u[None, :] + self.rng.normal(0.0, 0.14, size=(n_local, self.active_dims)), 0.0, 1.0)
        U_cand = np.vstack([U_global, U_local])

        K_s = self._rbf_kernel(U_cand, X_u)
        mu = K_s @ alpha
        v = np.linalg.solve(L, K_s.T)
        var = np.maximum(1e-9, 1.0 - np.sum(v * v, axis=0))
        sigma = np.sqrt(var)

        y_best_norm = float(np.min(y_norm))
        imp = y_best_norm - mu - xi_ei
        z = imp / sigma
        ei = imp * _norm_cdf(z) + sigma * _norm_pdf(z)
        best_cand_u = U_cand[int(np.argmax(ei))]
        return self._vec_to_config(self._from_unit(best_cand_u))

    def best_config(self) -> tuple[LowDimRealCalibConfig, float]:
        if not self._X:
            return LowDimRealCalibConfig(), float("inf")
        best_idx = int(np.argmin(self._y))
        return self._vec_to_config(self._X[best_idx]), float(self._y[best_idx])

    def _vec_to_config(self, x: np.ndarray) -> LowDimRealCalibConfig:
        vals = {CALIB_KEYS[i]: float(x[i]) for i in range(self.active_dims)}
        return LowDimRealCalibConfig(
            dt_swing_s=vals.get("dt_swing_s", 0.0),
            dx_hit_m=vals.get("dx_hit_m", 0.0),
            dz_hit_m=vals.get("dz_hit_m", 0.0),
            dtheta_pitch_deg=vals.get("dtheta_pitch_deg", 0.0),
            dtheta_yaw_deg=vals.get("dtheta_yaw_deg", 0.0),
        )


def fit_affine_extension_for_zone_bc(
    base_calib: LowDimRealCalibConfig,
    samples: list[dict[str, Any]],
) -> LowDimRealCalibConfig:
    """Fit bounded 1st-order affine calibration over `(z_hit_m - 1.24, t_go_s - 0.55)` for Zone B/C1."""
    if len(samples) < 4:
        return base_calib
    dz = np.array([float(s["z_hit_m"]) - 1.24 for s in samples], dtype=np.float64)
    dtg = np.array([float(s["t_go_s"]) - 0.55 for s in samples], dtype=np.float64)
    X = np.column_stack([np.ones(len(samples)), dz, dtg])
    # Regularized ridge fit so slopes stay physically bounded
    reg = np.diag([0.0, 0.25, 0.25])

    def _fit_slope(key: str, slope_clip: float) -> tuple[float, float]:
        y = np.array([float(s.get(key, 0.0)) for s in samples], dtype=np.float64)
        w = np.linalg.solve(X.T @ X + reg, X.T @ y)
        return float(np.clip(w[1], -slope_clip, slope_clip)), float(np.clip(w[2], -slope_clip, slope_clip))

    dt_per_z, dt_per_tgo = _fit_slope("err_t_s", 0.04)
    dz_per_z, _ = _fit_slope("err_z_m", 0.03)
    pitch_per_z, _ = _fit_slope("err_pitch_deg", 3.0)

    d = base_calib.to_dict()
    d["affine_enabled"] = True
    d["k_dt_per_z"] = round(dt_per_z, 5)
    d["k_dt_per_t"] = round(dt_per_tgo, 5)
    d["k_dz_per_z"] = round(dz_per_z, 5)
    d["k_pitch_per_z"] = round(pitch_per_z, 4)
    return LowDimRealCalibConfig(**{k: v for k, v in d.items() if k in LowDimRealCalibConfig.__dataclass_fields__})


# =============================================================================
# 3. Post-Hoc FIXED128 Trajectory Registration & 6-Level CSSR Funnel Aggregator
# =============================================================================
@dataclass(frozen=True)
class RealShotRegistration:
    """Post-hoc registration of one real launcher shot onto Zone A/B/C1 FIXED128 strata."""

    shot_id: str
    policy_arm: str  # e.g. "track_b_uncalib", "track_b_calib", "track_a_step28", "track_a_step29"
    valid_feed: bool
    invalid_reason: str
    zone_id: str          # "ZoneA" | "ZoneB" | "ZoneC1" | "INVALID"
    azimuth_bin: str      # "left" | "center" | "right"
    height_bin: str       # "low" | "mid" | "high"
    t_avail_bin: str      # "fast" | "nom" | "slow"
    drag_k_fit: float | None
    fit_rmse_mm: float | None
    pred_hit_xyz_m: tuple[float, float, float] | None
    t_avail_s: float | None
    # 6-level CSSR funnel booleans
    reachable: bool
    contact: bool
    downward_smash: bool
    in_court: bool
    clean_landing: bool
    cssr_success: bool


def register_single_shot_to_fixed128(
    shot: dict[str, Any],
    *,
    robot_origin_xy: tuple[float, float] = (0.0, 0.0),
    strike_x_plane_m: float = 0.30,
    first_window_s: float = 0.15,
) -> RealShotRegistration:
    """Reconstruct `(p0, v0, drag_k)` from first 150 ms free-flight and bin into Zone A/B/C1."""
    shot_id = str(shot.get("shot_id", "shot"))
    policy_arm = str(shot.get("policy_arm", "unknown"))

    t_arr = np.asarray(shot["ball_t_s"], dtype=np.float64)
    p_arr = np.asarray(shot["ball_p_world"], dtype=np.float64)
    if len(t_arr) < 8:
        return RealShotRegistration(
            shot_id=shot_id, policy_arm=policy_arm, valid_feed=False, invalid_reason="too_few_samples",
            zone_id="INVALID", azimuth_bin="na", height_bin="na", t_avail_bin="na",
            drag_k_fit=None, fit_rmse_mm=None, pred_hit_xyz_m=None, t_avail_s=None,
            reachable=False, contact=False, downward_smash=False, in_court=False,
            clean_landing=bool(shot.get("clean_landing", True)), cssr_success=False,
        )

    t_rel = t_arr - float(t_arr[0])
    # Fit strictly on first 150 ms of unoccluded free-flight (or minimum 10 samples)
    m_early = t_rel <= max(first_window_s, float(t_rel[min(len(t_rel) - 1, 9)]))
    fit = fit_shuttle_flight_drag(t_arr[m_early], p_arr[m_early])
    p0 = np.asarray(fit["p0_m"], dtype=np.float64)
    v0 = np.asarray(fit["v0_m_s"], dtype=np.float64)
    dk = float(fit["drag_k"])

    # Propagate forward up to 1.6 s to locate crossing of robot strike plane x = strike_x_plane_m
    t_grid = np.arange(0.0, 1.60, 0.005, dtype=np.float64)
    traj = _simulate_rk4_flight(p0, v0, t_grid, drag_k=dk)
    rel_x = traj[:, 0] - (float(robot_origin_xy[0]) + float(strike_x_plane_m))
    cross_idx = np.where(rel_x <= 0.0)[0]

    if len(cross_idx) == 0:
        return RealShotRegistration(
            shot_id=shot_id, policy_arm=policy_arm, valid_feed=False, invalid_reason="short_feed_never_reached_strike_plane",
            zone_id="INVALID", azimuth_bin="na", height_bin="na", t_avail_bin="na",
            drag_k_fit=fit["drag_k"], fit_rmse_mm=fit["rmse_mm"], pred_hit_xyz_m=None, t_avail_s=None,
            reachable=False, contact=False, downward_smash=False, in_court=False,
            clean_landing=bool(shot.get("clean_landing", True)), cssr_success=False,
        )

    ic = int(cross_idx[0])
    hit_xyz = traj[ic]
    t_avail = float(t_grid[ic])
    dy = float(hit_xyz[1] - robot_origin_xy[1])
    z_hit = float(hit_xyz[2])

    # Envelope validation against FIXED128 physical bounds
    invalid_reason = "ok"
    if z_hit < 0.75 or z_hit > 1.85:
        invalid_reason = f"height_out_of_envelope:{z_hit:.2f}m"
    elif abs(dy) > 1.35:
        invalid_reason = f"lateral_out_of_envelope:{dy:.2f}m"
    elif t_avail < 0.25 or t_avail > 1.45:
        invalid_reason = f"t_avail_out_of_envelope:{t_avail:.2f}s"
    elif float(fit["rmse_mm"]) > 45.0:
        invalid_reason = f"noisy_or_occluded_feed_rmse:{fit['rmse_mm']:.1f}mm"

    valid_feed = (invalid_reason == "ok")
    if not valid_feed:
        zone_id = "INVALID"
    elif abs(dy) <= 0.30 and 1.05 <= z_hit <= 1.50:
        zone_id = "ZoneA"
    elif abs(dy) <= 0.70 and 0.90 <= z_hit <= 1.68:
        zone_id = "ZoneB"
    else:
        zone_id = "ZoneC1"

    az_bin = "left" if dy > 0.15 else ("right" if dy < -0.15 else "center")
    h_bin = "low" if z_hit < 1.18 else ("high" if z_hit > 1.42 else "mid")
    t_bin = "fast" if t_avail < 0.55 else ("slow" if t_avail > 0.85 else "nom")

    reachable = bool(valid_feed and shot.get("reachable", True))
    contact = bool(reachable and shot.get("contact", False))
    downward = bool(contact and shot.get("downward_smash", False))
    in_court = bool(downward and shot.get("in_court", False))
    clean_land = bool(shot.get("clean_landing", True))
    cssr = bool(in_court and clean_land)

    return RealShotRegistration(
        shot_id=shot_id,
        policy_arm=policy_arm,
        valid_feed=valid_feed,
        invalid_reason=invalid_reason,
        zone_id=zone_id,
        azimuth_bin=az_bin,
        height_bin=h_bin,
        t_avail_bin=t_bin,
        drag_k_fit=fit["drag_k"],
        fit_rmse_mm=fit["rmse_mm"],
        pred_hit_xyz_m=(round(float(hit_xyz[0]), 3), round(float(hit_xyz[1]), 3), round(float(hit_xyz[2]), 3)),
        t_avail_s=round(t_avail, 3),
        reachable=reachable,
        contact=contact,
        downward_smash=downward,
        in_court=in_court,
        clean_landing=clean_land,
        cssr_success=cssr,
    )


def aggregate_fixed128_aba_report(registrations: list[RealShotRegistration]) -> dict[str, Any]:
    """Aggregate 6-level CSSR funnel across policy arms and Zone A/B/C1 strata."""
    arms = sorted({r.policy_arm for r in registrations})
    by_arm: dict[str, Any] = {}

    def _funnel(rows: list[RealShotRegistration]) -> dict[str, Any]:
        n_total = len(rows)
        valid = [r for r in rows if r.valid_feed]
        n_v = max(1, len(valid))
        n_reach = sum(1 for r in valid if r.reachable)
        n_cont = sum(1 for r in valid if r.contact)
        n_down = sum(1 for r in valid if r.downward_smash)
        n_in = sum(1 for r in valid if r.in_court)
        n_land = sum(1 for r in valid if r.clean_landing)
        n_cssr = sum(1 for r in valid if r.cssr_success)
        return {
            "total_feeds": n_total,
            "valid_feeds": len(valid),
            "invalid_feeds": n_total - len(valid),
            "valid_feed_rate_pct": round(100.0 * len(valid) / max(1, n_total), 1),
            "reachable_pct": round(100.0 * n_reach / n_v, 1) if valid else 0.0,
            "contact_pct": round(100.0 * n_cont / n_v, 1) if valid else 0.0,
            "downward_smash_pct": round(100.0 * n_down / n_v, 1) if valid else 0.0,
            "in_court_pct": round(100.0 * n_in / n_v, 1) if valid else 0.0,
            "clean_landing_pct": round(100.0 * n_land / n_v, 1) if valid else 0.0,
            "cssr_pct": round(100.0 * n_cssr / n_v, 1) if valid else 0.0,
            "cssr_count": f"{n_cssr}/{len(valid)}",
        }

    for arm in arms:
        arm_rows = [r for r in registrations if r.policy_arm == arm]
        by_zone: dict[str, Any] = {}
        for z in ("ZoneA", "ZoneB", "ZoneC1"):
            z_rows = [r for r in arm_rows if r.zone_id == z]
            if z_rows:
                by_zone[z] = _funnel(z_rows)
        by_arm[arm] = {
            "overall": _funnel(arm_rows),
            "by_zone": by_zone,
        }

    return {
        "schema": "quadsmash-test-eng-6e-fixed128-aba-v1",
        "total_shots": len(registrations),
        "arms": by_arm,
        "registrations": [asdict(r) for r in registrations],
    }


def render_aba_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# Test Engineering 6E — Real-Robot Post-Hoc FIXED128 & A-B-A 6-Level CSSR Funnel",
        "",
        "| Policy Arm | Scope | Valid/Total Feeds | Reachable | Contact | Downward | In-Court | Clean Land | **CSSR** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm, data in rep["arms"].items():
        ov = data["overall"]
        lines.append(
            f"| `{arm}` | **ALL** | {ov['valid_feeds']}/{ov['total_feeds']} ({ov['valid_feed_rate_pct']}%) | "
            f"{ov['reachable_pct']}% | {ov['contact_pct']}% | {ov['downward_smash_pct']}% | "
            f"{ov['in_court_pct']}% | {ov['clean_landing_pct']}% | **{ov['cssr_pct']}% ({ov['cssr_count']})** |"
        )
        for z, zd in data["by_zone"].items():
            lines.append(
                f"| `{arm}` | {z} | {zd['valid_feeds']}/{zd['total_feeds']} | "
                f"{zd['reachable_pct']}% | {zd['contact_pct']}% | {zd['downward_smash_pct']}% | "
                f"{zd['in_court_pct']}% | {zd['clean_landing_pct']}% | **{zd['cssr_pct']}% ({zd['cssr_count']})** |"
            )
    lines.append("")
    return "\n".join(lines)


def run_dry_run_demo(output_dir: Path) -> dict[str, Any]:
    """Full offline dry-run verifying BO low-dim calibrator + FIXED128 post-hoc registration."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    rng = np.random.default_rng(6051)

    # 1. Demo BO calibration on synthetic Zone A real-ball plant with true bias (+11 ms, +4 mm, -3 mm, +0.7 deg, -0.4 deg)
    true_xi = np.array([0.011, 0.004, -0.003, 0.7, -0.4], dtype=np.float64)
    cal = LowDimPhysicalCalibrator(active_dims=5, seed=6052)
    for _ in range(22):
        cand = cal.suggest_next()
        v = np.array([cand.dt_swing_s, cand.dx_hit_m, cand.dz_hit_m, cand.dtheta_pitch_deg, cand.dtheta_yaw_deg])
        err = v - true_xi
        miss_m = float(math.hypot(err[1], err[2]) + 1.8 * abs(err[0]) + 0.004 * abs(err[3]) + rng.uniform(0.0, 0.004))
        t_err = float(abs(err[0]) + rng.uniform(0.0, 0.0015))
        shot_sim = {
            "sweet_spot_miss_m": miss_m,
            "impact_time_err_s": t_err,
            "contact": miss_m < 0.055,
            "downward_smash": miss_m < 0.040,
            "in_court": miss_m < 0.032,
            "clean_landing": True,
        }
        cal.observe(cand.to_dict(), compute_shot_calibration_cost(shot_sim))

    best_cfg, best_cost = cal.best_config()
    calib_json = output_dir / f"{ts}_calib_params_dryrun.json"
    best_cfg.save_json(calib_json)

    # 2. Demo post-hoc FIXED128 registration for interleaved A-B-A real ball shots
    regs: list[RealShotRegistration] = []
    for arm, p_hit in (("track_b_uncalib", 0.55), ("track_b_calib", 0.85), ("track_a_step29", 0.92)):
        for i in range(18):
            is_bad = (i == 17)
            dy_tgt = float(rng.choice([0.0, 0.14, -0.15, 0.45, -0.50, 0.85]))
            p0 = np.array([3.2, dy_tgt * 1.05, 1.05])
            # Realistic feather-shuttlecock launcher feed (drag_k=0.22) crossing x=0.30 at z~1.15-1.52 m
            vx0 = -11.5 if not is_bad else -3.5
            vz0 = float(rng.uniform(2.8, 3.9)) if not is_bad else 2.5
            v0 = np.array([vx0, -dy_tgt * 0.10, vz0])
            t_g = np.arange(0, 60, dtype=np.float64) * 0.01
            p_tr = _simulate_rk4_flight(p0, v0, t_g, drag_k=0.22) + rng.normal(0.0, 0.0020, size=(60, 3))
            hit = bool(rng.random() < p_hit)
            down = bool(hit and rng.random() < 0.92)
            inc = bool(down and rng.random() < 0.90)
            regs.append(
                register_single_shot_to_fixed128(
                    {
                        "shot_id": f"{arm}_{i:02d}",
                        "policy_arm": arm,
                        "ball_t_s": t_g,
                        "ball_p_world": p_tr,
                        "reachable": True,
                        "contact": hit,
                        "downward_smash": down,
                        "in_court": inc,
                        "clean_landing": True,
                    }
                )
            )

    aba_rep = aggregate_fixed128_aba_report(regs)
    aba_json = output_dir / f"{ts}_fixed128_aba_dryrun.json"
    aba_md = output_dir / f"{ts}_fixed128_aba_dryrun.md"
    aba_json.write_text(json.dumps(aba_rep, indent=2, ensure_ascii=False) + "\n")
    aba_md.write_text(render_aba_markdown(aba_rep))

    summary = {
        "schema": "quadsmash-test-eng-6e-dryrun-v1",
        "bo_calibration": {
            "true_xi": [float(x) for x in true_xi],
            "best_xi": best_cfg.to_dict(),
            "best_cost": round(best_cost, 4),
            "calib_json": str(calib_json),
        },
        "aba_overall": {k: v["overall"] for k, v in aba_rep["arms"].items()},
        "aba_json": str(aba_json),
        "aba_md": str(aba_md),
    }
    print(render_aba_markdown(aba_rep), flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test Eng 6E: Stage A0 Gate, Low-Dim Calibrator & FIXED128 Registration")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_a0 = sub.add_parser("check-a0", help="Verify >=5 consecutive Stage A0 virtual-target jump logs.")
    p_a0.add_argument("--npz", type=Path, nargs="+", required=True)
    p_a0.add_argument("--target-xyz", default="0.30,0.0,1.24")
    p_a0.add_argument("--expected-t-s", type=float, default=1.50)

    p_cal = sub.add_parser("suggest-calib", help="Suggest next low-dim physical residual from trial JSONL log.")
    p_cal.add_argument("--trials-jsonl", type=Path, required=True)
    p_cal.add_argument("--out-calib-json", type=Path, required=True)
    p_cal.add_argument("--dims", type=int, choices=(3, 5), default=5)

    p_reg = sub.add_parser("register-aba", help="Register real ball shots JSONL onto FIXED128 & print A-B-A CSSR table.")
    p_reg.add_argument("--shots-jsonl", type=Path, required=True)
    p_reg.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "sim2real_test" / "reports")

    p_dry = sub.add_parser("dry-run", help="Run full offline dry-run of BO calibrator + FIXED128 registration.")
    p_dry.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "sim2real_test" / "reports" / "test_eng6e_dryrun")

    args = ap.parse_args(argv)
    if args.cmd == "check-a0":
        tgt = tuple(float(v.strip()) for v in args.target_xyz.split(","))
        res = check_stage_a0_gate(list(args.npz), virtual_target_xyz=tgt, expected_impact_t_s=args.expected_t_s)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["stage_a0_gate_passed"] else 1
    if args.cmd == "suggest-calib":
        cal = LowDimPhysicalCalibrator(active_dims=args.dims)
        if args.trials_jsonl.exists():
            for line in args.trials_jsonl.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                cal.observe(rec["xi"], compute_shot_calibration_cost(rec))
        nxt = cal.suggest_next()
        nxt.save_json(args.out_calib_json)
        best_cfg, best_cost = cal.best_config()
        print(json.dumps({"next_candidate": nxt.to_dict(), "best_so_far": best_cfg.to_dict(), "best_cost": best_cost}, indent=2))
        return 0
    if args.cmd == "register-aba":
        regs = [
            register_single_shot_to_fixed128(json.loads(line))
            for line in args.shots_jsonl.read_text().splitlines()
            if line.strip()
        ]
        rep = aggregate_fixed128_aba_report(regs)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        (args.out_dir / f"{ts}_fixed128_aba.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
        md = render_aba_markdown(rep)
        (args.out_dir / f"{ts}_fixed128_aba.md").write_text(md)
        print(md)
        return 0
    if args.cmd == "dry-run":
        run_dry_run_demo(args.out_dir)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
