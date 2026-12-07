#!/usr/bin/env python3
"""Build and freeze the canonical Zone-FIXED128 experimental manifest for Exp. 1.

Strict Design Guarantees:
  1. Canonical Launch Bank: 100% unmodified official FIXED128 (128 serves = 64 Panel A + 64 Panel B,
     panel_sha256 = 0e2c5cf34a165ec7aa6b68d73bbc2f7d27b38a98aad4b3f4b73cfc066365df0d).
  2. Policy-Independent Ready Point:
       p_ready_xy* = (0.000, 0.000) m, psi_nom = 0.0 rad (strictly causal pre-launch center;
       1.50 m behind the x=1.50 m net plane and 2.59 m from singles sidelines).
       At d_xy^(0) = 0 m, reproduces native FIXED128 and 0.60 m RunInBridge identically.
       We also record per-serve ball-plane ready offset d_ball_ready for full transparency.
  3. Three Distance Zones x 128 Canonical Serves = 384 Trials/Method (zero dropped samples):
       - Zone A (Micro-Adjust):      d_xy^(0) in [0.00, 0.30) m  (sampled in [0.020, 0.295] m)
       - Zone B (Approach-Jump):     d_xy^(0) in [0.30, 0.80) m  (sampled in [0.305, 0.795] m)
       - Zone C1 (Extended Approach):d_xy^(0) in [0.80, 1.25] m  (sampled in [0.805, 1.250] m)
  4. Exact Orthogonal 4-Direction x Panel A/B Stratification:
       In every zone, all 128 serves appear exactly once:
         - Fwd  (32 = 16 PA + 16 PB): spawn at (-d, 0) -> robot approaches forward (+X)
         - Bwd  (32 = 16 PA + 16 PB): spawn at (+x0, y0) -> robot retreats backward (-X)
         - Left (32 = 16 PA + 16 PB): spawn at (0, -d) -> robot strafes left (+Y)
         - Right(32 = 16 PA + 16 PB): spawn at (0, +d) -> robot strafes right (-Y)
       Serves rotate directions across zones so each serve probes distinct directions.
       Distances within each (zone, direction) 32-trial cell are jittered-stratified (Latin hypercube)
       for uniform coverage across the full zone interval.
  5. Physical Own-Half Net-Clearance Safety Projection:
       Measured front-most link of Go2_Piper_measured_calibrated.usda at neutral stance is
       Head_lower at +0.293 m ahead of root_x (net plane is at x = 1.500 m).
       To guarantee strictly legal own-half spawn clearance (max_body_x <= 1.415 m < 1.500 m)
       without modifying any canonical FIXED128 shuttle trajectory, any Bwd spawn with d > 1.120 m
       (only ~9/32 trials in Zone C1 Bwd) is projected onto the exact Euclidean radius circle
       x0 = 1.120 m, y0 = +/- sqrt(d^2 - 1.120^2) (<= 26.4 deg from pure -X), preserving exact
       d_xy^(0) in [0.80, 1.25] m and zero dropped samples.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
E2_ROOT = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
OUT_DIR = Path("/home/autodrive/LZQW/EXP.1")
for p in (str(REC_ROOT), str(REC_ROOT / "scripts"), str(MOVE_ROOT), str(E2_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from quadsmash.rl.supermimic_independent_panel import fixed128_cases
from quadsmash.rl.supermimic_task_contract import resolve_task_contract

SEED = 20261207
NET_SAFE_MAX_X0_M = 1.120  # Head_lower +0.293m -> max_body_x = 1.413m (< 1.500m net plane, 8.7cm clearance)
ZONES = [
    ("zone_a_micro",    "Zone A (Micro-Adjust)",     0.00, 0.30, 0.020, 0.295),
    ("zone_b_approach", "Zone B (Approach-Jump)",    0.30, 0.80, 0.305, 0.795),
    ("zone_c1_extend",  "Zone C1 (Extended Approach)", 0.80, 1.25, 0.805, 1.250),
]
DIRS = ("fwd", "bwd", "left", "right")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exec_root = Path("/home/autodrive/LZQW/unitree_smash")
    ck = torch.load(
        E2_ROOT / "final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt",
        map_location="cpu", weights_only=False,
    )
    src_p = Path(ck["metadata"]["init_policy_checkpoint"]["path"])
    src = torch.load(src_p, map_location="cpu", weights_only=False)
    contract, _, _, _ = resolve_task_contract(src, src_p, execution_root=exec_root, root=exec_root)
    cases, ident = fixed128_cases(contract["protocol_sha256"], 882072)
    assert len(cases) == 128

    pa_indices = [i for i, c in enumerate(cases) if c["panel"] == "A"]
    pb_indices = [i for i, c in enumerate(cases) if c["panel"] == "B"]
    assert len(pa_indices) == 64 and len(pb_indices) == 64

    rng = np.random.default_rng(SEED)
    pa_perm = rng.permutation(pa_indices).tolist()
    pb_perm = rng.permutation(pb_indices).tolist()

    zones_out = {}
    all_trials = []
    projected_count = 0

    for z_idx, (z_key, z_label, d_lo_nom, d_hi_nom, d_lo, d_hi) in enumerate(ZONES):
        # Assign each serve to one of 4 orthogonal directions, balanced 16 PA + 16 PB per direction,
        # rotated across zones so the same serve tests different directions across A / B / C1.
        dir_assign: dict[int, str] = {}
        for k, ci in enumerate(pa_perm):
            dir_assign[ci] = DIRS[(k // 16 + z_idx) % 4]
        for k, ci in enumerate(pb_perm):
            dir_assign[ci] = DIRS[(k // 16 + z_idx) % 4]

        # Generate jittered-stratified (Latin hypercube) distances inside each (zone, direction) 32-cell
        # independently stratified across PA (16) and PB (16) so both panels cover the full zone range!
        d_assign: dict[int, float] = {}
        for d_name in DIRS:
            pa_cell = [ci for ci in pa_perm if dir_assign[ci] == d_name]
            pb_cell = [ci for ci in pb_perm if dir_assign[ci] == d_name]
            assert len(pa_cell) == 16 and len(pb_cell) == 16
            # 16 strata for PA, 16 strata for PB (shuffled)
            for cell in (pa_cell, pb_cell):
                edges = np.linspace(d_lo, d_hi, len(cell) + 1)
                vals = rng.uniform(edges[:-1], edges[1:])
                rng.shuffle(vals)
                for ci, dv in zip(cell, vals):
                    d_assign[ci] = float(dv)

        z_trials = []
        sign_flip = 1.0
        for ci in range(128):
            c = cases[ci]
            d_name = dir_assign[ci]
            d_val = d_assign[ci]
            net_proj = False
            if d_name == "fwd":
                x0, y0 = -d_val, 0.0
            elif d_name == "bwd":
                if d_val <= NET_SAFE_MAX_X0_M:
                    x0, y0 = d_val, 0.0
                else:
                    x0 = NET_SAFE_MAX_X0_M
                    y0 = sign_flip * math.sqrt(max(0.0, d_val * d_val - x0 * x0))
                    sign_flip *= -1.0
                    net_proj = True
                    projected_count += 1
            elif d_name == "left":
                x0, y0 = 0.0, -d_val
            elif d_name == "right":
                x0, y0 = 0.0, +d_val
            else:
                raise ValueError(d_name)

            d_check = math.hypot(x0, y0)
            assert abs(d_check - d_val) < 1e-6
            assert d_lo_nom - 1e-9 <= d_check <= d_hi_nom + 1e-9
            assert -5.2 + 0.5 <= x0 <= NET_SAFE_MAX_X0_M + 1e-6
            assert abs(y0) <= 2.59 - 1.30

            ip = c["prediction_only"]["intercept_position_m"]
            ft = float(c["prediction_only"]["flight_time_s"])
            d_ball_ready = math.hypot(x0 - 0.0, y0 - float(ip[1]))

            rec = {
                "trial_global_idx": len(all_trials),
                "zone_key": z_key,
                "zone_label": z_label,
                "case_idx": ci,
                "case_id": c["case_id"],
                "panel": c["panel"],
                "direction": d_name,
                "d_xy_m": round(d_val, 6),
                "d_ball_ready_m": round(d_ball_ready, 6),
                "start_xy_m": [round(x0, 6), round(y0, 6)],
                "start_yaw_rad": 0.0,
                "net_safe_circle_projected": net_proj,
                "intercept_xyz_m": [round(float(ip[0]), 4), round(float(ip[1]), 4), round(float(ip[2]), 4)],
                "flight_time_s": round(ft, 4),
            }
            z_trials.append(rec)
            all_trials.append(rec)

        ds = np.array([t["d_xy_m"] for t in z_trials])
        zones_out[z_key] = {
            "label": z_label,
            "d_range_m": [d_lo_nom, d_hi_nom],
            "count": len(z_trials),
            "panel_counts": {"A": sum(t["panel"] == "A" for t in z_trials), "B": sum(t["panel"] == "B" for t in z_trials)},
            "dir_counts": {dn: sum(t["direction"] == dn for t in z_trials) for dn in DIRS},
            "d_stats_m": {"min": round(float(ds.min()), 4), "mean": round(float(ds.mean()), 4), "median": round(float(np.median(ds)), 4), "max": round(float(ds.max()), 4)},
            "net_projected_count": sum(t["net_safe_circle_projected"] for t in z_trials),
        }

    manifest = {
        "schema": "zone-fixed128-exp1-manifest-v1",
        "seed": SEED,
        "canonical_bank": ident,
        "court_contract": {
            "net_plane_x_m": 1.50,
            "own_x_limits_m": [-5.20, 1.50],
            "singles_y_limits_m": [-2.59, 2.59],
            "target_x_limits_m": [2.00, 4.00],
            "target_y_half_width_m": 1.00,
            "p_ready_xy_m": [0.0, 0.0],
            "psi_nom_rad": 0.0,
            "delta_p_strike_plane_from_ready_m": [1.100, 0.000],
            "delta_p_strike_from_apex_base_m": [0.400, 0.086],
            "robot_front_extent_m": 0.293,
            "net_safe_max_x0_m": NET_SAFE_MAX_X0_M,
            "total_net_projected_trials": projected_count,
        },
        "total_trials": len(all_trials),
        "zones": zones_out,
        "trials": all_trials,
    }

    out_path = OUT_DIR / "zone_fixed128_manifest.json"
    txt = json.dumps(manifest, indent=2) + "\n"
    out_path.write_text(txt)
    sha = hashlib.sha256(txt.encode()).hexdigest()
    print(f"Saved frozen manifest: {out_path} (N={len(all_trials)}, sha256={sha[:16]}...)")
    for zk, zinfo in zones_out.items():
        print(f"  {zk:16s}: N={zinfo['count']} | panels={zinfo['panel_counts']} | dirs={zinfo['dir_counts']} | d={zinfo['d_stats_m']} | net_proj={zinfo['net_projected_count']}")


if __name__ == "__main__":
    main()
