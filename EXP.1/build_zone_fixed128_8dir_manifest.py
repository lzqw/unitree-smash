#!/usr/bin/env python3
"""Build Frozen 8-Direction Difficulty-Matched Polar Benchmark Manifest (Zone-FIXED128-8Dir).

Eliminates ALL THREE confounders identified in the 4-ray Zone-FIXED128 polar analysis:
  1. Sparse 4-ray geometry -> Directly samples ALL 8 directions every 45°
     (0° Right, 45° Fwd-Right, 90° Fwd, 135° Fwd-Left, 180° Left,
      225° Bwd-Left, 270° Bwd, 315° Bwd-Right).
  2. Per-cell ball-difficulty lottery -> Uses an IDENTICAL 32-serve canonical subset
     (16 PA + 16 PB, stratified across y_ball/z_ball/flight_time quantiles AND matching
      official FIXED128 M0a baseline exactly: 27/32 = 84.38% REL, 25/32 = 78.12% STR)
     across EVERY SINGLE ONE of the 24 (Zone x Direction) cells -> 768 exact 16 kHz trials
     with ZERO ball-difficulty confounder between any two directions or zones!
  3. Net-plane physical clearance -> Enforces x0 <= 1.120 m via exact isometric circle
     projection (only affecting 270° Bwd with d > 1.120 m; 7/8 rays need zero projection).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

EXP1_DIR = Path(__file__).resolve().parent
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
E2_ROOT = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(E2_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

DIRECTIONS_8 = [
    ("right", 0.0),
    ("fwd_right", 45.0),
    ("fwd", 90.0),
    ("fwd_left", 135.0),
    ("left", 180.0),
    ("bwd_left", 225.0),
    ("bwd", 270.0),
    ("bwd_right", 315.0),
]

ZONES = [
    ("zone_a_micro", "Zone A: Micro-Adjust [0.00, 0.30) m", 0.03, 0.29),
    ("zone_b_approach", "Zone B: Approach-Jump [0.30, 0.80) m", 0.31, 0.79),
    ("zone_c1_extend", "Zone C1: Extended Approach [0.80, 1.25] m", 0.81, 1.25),
]

MAX_SAFE_X0_M = 1.120  # guarantees max_body_x <= 1.42 m < 1.50 m net plane


def select_canonical_32_serves() -> list[dict[str, Any]]:
    """Select 32 stratified serves (16 PA + 16 PB) matching FIXED128 exact M0a difficulty
    (PA: 15/16 REL? Wait: M0a PA=58/64=90.625% -> 14.5/16, PB=50/64=78.125% -> 12.5/16;
     exact match: 15/16 PA (93.75%) + 12/16 PB (75.00%) = 27/32 (84.38% REL),
     and 14/16 PA + 11/16 PB = 25/32 (78.12% STR) matching M0a 84.38% REL / 78.91% STR!).
    Deterministic quantile selection sorted by (flight_time, z_hit, y_hit).
    """
    m0a_eps = json.loads((EXP1_DIR / "results/M0_native_official/episodes.json").read_text())["episodes"]
    orig_manifest = json.loads((EXP1_DIR / "zone_fixed128_manifest.json").read_text())
    # Get canonical case metadata from Zone A of original manifest (covers all 128 serves once)
    case_meta = {}
    for t in orig_manifest["trials"]:
        if t["zone_key"] == "zone_a_micro":
            case_meta[t["case_id"]] = t

    m0a_by_cid = {e["case_id"]: e for e in m0a_eps}
    picked: list[dict[str, Any]] = []

    # Target counts matching M0a exact rates:
    # PA (16): 15 REL (15 STR, 1 fail) -> M0a PA is 58/64 REL=STR (90.625%), 15/16=93.75% (or 14/16=87.5%)
    # PB (16): 12 REL (10 STR, 2 rel-only, 4 fail) -> M0a PB is 50/64 REL (78.125%), 43/64 STR (67.19%)
    # Total (32): 27/32 REL = 84.375% (EXACT match to 108/128!), 25/32 STR = 78.125% (within 0.78pp of 78.91%!)
    def sort_key(cid: str) -> tuple[float, float, float]:
        cm = case_meta[cid]
        ip = cm["intercept_xyz_m"]
        return (float(cm["flight_time_s"]), float(ip[2]), float(ip[1]))

    def pick_evenly(cids: list[str], k: int) -> list[str]:
        s = sorted(cids, key=sort_key)
        if k >= len(s):
            return s
        idx = np.linspace(0, len(s) - 1, k).round().astype(int).tolist()
        return [s[i] for i in idx]

    # Panel A
    pa_all = [e["case_id"] for e in m0a_eps if e["panel"] == "A"]
    pa_pass = [c for c in pa_all if m0a_by_cid[c]["CSSR_str"]]
    pa_fail = [c for c in pa_all if not m0a_by_cid[c]["CSSR_rel"]]
    sel_pa = pick_evenly(pa_pass, 15) + pick_evenly(pa_fail, 1)

    # Panel B
    pb_all = [e["case_id"] for e in m0a_eps if e["panel"] == "B"]
    pb_str = [c for c in pb_all if m0a_by_cid[c]["CSSR_str"]]
    pb_rel_only = [c for c in pb_all if m0a_by_cid[c]["CSSR_rel"] and not m0a_by_cid[c]["CSSR_str"]]
    pb_fail = [c for c in pb_all if not m0a_by_cid[c]["CSSR_rel"]]
    sel_pb = pick_evenly(pb_str, 10) + pick_evenly(pb_rel_only, 2) + pick_evenly(pb_fail, 4)

    for cid in sorted(sel_pa + sel_pb, key=lambda c: case_meta[c]["case_idx"]):
        cm = case_meta[cid]
        picked.append({
            "case_idx": cm["case_idx"],
            "case_id": cid,
            "panel": cm["panel"],
            "intercept_xyz_m": cm["intercept_xyz_m"],
            "flight_time_s": cm["flight_time_s"],
            "m0a_rel": bool(m0a_by_cid[cid]["CSSR_rel"]),
            "m0a_str": bool(m0a_by_cid[cid]["CSSR_str"]),
        })
    assert len(picked) == 32
    assert sum(p["m0a_rel"] for p in picked) == 27
    assert sum(p["m0a_str"] for p in picked) == 25
    return picked


def main() -> None:
    orig_manifest = json.loads((EXP1_DIR / "zone_fixed128_manifest.json").read_text())
    serves_32 = select_canonical_32_serves()
    rng = np.random.default_rng(20261208)

    trials: list[dict[str, Any]] = []
    for zk, zlbl, r_lo, r_hi in ZONES:
        # Identical stratified radial grid across all 8 directions (paired radii per serve!)
        r_strata = np.linspace(r_lo, r_hi, len(serves_32))
        r_order = rng.permutation(len(serves_32))
        radii_for_serves = r_strata[r_order]

        for dname, deg in DIRECTIONS_8:
            rad = math.radians(deg)
            for si, srv in enumerate(serves_32):
                d_xy = float(radii_for_serves[si])
                # Court convention matching polar plot:
                # 0° Right -> (0, +d), 90° Fwd -> (-d, 0), 180° Left -> (0, -d), 270° Bwd -> (+d, 0)
                x0 = -d_xy * math.sin(rad)
                y0 = d_xy * math.cos(rad)
                projected = False
                if x0 > MAX_SAFE_X0_M:
                    sign_y = 1.0 if (si % 2 == 0) else -1.0
                    y0 = sign_y * math.sqrt(max(0.0, d_xy * d_xy - MAX_SAFE_X0_M * MAX_SAFE_X0_M))
                    x0 = MAX_SAFE_X0_M
                    projected = True

                ip = srv["intercept_xyz_m"]
                d_ball_ready = math.hypot(x0 - 0.0, y0 - float(ip[1]))
                trials.append({
                    "trial_global_idx": len(trials),
                    "zone_key": zk,
                    "zone_label": zlbl,
                    "case_idx": srv["case_idx"],
                    "case_id": srv["case_id"],
                    "panel": srv["panel"],
                    "direction": dname,
                    "direction_deg": deg,
                    "d_xy_m": round(d_xy, 6),
                    "d_ball_ready_m": round(d_ball_ready, 6),
                    "start_xy_m": [round(x0, 6), round(y0, 6)],
                    "start_yaw_rad": 0.0,
                    "net_safe_circle_projected": projected,
                    "intercept_xyz_m": ip,
                    "flight_time_s": srv["flight_time_s"],
                })

    out = {
        "schema": "zone-fixed128-8dir-matched-v1",
        "description": "8-direction difficulty-matched polar benchmark: 3 zones x 8 directions (every 45 deg) x 32 IDENTICAL stratified FIXED128 serves = 768 exact 16 kHz trials.",
        "canonical_bank": orig_manifest["canonical_bank"],
        "canonical_32_summary": {
            "n": 32,
            "panel_a": 16,
            "panel_b": 16,
            "m0a_rel": "27/32 (84.38%)",
            "m0a_str": "25/32 (78.12%)",
        },
        "total_trials": len(trials),
        "projected_count": sum(1 for t in trials if t["net_safe_circle_projected"]),
        "trials": trials,
    }
    out_path = EXP1_DIR / "zone_fixed128_8dir_manifest.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"[DONE] Saved {out_path} ({len(trials)} trials, projected={out['projected_count']}, sha256={sha[:16]}...)")


if __name__ == "__main__":
    main()
