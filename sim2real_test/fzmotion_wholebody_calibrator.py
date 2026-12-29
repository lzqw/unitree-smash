#!/usr/bin/env python3
"""Whole-Body Go2 + PiPER + Racket FZMotion Mocap Calibrator & Real-Time Tracker (Pure NumPy).

Identifies all 15 physical reflective markers mounted on the real Unitree Go2 EDU + AgileX PiPER
+ R2.1 AXFORCE80 racket assembly directly from unlabeled FZMotion 3D marker clouds (millimeters,
Y-up right-handed) WITHOUT relying on ephemeral FZMotion `MarkerXXXXXX` IDs:

  15 Robot Markers (verified against `/home/lzqw/Videos/go2反光条.mp4`):
    - Racket Head (3): 12h Top tip, 9h Left rim, 3h Right rim (`width ≈ 216 mm`, `top-side ≈ 190 mm`)
    - Clamp / J6  (1): Top of R2.1 clamp / J6 flange neck (`~103.6 mm` from J5 center)
    - PiPER J5    (2): Coaxial Left + Right wrist-cap pair (`width ≈ 83.2 mm`)
    - PiPER J3    (2): Coaxial Left + Right elbow-cap pair (`width ≈ 112.3 mm`, `||J5-J3|| ≈ 252.5 mm`)
    - PiPER J2    (2): Coaxial Left + Right shoulder-cap pair (`width ≈ 112.8 mm`, `||J3-J2|| ≈ 283.7 mm`)
    - Go2 Head    (1): Forehead top centerline (`(+235, 0, +118) mm` in Go2 `base_link`)
    - Go2 Ankles  (4): FL, FR, RL, RR ankle markers (`~56 mm` above floor when lying/standing)

Subcommands:
  - `calibrate`  : Multi-pose whole-body calibration from 1+ JSONL captures -> writes JSON report.
  - `track-stdin`: Real-time read-only tracker consuming JSONL frames piped from `mocap_raw_receiver.py`
                   (supports optional `--udp-out 127.0.0.1:15555` to stream extracted moving shuttlecock
                   `ball_state` packets into `real_robot_test_runner.py --mode intercept`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import socket
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sim2real_test.normal_hit_controller import (
    _CALIBRATED_ARM_CHAIN,
    COURT_HOME_XY,
    _quat_mul,
    _quat_rot,
    _rotmat_to_quat_wxyz,
    go2_leg_fk_and_jac,
    rotmat_from_gravity_and_yaw,
)
from sim2real_test.hardware_contract import go2_sdk_to_quad_legs, piper_sdk_to_quad_arm
from sim2real_test.mocap.mocap_datalink import (
    MocapCoordConfig,
    MocapUdpPublisher,
)

# Nominal physical constants for topology-invariant marker matching (meters)
NOMINAL_J2_WIDTH_M = 0.1125
NOMINAL_J3_WIDTH_M = 0.1123
NOMINAL_J5_WIDTH_M = 0.0832
NOMINAL_L23_M = 0.2844
NOMINAL_L35_M = 0.2525
NOMINAL_J5_CLAMP_M = 0.1036
NOMINAL_RKT_WIDTH_M = 0.2162
NOMINAL_RKT_TOP_SIDE_M = 0.1900
# 116.5 mm inner string half-length + 8.5 mm top frame rim + 7.0 mm reflective ball radius
RACKET_TOP_BALL_TO_SWEETSPOT_M = 0.1320


def fzm_mm_to_zup_m(xyz_mm: np.ndarray) -> np.ndarray:
    """Right-handed conversion from FZMotion raw (mm, Y-up) to QuadSmash world (m, Z-up).

    Exact orthonormal mapping (det = +1):
      X_w = +X_fzm * 1e-3
      Y_w = -Z_fzm * 1e-3
      Z_w = +Y_fzm * 1e-3
    """
    arr = np.asarray(xyz_mm, dtype=np.float64)
    if arr.ndim == 1:
        return np.array([arr[0], -arr[2], arr[1]], dtype=np.float64) * 1e-3
    out = np.empty_like(arr, dtype=np.float64)
    out[:, 0] = arr[:, 0] * 1e-3
    out[:, 1] = -arr[:, 2] * 1e-3
    out[:, 2] = arr[:, 1] * 1e-3
    return out


def fk_calibrated_chain_body(qa6_rad: list[float] | np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return `[(pos_b, R_b), ...]` for all 9 frames in `_CALIBRATED_ARM_CHAIN`."""
    pos = np.zeros(3, dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for rel_p, rel_q, j_idx in _CALIBRATED_ARM_CHAIN:
        pos = pos + _quat_rot(quat, np.asarray(rel_p, dtype=np.float64))
        rq = np.asarray(rel_q, dtype=np.float64)
        rq = rq / max(1e-12, float(np.linalg.norm(rq)))
        quat = _quat_mul(quat, rq)
        if j_idx is not None:
            ang = 0.5 * float(qa6_rad[j_idx])
            quat = _quat_mul(quat, np.array([math.cos(ang), 0.0, 0.0, math.sin(ang)], dtype=np.float64))
        quat = quat / max(1e-12, float(np.linalg.norm(quat)))
        R = np.column_stack(
            [
                _quat_rot(quat, np.array([1.0, 0.0, 0.0])),
                _quat_rot(quat, np.array([0.0, 1.0, 0.0])),
                _quat_rot(quat, np.array([0.0, 0.0, 1.0])),
            ]
        )
        out.append((pos.copy(), R))
    return out


_CAD_J2_IN_BASE_M = fk_calibrated_chain_body([0.0] * 6)[3][0]


def identify_scene_markers(pts_zup_m: np.ndarray) -> dict[str, Any]:
    """Identify L-square, PiPER J2/J3/J5 pairs, Clamp, Racket(3), Go2 Head, Feet(3-4), and background.

    Purely geometric & ID-agnostic: works across FZMotion restarts when MarkerXXXXXX IDs change.
    """
    pts = np.asarray(pts_zup_m, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n < 3:
        return {"ok": False, "reason": f"too_few_markers:{n}"}

    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)

    # 1. Detect ground L-square (3 floor markers with Z < 0.04 m, edges ~150 mm & ~200 mm, ~90 deg)
    floor_idx = [i for i in range(n) if pts[i, 2] < 0.040]
    l_square: dict[str, int] | None = None
    for i in floor_idx:
        c150 = [j for j in floor_idx if j != i and abs(dmat[i, j] - 0.150) < 0.008]
        c200 = [k for k in floor_idx if k != i and abs(dmat[i, k] - 0.200) < 0.008]
        for j in c150:
            for k in c200:
                if j == k:
                    continue
                v1 = pts[j] - pts[i]
                v2 = pts[k] - pts[i]
                cos_a = abs(float(np.dot(v1, v2) / max(1e-9, np.linalg.norm(v1) * np.linalg.norm(v2))))
                if cos_a < 0.05:
                    l_square = {"origin": i, "arm150": j, "arm200": k}
                    break
            if l_square is not None:
                break
        if l_square is not None:
            break

    used: set[int] = set(l_square.values()) if l_square else set()

    # 2. Detect coaxial pairs for J5 (~83 mm) and J2/J3 (~112 mm)
    # Widened slightly (18 mm / 22 mm) so high-speed 6-DoF airborne whip frames never drop valid pairs.
    j5_cands: list[tuple[int, int, np.ndarray]] = []
    j23_cands: list[tuple[int, int, np.ndarray]] = []
    for i in range(n):
        if i in used or pts[i, 2] < 0.14:
            continue
        for j in range(i + 1, n):
            if j in used or pts[j, 2] < 0.14:
                continue
            d = float(dmat[i, j])
            mid = 0.5 * (pts[i] + pts[j])
            if abs(d - NOMINAL_J5_WIDTH_M) < 0.018:
                j5_cands.append((i, j, mid))
            if abs(d - NOMINAL_J2_WIDTH_M) < 0.018:
                j23_cands.append((i, j, mid))

    # Match triplet (J2_pair, J3_pair, J5_pair) by exact link lengths ||J3-J2||≈284mm and ||J5-J3||≈252.5mm!
    best_chain = None
    best_cost = 1e9
    for p2 in j23_cands:
        for p3 in j23_cands:
            if len({p2[0], p2[1], p3[0], p3[1]}) < 4:
                continue
            e23 = abs(float(np.linalg.norm(p3[2] - p2[2])) - NOMINAL_L23_M)
            if e23 > 0.022:
                continue
            for p5 in j5_cands:
                if len({p2[0], p2[1], p3[0], p3[1], p5[0], p5[1]}) < 6:
                    continue
                e35 = abs(float(np.linalg.norm(p5[2] - p3[2])) - NOMINAL_L35_M)
                if e35 > 0.022:
                    continue
                ax2 = (pts[p2[0]] - pts[p2[1]]) / max(1e-9, dmat[p2[0], p2[1]])
                ax3 = (pts[p3[0]] - pts[p3[1]]) / max(1e-9, dmat[p3[0], p3[1]])
                par_err = 1.0 - abs(float(np.dot(ax2, ax3)))
                cost = e23 + e35 + 0.05 * par_err
                if cost < best_cost:
                    best_cost = cost
                    best_chain = (p2, p3, p5)

    partial_chain = False
    p2: tuple[int, int, np.ndarray] | None = None
    p3: tuple[int, int, np.ndarray] | None = None
    p5: tuple[int, int, np.ndarray] | None = None
    head_idx: int | None = None

    if best_chain is not None:
        p2, p3, p5 = best_chain
        used.update([p2[0], p2[1], p3[0], p3[1], p5[0], p5[1]])
    else:
        # Decoupled torso-first fallback: keep Go2 6-DoF base & 3-marker racket tracking 100% alive
        # even when a J5 wrist (or J3 elbow) marker occludes during fast 6-DoF pronated liftoff/whip!
        best_torso_score = 1e9
        for cand_p2 in j23_cands:
            c_j2 = cand_p2[2]
            # Look for rigid Go2 Head marker relative to candidate J2 shoulder pair
            cand_hd = None
            cand_hd_err = 1e9
            for i in range(n):
                if i in used or i in (cand_p2[0], cand_p2[1]):
                    continue
                dz = float(c_j2[2] - pts[i, 2])
                dxy = float(np.linalg.norm(pts[i, :2] - c_j2[:2]))
                if 0.05 <= dz <= 0.23 and 0.15 <= dxy <= 0.36:
                    err = abs(dz - 0.133) + abs(dxy - 0.252)
                    if err < cand_hd_err:
                        cand_hd_err = err
                        cand_hd = i
            if cand_hd is None:
                continue
            # Prefer candidate J2 pair that also connects to a visible 284 mm J3 elbow pair
            cand_p3 = None
            cand_e23 = 0.05
            for cp3 in j23_cands:
                if len({cand_p2[0], cand_p2[1], cp3[0], cp3[1]}) < 4 or cand_hd in (cp3[0], cp3[1]):
                    continue
                e23 = abs(float(np.linalg.norm(cp3[2] - c_j2)) - NOMINAL_L23_M)
                if e23 <= 0.025 and e23 < cand_e23:
                    cand_e23 = e23
                    cand_p3 = cp3
            score = cand_hd_err + (0.0 if cand_p3 is not None else 0.08) + cand_e23
            if score < best_torso_score:
                best_torso_score = score
                p2 = cand_p2
                p3 = cand_p3
                head_idx = cand_hd

        if p2 is None or head_idx is None:
            return {"ok": False, "reason": "piper_j2_j3_j5_chain_not_found", "l_square": l_square}
        partial_chain = True
        used.update([p2[0], p2[1], head_idx])
        if p3 is not None:
            used.update([p3[0], p3[1]])
            for cp5 in j5_cands:
                if cp5[0] not in used and cp5[1] not in used:
                    if abs(float(np.linalg.norm(cp5[2] - p3[2])) - NOMINAL_L35_M) <= 0.025:
                        p5 = cp5
                        used.update([p5[0], p5[1]])
                        break

    assert p2 is not None
    j2_mid = p2[2]
    j3_mid = p3[2] if p3 is not None else None
    j5_mid = p5[2] if p5 is not None else None

    # 3. Detect Clamp marker (nearest to J5_mid within [80, 130] mm when J5 is visible)
    clamp_idx = None
    if j5_mid is not None:
        best_cl_err = 1e9
        for i in range(n):
            if i in used:
                continue
            dc = float(np.linalg.norm(pts[i] - j5_mid))
            if abs(dc - NOMINAL_J5_CLAMP_M) < 0.028 and abs(dc - NOMINAL_J5_CLAMP_M) < best_cl_err:
                best_cl_err = abs(dc - NOMINAL_J5_CLAMP_M)
                clamp_idx = i
        if clamp_idx is not None:
            used.add(clamp_idx)

    # 4. Detect Racket Head isosceles triangle (width ~216 mm, two equal sides ~190 mm)
    rkt_idx = None
    best_rkt_cost = 1e9
    rkt_anchor = j5_mid if j5_mid is not None else (j3_mid if j3_mid is not None else j2_mid)
    rkt_max_r = 0.90 if j5_mid is not None else (0.98 if j3_mid is not None else 1.12)
    cand_r = [i for i in range(n) if i not in used and float(np.linalg.norm(pts[i] - rkt_anchor)) < rkt_max_r]
    for a_i, ia in enumerate(cand_r):
        for ib in cand_r[a_i + 1 :]:
            dw = abs(float(dmat[ia, ib]) - NOMINAL_RKT_WIDTH_M)
            if dw > 0.032:
                continue
            for ic in cand_r:
                if ic in (ia, ib):
                    continue
                d1 = float(dmat[ic, ia])
                d2 = float(dmat[ic, ib])
                if abs(d1 - NOMINAL_RKT_TOP_SIDE_M) < 0.032 and abs(d2 - NOMINAL_RKT_TOP_SIDE_M) < 0.032:
                    cost = dw + abs(d1 - d2) + abs(0.5 * (d1 + d2) - NOMINAL_RKT_TOP_SIDE_M)
                    if cost < best_rkt_cost:
                        best_rkt_cost = cost
                        rkt_idx = (ic, ia, ib)  # (top, side_a, side_b)
    if rkt_idx is not None:
        used.update(rkt_idx)

    # 5. Detect Go2 Head_Top marker if not already matched by torso-first fallback
    if head_idx is None:
        best_hd_err = 1e9
        for i in range(n):
            if i in used:
                continue
            dz = float(j2_mid[2] - pts[i, 2])
            dxy = float(np.linalg.norm(pts[i, :2] - j2_mid[:2]))
            if 0.05 <= dz <= 0.23 and 0.15 <= dxy <= 0.36:
                err = abs(dz - 0.133) + abs(dxy - 0.252)
                if err < best_hd_err:
                    best_hd_err = err
                    head_idx = i
        if head_idx is None:
            return {"ok": False, "reason": "go2_head_marker_not_found"}
        used.add(head_idx)

    # 6. Orient Left (+Y_body) vs Right (-Y_body) consistently using Head direction (`J2 -> Head` = +X_body)!
    fwd_approx = pts[head_idx] - j2_mid
    fwd_approx[2] = 0.0
    fwd_approx /= max(1e-9, float(np.linalg.norm(fwd_approx)))
    left_approx = np.cross(np.array([0.0, 0.0, 1.0]), fwd_approx)

    def _order_lr(i: int, j: int) -> tuple[int, int]:
        return (i, j) if float(np.dot(pts[i] - pts[j], left_approx)) >= 0.0 else (j, i)

    j2_L, j2_R = _order_lr(p2[0], p2[1])
    j3_L, j3_R = _order_lr(p3[0], p3[1]) if p3 is not None else (None, None)
    j5_L, j5_R = _order_lr(p5[0], p5[1]) if p5 is not None else (None, None)

    # 7. Detect Go2 ankle/foot markers (Z in [0.03, 0.15] m, horizontal distance < 0.50 m from J2_mid)
    foot_cands = [
        i
        for i in range(n)
        if i not in used and 0.030 <= pts[i, 2] <= 0.150 and float(np.linalg.norm(pts[i, :2] - j2_mid[:2])) < 0.50
    ]
    feet: dict[str, int] = {}
    for i in foot_cands:
        rel = pts[i] - j2_mid
        fx = float(np.dot(rel[:2], fwd_approx[:2]))
        fy = float(np.dot(rel[:2], left_approx[:2]))
        key = ("F" if fx > 0.0 else "R") + ("L" if fy > 0.0 else "R") + "_ft"
        if key not in feet:
            feet[key] = i
            used.add(i)

    # When running on partial chain (e.g. one J5 marker occluded), mask out the remaining unpaired
    # wrist/clamp/elbow markers along the arm chain so ShuttleExtractor NEVER treats them as a ball!
    if partial_chain:
        rkt_mid = (
            (pts[rkt_idx[0]] + pts[rkt_idx[1]] + pts[rkt_idx[2]]) / 3.0
            if rkt_idx is not None
            else None
        )
        for i in range(n):
            if i in used:
                continue
            if float(np.linalg.norm(pts[i] - j2_mid)) <= 0.31:
                used.add(i)
            elif j3_mid is not None and float(np.linalg.norm(pts[i] - j3_mid)) <= 0.31:
                used.add(i)
            elif rkt_mid is not None and float(np.linalg.norm(pts[i] - rkt_mid)) <= 0.24:
                used.add(i)

    # Order racket left vs right using left_approx (stabilized further temporally in run_track_stdin)
    rkt_map: dict[str, int] | None = None
    if rkt_idx is not None:
        rt, sa, sb = rkt_idx
        rl, rr = _order_lr(sa, sb)
        rkt_map = {"R_top": rt, "R_L": rl, "R_R": rr}

    unassigned = [i for i in range(n) if i not in used]
    return {
        "ok": True,
        "partial_chain": partial_chain,
        "l_square": l_square,
        "J2_L": j2_L,
        "J2_R": j2_R,
        "J3_L": j3_L,
        "J3_R": j3_R,
        "J5_L": j5_L,
        "J5_R": j5_R,
        "Clamp": clamp_idx,
        "Head": head_idx,
        "racket": rkt_map,
        "feet": feet,
        "unassigned_indices": unassigned,
    }


def solve_wholebody_pose(
    pts_zup_m: np.ndarray,
    ids_map: dict[str, Any],
    *,
    solve_arm_ik: bool = True,
) -> dict[str, Any]:
    """Solve Go2 6-DoF base pose, racket sweetspot/normal, and (optionally) PiPER 6-DoF joint angles.

    Set `solve_arm_ik=False` in 120 Hz real-time `track-stdin` streaming to skip the ~1s numerical
    1D search while preserving exact closed-form Go2 6-DoF torso pose and 3-marker racket sweetspot/normal!
    """
    pts = np.asarray(pts_zup_m, dtype=np.float64)
    j2_L, j2_R = pts[ids_map["J2_L"]], pts[ids_map["J2_R"]]
    j2 = 0.5 * (j2_L + j2_R)
    has_j3 = ids_map.get("J3_L") is not None and ids_map.get("J3_R") is not None
    has_j5 = ids_map.get("J5_L") is not None and ids_map.get("J5_R") is not None
    j3_L = pts[ids_map["J3_L"]] if has_j3 else j2
    j3_R = pts[ids_map["J3_R"]] if has_j3 else j2
    j5_L = pts[ids_map["J5_L"]] if has_j5 else j2
    j5_R = pts[ids_map["J5_R"]] if has_j5 else j2
    j3 = 0.5 * (j3_L + j3_R)
    j5 = 0.5 * (j5_L + j5_R)
    hd = pts[ids_map["Head"]]
    feet = ids_map["feet"]

    # Rigid-torso primary yaw (`J2_mid -> Head`):
    # J2_mid sits on the J1 rotation axis and Head is bolted rigidly to Go2's spine, so `hd - j2`
    # NEVER jumps 10-18 deg when feet leave Z<=0.15m at liftoff or splay asymmetrically on landing!
    v_torso = hd - j2
    dxy_torso = float(math.hypot(float(v_torso[0]), float(v_torso[1])))
    if dxy_torso >= 0.10:
        yaw_b = math.atan2(float(v_torso[1]), float(v_torso[0]))
    else:
        yaw_terms: list[float] = []
        if "FL_ft" in feet and "RL_ft" in feet:
            v = pts[feet["FL_ft"]] - pts[feet["RL_ft"]]
            yaw_terms.append(math.atan2(v[1], v[0]))
        if "FR_ft" in feet and "RR_ft" in feet:
            v = pts[feet["FR_ft"]] - pts[feet["RR_ft"]]
            yaw_terms.append(math.atan2(v[1], v[0]))
        yaw_b = (
            math.atan2(sum(math.sin(a) for a in yaw_terms), sum(math.cos(a) for a in yaw_terms))
            if yaw_terms
            else 0.0
        )

    # 3D Mocap Torso Pitch from rigid 285 mm `J2_mid -> Head` inclination (calibrated level dz0 = -0.133 m)
    # and grounded Mocap Roll when stance feet sit flat on the mat (zeroed in air, fused with <2 ms IMU in runner).
    dz_rel = float(v_torso[2]) - (-0.133)
    pitch_b = float(np.clip(math.atan2(-dz_rel, max(0.14, dxy_torso)), math.radians(-42.0), math.radians(42.0)))
    roll_b = 0.0
    if len(feet) >= 3:
        fz_vals = [float(pts[idx, 2]) for idx in feet.values()]
        if max(fz_vals) <= 0.115 and (max(fz_vals) - min(fz_vals)) <= 0.032:
            roll_est: list[float] = []
            if "FL_ft" in feet and "FR_ft" in feet:
                w_lr = max(0.12, float(np.linalg.norm(pts[feet["FL_ft"], :2] - pts[feet["FR_ft"], :2])))
                roll_est.append(math.atan2(float(pts[feet["FL_ft"], 2] - pts[feet["FR_ft"], 2]), w_lr))
            if "RL_ft" in feet and "RR_ft" in feet:
                w_lr = max(0.12, float(np.linalg.norm(pts[feet["RL_ft"], :2] - pts[feet["RR_ft"], :2])))
                roll_est.append(math.atan2(float(pts[feet["RL_ft"], 2] - pts[feet["RR_ft"], 2]), w_lr))
            if roll_est:
                roll_b = float(np.clip(sum(roll_est) / len(roll_est), math.radians(-25.0), math.radians(25.0)))

    # Keep horizontal yaw-only R_yaw for backwards-compatible static calibration `solve_arm_ik=True`,
    # while exposing full 3D `(base_roll_deg, base_pitch_deg, base_yaw_deg)` and pitch-compensated 3D base_pos!
    c, s = math.cos(yaw_b), math.sin(yaw_b)
    R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_wb_3d = _rot_xyz_rad(roll_b, pitch_b, yaw_b)
    R_wb = R_yaw if solve_arm_ik else R_wb_3d
    base_pos_w = j2 - R_wb @ _CAD_J2_IN_BASE_M

    def to_b(pw: np.ndarray) -> np.ndarray:
        return R_wb.T @ (pw - base_pos_w)

    hd_b, j3_b, j5_b = to_b(hd), to_b(j3), to_b(j5)
    ax2_b = R_wb.T @ ((j2_L - j2_R) / max(1e-9, float(np.linalg.norm(j2_L - j2_R))))
    ax5_b = R_wb.T @ ((j5_L - j5_R) / max(1e-9, float(np.linalg.norm(j5_L - j5_R)))) if has_j5 else ax2_b

    def _opt1d(fn, lo: float, hi: float, n0: int = 37) -> float:
        x = float(min(np.linspace(lo, hi, n0), key=fn))
        step = (hi - lo) / max(1, n0 - 1)
        for _ in range(3):
            x = float(min(np.linspace(max(lo, x - step), min(hi, x + step), 13), key=fn))
            step = (2.0 * step) / 12.0
        return x

    q1, q2, q3, q4 = 0.0, 0.0, 0.0, 0.0
    if solve_arm_ik and has_j3 and has_j5:
        q1 = math.atan2(-float(ax2_b[0]), float(ax2_b[1]))
        q2 = _opt1d(lambda v: float(np.linalg.norm(fk_calibrated_chain_body([q1, v, 0, 0, 0, 0])[4][0] - j3_b)), -0.3, 3.2)
        q3 = _opt1d(lambda v: float(np.linalg.norm(fk_calibrated_chain_body([q1, q2, v, 0, 0, 0])[6][0] - j5_b)), -3.1, 0.1)
        q4 = _opt1d(lambda v: float(np.linalg.norm(fk_calibrated_chain_body([q1, q2, q3, v, 0, 0])[6][1][:, 2] - ax5_b)), -math.pi, math.pi)

    res: dict[str, Any] = {
        "base_pos_zup_m": [round(float(x), 5) for x in base_pos_w],
        "base_roll_deg": round(math.degrees(roll_b), 3),
        "base_pitch_deg": round(math.degrees(pitch_b), 3),
        "base_yaw_deg": round(math.degrees(yaw_b), 3),
        "partial_chain": bool(ids_map.get("partial_chain", False)),
        "head_in_base_mm": [round(float(x * 1000.0), 2) for x in hd_b],
        "coaxial_widths_mm": {
            "J2": round(float(np.linalg.norm(j2_L - j2_R) * 1000.0), 2),
            "J3": round(float(np.linalg.norm(j3_L - j3_R) * 1000.0), 2) if has_j3 else 0.0,
            "J5": round(float(np.linalg.norm(j5_L - j5_R) * 1000.0), 2) if has_j5 else 0.0,
        },
        "link_lengths_mm": {
            "J2_to_J3": round(float(np.linalg.norm(j3 - j2) * 1000.0), 2) if has_j3 else 0.0,
            "J3_to_J5": round(float(np.linalg.norm(j5 - j3) * 1000.0), 2) if (has_j3 and has_j5) else 0.0,
        },
        "feet_z_mm": {k: round(float(pts[idx, 2] * 1000.0), 2) for k, idx in sorted(feet.items())},
    }

    rkt = ids_map.get("racket")
    q5, q6 = 0.0, 0.0
    if rkt is not None:
        rt_b, rl_b, rr_b = to_b(pts[rkt["R_top"]]), to_b(pts[rkt["R_L"]]), to_b(pts[rkt["R_R"]])
        rmid_b = 0.5 * (rl_b + rr_b)
        es_b = rt_b - rmid_b
        es_b /= max(1e-9, float(np.linalg.norm(es_b)))
        ew_b = rr_b - rl_b
        ew_b = ew_b - float(np.dot(ew_b, es_b)) * es_b
        ew_b /= max(1e-9, float(np.linalg.norm(ew_b)))
        en_b = np.cross(ew_b, es_b)
        es_w = R_wb @ es_b
        en_w = R_wb @ en_b
        sweet_w = pts[rkt["R_top"]] - RACKET_TOP_BALL_TO_SWEETSPOT_M * es_w
        res["sweetspot_zup_m"] = [round(float(x), 4) for x in sweet_w]
        res["racket_shaft_zup"] = [round(float(x), 5) for x in es_w]
        res["racket_normal_zup"] = [round(float(x), 5) for x in en_w]

        if solve_arm_ik and has_j3 and has_j5:
            v_j5_rt = rt_b - j5_b
            perp_j5_shaft = v_j5_rt - float(np.dot(v_j5_rt, es_b)) * es_b
            d_j5_shaft_mm = float(np.linalg.norm(perp_j5_shaft)) * 1000.0
            u_tube = perp_j5_shaft / max(1e-9, float(np.linalg.norm(perp_j5_shaft)))

            q5 = _opt1d(lambda v: float(np.linalg.norm(fk_calibrated_chain_body([q1, q2, q3, q4, v, 0])[7][1][:, 2] - u_tube)), -math.pi, math.pi)
            q6 = _opt1d(lambda v: float(np.linalg.norm(fk_calibrated_chain_body([q1, q2, q3, q4, q5, v])[7][1][:, 0] - es_b)), -math.pi, math.pi)

            fb = fk_calibrated_chain_body([q1, q2, q3, q4, q5, q6])
            p6_b, R6_b = fb[7]
            def _in6(p_b: np.ndarray) -> np.ndarray:
                return (R6_b.T @ (p_b - p6_b)) * 1000.0

            rt_6, rl_6, rr_6 = _in6(rt_b), _in6(rl_b), _in6(rr_b)
            es_6 = R6_b.T @ es_b
            sweet_6 = rt_6 - (RACKET_TOP_BALL_TO_SWEETSPOT_M * 1000.0) * es_6

            res["piper_joints_model_deg"] = [round(math.degrees(x), 2) for x in (q1, q2, q3, q4, q5, q6)]
            res["piper_joints_sdk_deg"] = [
                round(math.degrees(q1), 2),
                round(math.degrees(q2) - 2.0, 2),
                round(math.degrees(q3) + 2.0, 2),
                round(math.degrees(q4), 2),
                round(math.degrees(q5), 2),
                round(math.degrees(q6), 2),
            ]
            res["fk_residuals_mm"] = {
                "J3_center": round(float(np.linalg.norm(fb[4][0] - j3_b) * 1000.0), 2),
                "J5_center": round(float(np.linalg.norm(fb[6][0] - j5_b) * 1000.0), 2),
            }
            res["racket_in_link6_mm"] = {
                "R_top_12h": [round(float(x), 2) for x in rt_6],
                "R_left_9h": [round(float(x), 2) for x in rl_6],
                "R_right_3h": [round(float(x), 2) for x in rr_6],
                "true_sweetspot": [round(float(x), 2) for x in sweet_6],
                "j5_to_shaft_standoff_mm": round(d_j5_shaft_mm, 2),
                "racket_head_width_mm": round(float(np.linalg.norm(rr_b - rl_b) * 1000.0), 2),
            }
            if ids_map.get("Clamp") is not None:
                cl_b = to_b(pts[ids_map["Clamp"]])
                res["racket_in_link6_mm"]["Clamp_J6_Top"] = [round(float(x), 2) for x in _in6(cl_b)]
                res["link_lengths_mm"]["J5_to_Clamp"] = round(float(np.linalg.norm(pts[ids_map["Clamp"]] - j5) * 1000.0), 2)
    return res


def load_jsonl_marker_means(path: Path) -> tuple[np.ndarray, list[int], dict[str, Any]]:
    """Load an FZMotion JSONL recording and return mean 3D marker positions (Z-up meters) + link stats."""
    pts_by_id: dict[int, list[list[float]]] = defaultdict(list)
    fids: list[int] = []
    cam_us: list[int] = []
    bcast_us: list[int] = []
    rx_mono: list[float] = []
    for line in path.open("r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        fids.append(int(r.get("FrameId", 0)))
        if "uCameraSyncTime" in r:
            cam_us.append(int(r["uCameraSyncTime"]))
        if "uBroadcastTime" in r:
            bcast_us.append(int(r["uBroadcastTime"]))
        if "_receive_monotonic_s" in r:
            rx_mono.append(float(r["_receive_monotonic_s"]))
        for mk in r.get("markers", []):
            pts_by_id[int(mk["Id"])].append([float(mk.get("X", 0.0)), float(mk.get("Y", 0.0)), float(mk.get("Z", 0.0))])
    mids = sorted(pts_by_id.keys())
    means_fzm_mm = np.array([np.mean(pts_by_id[m], axis=0) for m in mids], dtype=np.float64)
    stds_mm = np.array([np.std(pts_by_id[m], axis=0) for m in mids], dtype=np.float64)
    stats: dict[str, Any] = {
        "source_file": str(path),
        "frames": len(fids),
        "unique_markers": len(mids),
        "median_marker_jitter_mm": round(float(np.median(np.linalg.norm(stds_mm, axis=1))), 3) if len(mids) else None,
    }
    if len(rx_mono) >= 2 and rx_mono[-1] > rx_mono[0]:
        stats["receipt_hz"] = round((len(rx_mono) - 1) / (rx_mono[-1] - rx_mono[0]), 2)
    if len(cam_us) >= 2 and len(bcast_us) == len(cam_us):
        lat_ms = (np.asarray(bcast_us, dtype=np.int64) - np.asarray(cam_us, dtype=np.int64)) / 1000.0
        stats["internal_solve_broadcast_latency_ms_p50_p95_max"] = [
            round(float(np.percentile(lat_ms, 50)), 2),
            round(float(np.percentile(lat_ms, 95)), 2),
            round(float(np.max(lat_ms)), 2),
        ]
    return fzm_mm_to_zup_m(means_fzm_mm), mids, stats


def run_calibrate(jsonl_paths: list[Path], out_json: Path) -> dict[str, Any]:
    poses_out: list[dict[str, Any]] = []
    static_bg_pts: list[np.ndarray] = []

    for idx, p in enumerate(jsonl_paths):
        pts_zup, mids, stats = load_jsonl_marker_means(p)
        ids_map = identify_scene_markers(pts_zup)
        if not ids_map.get("ok"):
            raise RuntimeError(f"Pose {idx + 1} ({p}) marker identification failed: {ids_map}")
        solved = solve_wholebody_pose(pts_zup, ids_map)
        l_sq_info = None
        if ids_map.get("l_square"):
            ls = ids_map["l_square"]
            po, p150, p200 = pts_zup[ls["origin"]], pts_zup[ls["arm150"]], pts_zup[ls["arm200"]]
            l_sq_info = {
                "origin_zup_m": [round(float(x), 5) for x in po],
                "arm150_mm": round(float(np.linalg.norm(p150 - po) * 1000.0), 2),
                "arm200_mm": round(float(np.linalg.norm(p200 - po) * 1000.0), 2),
                "ortho_deg": round(
                    math.degrees(
                        math.acos(
                            np.clip(
                                float(np.dot(p150 - po, p200 - po) / (np.linalg.norm(p150 - po) * np.linalg.norm(p200 - po))),
                                -1.0,
                                1.0,
                            )
                        )
                    ),
                    3,
                ),
            }
        bg_pts = [pts_zup[i] for i in ids_map["unassigned_indices"]]
        if bg_pts:
            static_bg_pts.append(np.asarray(bg_pts, dtype=np.float64))
        poses_out.append(
            {
                "pose_index": idx + 1,
                "capture_stats": stats,
                "l_square": l_sq_info,
                "solved": solved,
                "unassigned_bg_zup_m": [[round(float(x), 4) for x in v] for v in bg_pts],
            }
        )

    # Aggregate multi-pose calibrated averages
    heads = np.array([po["solved"]["head_in_base_mm"] for po in poses_out], dtype=np.float64)
    sweets = np.array([po["solved"]["racket_in_link6_mm"]["true_sweetspot"] for po in poses_out], dtype=np.float64)
    clamps = np.array([po["solved"]["racket_in_link6_mm"]["Clamp_J6_Top"] for po in poses_out], dtype=np.float64)
    l23 = [po["solved"]["link_lengths_mm"]["J2_to_J3"] for po in poses_out]
    l35 = [po["solved"]["link_lengths_mm"]["J3_to_J5"] for po in poses_out]
    j5_st = [po["solved"]["racket_in_link6_mm"]["j5_to_shaft_standoff_mm"] for po in poses_out]
    w_j2 = [po["solved"]["coaxial_widths_mm"]["J2"] for po in poses_out]
    w_j3 = [po["solved"]["coaxial_widths_mm"]["J3"] for po in poses_out]
    w_j5 = [po["solved"]["coaxial_widths_mm"]["J5"] for po in poses_out]

    # Collect static room landmarks (L-square + persistent unassigned background markers from last capture)
    static_mask_zup_m: list[list[float]] = []
    if poses_out[-1]["l_square"] is not None:
        pts_last, _, _ = load_jsonl_marker_means(jsonl_paths[-1])
        id_last = identify_scene_markers(pts_last)
        for i in id_last["l_square"].values():
            static_mask_zup_m.append([round(float(x), 4) for x in pts_last[i]])
        for i in id_last["unassigned_indices"]:
            static_mask_zup_m.append([round(float(x), 4) for x in pts_last[i]])

    calib = {
        "schema": "quadsmash-fzmotion-wholebody-calib-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "fzmotion_to_zup_world": {
            "units_scale": 0.001,
            "axis_map": {"X_w": "+X_fzm", "Y_w": "-Z_fzm", "Z_w": "+Y_fzm"},
            "det": 1,
            "recommended_max_ball_age_ms": 85.0,
            "measured_internal_latency_note": "uBroadcastTime - uCameraSyncTime ≈ 42 ms @ 120 Hz; always predict from uCameraSyncTime!",
        },
        "robot_calibrated_geometry": {
            "num_poses": len(poses_out),
            "go2_head_top_in_base_m": [round(float(x * 1e-3), 5) for x in heads.mean(axis=0)],
            "go2_head_cross_pose_spread_mm": round(float(np.linalg.norm(heads.max(axis=0) - heads.min(axis=0))), 2),
            "piper_coaxial_pair_widths_mm": {
                "J2": round(float(np.mean(w_j2)), 2),
                "J3": round(float(np.mean(w_j3)), 2),
                "J5": round(float(np.mean(w_j5)), 2),
            },
            "piper_link_lengths_mm": {
                "J2_to_J3_measured": round(float(np.mean(l23)), 2),
                "J2_to_J3_cad": 285.03,
                "J3_to_J5_measured": round(float(np.mean(l35)), 2),
                "J3_to_J5_cad": 251.71,
            },
            "racket_tool_offset_calibrated_m": [round(float(x * 1e-3), 5) for x in sweets.mean(axis=0)],
            "racket_tool_offset_cad_m": [0.45, 0.0, 0.04],
            "racket_tool_delta_vs_cad_mm": [
                round(float(sweets.mean(axis=0)[0] - 450.0), 2),
                round(float(sweets.mean(axis=0)[1] - 0.0), 2),
                round(float(sweets.mean(axis=0)[2] - 40.0), 2),
            ],
            "j5_to_shaft_standoff_mm": round(float(np.mean(j5_st)), 2),
            "clamp_j6_top_in_link6_m": [round(float(x * 1e-3), 5) for x in clamps.mean(axis=0)],
        },
        "static_background_mask_zup_m": static_mask_zup_m,
        "poses": poses_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(calib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return calib


def transform_fzm_world_to_target_frame(
    pos_w: np.ndarray,
    *,
    origin_xy_m: tuple[float, float],
    origin_yaw_rad: float,
    home_xy_m: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Transform a 3D point from FZMotion Z-up world frame into `launch_origin` or `court` frame.

    Rotates around +Z by `-origin_yaw_rad` after subtracting `(origin_x, origin_y, 0)`, then adds
    `(home_x, home_y, 0)` (which is `(0, 0)` for `launch_origin` and `COURT_HOME_XY` for `court`).
    """
    p = np.asarray(pos_w, dtype=np.float64).reshape(3)
    dx = p[0] - float(origin_xy_m[0])
    dy = p[1] - float(origin_xy_m[1])
    c, s = math.cos(-float(origin_yaw_rad)), math.sin(-float(origin_yaw_rad))
    return np.array(
        [
            c * dx - s * dy + float(home_xy_m[0]),
            s * dx + c * dy + float(home_xy_m[1]),
            p[2],
        ],
        dtype=np.float64,
    )


def _extract_fzm_capture_latency_s(record: dict[str, Any], default_latency_s: float = 0.04203) -> float:
    """Extract per-frame FZMotion camera-to-broadcast latency (s) without hiding it in wall stamps."""
    if "uBroadcastTime" in record and "uCameraSyncTime" in record:
        try:
            dt_us = int(record["uBroadcastTime"]) - int(record["uCameraSyncTime"])
            if 0 <= dt_us <= 250_000:
                return float(dt_us) * 1e-6
        except Exception:
            pass
    return float(default_latency_s)


class OnlineShuttleExtractor:
    """Extracts a single flying shuttlecock centroid from unassigned FZMotion markers.

    Handles four real-arena hazards:
      1. Launcher chassis / tripod static reflections not in `fzmotion_wholebody_calib_v1.json`
         (auto-masked after lingering in the same 10 cm voxel for >= 30 frames / ~0.25 s).
      2. Badminton net markers & swaying top net cord (`net_mask_pts` with sway-tolerant 0.16 m
         sphere + optional top-cord cylinder exclusion so net vibration NEVER triggers Go2!).
      3. Multi-strip / wrapped-cork shuttlecock markers splitting into 2–4 nearby points (clustered
         within 9.5 cm into one stable centroid so velocity estimation has zero strip-flicker spikes).
      4. Single-frame robot-topology flicker during jump/swing (falls back to masking last known
         robot marker cloud) + optional `min_ball_speed_mps` gate for manual feeding so waving a
         shuttlecock slowly in hand never falsely arms Go2 countdown.
    """

    def __init__(
        self,
        *,
        initial_bg_mask: np.ndarray | None = None,
        net_mask_pts: np.ndarray | None = None,
        net_cord_segment: tuple[np.ndarray, np.ndarray] | None = None,
        static_radius_m: float = 0.09,
        net_radius_m: float = 0.16,
        net_cord_radius_m: float = 0.12,
        cluster_radius_m: float = 0.095,
        min_z_m: float = 0.35,
        auto_static_frames: int = 30,
        min_ball_speed_mps: float = 0.0,
    ) -> None:
        self.static_pts: list[np.ndarray] = []
        if initial_bg_mask is not None and len(initial_bg_mask) > 0:
            for pt in np.asarray(initial_bg_mask, dtype=np.float64).reshape(-1, 3):
                self.static_pts.append(pt.copy())
        self.net_pts: list[np.ndarray] = []
        if net_mask_pts is not None and len(net_mask_pts) > 0:
            for pt in np.asarray(net_mask_pts, dtype=np.float64).reshape(-1, 3):
                self.net_pts.append(pt.copy())
        self.net_cord_segment: tuple[np.ndarray, np.ndarray] | None = None
        if net_cord_segment is not None:
            a, b = net_cord_segment
            self.net_cord_segment = (
                np.asarray(a, dtype=np.float64).reshape(3).copy(),
                np.asarray(b, dtype=np.float64).reshape(3).copy(),
            )
        self.static_radius_m = float(static_radius_m)
        self.net_radius_m = float(net_radius_m)
        self.net_cord_radius_m = float(net_cord_radius_m)
        self.cluster_radius_m = float(cluster_radius_m)
        self.min_z_m = float(min_z_m)
        self.auto_static_frames = int(auto_static_frames)
        self.min_ball_speed_mps = float(min_ball_speed_mps)
        self._voxels: dict[tuple[int, int, int], list[Any]] = {}
        self._last_ball: np.ndarray | None = None
        self._last_ball_t: float | None = None
        self._last_robot_pts: np.ndarray | None = None

    def _is_net_masked(self, pt: np.ndarray) -> bool:
        if self.net_pts:
            arr = np.asarray(self.net_pts, dtype=np.float64)
            if float(np.min(np.linalg.norm(arr - pt[None, :], axis=1))) <= self.net_radius_m:
                return True
        if self.net_cord_segment is not None:
            a, b = self.net_cord_segment
            ab = b - a
            ab2 = float(np.dot(ab, ab))
            if ab2 > 1e-6:
                u = float(np.clip(np.dot(pt - a, ab) / ab2, 0.0, 1.0))
                closest = a + u * ab
                if float(np.linalg.norm(pt - closest)) <= self.net_cord_radius_m:
                    return True
        return False

    def _is_static(self, pt: np.ndarray) -> bool:
        if self._is_net_masked(pt):
            return True
        if not self.static_pts:
            return False
        arr = np.asarray(self.static_pts, dtype=np.float64)
        return bool(np.min(np.linalg.norm(arr - pt[None, :], axis=1)) <= self.static_radius_m)

    def _cluster(self, pts: np.ndarray) -> np.ndarray:
        n = len(pts)
        if n <= 1:
            return pts
        vis = np.zeros(n, dtype=bool)
        out: list[np.ndarray] = []
        for i in range(n):
            if vis[i]:
                continue
            q = [i]
            vis[i] = True
            mem = [i]
            while q:
                cur = q.pop()
                d = np.linalg.norm(pts - pts[cur], axis=1)
                for j in np.where((~vis) & (d <= self.cluster_radius_m))[0]:
                    vis[int(j)] = True
                    q.append(int(j))
                    mem.append(int(j))
            out.append(np.mean(pts[mem], axis=0))
        return np.asarray(out, dtype=np.float64)

    def extract(
        self,
        pts_zup: np.ndarray,
        ids_map: dict[str, Any],
        now_s: float,
    ) -> np.ndarray | None:
        pts = np.asarray(pts_zup, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return None

        if ids_map.get("ok"):
            unassigned_set = set(ids_map.get("unassigned_indices", []))
            robot_idx = [i for i in range(len(pts)) if i not in unassigned_set]
            if robot_idx and not ids_map.get("partial_chain", False):
                self._last_robot_pts = pts[robot_idx].copy()
            cand_pts = pts[sorted(unassigned_set)] if unassigned_set else np.zeros((0, 3), dtype=np.float64)
            if len(cand_pts) > 0 and ids_map.get("partial_chain", False) and self._last_robot_pts is not None:
                d_rob = np.min(np.linalg.norm(cand_pts[:, None, :] - self._last_robot_pts[None, :, :], axis=2), axis=1)
                cand_pts = cand_pts[d_rob > 0.24]
        elif self._last_robot_pts is not None:
            # Fallback during single-frame robot marker flicker: exclude points near last robot cloud
            # (0.38 m guards fast mid-air racket whip so racket markers NEVER impersonate a ball!)
            d_rob = np.min(np.linalg.norm(pts[:, None, :] - self._last_robot_pts[None, :, :], axis=2), axis=1)
            cand_pts = pts[d_rob > 0.38]
        else:
            return None

        if len(cand_pts) == 0:
            return None

        # Update online static voxel learner on unassigned points (catches launcher/tripod reflections!)
        for pt in cand_pts:
            if self._is_static(pt):
                continue
            key = (int(round(pt[0] / 0.10)), int(round(pt[1] / 0.10)), int(round(pt[2] / 0.10)))
            entry = self._voxels.get(key)
            if entry is None:
                self._voxels[key] = [1, pt.copy()]
            else:
                entry[0] += 1
                entry[1] = entry[1] + (pt - entry[1]) / entry[0]
                if entry[0] == self.auto_static_frames:
                    self.static_pts.append(entry[1].copy())

        dyn = [p for p in cand_pts if p[2] >= self.min_z_m and not self._is_static(p)]
        if not dyn:
            return None

        clusters = self._cluster(np.asarray(dyn, dtype=np.float64))
        chosen: np.ndarray
        if self._last_ball is not None and self._last_ball_t is not None and 0.0 < (now_s - self._last_ball_t) <= 0.22:
            dists = np.linalg.norm(clusters - self._last_ball[None, :], axis=1)
            best_i = int(np.argmin(dists))
            if float(dists[best_i]) <= 0.65:
                chosen = clusters[best_i]
            else:
                chosen = clusters[int(np.argmax(clusters[:, 2]))]
        else:
            chosen = clusters[int(np.argmax(clusters[:, 2]))]

        prev_ball = self._last_ball
        prev_t = self._last_ball_t
        self._last_ball = chosen.copy()
        self._last_ball_t = float(now_s)

        if self.min_ball_speed_mps > 0.0:
            if prev_ball is None or prev_t is None:
                return None
            dt = float(now_s) - prev_t
            if dt <= 1e-4 or dt > 0.22:
                return None
            speed = float(np.linalg.norm(chosen - prev_ball)) / dt
            if speed < self.min_ball_speed_mps:
                return None
        return chosen


def load_net_mask_json(net_mask_json: Path | None) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None, float]:
    """Load net marker cloud & top-cord endpoints from `calibrate-net` JSON if present."""
    if net_mask_json is None or not net_mask_json.exists():
        return np.zeros((0, 3), dtype=np.float64), None, 0.16
    data = json.loads(net_mask_json.read_text(encoding="utf-8"))
    pts_raw = data.get("net_markers_zup_m", [])
    pts = np.asarray(pts_raw, dtype=np.float64).reshape(-1, 3) if pts_raw else np.zeros((0, 3), dtype=np.float64)
    seg = None
    ep = data.get("net_cord_endpoints_m")
    if isinstance(ep, list) and len(ep) == 2:
        seg = (np.asarray(ep[0], dtype=np.float64).reshape(3), np.asarray(ep[1], dtype=np.float64).reshape(3))
    rad = float(data.get("mask_radius_m", 0.16))
    return pts, seg, rad


def run_track_stdin(
    *,
    calib_json: Path | None,
    udp_out: str | None,
    mocap_udp_out: str | None = None,
    net_mask_json: Path | None = None,
    min_ball_speed_mps: float = 0.0,
    frame_mode: str = "launch_origin",
    origin_xy_override: tuple[float, float] | None = None,
    origin_yaw_deg_override: float | None = None,
    default_capture_latency_s: float = 0.04203,
    print_hz: float = 2.0,
) -> None:
    """Consume live JSONL frames from `mocap_raw_receiver.py`, transform coordinates & stream UDP.

    P0 Fixes enforced:
      1. NEVER subtracts 42 ms from `stamp` alone (which `ClockSyncTracker` absorbs into clock skew!).
         Always sends unsubtracted `t_send_epoch_s = time.time()` PLUS explicit per-frame
         `capture_latency_s = (uBroadcastTime - uCameraSyncTime) * 1e-6` (~42.03 ms).
      2. Transforms FZMotion world Z-up coordinates into `launch_origin` (`Go2` starts at `(0,0)`
         facing `+X`), `court` (`Go2` starts at `COURT_HOME_XY=(-0.50, 0.00)` facing `+X`), or
         `fzm_world` before broadcasting.
      3. Supports simultaneous `--mocap-udp-out <host:15556>` (`quadsmash-mocap-frame-v1` carrying
         Go2_Base + Racket_Head + Shuttlecock) and `--udp-out <host:15555>` (`ball_state`).
    """
    bg_mask = np.zeros((0, 3), dtype=np.float64)
    if calib_json is not None and calib_json.exists():
        c = json.loads(calib_json.read_text(encoding="utf-8"))
        bg_list = c.get("static_background_mask_zup_m", [])
        if bg_list:
            bg_mask = np.asarray(bg_list, dtype=np.float64).reshape(-1, 3)

    sock = None
    addr = None
    if udp_out:
        host, port_s = udp_out.rsplit(":", 1)
        addr = (host, int(port_s))
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    mocap_pub: MocapUdpPublisher | None = None
    if mocap_udp_out:
        mhost, mport_s = mocap_udp_out.rsplit(":", 1)
        mocap_pub = MocapUdpPublisher(
            mhost,
            int(mport_s),
            coord_cfg=MocapCoordConfig(axis_convention="z_up", unit_scale=1.0),
            mocap_fps=120.0,
        )

    home_xy = COURT_HOME_XY if frame_mode == "court" else (0.0, 0.0)
    origin_xy: tuple[float, float] | None = origin_xy_override
    origin_yaw_rad: float | None = (
        math.radians(float(origin_yaw_deg_override)) if origin_yaw_deg_override is not None else None
    )
    if frame_mode == "fzm_world":
        origin_xy = (0.0, 0.0)
        origin_yaw_rad = 0.0

    net_pts, net_seg, net_rad = load_net_mask_json(net_mask_json)
    last_print = 0.0
    seq = 0
    t_stream0 = time.monotonic()
    shuttle_extractor = OnlineShuttleExtractor(
        initial_bg_mask=bg_mask,
        net_mask_pts=net_pts,
        net_cord_segment=net_seg,
        net_radius_m=net_rad,
        min_ball_speed_mps=float(min_ball_speed_mps),
    )

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            mks = r.get("markers", [])
            if not mks:
                continue
            pts_raw = np.array(
                [[float(m.get("X", 0.0)), float(m.get("Y", 0.0)), float(m.get("Z", 0.0))] for m in mks],
                dtype=np.float64,
            )
            pts_zup = fzm_mm_to_zup_m(pts_raw)
            ids_map = identify_scene_markers(pts_zup)
            now = time.monotonic()
            cap_lat_s = _extract_fzm_capture_latency_s(r, default_latency_s=default_capture_latency_s)
            t_cam_s = (
                float(int(r["uCameraSyncTime"])) * 1e-6
                if "uCameraSyncTime" in r
                else (now - t_stream0 - cap_lat_s)
            )
            sol = solve_wholebody_pose(pts_zup, ids_map, solve_arm_ik=False) if ids_map.get("ok") else None

            if sol is not None and (origin_xy is None or origin_yaw_rad is None):
                bp0 = sol["base_pos_zup_m"]
                if origin_xy is None:
                    origin_xy = (float(bp0[0]), float(bp0[1]))
                if origin_yaw_rad is None:
                    origin_yaw_rad = math.radians(float(sol["base_yaw_deg"]))

            eff_ox_oy = (0.0, 0.0) if origin_xy is None else origin_xy
            eff_yaw = 0.0 if origin_yaw_rad is None else origin_yaw_rad
            Rz_inv = _rot_xyz_rad(0.0, 0.0, -eff_yaw)

            # Extract flying shuttlecock centroid using crystal uCameraSyncTime (immune to Wi-Fi TCP burst jitter!)
            ball_pt_w = shuttle_extractor.extract(pts_zup, ids_map, t_cam_s)

            ball_pt_out = (
                transform_fzm_world_to_target_frame(
                    ball_pt_w, origin_xy_m=eff_ox_oy, origin_yaw_rad=eff_yaw, home_xy_m=home_xy
                )
                if ball_pt_w is not None
                else None
            )

            now_epoch = time.time()
            if ball_pt_out is not None and sock is not None and addr is not None:
                seq += 1
                payload = {
                    "type": "ball_state",
                    "seq": seq,
                    "pos": [round(float(x), 5) for x in ball_pt_out],
                    "stamp": round(now_epoch, 6),
                    "t_mocap_s": round(t_cam_s, 6),
                    "t_send_epoch_s": round(now_epoch, 6),
                    "capture_latency_s": round(cap_lat_s, 6),
                    "coord_frame": frame_mode,
                }
                sock.sendto(json.dumps(payload, separators=(",", ":")).encode("utf-8"), addr)

            if mocap_pub is not None:
                go2_valid = sol is not None
                go2_pos_out = None
                go2_quat_out = None
                rkt_valid = False
                rkt_pos_out = None
                rkt_quat_out = None
                if sol is not None:
                    go2_pos_out = transform_fzm_world_to_target_frame(
                        np.asarray(sol["base_pos_zup_m"], dtype=np.float64),
                        origin_xy_m=eff_ox_oy,
                        origin_yaw_rad=eff_yaw,
                        home_xy_m=home_xy,
                    )
                    R_base_w = _rot_xyz_rad(
                        math.radians(float(sol.get("base_roll_deg", 0.0))),
                        math.radians(float(sol.get("base_pitch_deg", 0.0))),
                        math.radians(float(sol["base_yaw_deg"])),
                    )
                    go2_quat_out = _rotmat_to_quat_wxyz(Rz_inv @ R_base_w)
                    if "sweetspot_zup_m" in sol and "racket_normal_zup" in sol and "racket_shaft_zup" in sol:
                        rkt_valid = True
                        rkt_pos_out = transform_fzm_world_to_target_frame(
                            np.asarray(sol["sweetspot_zup_m"], dtype=np.float64),
                            origin_xy_m=eff_ox_oy,
                            origin_yaw_rad=eff_yaw,
                            home_xy_m=home_xy,
                        )
                        ex = Rz_inv @ np.asarray(sol["racket_normal_zup"], dtype=np.float64)
                        ez = Rz_inv @ np.asarray(sol["racket_shaft_zup"], dtype=np.float64)
                        ex /= max(1e-9, float(np.linalg.norm(ex)))
                        ez = ez - float(np.dot(ez, ex)) * ex
                        ez /= max(1e-9, float(np.linalg.norm(ez)))
                        # Stabilize 3-marker racket normal sign across vertical 75-90 deg smash postures
                        prev_ex = getattr(shuttle_extractor, "_prev_rkt_ex", None)
                        prev_ex_t = float(getattr(shuttle_extractor, "_prev_rkt_t", -99.0))
                        if prev_ex is not None and 0.0 < (t_cam_s - prev_ex_t) <= 0.065:
                            if float(np.dot(ex, prev_ex)) < -0.25:
                                ex = -ex
                        setattr(shuttle_extractor, "_prev_rkt_ex", ex.copy())
                        setattr(shuttle_extractor, "_prev_rkt_t", float(t_cam_s))
                        ey = np.cross(ez, ex)
                        ey /= max(1e-9, float(np.linalg.norm(ey)))
                        rkt_quat_out = _rotmat_to_quat_wxyz(np.column_stack([ex, ey, ez]))

                mocap_pub.publish_raw_frame(
                    frame_id=int(r.get("FrameId", 0)),
                    t_mocap_s=t_cam_s,
                    quat_order="wxyz",
                    go2_valid=go2_valid,
                    go2_pos_raw=go2_pos_out,
                    go2_quat_raw=go2_quat_out,
                    go2_n_markers=len(ids_map.get("feet", [])) + 3 if go2_valid else 0,
                    racket_valid=rkt_valid,
                    racket_pos_raw=rkt_pos_out,
                    racket_quat_raw=rkt_quat_out,
                    racket_n_markers=3 if rkt_valid else 0,
                    shuttle_valid=(ball_pt_out is not None),
                    shuttle_pos_raw=ball_pt_out,
                    capture_latency_s=cap_lat_s,
                    coord_frame=frame_mode,
                )

            if now - last_print >= (1.0 / max(0.2, print_hz)):
                last_print = now
                if sol is not None:
                    bp = transform_fzm_world_to_target_frame(
                        np.asarray(sol["base_pos_zup_m"], dtype=np.float64),
                        origin_xy_m=eff_ox_oy,
                        origin_yaw_rad=eff_yaw,
                        home_xy_m=home_xy,
                    )
                    sw_str = (
                        f"({rkt_pos_out[0]:+.3f},{rkt_pos_out[1]:+.3f},{rkt_pos_out[2]:+.3f})m"
                        if (mocap_pub is not None and rkt_pos_out is not None)
                        else (
                            str(np.round(
                                transform_fzm_world_to_target_frame(
                                    np.asarray(sol["sweetspot_zup_m"], dtype=np.float64),
                                    origin_xy_m=eff_ox_oy,
                                    origin_yaw_rad=eff_yaw,
                                    home_xy_m=home_xy,
                                ), 3
                            ).tolist()) if "sweetspot_zup_m" in sol else "None"
                        )
                    )
                    print(
                        f"[FZM-LIVE:{frame_mode}] fid={r.get('FrameId')} lat={cap_lat_s*1000:.1f}ms | "
                        f"Go2=({bp[0]:+.3f},{bp[1]:+.3f},{bp[2]:+.3f})m "
                        f"yaw={math.degrees(math.radians(float(sol['base_yaw_deg'])) - eff_yaw):+.1f}deg | "
                        f"sweet={sw_str} | "
                        f"ball={np.round(ball_pt_out,3).tolist() if ball_pt_out is not None else None}",
                        flush=True,
                    )
                else:
                    print(
                        f"[FZM-LIVE:{frame_mode}] fid={r.get('FrameId')} | markers={len(pts_zup)} | status={ids_map.get('reason')}",
                        flush=True,
                    )
    finally:
        if sock is not None:
            sock.close()
        if mocap_pub is not None:
            mocap_pub.close()


def _wrap_deg_180(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _rot_xyz_rad(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _extract_mocap_features(pts_zup: np.ndarray, ids_map: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical 3D ground-truth features (meters, Z-up world) from identified markers."""
    j2_L, j2_R = pts_zup[ids_map["J2_L"]], pts_zup[ids_map["J2_R"]]
    j3_L, j3_R = pts_zup[ids_map["J3_L"]], pts_zup[ids_map["J3_R"]]
    j5_L, j5_R = pts_zup[ids_map["J5_L"]], pts_zup[ids_map["J5_R"]]
    j2 = 0.5 * (j2_L + j2_R)
    j3 = 0.5 * (j3_L + j3_R)
    j5 = 0.5 * (j5_L + j5_R)
    hd = pts_zup[ids_map["Head"]]
    feet = {k: pts_zup[idx].tolist() for k, idx in sorted(ids_map["feet"].items())}
    out: dict[str, Any] = {
        "J2_mid": j2.tolist(),
        "J3_mid": j3.tolist(),
        "J5_mid": j5.tolist(),
        "J2_axis": ((j2_L - j2_R) / max(1e-9, float(np.linalg.norm(j2_L - j2_R)))).tolist(),
        "J5_axis": ((j5_L - j5_R) / max(1e-9, float(np.linalg.norm(j5_L - j5_R)))).tolist(),
        "Head": hd.tolist(),
        "feet": feet,
    }
    if ids_map.get("Clamp") is not None:
        out["Clamp"] = pts_zup[ids_map["Clamp"]].tolist()
    rkt = ids_map.get("racket")
    if rkt is not None:
        rt, rl, rr = pts_zup[rkt["R_top"]], pts_zup[rkt["R_L"]], pts_zup[rkt["R_R"]]
        rmid = 0.5 * (rl + rr)
        es = rt - rmid
        es = es / max(1e-9, float(np.linalg.norm(es)))
        ew = rr - rl
        ew = ew - float(np.dot(ew, es)) * es
        ew = ew / max(1e-9, float(np.linalg.norm(ew)))
        en = np.cross(ew, es)
        # Ensure normal points along J5 -> shaft (same side as link6 +Z / CAD +normal)
        v_j5_rt = rt - j5
        perp = v_j5_rt - float(np.dot(v_j5_rt, es)) * es
        if float(np.dot(en, perp)) < 0.0:
            en = -en
            ew = -ew
        sweet = rt - RACKET_TOP_BALL_TO_SWEETSPOT_M * es
        out["racket"] = {
            "R_top": rt.tolist(),
            "R_L": rl.tolist(),
            "R_R": rr.tolist(),
            "sweetspot": sweet.tolist(),
            "e_shaft": es.tolist(),
            "e_width": ew.tolist(),
            "e_normal": en.tolist(),
        }
    return out


def _eval_forward_pose(
    snap: dict[str, Any],
    *,
    mount_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    piper_zero_offset_deg: np.ndarray,
    racket_tool_offset_m: np.ndarray,
    racket_rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, Any]:
    """Evaluate end-to-end Go2 IMU + MountPlate RPY + PiPER Encoder FK against FZMotion 3D ground truth."""
    feat = snap["mocap_features"]
    hw = snap["hardware_probe"]
    grav_b = np.asarray(hw["gravity_b"], dtype=np.float64).reshape(3)
    grav_b = grav_b / max(1e-9, float(np.linalg.norm(grav_b)))

    j2_w = np.asarray(feat["J2_mid"], dtype=np.float64)
    hd_w = np.asarray(feat["Head"], dtype=np.float64)
    yaw_head = math.atan2(float(hd_w[1] - j2_w[1]), float(hd_w[0] - j2_w[0]))
    R_wb = rotmat_from_gravity_and_yaw(grav_b, yaw_head)
    base_pos_w = j2_w - R_wb @ _CAD_J2_IN_BASE_M

    # Calibrated MountPlate + Orin + 6061 Aluminum Box orientation offset on Go2 curved back shell
    R_mount = _rot_xyz_rad(
        math.radians(mount_rpy_deg[0]),
        math.radians(mount_rpy_deg[1]),
        math.radians(mount_rpy_deg[2]),
    )
    q_sdk_deg = np.asarray(hw["piper"]["q_sdk_deg"], dtype=np.float64).reshape(6)
    q_model_rad = np.deg2rad(q_sdk_deg + np.asarray(piper_zero_offset_deg, dtype=np.float64).reshape(6))
    fb = fk_calibrated_chain_body(q_model_rad)

    def _xform_arm(p_b: np.ndarray) -> np.ndarray:
        return base_pos_w + R_wb @ (_CAD_J2_IN_BASE_M + R_mount @ (p_b - _CAD_J2_IN_BASE_M))

    j3_fk_w = _xform_arm(fb[4][0])
    j5_fk_w = _xform_arm(fb[6][0])
    p6_w = _xform_arm(fb[7][0])
    R6_w = R_wb @ R_mount @ fb[7][1]

    # Calibrated racket sweet-spot & frame from link6
    R_tool_nom = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    R_tool_corr = _rot_xyz_rad(
        math.radians(racket_rot_deg[0]),
        math.radians(racket_rot_deg[1]),
        math.radians(racket_rot_deg[2]),
    )
    R_rkt_w = R6_w @ R_tool_nom @ R_tool_corr
    sweet_fk_w = p6_w + R6_w @ np.asarray(racket_tool_offset_m, dtype=np.float64).reshape(3)
    shaft_fk_w = R_rkt_w[:, 2]
    norm_fk_w = R_rkt_w[:, 0]

    j3_err_mm = float(np.linalg.norm(j3_fk_w - np.asarray(feat["J3_mid"])) * 1000.0)
    j5_err_mm = float(np.linalg.norm(j5_fk_w - np.asarray(feat["J5_mid"])) * 1000.0)

    # Go2 Leg FK base height estimate vs Mocap base_z
    q_leg_quad = go2_sdk_to_quad_legs(np.asarray(hw["go2_q_sdk_rad"], dtype=np.float64))
    foot_pos_b, _ = go2_leg_fk_and_jac(q_leg_quad)
    foot_lvl_z = (foot_pos_b @ R_wb.T)[:, 2]
    fk_base_z_m = float(-np.min(foot_lvl_z) + 0.022)

    out: dict[str, Any] = {
        "base_pos_w": base_pos_w.tolist(),
        "base_z_mocap_mm": round(float(base_pos_w[2] * 1000.0), 2),
        "base_z_leg_fk_mm": round(fk_base_z_m * 1000.0, 2),
        "base_z_diff_mm": round(float((base_pos_w[2] - fk_base_z_m) * 1000.0), 2),
        "j3_err_mm": round(j3_err_mm, 2),
        "j5_err_mm": round(j5_err_mm, 2),
        "head_in_base_mm": [round(float(x * 1000.0), 2) for x in (R_wb.T @ (hd_w - base_pos_w))],
    }
    if "racket" in feat:
        rk = feat["racket"]
        sw_m = np.asarray(rk["sweetspot"], dtype=np.float64)
        es_m = np.asarray(rk["e_shaft"], dtype=np.float64)
        en_m = np.asarray(rk["e_normal"], dtype=np.float64)
        sw_err_mm = float(np.linalg.norm(sweet_fk_w - sw_m) * 1000.0)
        shaft_ang_deg = math.degrees(math.acos(np.clip(float(np.dot(shaft_fk_w, es_m)), -1.0, 1.0)))
        norm_ang_deg = math.degrees(math.acos(np.clip(abs(float(np.dot(norm_fk_w, en_m))), -1.0, 1.0)))
        sw_in_6_mm = (R6_w.T @ (sw_m - p6_w)) * 1000.0
        out["sweetspot_err_mm"] = round(sw_err_mm, 2)
        out["shaft_ang_err_deg"] = round(shaft_ang_deg, 2)
        out["face_normal_ang_err_deg"] = round(norm_ang_deg, 2)
        out["measured_sweetspot_in_link6_mm"] = [round(float(x), 2) for x in sw_in_6_mm]
    return out


def run_pair_snapshot(
    *,
    label: str,
    go2_iface: str,
    piper_can: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Capture 100% READ-ONLY synchronized snapshot of FZMotion (stdin JSONL) + Go2 LowState + PiPER Encoders."""
    from sim2real_test.real_robot_test_runner import run_probe_hardware

    # 1. Read live FZMotion JSONL frames from stdin (typically piped from mocap_raw_receiver.py --seconds 2.0)
    pts_by_id: dict[int, list[list[float]]] = defaultdict(list)
    fids: list[int] = []
    cam_us: list[int] = []
    bcast_us: list[int] = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        fids.append(int(r.get("FrameId", 0)))
        if "uCameraSyncTime" in r:
            cam_us.append(int(r["uCameraSyncTime"]))
        if "uBroadcastTime" in r:
            bcast_us.append(int(r["uBroadcastTime"]))
        for mk in r.get("markers", []):
            pts_by_id[int(mk["Id"])].append([float(mk.get("X", 0.0)), float(mk.get("Y", 0.0)), float(mk.get("Z", 0.0))])

    if not fids:
        raise RuntimeError("No FZMotion JSONL frames received on stdin; check SSH tunnel & mocap_raw_receiver.py!")

    # 2. Read-only hardware probe (Go2 rt/lowstate + PiPER GetArmJointMsgs, ZERO actuation!)
    hw = run_probe_hardware(go2_iface=go2_iface, piper_can=piper_can)
    if hw.get("piper", {}).get("status") != "connected":
        raise RuntimeError(f"PiPER read-only probe failed: {hw.get('piper')}")

    mids = sorted(pts_by_id.keys())
    means_fzm_mm = np.array([np.mean(pts_by_id[m], axis=0) for m in mids], dtype=np.float64)
    pts_zup = fzm_mm_to_zup_m(means_fzm_mm)
    ids_map = identify_scene_markers(pts_zup)
    if not ids_map.get("ok"):
        raise RuntimeError(f"Failed to identify 15 robot markers in FZMotion frame: {ids_map}")

    solved = solve_wholebody_pose(pts_zup, ids_map)
    feat = _extract_mocap_features(pts_zup, ids_map)

    ts = time.strftime("%Y%m%d_%H%M%S")
    snap: dict[str, Any] = {
        "schema": "quadsmash-fzmotion-paired-snapshot-v1",
        "timestamp": ts,
        "label": str(label),
        "mocap_frames": len(fids),
        "mocap_solved": solved,
        "mocap_features": feat,
        "hardware_probe": hw,
    }

    # Immediate nominal S-V1.9-0 + CAD audit!
    nom_offset = np.array([0.0, 2.0, -2.0, 0.0, 0.0, 0.0], dtype=np.float64)
    nom_eval = _eval_forward_pose(
        snap,
        mount_rpy_deg=(0.0, 0.0, 0.0),
        piper_zero_offset_deg=nom_offset,
        racket_tool_offset_m=np.array([0.45, 0.0, 0.04], dtype=np.float64),
    )
    snap["nominal_cad_eval"] = nom_eval

    # Raw joint-by-joint comparison: Mocap-solved SDK deg vs Live PiPER Encoder SDK deg
    enc_sdk = np.asarray(hw["piper"]["q_sdk_deg"], dtype=np.float64)
    moc_sdk = np.asarray(solved.get("piper_joints_sdk_deg", [0.0] * 6), dtype=np.float64)
    delta_sdk = [_wrap_deg_180(float(moc_sdk[i] - enc_sdk[i])) for i in range(6)]
    snap["mocap_minus_encoder_sdk_deg"] = [round(x, 2) for x in delta_sdk]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{ts}_{label}.json"
    out_file.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    snap["saved_file"] = str(out_file)
    return snap


RECOMMENDED_16_POSE_CALIB_PLAN: list[dict[str, Any]] = [
    {"id": "P01_stand_ready",       "go2": "stand", "q_sdk_deg": [  0.0,  48.0, -138.0,   0.0, -50.0,   0.0], "note": "基准正中预备"},
    {"id": "P02_stand_high_smash",  "go2": "stand", "q_sdk_deg": [  0.0,  86.0, -108.0,   0.0, -20.0,   0.0], "note": "正中跳杀高点"},
    {"id": "P03_stand_backswing",   "go2": "stand", "q_sdk_deg": [  0.0,  58.0, -155.0,   0.0, -58.0,   0.0], "note": "正中引拍后仰"},
    {"id": "P04_stand_followthru",  "go2": "stand", "q_sdk_deg": [  0.0, 100.0,  -95.0,   0.0,  15.0,   0.0], "note": "正中随挥前压"},
    {"id": "P05_stand_j1_left30",   "go2": "stand", "q_sdk_deg": [ 30.0,  68.0, -125.0,   0.0, -35.0,   0.0], "note": "左偏正手斜击 (J1+)"},
    {"id": "P06_stand_j1_right30",  "go2": "stand", "q_sdk_deg": [-30.0,  68.0, -125.0,   0.0, -35.0,   0.0], "note": "右偏反手斜击 (J1-)"},
    {"id": "P07_stand_j1_left45",   "go2": "stand", "q_sdk_deg": [ 45.0,  80.0, -115.0,  15.0, -25.0,  20.0], "note": "大左角+J4/J6耦合"},
    {"id": "P08_stand_j1_right45",  "go2": "stand", "q_sdk_deg": [-45.0,  80.0, -115.0, -15.0, -25.0, -20.0], "note": "大右角+J4/J6耦合"},
    {"id": "P09_stand_j4_plus40",   "go2": "stand", "q_sdk_deg": [ 10.0,  75.0, -120.0,  40.0, -30.0,   0.0], "note": "解耦 J4 正转"},
    {"id": "P10_stand_j4_minus40",  "go2": "stand", "q_sdk_deg": [-10.0,  75.0, -120.0, -40.0, -30.0,   0.0], "note": "解耦 J4 反转"},
    {"id": "P11_stand_j6_plus50",   "go2": "stand", "q_sdk_deg": [  0.0,  72.0, -128.0,   0.0, -35.0,  50.0], "note": "解耦 J6 拍面正旋"},
    {"id": "P12_stand_j6_minus50",  "go2": "stand", "q_sdk_deg": [  0.0,  72.0, -128.0,   0.0, -35.0, -50.0], "note": "解耦 J6 拍面反旋"},
    {"id": "P13_stand_j5_up35",     "go2": "stand", "q_sdk_deg": [  0.0,  90.0, -155.0,   0.0,  35.0,   0.0], "note": "高位 J5 抬头解耦"},
    {"id": "P14_stand_j4_j6_cross", "go2": "stand", "q_sdk_deg": [ 20.0,  62.0, -135.0,  35.0, -40.0, -45.0], "note": "J4+/J6- 反向交叉"},
    {"id": "P15_lying_high_up",     "go2": "lying", "q_sdk_deg": [ -5.0,  96.0, -165.0,  10.0,  35.0,  30.0], "note": "趴姿高举交叉验证"},
    {"id": "P16_lying_mid_left",    "go2": "lying", "q_sdk_deg": [ 25.0,  64.0, -132.0, -25.0, -42.0, -35.0], "note": "趴姿左斜交叉验证"},
]


def _fit_joint_calib_params(
    snaps: list[dict[str, Any]],
) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, tuple[float, float, float], float]:
    """Fit `(mount_rpy_deg, piper_zero_offset_deg, tool_offset_m, racket_rot_deg, j6_init)` on `snaps`."""
    j6_diffs = [_wrap_deg_180(float(s["mocap_minus_encoder_sdk_deg"][5])) for s in snaps]
    j6_init = 180.0 if abs(float(np.median(j6_diffs))) > 90.0 else 0.0

    x = np.array([0.0, -3.0, 2.0, 2.0, -2.0, 0.0, 0.0, j6_init, 450.0, 0.0, 40.0], dtype=np.float64)

    def _loss(p: np.ndarray) -> float:
        mrpy = (float(p[0]), float(p[1]), float(p[2]))
        off = np.array([0.0, p[3], p[4], p[5], p[6], p[7]], dtype=np.float64)
        tool_m = p[8:11] * 1e-3
        total = 0.0
        for s in snaps:
            ev = _eval_forward_pose(s, mount_rpy_deg=mrpy, piper_zero_offset_deg=off, racket_tool_offset_m=tool_m)
            total += (ev["j3_err_mm"] ** 2) + (ev["j5_err_mm"] ** 2)
            if "sweetspot_err_mm" in ev:
                total += 2.0 * (ev["sweetspot_err_mm"] ** 2)
                total += 12.0 * (ev["shaft_ang_err_deg"] ** 2) + 8.0 * (ev["face_normal_ang_err_deg"] ** 2)
        total += 0.2 * ((p[3] - 2.0) ** 2 + (p[4] + 2.0) ** 2 + p[5] ** 2 + p[6] ** 2 + (p[7] - j6_init) ** 2)
        return float(total)

    bounds = [
        (-8.0, 8.0), (-8.0, 8.0), (-15.0, 15.0),
        (-10.0, 14.0), (-14.0, 10.0), (-15.0, 15.0), (-15.0, 15.0), (j6_init - 25.0, j6_init + 25.0),
        (350.0, 520.0), (-40.0, 40.0), (15.0, 75.0),
    ]
    step_scales = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 3.0, 3.0]
    best_l = _loss(x)
    for round_scale in (1.0, 0.35, 0.12, 0.04, 0.01):
        for _ in range(6):
            improved = False
            for k in range(len(x)):
                st = step_scales[k] * round_scale
                for sgn in (-1.0, 1.0):
                    cand = x.copy()
                    cand[k] = float(np.clip(x[k] + sgn * st, bounds[k][0], bounds[k][1]))
                    l_c = _loss(cand)
                    if l_c + 1e-6 < best_l:
                        x, best_l = cand, l_c
                        improved = True
            if not improved:
                break

    rot_deg = np.zeros(3, dtype=np.float64)
    mrpy_opt = (float(x[0]), float(x[1]), float(x[2]))
    off_opt = np.array([0.0, x[3], x[4], x[5], x[6], x[7]], dtype=np.float64)
    tool_opt = x[8:11] * 1e-3

    def _rot_loss(rd: np.ndarray) -> float:
        tot = 0.0
        for s in snaps:
            ev = _eval_forward_pose(
                s,
                mount_rpy_deg=mrpy_opt,
                piper_zero_offset_deg=off_opt,
                racket_tool_offset_m=tool_opt,
                racket_rot_deg=(float(rd[0]), float(rd[1]), float(rd[2])),
            )
            if "shaft_ang_err_deg" in ev:
                tot += ev["shaft_ang_err_deg"] ** 2 + ev["face_normal_ang_err_deg"] ** 2
        return float(tot)

    best_rl = _rot_loss(rot_deg)
    for sc in (2.0, 0.6, 0.2, 0.05):
        for _ in range(4):
            for k in range(3):
                for sgn in (-1.0, 1.0):
                    c = rot_deg.copy()
                    c[k] = float(np.clip(c[k] + sgn * sc, -15.0, 15.0))
                    lv = _rot_loss(c)
                    if lv + 1e-6 < best_rl:
                        rot_deg, best_rl = c, lv

    return mrpy_opt, off_opt, tool_opt, (float(rot_deg[0]), float(rot_deg[1]), float(rot_deg[2])), j6_init


def run_solve_joint_calib(
    snapshot_paths: list[Path],
    out_json: Path,
    *,
    run_loo_cv: bool = True,
    loo_max_sweetspot_mm: float = 5.0,
    loo_max_normal_deg: float = 1.0,
    min_poses_for_gate: int = 6,
) -> dict[str, Any]:
    """Joint multi-pose calibration with automatic Leave-One-Pose-Out (LOO) cross-validation gate."""
    snaps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in snapshot_paths]
    if not snaps:
        raise ValueError("Need at least 1 paired snapshot JSON")

    nom_off = np.array([0.0, 2.0, -2.0, 0.0, 0.0, 0.0], dtype=np.float64)
    nom_tool = np.array([0.45, 0.0, 0.04], dtype=np.float64)

    before_evals = [
        _eval_forward_pose(s, mount_rpy_deg=(0.0, 0.0, 0.0), piper_zero_offset_deg=nom_off, racket_tool_offset_m=nom_tool)
        for s in snaps
    ]

    mrpy_opt, off_opt, tool_opt, rot_opt, _j6_init = _fit_joint_calib_params(snaps)

    after_evals = [
        _eval_forward_pose(
            s,
            mount_rpy_deg=mrpy_opt,
            piper_zero_offset_deg=off_opt,
            racket_tool_offset_m=tool_opt,
            racket_rot_deg=rot_opt,
        )
        for s in snaps
    ]

    # Automatic Leave-One-Pose-Out (LOO) Cross-Validation Gate
    loo_section: dict[str, Any] = {"enabled": bool(run_loo_cv), "per_pose": [], "loo_gate_passed": False}
    if run_loo_cv and len(snaps) >= 2:
        loo_rows: list[dict[str, Any]] = []
        for hold_idx in range(len(snaps)):
            train_snaps = [s for j, s in enumerate(snaps) if j != hold_idx]
            mrpy_cv, off_cv, tool_cv, rot_cv, _ = _fit_joint_calib_params(train_snaps)
            ev_hold = _eval_forward_pose(
                snaps[hold_idx],
                mount_rpy_deg=mrpy_cv,
                piper_zero_offset_deg=off_cv,
                racket_tool_offset_m=tool_cv,
                racket_rot_deg=rot_cv,
            )
            sw_mm = ev_hold.get("sweetspot_err_mm")
            nm_deg = ev_hold.get("face_normal_ang_err_deg")
            pose_pass = (
                sw_mm is not None
                and nm_deg is not None
                and float(sw_mm) <= loo_max_sweetspot_mm
                and float(nm_deg) <= loo_max_normal_deg
            )
            loo_rows.append(
                {
                    "held_out_label": snaps[hold_idx]["label"],
                    "sweetspot_err_mm": sw_mm,
                    "face_normal_ang_err_deg": nm_deg,
                    "j3_err_mm": ev_hold.get("j3_err_mm"),
                    "j5_err_mm": ev_hold.get("j5_err_mm"),
                    "pose_gate_passed": bool(pose_pass),
                }
            )
        sw_vals = [float(r["sweetspot_err_mm"]) for r in loo_rows if r["sweetspot_err_mm"] is not None]
        nm_vals = [float(r["face_normal_ang_err_deg"]) for r in loo_rows if r["face_normal_ang_err_deg"] is not None]
        mean_sw = round(float(np.mean(sw_vals)), 2) if sw_vals else None
        max_sw = round(float(np.max(sw_vals)), 2) if sw_vals else None
        mean_nm = round(float(np.mean(nm_vals)), 2) if nm_vals else None
        max_nm = round(float(np.max(nm_vals)), 2) if nm_vals else None
        gate_ok = (
            len(snaps) >= int(min_poses_for_gate)
            and max_sw is not None
            and max_nm is not None
            and max_sw <= float(loo_max_sweetspot_mm)
            and max_nm <= float(loo_max_normal_deg)
        )
        loo_section = {
            "enabled": True,
            "num_poses": len(snaps),
            "min_poses_required": int(min_poses_for_gate),
            "thresholds": {"max_sweetspot_mm": float(loo_max_sweetspot_mm), "max_normal_deg": float(loo_max_normal_deg)},
            "mean_sweetspot_err_mm": mean_sw,
            "max_sweetspot_err_mm": max_sw,
            "mean_face_normal_err_deg": mean_nm,
            "max_face_normal_err_deg": max_nm,
            "loo_gate_passed": bool(gate_ok),
            "per_pose": loo_rows,
        }

    report = {
        "schema": "quadsmash-fzmotion-joint-calib-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "snapshots_used": [str(p) for p in snapshot_paths],
        "calibrated_parameters": {
            "go2_imu_bias_deg": [0.0, 0.0],
            "mountplate_rpy_offset_deg": [round(float(v), 3) for v in mrpy_opt],
            "piper_zero_offset_model_minus_sdk_deg": [round(float(v), 3) for v in off_opt],
            "piper_nominal_sv190_offset_deg": [0.0, 2.0, -2.0, 0.0, 0.0, 0.0],
            "piper_delta_vs_sv190_deg": [round(float(off_opt[i] - nom_off[i]), 3) for i in range(6)],
            "j6_180deg_clamp_flip_detected": bool(abs(_wrap_deg_180(float(off_opt[5]))) > 90.0),
            "racket_tool_offset_calibrated_m": [round(float(v), 5) for v in tool_opt],
            "racket_tool_rot_corr_deg": [round(float(v), 3) for v in rot_opt],
            "go2_leg_fk_base_z_diff_mm_per_pose": [ev["base_z_diff_mm"] for ev in after_evals],
        },
        "before_vs_after_summary": {
            "mean_j3_err_mm": [
                round(float(np.mean([e["j3_err_mm"] for e in before_evals])), 2),
                round(float(np.mean([e["j3_err_mm"] for e in after_evals])), 2),
            ],
            "mean_j5_err_mm": [
                round(float(np.mean([e["j5_err_mm"] for e in before_evals])), 2),
                round(float(np.mean([e["j5_err_mm"] for e in after_evals])), 2),
            ],
            "mean_sweetspot_err_mm": [
                round(float(np.mean([e["sweetspot_err_mm"] for e in before_evals if "sweetspot_err_mm" in e])), 2),
                round(float(np.mean([e["sweetspot_err_mm"] for e in after_evals if "sweetspot_err_mm" in e])), 2),
            ],
            "mean_face_normal_err_deg": [
                round(float(np.mean([e["face_normal_ang_err_deg"] for e in before_evals if "face_normal_ang_err_deg" in e])), 2),
                round(float(np.mean([e["face_normal_ang_err_deg"] for e in after_evals if "face_normal_ang_err_deg" in e])), 2),
            ],
        },
        "leave_one_pose_out_cv": loo_section,
        "per_pose_audit": [
            {"label": s["label"], "before": b, "after": a}
            for s, b, a in zip(snaps, before_evals, after_evals)
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Run multi-pose whole-body calibration from FZMotion JSONL capture(s).")
    p_cal.add_argument("--inputs", nargs="+", required=True, help="One or more FZMotion JSONL files.")
    p_cal.add_argument(
        "--out-json",
        default=str(_REPO_ROOT / "sim2real_test/weights/fzmotion_wholebody_calib_v1.json"),
        help="Output calibration JSON path.",
    )

    p_trk = sub.add_parser("track-stdin", help="Read live JSONL stream on stdin and solve real-time whole-body pose.")
    p_trk.add_argument(
        "--calib-json",
        default=str(_REPO_ROOT / "sim2real_test/weights/fzmotion_wholebody_calib_v1.json"),
    )
    p_trk.add_argument("--udp-out", default=None, help="Optional host:port to stream legacy shuttlecock ball_state (e.g. 127.0.0.1:15555).")
    p_trk.add_argument("--mocap-udp-out", default=None, help="Optional host:port to stream full quadsmash-mocap-frame-v1 (e.g. 127.0.0.1:15556).")
    p_trk.add_argument("--net-mask-json", default=None, help="Optional net calibration JSON from `launcher_angle_calibrator.py calibrate-net` (sway-tolerant mask).")
    p_trk.add_argument("--min-ball-speed-mps", type=float, default=0.0, help="Optional min shuttlecock speed (m/s) before emitting ball_state (e.g. 2.2 for manual feeding).")
    p_trk.add_argument("--frame-mode", choices=("launch_origin", "court", "fzm_world"), default="launch_origin")
    p_trk.add_argument("--origin-xy", default=None, help="Optional fixed origin x,y (m) in FZMotion Z-up world.")
    p_trk.add_argument("--origin-yaw-deg", type=float, default=None, help="Optional fixed heading yaw (deg) in FZMotion Z-up world.")
    p_trk.add_argument("--print-hz", type=float, default=2.0)

    p_snap = sub.add_parser("pair-snapshot", help="Read-only synchronized snapshot: FZMotion (stdin) + Go2 + PiPER.")
    p_snap.add_argument("--label", required=True, help="Pose tag, e.g. pose1_lying_init, pose2_stand_ready.")
    p_snap.add_argument("--go2-iface", default="enx9c69d36ff46a")
    p_snap.add_argument("--piper-can", default="can0")
    p_snap.add_argument("--out-dir", default=str(_REPO_ROOT / "sim2real_test/live_logs/fzmotion_calib"))

    p_jc = sub.add_parser("solve-joint-calib", help="Solve joint PiPER 6-axis + Go2 IMU + Racket 6-DoF calibration + LOO CV.")
    p_jc.add_argument("--snapshots", nargs="+", required=True, help="One or more paired snapshot JSON paths.")
    p_jc.add_argument(
        "--out-json",
        default=str(_REPO_ROOT / "sim2real_test/weights/fzmotion_joint_calib_v1.json"),
    )
    p_jc.add_argument("--no-loo", action="store_true", help="Skip Leave-One-Pose-Out cross-validation.")

    sub.add_parser("pose-plan", help="Print 16 safe diverse calibration poses covering J1-J6 for LOO <= 5 mm validation.")

    args = parser.parse_args()
    if args.cmd == "calibrate":
        res = run_calibrate([Path(p) for p in args.inputs], Path(args.out_json))
        print(json.dumps(res["robot_calibrated_geometry"], indent=2, ensure_ascii=False))
        print(f"[CALIB] Saved whole-body calibration -> {args.out_json}")
    elif args.cmd == "track-stdin":
        oxy = None
        if args.origin_xy:
            parts = [float(s.strip()) for s in args.origin_xy.split(",")]
            if len(parts) != 2:
                raise ValueError(f"Expected x,y for --origin-xy, got {args.origin_xy!r}")
            oxy = (parts[0], parts[1])
        run_track_stdin(
            calib_json=Path(args.calib_json) if args.calib_json else None,
            udp_out=args.udp_out,
            mocap_udp_out=args.mocap_udp_out,
            net_mask_json=Path(args.net_mask_json) if args.net_mask_json else None,
            min_ball_speed_mps=float(args.min_ball_speed_mps),
            frame_mode=args.frame_mode,
            origin_xy_override=oxy,
            origin_yaw_deg_override=args.origin_yaw_deg,
            print_hz=float(args.print_hz),
        )
    elif args.cmd == "pair-snapshot":
        snap = run_pair_snapshot(
            label=args.label,
            go2_iface=args.go2_iface,
            piper_can=args.piper_can,
            out_dir=Path(args.out_dir),
        )
        print(
            json.dumps(
                {
                    "saved_file": snap["saved_file"],
                    "mocap_frames": snap["mocap_frames"],
                    "go2_soc_pct": snap["hardware_probe"]["battery_soc_pct"],
                    "go2_temp_min_max_c": snap["hardware_probe"]["motor_temp_min_max_c"],
                    "piper_encoder_sdk_deg": snap["hardware_probe"]["piper"]["q_sdk_deg"],
                    "mocap_solved_sdk_deg": snap["mocap_solved"].get("piper_joints_sdk_deg"),
                    "mocap_minus_encoder_sdk_deg": snap["mocap_minus_encoder_sdk_deg"],
                    "nominal_cad_eval": snap["nominal_cad_eval"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "solve-joint-calib":
        rep = run_solve_joint_calib(
            [Path(p) for p in args.snapshots],
            Path(args.out_json),
            run_loo_cv=(not args.no_loo),
        )
        print(json.dumps(rep["calibrated_parameters"], indent=2, ensure_ascii=False))
        print(json.dumps(rep["before_vs_after_summary"], indent=2, ensure_ascii=False))
        print(json.dumps(rep["leave_one_pose_out_cv"], indent=2, ensure_ascii=False))
        print(f"[JOINT-CALIB] Saved joint calibration -> {args.out_json}")
    elif args.cmd == "pose-plan":
        print(json.dumps(RECOMMENDED_16_POSE_CALIB_PLAN, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
