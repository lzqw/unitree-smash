#!/usr/bin/env python3
"""Pure-pixel monocular 3D badminton trajectory & tactical shot extractor.

Given a fixed-camera match video (e.g., BWF broadcast or self-recorded court video)
and the 4 singles court corners (+ net post tops), this script performs:
  1. Static-camera main-rally span detection & median court background estimation.
  2. Full 3D camera calibration (solvePnP on 12 court + net 3D landmarks).
  3. Pure-pixel player tracking (background subtraction -> Player A / B floor coordinates).
  4. Pure-pixel shuttlecock 2D tracking (3-frame motion + background diff + player-torso masking
     + physics-guided ballistic arc linking & hit-event segmentation).
  5. MonoTrack-style physics-constrained 3D aerodynamic RK4 inversion
     (dv/dt = g - kappa * ||v|| * v, kappa = 0.02544 m^-1) minimizing 2D pixel reprojection error.
  6. Export to Go2+PiPER court frame (NET_X = 1.50 m) JSONL + visual overlay video & report PNG.

ZERO ground-truth labels are used during extraction. An optional `--eval-shuttleset-csv`
argument evaluates the pure-pixel output against ShuttleSet ground truth afterwards.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import scipy.optimize


KAPPA_REAL_VIDEO = 0.219  # real BWF feather shuttlecock aerodynamic drag [1/m] (v_T ≈ 6.7 m/s, L = 4.56 m)
KAPPA_SIM_FROZEN = 0.02544  # frozen Go2+PiPER simulator shuttle_physics_v2.json drag [1/m]
KAPPA_DRAG = KAPPA_REAL_VIDEO
G_VEC = np.array([0.0, 0.0, -9.81], dtype=np.float64)
SIM_NET_X = 1.50  # Go2+PiPER simulation court net X coordinate [m]


def rk4_step(p: np.ndarray, v: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    def acc(vel: np.ndarray) -> np.ndarray:
        return G_VEC - KAPPA_DRAG * float(np.linalg.norm(vel)) * vel

    k1_p = v
    k1_v = acc(v)
    k2_p = v + 0.5 * dt * k1_v
    k2_v = acc(v + 0.5 * dt * k1_v)
    k3_p = v + 0.5 * dt * k2_v
    k3_v = acc(v + 0.5 * dt * k2_v)
    k4_p = v + dt * k3_v
    k4_v = acc(v + dt * k3_v)
    p_next = p + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
    v_next = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return p_next, v_next


def simulate_rk4_times(p0: np.ndarray, v0: np.ndarray, times: np.ndarray, sub_dt: float = 0.005) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate shuttlecock 3D position and velocity at ascending timestamps `times` (starting at >= 0)."""
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()
    t_curr = 0.0
    n = len(times)
    ps = np.zeros((n, 3), dtype=np.float64)
    vs = np.zeros((n, 3), dtype=np.float64)
    for i, t_tgt in enumerate(times):
        rem = float(t_tgt) - t_curr
        while rem > 1e-9:
            step = min(sub_dt, rem)
            p, v = rk4_step(p, v, step)
            t_curr += step
            rem -= step
        ps[i] = p
        vs[i] = v
    return ps, vs


def simulate_to_ground(p0: np.ndarray, v0: np.ndarray, max_t: float = 3.0, dt: float = 0.005) -> Dict[str, float]:
    """Integrate full flight until z <= 0 to get landing point, apex, net crossing height, and flight time."""
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()
    t = 0.0
    z_apex = float(p[2])
    z_net = float("nan")
    prev_p = p.copy()
    while t < max_t and p[2] > 0.0:
        prev_p = p.copy()
        p, v = rk4_step(p, v, dt)
        t += dt
        if p[2] > z_apex:
            z_apex = float(p[2])
        if math.isnan(z_net) and ((prev_p[0] <= 0.0 <= p[0]) or (prev_p[0] >= 0.0 >= p[0])):
            denom = p[0] - prev_p[0]
            alpha = (0.0 - prev_p[0]) / denom if abs(denom) > 1e-9 else 0.5
            z_net = float(prev_p[2] + alpha * (p[2] - prev_p[2]))
    # Linear interpolation to z=0
    if p[2] <= 0.0 and prev_p[2] > 0.0:
        alpha = prev_p[2] / (prev_p[2] - p[2] + 1e-9)
        p_land = prev_p + alpha * (p - prev_p)
        t_land = t - dt + alpha * dt
    else:
        p_land = p
        t_land = t
    return {
        "land_x_bwf": float(p_land[0]),
        "land_y_bwf": float(p_land[1]),
        "flight_t_s": float(t_land),
        "z_apex_m": float(z_apex),
        "z_net_m": float(z_net) if not math.isnan(z_net) else float(max(0.0, p0[2])),
    }


def calibrate_camera_from_court(
    bg: np.ndarray,
    corners_px: np.ndarray,
) -> Dict[str, object]:
    """Calibrate both ground homography and full 3D camera PnP using 12 BWF court + net landmarks."""
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape
    src_bwf = np.array([[-6.70, +2.59], [-6.70, -2.59], [+6.70, -2.59], [+6.70, +2.59]], dtype=np.float32)
    dst_px = np.asarray(corners_px, dtype=np.float32)
    H_w2p, _ = cv2.findHomography(src_bwf, dst_px)
    H_p2w = np.linalg.inv(H_w2p)

    def proj2d(xy: Tuple[float, float]) -> Tuple[float, float]:
        p = cv2.perspectiveTransform(np.array([[xy]], dtype=np.float32), H_w2p)[0, 0]
        return float(p[0]), float(p[1])

    post_L_base = proj2d((0.0, +3.05))
    post_R_base = proj2d((0.0, -3.05))

    # Locate net post dark vertical columns & white net top tape near post bases
    xL0 = int(round(post_L_base[0]))
    xR0 = int(round(post_R_base[0]))
    col_L = gray[max(0, int(post_L_base[1]) - 115):max(1, int(post_L_base[1]) - 35), max(0, xL0 - 15):min(w_img, xL0 + 15)].mean(axis=0)
    col_R = gray[max(0, int(post_R_base[1]) - 115):max(1, int(post_R_base[1]) - 35), max(0, xR0 - 15):min(w_img, xR0 + 15)].mean(axis=0)
    x_post_L = max(0, xL0 - 15) + int(np.argmin(col_L))
    x_post_R = max(0, xR0 - 15) + int(np.argmin(col_R))

    # White net tape sits ~130 px above post base in broadcast view; search bright horizontal ridge
    y_search_lo = max(0, int(post_L_base[1]) - 165)
    y_search_hi = max(y_search_lo + 10, int(post_L_base[1]) - 110)
    y_tape_L = y_search_lo + int(np.argmax(gray[y_search_lo:y_search_hi, x_post_L + 15:x_post_L + 45].mean(axis=1)))
    y_tape_R = y_search_lo + int(np.argmax(gray[y_search_lo:y_search_hi, x_post_R - 45:x_post_R - 15].mean(axis=1)))

    pts3d = np.array([
        [-6.70, +2.59, 0.0],
        [-6.70, -2.59, 0.0],
        [+6.70, -2.59, 0.0],
        [+6.70, +2.59, 0.0],
        [-6.70, +3.05, 0.0],
        [-6.70, -3.05, 0.0],
        [+6.70, -3.05, 0.0],
        [+6.70, +3.05, 0.0],
        [ 0.00, +3.05, 0.0],
        [ 0.00, -3.05, 0.0],
        [ 0.00, +3.05, 1.55],
        [ 0.00, -3.05, 1.55],
    ], dtype=np.float64)
    pts2d = np.array([
        dst_px[0], dst_px[1], dst_px[2], dst_px[3],
        proj2d((-6.70, +3.05)),
        proj2d((-6.70, -3.05)),
        proj2d((+6.70, -3.05)),
        proj2d((+6.70, +3.05)),
        post_L_base,
        post_R_base,
        (float(x_post_L), float(y_tape_L)),
        (float(x_post_R), float(y_tape_R)),
    ], dtype=np.float64)

    best = None
    for f_px in np.linspace(800.0, 3400.0, 261):
        K = np.array([[f_px, 0.0, w_img * 0.5], [0.0, f_px, h_img * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(pts3d, pts2d, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(pts3d, rvec, tvec, K, None)
        rmse = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts2d) ** 2, axis=1))))
        if best is None or rmse < best[0]:
            best = (rmse, f_px, K, rvec, tvec)

    rmse, f_px, K, rvec, tvec = best
    R, _ = cv2.Rodrigues(rvec)
    cam_pos = (-R.T @ tvec.reshape(3)).tolist()
    pitch_deg = float(np.degrees(np.arcsin(np.clip(-R[2, 2], -1.0, 1.0))))
    return {
        "H_w2p": H_w2p,
        "H_p2w": H_p2w,
        "K": K,
        "rvec": rvec,
        "tvec": tvec,
        "pnp_rmse_px": rmse,
        "focal_px": float(f_px),
        "cam_pos_bwf_m": cam_pos,
        "pitch_deg": pitch_deg,
        "net_y_px": float(0.5 * (post_L_base[1] + post_R_base[1])),
        "net_tape_y_px": float(0.5 * (y_tape_L + y_tape_R)),
    }


def px_to_bwf(H_p2w: np.ndarray, u: float, v: float) -> Tuple[float, float]:
    pt = cv2.perspectiveTransform(np.array([[[u, v]]], dtype=np.float32), H_p2w)[0, 0]
    return float(pt[0]), float(pt[1])


def track_players(
    frames: List[np.ndarray],
    bg: np.ndarray,
    valid_indices: np.ndarray,
    H_p2w: np.ndarray,
    net_y_px: float,
) -> Dict[int, Dict[str, object]]:
    """Pure-pixel foreground player segmentation and foot court-coordinate tracking."""
    bg_f = bg.astype(np.int16)
    h, w = bg.shape[:2]
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 15))

    prev_A = np.array([w * 0.5, 560.0])
    prev_B = np.array([w * 0.5, 360.0])
    tracks: Dict[int, Dict[str, object]] = {}

    for idx in valid_indices:
        diff = np.max(np.abs(frames[idx].astype(np.int16) - bg_f), axis=2).astype(np.uint8)
        mask = (diff > 28).astype(np.uint8) * 255
        # Restrict to court + apron (exclude scoreboards & side referees)
        mask[:175, :] = 0
        mask[:, :260] = 0
        mask[:, 1020:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cand_A, cand_B = [], []
        for c in range(1, num):
            x, y, bw, bh, area = stats[c]
            if area < 260 or bh < 24:
                continue
            y_bot = y + bh
            cx = x + 0.5 * bw
            # Near player A: feet below net ground line (~450 px)
            if y_bot > net_y_px - 10 and area >= 450:
                dist = float(np.hypot(cx - prev_A[0], y_bot - prev_A[1]))
                score = area - 3.5 * dist
                cand_A.append((score, (int(x), int(y), int(x + bw), int(y + bh)), (float(cx), float(y_bot - 4))))
            # Far player B: feet above/near net ground line (y_bot in 280..455)
            elif 270 <= y_bot <= net_y_px + 15 and area >= 260:
                dist = float(np.hypot(cx - prev_B[0], y_bot - prev_B[1]))
                score = area - 4.0 * dist
                cand_B.append((score, (int(x), int(y), int(x + bw), int(y + bh)), (float(cx), float(y_bot - 3))))

        if cand_A:
            cand_A.sort(key=lambda t: t[0], reverse=True)
            box_A, foot_A = cand_A[0][1], cand_A[0][2]
            prev_A = np.array(foot_A)
        else:
            box_A = (int(prev_A[0] - 25), int(prev_A[1] - 110), int(prev_A[0] + 25), int(prev_A[1]))
            foot_A = (float(prev_A[0]), float(prev_A[1]))

        if cand_B:
            cand_B.sort(key=lambda t: t[0], reverse=True)
            box_B, foot_B = cand_B[0][1], cand_B[0][2]
            prev_B = np.array(foot_B)
        else:
            box_B = (int(prev_B[0] - 20), int(prev_B[1] - 85), int(prev_B[0] + 20), int(prev_B[1]))
            foot_B = (float(prev_B[0]), float(prev_B[1]))

        tracks[int(idx)] = {
            "box_A": box_A,
            "foot_A_px": foot_A,
            "pos_A_bwf": px_to_bwf(H_p2w, foot_A[0], foot_A[1]),
            "box_B": box_B,
            "foot_B_px": foot_B,
            "pos_B_bwf": px_to_bwf(H_p2w, foot_B[0], foot_B[1]),
        }

    # Light median smoothing (window=5) on player foot positions to eliminate 1-frame shadow flicker
    idxs = [int(i) for i in valid_indices]
    for key_px, key_w in [("foot_A_px", "pos_A_bwf"), ("foot_B_px", "pos_B_bwf")]:
        arr = np.array([tracks[i][key_px] for i in idxs], dtype=np.float64)
        for k, i in enumerate(idxs):
            lo, hi = max(0, k - 2), min(len(idxs), k + 3)
            u_s = float(np.median(arr[lo:hi, 0]))
            v_s = float(np.median(arr[lo:hi, 1]))
            tracks[i][key_px] = (u_s, v_s)
            tracks[i][key_w] = px_to_bwf(H_p2w, u_s, v_s)

    return tracks


def detect_shuttle_candidates(
    frames: List[np.ndarray],
    bg: np.ndarray,
    valid_indices: np.ndarray,
    player_tracks: Dict[int, Dict[str, object]],
) -> Dict[int, List[Tuple[float, float, float]]]:
    """Extract small bright moving shuttlecock candidates per frame (pure pixels, torso-masked)."""
    grays = {int(i): cv2.cvtColor(frames[int(i)], cv2.COLOR_BGR2GRAY).astype(np.int16) for i in valid_indices}
    bg_g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.int16)
    h, w = bg_g.shape

    cands_by_frame: Dict[int, List[Tuple[float, float, float]]] = {}
    vlist = [int(i) for i in valid_indices]
    for pos in range(1, len(vlist) - 1):
        f_prev, f_cur, f_next = vlist[pos - 1], vlist[pos], vlist[pos + 1]
        if f_cur - f_prev != 1 or f_next - f_cur != 1:
            continue
        g_cur = grays[f_cur]
        d1 = np.abs(g_cur - grays[f_prev])
        d2 = np.abs(g_cur - grays[f_next])
        m3 = np.minimum(d1, d2)
        mbg = np.abs(g_cur - bg_g)

        # Bright moving small object (works over dark stadium ceiling AND green court mat)
        bright_motion = ((m3 >= 11) & (mbg >= 13) & (g_cur >= 92) & ((g_cur - bg_g) >= -10)).astype(np.uint8) * 255
        # Mask out broadcast scoreboards & far-side non-court margins
        bright_motion[:108, :460] = 0
        bright_motion[:140, 1040:] = 0
        bright_motion[:, :260] = 0
        bright_motion[:, 1020:] = 0
        bright_motion[695:, :] = 0

        # Mask out player lower/torso core (shoes, socks, shorts) while preserving overhead & racket swing zone
        pt = player_tracks[f_cur]
        for box_key in ("box_A", "box_B"):
            x1, y1, x2, y2 = pt[box_key]
            bw, bh = x2 - x1, y2 - y1
            # Inner torso + legs (skip top 22% so overhead hits / racket tips stay visible)
            mx1 = max(0, x1 + int(0.10 * bw))
            mx2 = min(w, x2 - int(0.10 * bw))
            my1 = max(0, y1 + int(0.24 * bh))
            my2 = min(h, y2 + 4)
            if mx2 > mx1 and my2 > my1:
                bright_motion[my1:my2, mx1:mx2] = 0

        num, labels, stats, _ = cv2.connectedComponentsWithStats(bright_motion, connectivity=8)
        frame_cands: List[Tuple[float, float, float]] = []
        for c in range(1, num):
            x, y, bw, bh, area = stats[c]
            if area < 2 or area > 240 or max(bw, bh) > 48:
                continue
            patch_m3 = m3[y:y + bh, x:x + bw]
            patch_g = g_cur[y:y + bh, x:x + bw]
            patch_mask = (labels[y:y + bh, x:x + bw] == c)
            weights = (patch_m3 * patch_mask).astype(np.float64)
            wsum = float(weights.sum())
            if wsum <= 0:
                continue
            yy, xx = np.mgrid[y:y + bh, x:x + bw]
            cu = float((xx * weights).sum() / wsum)
            cv = float((yy * weights).sum() / wsum)
            peak_val = float(patch_g[patch_mask].max())
            peak_m3 = float(patch_m3[patch_mask].max())
            # Reject very faint low-contrast noise
            if peak_m3 < 15 or peak_val < 110:
                continue
            score = peak_m3 * 0.6 + (peak_val - 90.0) * 0.4
            frame_cands.append((cu, cv, score))

        # Keep top 14 candidates per frame sorted by salience
        frame_cands.sort(key=lambda t: t[2], reverse=True)
        cands_by_frame[f_cur] = frame_cands[:14]

    return cands_by_frame


def link_ballistic_arcs(
    cands_by_frame: Dict[int, List[Tuple[float, float, float]]],
    player_tracks: Dict[int, Dict[str, object]],
    valid_indices: np.ndarray,
) -> List[List[Tuple[int, float, float]]]:
    """Link 2D shuttle candidates into smooth gravity-consistent ballistic flight arcs."""
    frames_sorted = sorted(cands_by_frame.keys())
    if not frames_sorted:
        return []

    # Active track hypotheses: list of dicts {pts: [(f,u,v)], last_f, vx, vy, miss}
    active: List[Dict[str, object]] = []
    finished: List[List[Tuple[int, float, float]]] = []

    for f in frames_sorted:
        cands = cands_by_frame[f]
        used_cand = set()

        # Sort active tracks by length descending (prefer extending established smooth arcs)
        active.sort(key=lambda tr: len(tr["pts"]), reverse=True)
        still_active = []

        for tr in active:
            pts = tr["pts"]
            dt = f - pts[-1][0]
            if dt > 3:
                if len(pts) >= 4:
                    finished.append(pts)
                continue

            # Predict position using constant-velocity + mild downward gravity (+2.0 px/f^2)
            if len(pts) == 1:
                pred_u, pred_v = pts[-1][1], pts[-1][2]
                gate = 78.0 * dt
            else:
                u1, v1 = pts[-1][1], pts[-1][2]
                u0, v0 = pts[-2][1], pts[-2][2]
                dt_prev = max(1, pts[-1][0] - pts[-2][0])
                vx = (u1 - u0) / dt_prev
                vy = (v1 - v0) / dt_prev
                # Estimate empirical acceleration if >= 3 pts
                ax, ay = 0.0, 1.8
                if len(pts) >= 3:
                    dt_prev2 = max(1, pts[-2][0] - pts[-3][0])
                    vx_p = (pts[-2][1] - pts[-3][1]) / dt_prev2
                    vy_p = (pts[-2][2] - pts[-3][2]) / dt_prev2
                    ax = np.clip((vx - vx_p) / max(1.0, 0.5 * (dt_prev + dt_prev2)), -8.0, 8.0)
                    ay = np.clip((vy - vy_p) / max(1.0, 0.5 * (dt_prev + dt_prev2)), -2.5, 10.0)
                pred_u = u1 + vx * dt + 0.5 * ax * dt * dt
                pred_v = v1 + vy * dt + 0.5 * ay * dt * dt
                gate = 18.0 + 11.0 * dt

            best_j = None
            best_err = 1e9
            for j, (cu, cv, sc) in enumerate(cands):
                if j in used_cand:
                    continue
                err = float(np.hypot(cu - pred_u, cv - pred_v))
                if err > gate:
                    continue
                # Enforce physical ballistic smoothness for len >= 2
                if len(pts) >= 2:
                    vx_new = (cu - pts[-1][1]) / dt
                    vy_new = (cv - pts[-1][2]) / dt
                    spd = float(np.hypot(vx_new, vy_new))
                    if spd < 1.2 or spd > 105.0:
                        continue
                    dt_prev = max(1, pts[-1][0] - pts[-2][0])
                    vx_old = (pts[-1][1] - pts[-2][1]) / dt_prev
                    vy_old = (pts[-1][2] - pts[-2][2]) / dt_prev
                    # Reject sharp direction reversal (that belongs to the NEXT shot after a hit!)
                    dot = vx_new * vx_old + vy_new * vy_old
                    n_prod = (math.hypot(vx_new, vy_new) * math.hypot(vx_old, vy_old)) + 1e-6
                    cos_ang = dot / n_prod
                    # High lob apex can curve down smoothly (vy changes from negative to positive),
                    # while vx should not flip sharply mid-flight.
                    if cos_ang < 0.25 and (vy_new - vy_old) < 1.0:
                        continue
                    if (vx_new * vx_old < -40.0) and abs(vx_new - vx_old) > 14.0:
                        continue
                if err < best_err:
                    best_err = err
                    best_j = j

            if best_j is not None:
                cu, cv, _ = cands[best_j]
                pts.append((f, cu, cv))
                used_cand.add(best_j)
                still_active.append(tr)
            else:
                if dt < 3:
                    still_active.append(tr)
                elif len(pts) >= 4:
                    finished.append(pts)

        # Spawn new tracks from unused candidates
        for j, (cu, cv, sc) in enumerate(cands):
            if j not in used_cand:
                still_active.append({"pts": [(f, cu, cv)]})

        active = still_active

    for tr in active:
        if len(tr["pts"]) >= 4:
            finished.append(tr["pts"])

    # Filter out static/player-glued jitter tracks and keep true ballistic flight arcs
    clean_arcs: List[List[Tuple[int, float, float]]] = []
    for pts in finished:
        arr = np.array(pts, dtype=np.float64)
        span_f = arr[-1, 0] - arr[0, 0]
        disp = float(np.hypot(arr[-1, 1] - arr[0, 1], arr[-1, 2] - arr[0, 2]))
        if len(pts) < 4 or span_f < 4 or disp < 42.0:
            continue
        # Fit quadratic u(t), v(t) and verify low residual (ballistic smoothness!)
        t = arr[:, 0] - arr[0, 0]
        deg = 2 if len(pts) >= 5 else 1
        pu = np.polyval(np.polyfit(t, arr[:, 1], deg), t)
        pv = np.polyval(np.polyfit(t, arr[:, 2], deg), t)
        fit_rmse = float(np.sqrt(np.mean((pu - arr[:, 1]) ** 2 + (pv - arr[:, 2]) ** 2)))
        if fit_rmse > 12.0:
            continue
        # Reject purely stuck-on-player arcs (where EVERY point stays inside one player's expanded box)
        in_A_all = True
        in_B_all = True
        for f_i, u_i, v_i in pts:
            fi = int(f_i)
            if fi not in player_tracks:
                continue
            x1a, y1a, x2a, y2a = player_tracks[fi]["box_A"]
            x1b, y1b, x2b, y2b = player_tracks[fi]["box_B"]
            if not (x1a - 18 <= u_i <= x2a + 18 and y1a - 18 <= v_i <= y2a + 18):
                in_A_all = False
            if not (x1b - 18 <= u_i <= x2b + 18 and y1b - 18 <= v_i <= y2b + 18):
                in_B_all = False
        if in_A_all or in_B_all:
            continue
        clean_arcs.append(pts)

    # Merge collinear ballistic fragments separated by <= 10 frames
    # (handles shuttle passing behind net tape, player head, or briefly leaving top of frame on high lobs!)
    clean_arcs.sort(key=lambda a: a[0][0])
    merged = True
    while merged:
        merged = False
        for i in range(len(clean_arcs)):
            for j in range(i + 1, len(clean_arcs)):
                a1, a2 = clean_arcs[i], clean_arcs[j]
                gap = a2[0][0] - a1[-1][0]
                if gap < 1 or gap > 12:
                    continue
                # For large gaps (8..12 frames), only allow if both ends are near top of frame (high lob out-of-frame!)
                if gap > 7 and not (a1[-1][2] < 160.0 and a2[0][2] < 160.0):
                    continue
                comb = np.array(a1 + a2, dtype=np.float64)
                t = comb[:, 0] - comb[0, 0]
                if t[-1] > 58:
                    continue
                cu = np.polyfit(t, comb[:, 1], 2)
                cv = np.polyfit(t, comb[:, 2], 2)
                # Gravity in image-y must be downward (cv[0] >= -0.25)
                if cv[0] < -0.25:
                    continue
                err = np.sqrt((np.polyval(cu, t) - comb[:, 1]) ** 2 + (np.polyval(cv, t) - comb[:, 2]) ** 2)
                if float(np.sqrt(np.mean(err ** 2))) < 8.0 and float(err.max()) < 18.0:
                    clean_arcs[i] = sorted(a1 + a2, key=lambda p: p[0])
                    clean_arcs.pop(j)
                    merged = True
                    break
            if merged:
                break

    # Resolve overlapping competing arcs in the same time window: keep highest-quality non-overlapping set
    def arc_quality(pts: List[Tuple[int, float, float]]) -> float:
        arr = np.array(pts, dtype=np.float64)
        disp = float(np.hypot(arr[-1, 1] - arr[0, 1], arr[-1, 2] - arr[0, 2]))
        return len(pts) * 3.0 + 0.04 * disp

    clean_arcs.sort(key=arc_quality, reverse=True)
    selected: List[List[Tuple[int, float, float]]] = []
    for arc in clean_arcs:
        s0, e0 = arc[0][0], arc[-1][0]
        overlap = False
        for sel in selected:
            s1, e1 = sel[0][0], sel[-1][0]
            ov = min(e0, e1) - max(s0, s1)
            if ov >= 3:
                overlap = True
                break
        if not overlap:
            selected.append(arc)

    selected.sort(key=lambda a: a[0][0])
    return selected


def _compute_player_swing_energy(
    frames: List[np.ndarray],
    player_tracks: Dict[int, Dict[str, object]],
    f_center: int,
    box_key: str,
) -> float:
    """Measure pure-pixel upper-body/racket swing motion around frame `f_center`."""
    h, w = frames[0].shape[:2]
    energies = []
    for f in range(max(1, f_center - 3), min(len(frames) - 1, f_center + 2)):
        if f not in player_tracks:
            continue
        x1, y1, x2, y2 = player_tracks[f][box_key]
        bw, bh = x2 - x1, y2 - y1
        # Expand slightly upward & sideways to capture racket swing halo
        rx1 = max(0, x1 - int(0.45 * bw))
        rx2 = min(w, x2 + int(0.45 * bw))
        ry1 = max(0, y1 - int(0.55 * bh))
        ry2 = min(h, y1 + int(0.65 * bh))
        if rx2 <= rx1 + 4 or ry2 <= ry1 + 4:
            continue
        g1 = cv2.cvtColor(frames[f][ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        g0 = cv2.cvtColor(frames[f - 1][ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        energies.append(float(np.mean(np.abs(g1 - g0))))
    return float(max(energies)) if energies else 0.0


def _fit_3d_hypothesis(
    arc: List[Tuple[int, float, float]],
    fps: float,
    calib: Dict[str, object],
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    hitter: str,
    pt0: Dict[str, object],
    pt1: Dict[str, object],
    frames: List[np.ndarray],
    player_tracks: Dict[int, Dict[str, object]],
) -> Optional[Dict[str, object]]:
    """Solve 3D RK4 trajectory under a specific hitter hypothesis (A->B or B->A)."""
    K, rvec, tvec = calib["K"], calib["rvec"], calib["tvec"]
    frames_f = np.array([p[0] for p in arc], dtype=np.int64)
    uv_obs = np.array([[p[1], p[2]] for p in arc], dtype=np.float64)
    t_rel = (frames_f - frames_f[0]).astype(np.float64) / fps
    dur = max(0.16, float(t_rel[-1]))

    dxy = dst_xy - src_xy
    dist_xy = float(np.linalg.norm(dxy))
    if dist_xy < 0.8:
        return None
    dir_xy = dxy / (dist_xy + 1e-6)

    frac_start = 0.10 if dur >= 0.40 else 0.20
    p0_xy_init = src_xy + frac_start * dxy
    # Under real feather shuttlecock drag kappa=0.219 m^-1, d(t) = (1/k)*ln(1 + k*v0*t) => v0 = (exp(k*d)-1)/(k*t)
    d_rem = max(1.0, dist_xy * (1.0 - frac_start))
    v_horiz_init = float(np.clip((math.exp(min(3.0, KAPPA_DRAG * d_rem)) - 1.0) / (KAPPA_DRAG * max(dur, 0.25)), 6.0, 70.0))
    dv_dt_init = (uv_obs[min(2, len(uv_obs) - 1), 1] - uv_obs[0, 1]) / max(0.04, t_rel[min(2, len(t_rel) - 1)])
    vz_init = float(np.clip(-dv_dt_init * 0.045 + 6.0, -25.0, 45.0))
    z0_init = 2.2 if dv_dt_init > 35 else 1.35

    # Real BWF pro shuttlecock speeds reach 80-100 m/s (~320 km/h) at racket strike!
    vx_lb, vx_ub = (3.0, 95.0) if hitter == "A" else (-95.0, -3.0)
    z0_max = 3.25 if dv_dt_init >= -15.0 else 4.50
    x_min = min(src_xy[0], dst_xy[0]) - 1.2
    x_max = max(src_xy[0], dst_xy[0]) + 1.2
    y_min = min(src_xy[1], dst_xy[1]) - 1.8
    y_max = max(src_xy[1], dst_xy[1]) + 1.8
    lb = np.array([max(-7.2, x_min), max(-3.5, y_min), 0.30, vx_lb, -45.0, -35.0], dtype=np.float64)
    ub = np.array([min(+7.2, x_max), min(+3.5, y_max), z0_max, vx_ub, +45.0, +65.0], dtype=np.float64)
    x_init = np.array([p0_xy_init[0], p0_xy_init[1], z0_init, dir_xy[0] * v_horiz_init, dir_xy[1] * v_horiz_init, vz_init], dtype=np.float64)
    x_init = np.clip(x_init, lb + 1e-3, ub - 1e-3)

    perp_xy = np.array([-dir_xy[1], dir_xy[0]], dtype=np.float64)

    def residuals(state: np.ndarray) -> np.ndarray:
        p0 = state[:3]
        v0 = state[3:]
        ps, _ = simulate_rk4_times(p0, v0, t_rel, sub_dt=0.01)
        proj, _ = cv2.projectPoints(ps, rvec, tvec, K, None)
        uv_pred = proj.reshape(-1, 2)
        res_px = (uv_pred - uv_obs).reshape(-1)

        lat_err_start = float(np.dot(p0[:2] - src_xy, perp_xy))
        lat_err_end = float(np.dot(ps[-1, :2] - dst_xy, perp_xy))
        along_start = float(np.dot(p0[:2] - src_xy, dir_xy))
        along_end = float(np.dot(ps[-1, :2] - dst_xy, dir_xy))
        pen_start = max(0.0, -0.8 - along_start) * 14.0 + max(0.0, along_start - 0.50 * dist_xy) * 7.0
        pen_end = max(0.0, along_end - 1.0) * 14.0 + max(0.0, -0.45 * dist_xy - along_end) * 4.0
        spd = float(np.linalg.norm(v0))
        pen_spd = max(0.0, spd - 88.0) * 3.0
        pen_zend = max(0.0, 0.20 - ps[-1, 2]) * 22.0 + max(0.0, ps[-1, 2] - 3.3) * 18.0
        pen_oob = max(0.0, abs(float(ps[-1, 0])) - 7.3) * 15.0 + max(0.0, abs(float(ps[-1, 1])) - 3.3) * 15.0

        return np.concatenate([
            res_px,
            np.array([lat_err_start * 6.0, lat_err_end * 6.0, pen_start, pen_end, pen_spd, pen_zend, pen_oob]),
        ])

    sol = scipy.optimize.least_squares(residuals, x_init, bounds=(lb, ub), loss="soft_l1", f_scale=4.0, max_nfev=120)
    st = sol.x
    p0_bwf, v0_bwf = st[:3], st[3:]
    ps_bwf, _ = simulate_rk4_times(p0_bwf, v0_bwf, t_rel, sub_dt=0.005)
    proj, _ = cv2.projectPoints(ps_bwf, rvec, tvec, K, None)
    uv_pred = proj.reshape(-1, 2)
    reproj_rmse = float(np.sqrt(np.mean(np.sum((uv_pred - uv_obs) ** 2, axis=1))))
    full = simulate_to_ground(p0_bwf, v0_bwf)

    # Break monocular telephoto depth-vs-height ambiguity using 3 pure-pixel physical cues:
    # (1) Horizontal pixel u alignment (completely invariant to shuttlecock height z!)
    src_foot_u = pt0["foot_A_px"][0] if hitter == "A" else pt0["foot_B_px"][0]
    dst_foot_u = pt1["foot_B_px"][0] if hitter == "A" else pt1["foot_A_px"][0]
    u_align_pen = (abs(uv_obs[0, 0] - src_foot_u) + abs(uv_obs[-1, 0] - dst_foot_u)) * 0.045

    # (2) 2D vertical plausibility: a ball hit by near Player A starts BELOW or near A's overhead reach (v_start > 260)
    #     and travels UPWARD in image (v decreases) or across net; a smash from far Player B starts near B's head
    #     (v_start ~ 180..360) and dives DOWNWARD toward near Player A's waist (v_end > 440)!
    bA0, bB0 = pt0["box_A"], pt0["box_B"]
    bA1, bB1 = pt1["box_A"], pt1["box_B"]
    src_head_v = bA0[1] - 25.0 if hitter == "A" else bB0[1] - 25.0
    dst_mid_v = 0.5 * (bB1[1] + bB1[3]) if hitter == "A" else 0.5 * (bA1[1] + bA1[3])
    # Strong cue when ball ends low near near-court player (v_end > 455 -> receiver MUST be near Player A, so hitter is B!)
    v_dir_pen = 0.0
    if uv_obs[-1, 1] > 450.0 and hitter == "A":
        v_dir_pen += 14.0  # A cannot hit a ball that ends at near-court ground (v>450)!
    if uv_obs[0, 1] > 455.0 and hitter == "B":
        v_dir_pen += 14.0  # B (far court, y<380) cannot hit a ball starting at near-court low (v>455)!
    if uv_obs[-1, 1] < 365.0 and uv_obs[-1, 1] > 230.0 and (uv_obs[-1, 1] - uv_obs[0, 1]) < -35.0 and hitter == "B":
        v_dir_pen += 6.0   # Ball rising steeply from near court into far court belongs to A!
    # Vertical proximity at start/end
    v_dir_pen += 0.015 * abs(uv_obs[-1, 1] - dst_mid_v)

    # (3) Player racket swing motion energy at f_start (hitter swings, receiver is in split-step!)
    f0 = int(frames_f[0])
    sw_src = _compute_player_swing_energy(frames, player_tracks, f0, "box_A" if hitter == "A" else "box_B")
    sw_opp = _compute_player_swing_energy(frames, player_tracks, f0, "box_B" if hitter == "A" else "box_A")
    swing_bonus = -1.2 * np.clip(sw_src - sw_opp, -4.0, 4.0)

    land_oob = max(0.0, abs(full["land_x_bwf"]) - 7.2) + max(0.0, abs(full["land_y_bwf"]) - 3.2)
    wrong_half = 0.0
    if hitter == "A" and full["land_x_bwf"] < 0.0:
        wrong_half = abs(full["land_x_bwf"]) + 2.0
    if hitter == "B" and full["land_x_bwf"] > 0.0:
        wrong_half = abs(full["land_x_bwf"]) + 2.0
    net_pen = max(0.0, 1.30 - full["z_net_m"]) * 6.0
    src_dist = float(np.linalg.norm(p0_bwf[:2] - src_xy))
    dst_dist = float(np.linalg.norm(ps_bwf[-1, :2] - dst_xy))
    cost = reproj_rmse + 3.5 * land_oob + 12.0 * wrong_half + net_pen + 0.8 * src_dist + 0.8 * dst_dist + u_align_pen + v_dir_pen + swing_bonus

    return {
        "cost": cost,
        "hitter": hitter,
        "reproj_rmse": reproj_rmse,
        "p0_bwf": p0_bwf,
        "v0_bwf": v0_bwf,
        "ps_bwf": ps_bwf,
        "uv_obs": uv_obs,
        "uv_pred": uv_pred,
        "frames_f": frames_f,
        "full": full,
    }


def reconstruct_all_3d_arcs(
    arcs: List[List[Tuple[int, float, float]]],
    fps: float,
    calib: Dict[str, object],
    player_tracks: Dict[int, Dict[str, object]],
    frames: List[np.ndarray],
) -> List[Dict[str, object]]:
    """Dual-hypothesis 3D RK4 reconstruction + rally-alternation Viterbi decoding (pure pixels)."""
    candidates = []
    for arc in arcs:
        if len(arc) < 5:
            continue
        f0, f1 = int(arc[0][0]), int(arc[-1][0])
        if (f1 - f0) / fps < 0.18:
            continue
        pt0 = player_tracks.get(f0, player_tracks[min(player_tracks.keys(), key=lambda k: abs(k - f0))])
        pt1 = player_tracks.get(f1, player_tracks[min(player_tracks.keys(), key=lambda k: abs(k - f1))])
        srcA, dstB = np.array(pt0["pos_A_bwf"], dtype=np.float64), np.array(pt1["pos_B_bwf"], dtype=np.float64)
        srcB, dstA = np.array(pt0["pos_B_bwf"], dtype=np.float64), np.array(pt1["pos_A_bwf"], dtype=np.float64)

        hypA = _fit_3d_hypothesis(arc, fps, calib, srcA, dstB, "A", pt0, pt1, frames, player_tracks)
        hypB = _fit_3d_hypothesis(arc, fps, calib, srcB, dstA, "B", pt0, pt1, frames, player_tracks)
        best_rmse = min(hypA["reproj_rmse"] if hypA else 999.0, hypB["reproj_rmse"] if hypB else 999.0)
        if best_rmse > 12.5:
            continue
        candidates.append((arc, pt0, hypA, hypB))

    if not candidates:
        return []

    # 2-state Viterbi across sequential arcs enforcing badminton rally alternation (A <-> B)
    # Transition penalty: same hitter consecutively within < 1.8 s gets a strong physical penalty (+10.0)
    n = len(candidates)
    dp = np.full((n, 2), 1e9, dtype=np.float64)
    back = np.zeros((n, 2), dtype=np.int64)
    for s_idx, hyp in enumerate((candidates[0][2], candidates[0][3])):
        dp[0, s_idx] = hyp["cost"] if hyp is not None else 1e6

    for i in range(1, n):
        gap_s = (candidates[i][0][0][0] - candidates[i - 1][0][-1][0]) / fps
        same_pen = 11.0 if gap_s < 1.6 else 3.0
        for cur in (0, 1):
            hyp = candidates[i][2 + cur]
            emit = hyp["cost"] if hyp is not None else 1e6
            for prev in (0, 1):
                trans = same_pen if cur == prev else 0.0
                val = dp[i - 1, prev] + trans + emit
                if val < dp[i, cur]:
                    dp[i, cur] = val
                    back[i, cur] = prev

    states = [0] * n
    states[-1] = int(np.argmin(dp[-1]))
    for i in range(n - 2, -1, -1):
        states[i] = int(back[i + 1, states[i + 1]])

    shots: List[Dict[str, object]] = []
    for i, (arc, pt0, hypA, hypB) in enumerate(candidates):
        hyp = hypA if states[i] == 0 else hypB
        if hyp is None or hyp["reproj_rmse"] > 12.5:
            continue
        p0_bwf = hyp["p0_bwf"]
        v0_bwf = hyp["v0_bwf"]
        full = hyp["full"]
        # Reject absurdly out-of-court extrapolations
        if abs(full["land_x_bwf"]) > 9.0 or abs(full["land_y_bwf"]) > 4.5:
            continue

        speed0 = float(np.linalg.norm(v0_bwf))
        launch_elev_deg = float(np.degrees(math.atan2(v0_bwf[2], math.hypot(v0_bwf[0], v0_bwf[1]) + 1e-6)))
        land_depth_from_net = abs(full["land_x_bwf"])

        if launch_elev_deg < 7.0 and speed0 >= 15.0 and p0_bwf[2] >= 1.50:
            cat = "overhead_smash"
        elif full["z_apex_m"] >= 3.2 and land_depth_from_net >= 3.6:
            cat = "net_lift" if abs(p0_bwf[0]) < 2.8 else "back_clear"
        elif land_depth_from_net <= 2.7:
            cat = "drop_slice"
        elif speed0 >= 14.0 and full["z_apex_m"] < 2.9:
            cat = "fast_drive"
        else:
            cat = "back_clear" if land_depth_from_net >= 3.6 else "drop_slice"

        f0, f1 = int(arc[0][0]), int(arc[-1][0])
        shots.append({
            "frame_start": f0,
            "frame_end": f1,
            "t_start_s": round(f0 / fps, 3),
            "t_end_s": round(f1 / fps, 3),
            "n_tracked_pts": int(len(arc)),
            "hitter": hyp["hitter"],
            "incoming_cat": cat,
            "reproj_rmse_px": round(hyp["reproj_rmse"], 2),
            "speed0_mps": round(speed0, 2),
            "launch_elev_deg": round(launch_elev_deg, 1),
            "z_apex_m": round(full["z_apex_m"], 2),
            "z_net_m": round(full["z_net_m"], 2),
            "flight_t_s": round(full["flight_t_s"], 3),
            "p0_bwf": [round(float(x), 3) for x in p0_bwf],
            "v0_bwf": [round(float(x), 3) for x in v0_bwf],
            "land_xy_bwf": [round(full["land_x_bwf"], 3), round(full["land_y_bwf"], 3)],
            "ball_p0": [round(float(p0_bwf[0] + SIM_NET_X), 4), round(float(p0_bwf[1]), 4), round(float(p0_bwf[2]), 4)],
            "ball_v0": [round(float(v0_bwf[0]), 4), round(float(v0_bwf[1]), 4), round(float(v0_bwf[2]), 4)],
            "land_xy": [round(full["land_x_bwf"] + SIM_NET_X, 3), round(full["land_y_bwf"], 3)],
            "player_A_xy_bwf": [round(float(pt0["pos_A_bwf"][0]), 3), round(float(pt0["pos_A_bwf"][1]), 3)],
            "player_B_xy_bwf": [round(float(pt0["pos_B_bwf"][0]), 3), round(float(pt0["pos_B_bwf"][1]), 3)],
            "uv_obs": [[round(float(u), 1), round(float(v), 1)] for u, v in hyp["uv_obs"]],
            "uv_pred": [[round(float(u), 1), round(float(v), 1)] for u, v in hyp["uv_pred"]],
            "frames_obs": [int(x) for x in hyp["frames_f"]],
            "traj_3d_bwf": [[round(float(x), 3) for x in p] for p in hyp["ps_bwf"]],
        })
    return shots


def evaluate_against_shuttleset(
    shots: List[Dict[str, object]],
    player_tracks: Dict[int, Dict[str, object]],
    gt_csv: str,
    rally_id: str,
    clip_start_sec: float,
    fps: float,
    H_p2w: np.ndarray,
) -> Dict[str, object]:
    """Compare pure-pixel extracted shots & player tracks against ShuttleSet ground truth."""
    with open(gt_csv, newline="", encoding="utf-8") as f:
        gt_rows = [r for r in csv.DictReader(f) if r.get("rally") == str(rally_id)]

    # Estimate exact frame offset between global video frame_num and our clip frame index
    # by matching player A/B pixel locations across the GT stroke frames!
    best_off = None
    for off in range(int(clip_start_sec * fps) - 100, int(clip_start_sec * fps) + 100):
        errs = []
        for r in gt_rows:
            gf = int(round(float(r["frame_num"]))) - off
            if gf not in player_tracks:
                continue
            if not r["player_location_x"] or not r["opponent_location_x"]:
                continue
            px_p = (float(r["player_location_x"]), float(r["player_location_y"]))
            px_o = (float(r["opponent_location_x"]), float(r["opponent_location_y"]))
            if r["player"] == "A":
                gtA, gtB = px_p, px_o
            else:
                gtA, gtB = px_o, px_p
            eA = math.hypot(player_tracks[gf]["foot_A_px"][0] - gtA[0], player_tracks[gf]["foot_A_px"][1] - gtA[1])
            eB = math.hypot(player_tracks[gf]["foot_B_px"][0] - gtB[0], player_tracks[gf]["foot_B_px"][1] - gtB[1])
            errs.append(0.5 * (eA + eB))
        if len(errs) >= 15:
            med = float(np.median(errs))
            if best_off is None or med < best_off[0]:
                best_off = (med, off, errs)

    med_player_px_err, frame_offset, _ = best_off
    # Compute player court metric error (meters) at all GT stroke frames
    player_m_errs = []
    gt_strokes = []
    for r in gt_rows:
        br = int(float(r["ball_round"]))
        gf = int(round(float(r["frame_num"]))) - frame_offset
        gt_strokes.append({
            "ball_round": br,
            "clip_frame": gf,
            "t_s": round(gf / fps, 3),
            "player": r["player"],
            "type_zh": r["type"],
            "hit_px": (float(r["hit_x"]), float(r["hit_y"])) if r["hit_x"] else None,
            "land_px": (float(r["landing_x"]), float(r["landing_y"])) if r["landing_x"] else None,
            "land_bwf": px_to_bwf(H_p2w, float(r["landing_x"]), float(r["landing_y"])) if r["landing_x"] else None,
        })
        if gf in player_tracks and r["player_location_x"]:
            px_p = (float(r["player_location_x"]), float(r["player_location_y"]))
            px_o = (float(r["opponent_location_x"]), float(r["opponent_location_y"]))
            gtA, gtB = (px_p, px_o) if r["player"] == "A" else (px_o, px_p)
            gtA_w = px_to_bwf(H_p2w, gtA[0], gtA[1])
            gtB_w = px_to_bwf(H_p2w, gtB[0], gtB[1])
            trA_w = player_tracks[gf]["pos_A_bwf"]
            trB_w = player_tracks[gf]["pos_B_bwf"]
            player_m_errs.append(math.hypot(trA_w[0] - gtA_w[0], trA_w[1] - gtA_w[1]))
            player_m_errs.append(math.hypot(trB_w[0] - gtB_w[0], trB_w[1] - gtB_w[1]))

    # Match each GT stroke interval [f_k, f_{k+1}] to any extracted pure-pixel shot overlapping it!
    matched = []
    used_shots = set()
    for i, g in enumerate(gt_strokes):
        f_start = g["clip_frame"]
        f_end = gt_strokes[i + 1]["clip_frame"] if i + 1 < len(gt_strokes) else f_start + 25
        best_s = None
        best_ov = 0
        for j, s in enumerate(shots):
            if j in used_shots:
                continue
            ov = min(f_end + 3, s["frame_end"]) - max(f_start - 3, s["frame_start"])
            if ov > best_ov:
                best_ov = ov
                best_s = j
        if best_s is not None and best_ov >= 4:
            used_shots.add(best_s)
            s = shots[best_s]
            hitter_ok = (s["hitter"] == g["player"])
            land_err_m = None
            if g["land_bwf"] is not None:
                land_err_m = round(math.hypot(s["land_xy_bwf"][0] - g["land_bwf"][0], s["land_xy_bwf"][1] - g["land_bwf"][1]), 2)
            matched.append({
                "ball_round": g["ball_round"],
                "gt_frame_span": [f_start, f_end],
                "gt_player": g["player"],
                "gt_type": g["type_zh"],
                "ext_frame_span": [s["frame_start"], s["frame_end"]],
                "ext_hitter": s["hitter"],
                "hitter_match": hitter_ok,
                "ext_cat": s["incoming_cat"],
                "ext_speed0_mps": s["speed0_mps"],
                "ext_z_apex_m": s["z_apex_m"],
                "ext_reproj_rmse_px": s["reproj_rmse_px"],
                "land_err_m": land_err_m,
            })

    n_gt = len(gt_strokes)
    n_matched = len(matched)
    hitter_acc = sum(1 for m in matched if m["hitter_match"]) / max(1, n_matched)
    return {
        "frame_offset_detected": int(frame_offset),
        "gt_total_strokes": n_gt,
        "extracted_3d_shots": len(shots),
        "matched_gt_strokes": n_matched,
        "stroke_recall": round(n_matched / max(1, n_gt), 3),
        "matched_hitter_acc": round(hitter_acc, 3),
        "player_foot_median_err_px": round(med_player_px_err, 1),
        "player_court_median_err_m": round(float(np.median(player_m_errs)), 2) if player_m_errs else None,
        "mean_3d_reproj_rmse_px": round(float(np.mean([s["reproj_rmse_px"] for s in shots])), 2) if shots else None,
        "matched_details": matched,
        "gt_strokes": gt_strokes,
    }


def render_overlay_video(
    frames: List[np.ndarray],
    fps: float,
    valid_indices: np.ndarray,
    calib: Dict[str, object],
    player_tracks: Dict[int, Dict[str, object]],
    shots: List[Dict[str, object]],
    out_mp4: str,
) -> None:
    """Render annotated H.264 verification video showing homography, tracked players, shuttle & 3D shot tags."""
    import imageio_ffmpeg

    h, w = frames[0].shape[:2]
    H_w2p = calib["H_w2p"]
    K, rvec, tvec = calib["K"], calib["rvec"], calib["tvec"]

    def proj_g(pts):
        arr = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(arr, H_w2p).reshape(-1, 2)
        return [(int(round(x)), int(round(y))) for x, y in out]

    # Map frame -> active shot + observed/predicted 2D shuttle trail
    frame_to_shot: Dict[int, Dict[str, object]] = {}
    for idx_s, s in enumerate(shots):
        for f in range(s["frame_start"], s["frame_end"] + 1):
            frame_to_shot[f] = {"idx": idx_s + 1, "shot": s}

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    court_segs = [
        ([(-6.70, 2.59), (-6.70, -2.59)], (0, 230, 0)),
        ([(6.70, 2.59), (6.70, -2.59)], (0, 230, 0)),
        ([(-6.70, 2.59), (6.70, 2.59)], (0, 230, 0)),
        ([(-6.70, -2.59), (6.70, -2.59)], (0, 230, 0)),
        ([(-1.98, 2.59), (-1.98, -2.59)], (0, 200, 230)),
        ([(1.98, 2.59), (1.98, -2.59)], (0, 200, 230)),
        ([(0.0, 3.05), (0.0, -3.05)], (0, 70, 255)),
    ]
    pre_segs = [(proj_g(seg), col) for seg, col in court_segs]
    # Net top tape projected from 3D (z=1.55m)
    net_top_3d = np.array([[0.0, 3.05, 1.55], [0.0, -3.05, 1.55]], dtype=np.float64)
    net_top_2d = cv2.projectPoints(net_top_3d, rvec, tvec, K, None)[0].reshape(-1, 2)
    nt0 = (int(round(net_top_2d[0, 0])), int(round(net_top_2d[0, 1])))
    nt1 = (int(round(net_top_2d[1, 0])), int(round(net_top_2d[1, 1])))

    cat_colors = {
        "overhead_smash": (40, 40, 255),
        "fast_drive": (0, 165, 255),
        "back_clear": (255, 190, 0),
        "net_lift": (255, 120, 220),
        "drop_slice": (80, 255, 120),
    }

    for f in valid_indices:
        fi = int(f)
        vis = frames[fi].copy()

        # 1. Draw translucent court wireframe
        overlay = vis.copy()
        for (p0, p1), col in pre_segs:
            cv2.line(overlay, p0, p1, col, 2, cv2.LINE_AA)
        cv2.line(overlay, nt0, nt1, (255, 255, 255), 1, cv2.LINE_AA)
        vis = cv2.addWeighted(overlay, 0.55, vis, 0.45, 0)

        # 2. Draw tracked players + real court coordinates
        pt = player_tracks[fi]
        for label, box_k, foot_k, w_k, col in [
            ("Player A (Near)", "box_A", "foot_A_px", "pos_A_bwf", (255, 210, 0)),
            ("Player B (Far)", "box_B", "foot_B_px", "pos_B_bwf", (255, 120, 180)),
        ]:
            x1, y1, x2, y2 = pt[box_k]
            fu, fv = pt[foot_k]
            wx, wy = pt[w_k]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.circle(vis, (int(round(fu)), int(round(fv))), 5, col, -1)
            cv2.putText(vis, f"{label}: ({wx:+.1f},{wy:+.1f})m", (x1 - 10, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        # 3. Draw active extracted 3D shuttle trajectory
        info = frame_to_shot.get(fi)
        banner_txt = f"PURE-PIXEL 3D EXTRACTION | f={fi:03d} ({fi/fps:5.2f}s) | PnP RMSE={calib['pnp_rmse_px']:.2f}px"
        if info is not None:
            s = info["shot"]
            col = cat_colors.get(s["incoming_cat"], (0, 255, 255))
            # Draw full RK4 reprojected curve for this shot in cyan/color, and observed detections up to fi
            pred_pts = np.array([[int(round(u)), int(round(v))] for u, v in s["uv_pred"]], dtype=np.int32)
            if len(pred_pts) >= 2:
                cv2.polylines(vis, [pred_pts], False, col, 2, cv2.LINE_AA)
            for fk, (ou, ov) in zip(s["frames_obs"], s["uv_obs"]):
                if fk <= fi:
                    rad = 6 if fk == fi else 3
                    cv2.circle(vis, (int(round(ou)), int(round(ov))), rad, (0, 255, 255), -1 if fk == fi else 1)
            banner2 = (
                f"Shot #{info['idx']:02d} [{s['hitter']}] {s['incoming_cat'].upper()} | "
                f"v0={s['speed0_mps']:.1f}m/s  elev={s['launch_elev_deg']:+.0f}deg  "
                f"apex={s['z_apex_m']:.2f}m  reproj={s['reproj_rmse_px']:.1f}px"
            )
            cv2.rectangle(vis, (16, h - 66), (w - 16, h - 14), (15, 23, 42), -1)
            cv2.putText(vis, banner_txt, (28, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 220, 240), 1, cv2.LINE_AA)
            cv2.putText(vis, banner2, (28, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)
        else:
            cv2.rectangle(vis, (16, h - 46), (w - 16, h - 14), (15, 23, 42), -1)
            cv2.putText(vis, banner_txt, (28, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 220, 240), 1, cv2.LINE_AA)

        proc.stdin.write(vis.tobytes())

    proc.stdin.close()
    proc.wait()


def render_summary_figure(
    bg: np.ndarray,
    calib: Dict[str, object],
    shots: List[Dict[str, object]],
    player_tracks: Dict[int, Dict[str, object]],
    eval_res: Optional[Dict[str, object]],
    out_png: str,
) -> None:
    """Render a crisp 4-panel Chinese engineering verification figure (zero overlaps)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 10.5), dpi=150, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, wspace=0.22, hspace=0.28, left=0.05, right=0.97, top=0.90, bottom=0.07)

    cat_hex = {
        "overhead_smash": "#DC2626",
        "fast_drive": "#EA580C",
        "back_clear": "#2563EB",
        "net_lift": "#9333EA",
        "drop_slice": "#059669",
    }
    cat_zh = {
        "overhead_smash": "扣杀",
        "fast_drive": "平抽",
        "back_clear": "高远/长球",
        "net_lift": "挑球",
        "drop_slice": "吊/放网",
    }

    # Panel 1: 2D Image-space tracked arcs & 3D RK4 reprojection overlaid on real BWF court
    ax1 = fig.add_subplot(gs[0, 0])
    bg_rgb = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
    ax1.imshow(bg_rgb)
    # Draw court wireframe
    H_w2p = calib["H_w2p"]
    def p2(xy_list):
        arr = np.asarray(xy_list, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(arr, H_w2p).reshape(-1, 2)
    for seg in [[(-6.7, 2.59), (-6.7, -2.59), (6.7, -2.59), (6.7, 2.59), (-6.7, 2.59)], [(0, 3.05), (0, -3.05)]]:
        pp = p2(seg)
        ax1.plot(pp[:, 0], pp[:, 1], color="#22C55E", lw=1.4, alpha=0.7)
    for s in shots:
        col = cat_hex.get(s["incoming_cat"], "#F59E0B")
        obs = np.array(s["uv_obs"])
        prd = np.array(s["uv_pred"])
        ax1.plot(prd[:, 0], prd[:, 1], color=col, lw=1.6, alpha=0.88)
        ax1.scatter(obs[:, 0], obs[:, 1], color="#FACC15", s=10, edgecolors="k", linewidths=0.3, zorder=5)
    ax1.set_xlim(220, 1060)
    ax1.set_ylim(700, 30)
    ax1.set_title(
        f"(1) 纯像素追踪 2D 弧段与 3D RK4 重投影（{len(shots)} 拍，平均重投影误差 {np.mean([s['reproj_rmse_px'] for s in shots]):.2f} px）",
        fontsize=11.5, fontweight="bold", pad=8,
    )
    ax1.set_xticks([])
    ax1.set_yticks([])

    # Panel 2: Top-down 3D court trajectories & player trajectories in Go2+PiPER sim frame (NET_X=1.50m)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#ECFDF5")
    # Draw standard court shifted by SIM_NET_X = +1.50m
    ax2.plot([-5.2, 8.2, 8.2, -5.2, -5.2], [-2.59, -2.59, 2.59, 2.59, -2.59], color="#065F46", lw=2.0)
    ax2.axvline(SIM_NET_X, color="#DC2626", lw=2.2, ls="--", label="球网 (X=+1.50 m)")
    ax2.axvline(SIM_NET_X - 1.98, color="#047857", lw=1.0, ls=":")
    ax2.axvline(SIM_NET_X + 1.98, color="#047857", lw=1.0, ls=":")
    # Plot tracked player A/B trajectories
    pA_xy = np.array([v["pos_A_bwf"] for v in player_tracks.values()])
    pB_xy = np.array([v["pos_B_bwf"] for v in player_tracks.values()])
    ax2.plot(pA_xy[:, 0] + SIM_NET_X, pA_xy[:, 1], color="#0284C7", lw=1.1, alpha=0.45, label="球员 A (近侧) 跑动轨迹")
    ax2.plot(pB_xy[:, 0] + SIM_NET_X, pB_xy[:, 1], color="#7C3AED", lw=1.1, alpha=0.45, label="球员 B (远侧) 跑动轨迹")
    seen_cats = set()
    for s in shots:
        cat = s["incoming_cat"]
        col = cat_hex.get(cat, "#64748B")
        pts3 = np.array(s["traj_3d_bwf"])
        lbl = cat_zh.get(cat, cat) if cat not in seen_cats else None
        seen_cats.add(cat)
        ax2.plot(pts3[:, 0] + SIM_NET_X, pts3[:, 1], color=col, lw=1.8, alpha=0.88, label=lbl)
        ax2.scatter([pts3[0, 0] + SIM_NET_X], [pts3[0, 1]], color=col, s=22, zorder=5)
    ax2.set_xlim(-5.8, 8.8)
    ax2.set_ylim(-3.4, 3.4)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel("Go2+PiPER 场地 X [m]（球网 X=1.50 m）", fontsize=10)
    ax2.set_ylabel("场地横向 Y [m]", fontsize=10)
    ax2.set_title("(2) 转换至 Go2+PiPER 坐标系的 3D 球路俯视图与双人跑位", fontsize=11.5, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92)
    ax2.grid(True, ls=":", alpha=0.35)

    # Panel 3: Side-view 3D height profiles X-Z (showing real high clears/lifts vs flat smashes/drops!)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor("#FFFFFF")
    ax3.plot([SIM_NET_X, SIM_NET_X], [0.0, 1.55], color="#DC2626", lw=3.0, label="球网 1.55 m")
    ax3.axhline(0.0, color="#334155", lw=1.5)
    for s in shots:
        cat = s["incoming_cat"]
        col = cat_hex.get(cat, "#64748B")
        pts3 = np.array(s["traj_3d_bwf"])
        ax3.plot(pts3[:, 0] + SIM_NET_X, pts3[:, 2], color=col, lw=1.7, alpha=0.82)
    ax3.set_xlim(-5.5, 8.5)
    ax3.set_ylim(0.0, 6.2)
    ax3.set_xlabel("场地 X [m]", fontsize=10)
    ax3.set_ylabel("羽毛球 3D 高度 Z [m]", fontsize=10)
    ax3.set_title("(3) 单目 3D 气动反演侧视高度剖面（真实羽球阻力 kappa=0.219 m^-1）", fontsize=11.0, fontweight="bold", pad=8)
    ax3.grid(True, ls=":", alpha=0.4)
    ax3.legend(loc="upper right", fontsize=8.5)

    # Panel 4: Timeline comparison vs ShuttleSet Rally 3 Ground Truth (27 strokes)
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#FFFFFF")
    if eval_res is not None:
        gt_st = eval_res["gt_strokes"]
        # Draw GT stroke intervals on top row (y=1.0)
        for i, g in enumerate(gt_st):
            t0 = g["t_s"]
            t1 = gt_st[i + 1]["t_s"] if i + 1 < len(gt_st) else t0 + 0.9
            col = "#0EA5E9" if g["player"] == "A" else "#8B5CF6"
            ax4.barh(1.0, max(0.15, t1 - t0 - 0.04), left=t0, height=0.32, color=col, alpha=0.75, edgecolor="#1E293B", lw=0.6)
        # Draw pure-pixel extracted arcs on bottom row (y=0.35)
        for s in shots:
            col = cat_hex.get(s["incoming_cat"], "#64748B")
            ax4.barh(0.35, max(0.15, s["t_end_s"] - s["t_start_s"]), left=s["t_start_s"], height=0.32, color=col, alpha=0.85, edgecolor="#0F172A", lw=0.7)
        ax4.set_yticks([0.35, 1.0])
        ax4.set_yticklabels(["纯像素自动提取\n(零人工标注)", "ShuttleSet 真值\n(Rally 3, 27拍)"], fontsize=9.5, fontweight="bold")
        ax4.set_ylim(-0.05, 1.55)
        ax4.set_xlabel("视频时间 t [s]", fontsize=10)
        summary_box = (
            f"定量对照 (vs ShuttleSet Rally 3 真值):\n"
            f"• 3D 相机标定重投影误差: {calib['pnp_rmse_px']:.2f} px (机位高 {calib['cam_pos_bwf_m'][2]:.1f}m, 俯角 {calib['pitch_deg']:.1f}°)\n"
            f"• 球员脚部定位中位误差: {eval_res['player_foot_median_err_px']:.1f} px ({eval_res['player_court_median_err_m']:.2f} m)\n"
            f"• 纯像素召回拍次: {eval_res['matched_gt_strokes']}/{eval_res['gt_total_strokes']} ({eval_res['stroke_recall']*100:.1f}%) | "
            f"击球方判定准确率: {eval_res['matched_hitter_acc']*100:.1f}%"
        )
        ax4.text(0.02, 0.96, summary_box, transform=ax4.transAxes, va="top", ha="left", fontsize=8.5,
                 bbox=dict(boxstyle="round,pad=0.45", facecolor="#F1F5F9", edgecolor="#94A3B8"))
        ax4.set_title("(4) 纯像素提取时间轴 vs ShuttleSet 人工真值（27 拍）对照", fontsize=11.5, fontweight="bold", pad=8)
        ax4.grid(True, axis="x", ls=":", alpha=0.4)

    fig.suptitle(
        "BWF 实拍比赛视频纯像素 3D 轨迹与战术提取验证（2019 福州公开赛男单决赛：桃田贤斗 vs 周天成 Rally 3）",
        fontsize=13.5, fontweight="bold", y=0.965, color="#0F172A",
    )
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--corners-px", required=True, help="near_L;near_R;far_R;far_L")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-shuttleset-csv", default="")
    ap.add_argument("--rally-id", default="3")
    ap.add_argument("--clip-start-sec", type=float, default=489.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    corners = np.array([[float(x) for x in p.split(",")] for p in args.corners_px.split(";")], dtype=np.float32)

    cap = cv2.VideoCapture(args.video)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    assert len(frames) > 20, "Video too short"

    # 1. Detect static main-camera rally span (compare against mid-clip reference frame)
    ref_idx = len(frames) // 3
    ref_g = cv2.cvtColor(frames[ref_idx], cv2.COLOR_BGR2GRAY).astype(np.float32)
    mads = np.array([float(np.mean(np.abs(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) - ref_g))) for fr in frames])
    valid_indices = np.where(mads < 22.0)[0]
    bg = np.median(np.stack([frames[int(i)] for i in valid_indices[::5]], axis=0), axis=0).astype(np.uint8)

    # 2. Full 3D camera PnP calibration
    calib = calibrate_camera_from_court(bg, corners)

    # 3. Pure-pixel player tracking
    player_tracks = track_players(frames, bg, valid_indices, calib["H_p2w"], calib["net_y_px"])

    # 4. Pure-pixel shuttlecock 2D tracking & ballistic arc linking
    cands = detect_shuttle_candidates(frames, bg, valid_indices, player_tracks)
    arcs = link_ballistic_arcs(cands, player_tracks, valid_indices)

    # 5. MonoTrack-style dual-hypothesis 3D RK4 aerodynamic inversion + rally-alternation Viterbi
    shots = reconstruct_all_3d_arcs(arcs, fps, calib, player_tracks, frames)

    # Write pure-pixel extracted 3D shots JSONL (clean Go2+PiPER format)
    out_jsonl = os.path.join(args.out_dir, "extracted_3d_shots_monotrack.jsonl")
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for s in shots:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # Optional evaluation vs ShuttleSet ground truth
    eval_res = None
    if args.eval_shuttleset_csv and os.path.exists(args.eval_shuttleset_csv):
        eval_res = evaluate_against_shuttleset(
            shots, player_tracks, args.eval_shuttleset_csv, args.rally_id,
            args.clip_start_sec, fps, calib["H_p2w"],
        )
        with open(os.path.join(args.out_dir, "eval_vs_shuttleset_gt.json"), "w", encoding="utf-8") as f:
            json.dump(eval_res, f, indent=2, ensure_ascii=False)

    # Render annotated overlay video & 4-panel verification figure
    out_mp4 = os.path.join(args.out_dir, "bwf_fuzhou2019_rally3_extracted_overlay.mp4")
    render_overlay_video(frames, fps, valid_indices, calib, player_tracks, shots, out_mp4)

    out_png = os.path.join(args.out_dir, "bwf_video_extraction_report.png")
    render_summary_figure(bg, calib, shots, player_tracks, eval_res, out_png)

    summary = {
        "video": args.video,
        "fps": fps,
        "main_camera_frames": [int(valid_indices[0]), int(valid_indices[-1])],
        "camera_pnp_rmse_px": round(calib["pnp_rmse_px"], 2),
        "camera_pos_bwf_m": [round(x, 2) for x in calib["cam_pos_bwf_m"]],
        "camera_pitch_deg": round(calib["pitch_deg"], 1),
        "raw_2d_ballistic_arcs": len(arcs),
        "reconstructed_3d_shots": len(shots),
        "shot_type_counts": {c: sum(1 for s in shots if s["incoming_cat"] == c) for c in sorted(set(s["incoming_cat"] for s in shots))},
        "mean_reproj_rmse_px": round(float(np.mean([s["reproj_rmse_px"] for s in shots])), 2) if shots else None,
        "out_jsonl": out_jsonl,
        "out_mp4": out_mp4,
        "out_png": out_png,
    }
    if eval_res is not None:
        summary["eval_vs_shuttleset_gt"] = {
            k: v for k, v in eval_res.items() if k not in ("matched_details", "gt_strokes")
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if eval_res is not None:
        print("\nMatched strokes detail:")
        for m in eval_res["matched_details"]:
            print(
                f"  GT#{m['ball_round']:2d} [{m['gt_player']}] {m['gt_type']:<6s} ({m['gt_frame_span'][0]:3d}-{m['gt_frame_span'][1]:3d})  <->  "
                f"EXT [{m['ext_hitter']}] {m['ext_cat']:<14s} ({m['ext_frame_span'][0]:3d}-{m['ext_frame_span'][1]:3d}) "
                f"v0={m['ext_speed0_mps']:4.1f}m/s apex={m['ext_z_apex_m']:4.2f}m reproj={m['ext_reproj_rmse_px']:4.1f}px land_err={m['land_err_m']}m"
            )


if __name__ == "__main__":
    main()
