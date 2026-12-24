#!/usr/bin/env python3
"""Exp. 2 New (v2): Publication Figures for Common-Target Controlled Benchmark (L = 4.1 m).

Generates two standalone publication-grade figures (300-DPI PNG + vector PDF):
  1. Figure 1 (`fig1_exp2_new_full_trajectory.{png,pdf}`):
     Full serve-to-landing trajectory (incoming real-shuttle high clear -> intercept -> return over 1.524 m net
     into shared frozen Panel A & Panel B targets), with both strategies' maximum contact height (`Max z_hit`)
     annotated directly next to their respective contact points.
     (a) Distortion-free side elevation `(d, z)` showing the complete incoming->intercept->return geometry.
     (b) Full 3D incoming-to-return trajectories over the 1.524 m net into the drawn Panel A & Panel B floor boxes.
  2. Figure 2 (`fig2_exp2_new_theta_v_total_scatter.{png,pdf}`):
     Unified single-panel scatter plot:
       - X-axis: outgoing elevation angle θ_out (°)
       - Y-axis: outgoing speed v_out ↑ (m/s)
       - Marker shape: Circle (○) = Grounded Whole-Body Hit; Triangle (△) = Ours — Jump-Smash
       - Color depth: total serve-to-landing time T_total = t_first_landing - t_launch (ms)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import colors, cm
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

BASE_DIR = Path("/home/autodrive/LZQW/EXP-paper/EXP2_new")
DATA_DIR = BASE_DIR / "data"
NET_X_M = 1.50
NET_TOP_Z_M = 1.524
DRAG_K = 1.0 / 4.1

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.95,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#111111",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def rk4_incoming_traj(p0: list[float], v0: list[float], t_end: float, dt: float = 0.008) -> np.ndarray:
    """Exact L = 4.1 m feathered shuttlecock RK4 incoming serve trajectory from t = 0 to t_contact."""
    p = np.array(p0, dtype=np.float64)
    v = np.array(v0, dtype=np.float64)
    g = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    t = 0.0
    pts = [p.copy()]
    while t < t_end - 1e-9:
        h = min(dt, t_end - t)
        def acc(u: np.ndarray) -> np.ndarray:
            return g - DRAG_K * np.linalg.norm(u) * u
        a1 = acc(v)
        v2 = v + 0.5 * h * a1; a2 = acc(v2)
        v3 = v + 0.5 * h * a2; a3 = acc(v3)
        v4 = v + h * a3; a4 = acc(v4)
        p = p + (h / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
        v = v + (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        t += h
        pts.append(p.copy())
    return np.asarray(pts, dtype=np.float64)


def load_all_data() -> dict[str, Any]:
    serves_d = json.loads((DATA_DIR / "fixed128_real_L41_serves.json").read_text())
    serves = {int(s["case_idx"]): s for s in serves_d["serves"]}
    out: dict[str, Any] = {"serves": serves}
    for pk in ("PanelA", "PanelB"):
        gh = json.loads((DATA_DIR / f"grounded_{pk}/episodes.json").read_text())
        js = json.loads((DATA_DIR / f"jumpsmash_{pk}/episodes.json").read_text())
        gh_tr = json.loads((DATA_DIR / f"grounded_{pk}/trajectories_3d.json").read_text())
        js_tr = json.loads((DATA_DIR / f"jumpsmash_{pk}/trajectories_3d.json").read_text())
        for e in gh["episodes"]:
            e["T_pre_ms"] = 1000.0 * e["release_time_s"] if e.get("release_time_s") is not None else None
            e["T_total_ms"] = 1000.0 * e["first_landing_time_s"] if (e.get("LRS") and e.get("first_landing_time_s") is not None) else None
        for e in js["episodes"]:
            e["T_pre_ms"] = 1000.0 * e["release_time_s"] if e.get("release_time_s") is not None else None
            e["T_total_ms"] = 1000.0 * e["first_landing_time_s"] if (e.get("LRS") and e.get("first_landing_time_s") is not None) else None
        out[pk] = {
            "gh_eps": gh["episodes"],
            "js_eps": js["episodes"],
            "gh_map": {int(e["trial_global_idx"]): e for e in gh["episodes"]},
            "js_map": {int(e["trial_global_idx"]): e for e in js["episodes"]},
            "gh_tr": gh_tr,
            "js_tr": js_tr,
        }
    return out


def plot_figure1_full_trajectories(data: dict[str, Any], proto: dict[str, Any]) -> None:
    """Figure 1: Complete incoming serve -> intercept -> return trajectories with max z_hit labeled beside contact points."""
    serves = data["serves"]
    box_a = proto["target_regions"]["PanelA"]
    box_b = proto["target_regions"]["PanelB"]

    # Collect paired episodes across Panel A & Panel B and find EXACT max contact heights
    all_gh_in = []
    all_js_in = []
    paired_entries: list[tuple[str, int, dict, dict, np.ndarray, np.ndarray]] = []
    for pk in ("PanelA", "PanelB"):
        pd_obj = data[pk]
        all_gh_in.extend([e for e in pd_obj["gh_eps"] if e["HR"] and e["z_hit_m"] is not None])
        all_js_in.extend([e for e in pd_obj["js_eps"] if e["HR"] and e["z_hit_m"] is not None])
        p_keys = [
            k for k in sorted(pd_obj["gh_map"])
            if pd_obj["gh_map"][k]["in_target"] and pd_obj["js_map"][k]["in_target"]
            and str(k) in pd_obj["gh_tr"] and str(k) in pd_obj["js_tr"]
        ]
        for k in p_keys:
            g_ep = pd_obj["gh_map"][k]
            j_ep = pd_obj["js_map"][k]
            g_ret = np.asarray(pd_obj["gh_tr"][str(k)], dtype=np.float64)
            j_ret = np.asarray(pd_obj["js_tr"][str(k)], dtype=np.float64)
            if len(g_ret) >= 4 and len(j_ret) >= 4:
                paired_entries.append((pk, k, g_ep, j_ep, g_ret, j_ret))

    # Global max z_hit across all valid hits (and check paired max)
    max_js_ep = max(all_js_in, key=lambda e: float(e["z_hit_m"]))
    max_gh_ep = max(all_gh_in, key=lambda e: float(e["z_hit_m"]))
    max_js_z = float(max_js_ep["z_hit_m"])
    max_gh_z = float(max_gh_ep["z_hit_m"])
    max_js_pt = max_js_ep["contact_point_m"]
    max_gh_pt = max_gh_ep["contact_point_m"]

    # Pick 10 clean tightly distance-matched pairs from Panel A + 10 from Panel B
    rng = np.random.default_rng(20261224)
    chosen: list[tuple[str, int, dict, dict, np.ndarray, np.ndarray]] = []
    for pk in ("PanelA", "PanelB"):
        sub = [x for x in paired_entries if x[0] == pk]
        sub.sort(key=lambda x: abs(x[3]["d_land_m"] - x[2]["d_land_m"]))
        pool = sub[: min(50, len(sub))]
        idx = rng.choice(len(pool), size=min(10, len(pool)), replace=False)
        chosen.extend([pool[i] for i in idx])

    # Also ensure the highest-z paired episode for Jump-Smash and Grounded are included for visual precision
    top_js_pair = max(paired_entries, key=lambda x: float(x[3]["z_hit_m"]))
    top_gh_pair = max(paired_entries, key=lambda x: float(x[2]["z_hit_m"]))
    chosen_ids = {(x[0], x[1]) for x in chosen}
    for extra in (top_js_pair, top_gh_pair):
        if (extra[0], extra[1]) not in chosen_ids:
            chosen.append(extra)
            chosen_ids.add((extra[0], extra[1]))

    c_inc = "#7E8C9A"
    c_js = "#4B2991"
    c_gh = "#1B9E77"
    c_pa = "#1F6FA8"
    c_pb = "#C85A17"

    fig = plt.figure(figsize=(15.6, 5.85), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.05], wspace=0.14, left=0.055, right=0.975, top=0.89, bottom=0.12)
    ax2d = fig.add_subplot(gs[0, 0])
    ax3d = fig.add_subplot(gs[0, 1], projection="3d")

    # ================= PANEL (a): Side-Elevation Full Incoming -> Contact -> Return =================
    ax2d.set_facecolor("#FAFBFD")

    # Shaded floor target bands for Panel A & Panel B cleanly on the floor (z = 0)
    ax2d.add_patch(patches.Rectangle((box_a["d_land_min"], -0.05), box_a["d_land_max"] - box_a["d_land_min"], 0.12,
                                     facecolor=c_pa, edgecolor="none", alpha=0.25, zorder=2))
    ax2d.add_patch(patches.Rectangle((box_b["d_land_min"], -0.05), box_b["d_land_max"] - box_b["d_land_min"], 0.12,
                                     facecolor=c_pb, edgecolor="none", alpha=0.25, zorder=2))
    ax2d.plot([box_a["d_land_min"], box_a["d_land_max"]], [0.02, 0.02], color=c_pa, lw=3.8, solid_capstyle="butt", zorder=6)
    ax2d.plot([box_b["d_land_min"], box_b["d_land_max"]], [0.02, 0.02], color=c_pb, lw=3.8, solid_capstyle="butt", zorder=6)
    ax2d.text(1.90, -0.14, "Panel A\n[1.50, 2.30] m", ha="center", va="top", fontsize=8.3, color=c_pa, fontweight="bold")
    ax2d.text(2.70, -0.14, "Panel B\n[2.30, 3.10] m", ha="center", va="top", fontsize=8.3, color=c_pb, fontweight="bold")

    # Draw 1.524 m Net & horizontal net-height reference line
    ax2d.plot([0.0, 0.0], [0.0, NET_TOP_Z_M], color="#222831", lw=3.0, zorder=8)
    ax2d.axhline(NET_TOP_Z_M, color="#666E78", lw=1.0, ls="--", alpha=0.75, zorder=2)
    ax2d.annotate(
        "Net (1.524 m)", xy=(0.03, 1.10), xytext=(0.72, 0.28),
        ha="left", va="center", fontsize=8.3, color="#333A42", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#88929E", alpha=0.92, lw=0.7),
        arrowprops=dict(arrowstyle="-|>", color="#4A525C", lw=1.0), zorder=11,
    )

    # Plot full incoming + return trajectories on 2D side elevation AND 3D view
    for idx_c, (pk, k, g_ep, j_ep, g_ret, j_ret) in enumerate(chosen):
        srv = serves[int(g_ep["case_idx"])]
        # Full incoming serve up to Grounded contact (passes right through Jump-Smash contact ~100 ms earlier!)
        inc_pts_full = rk4_incoming_traj(srv["launch_pos_m"], srv["launch_vel_mps"], float(g_ep["contact_time_s"]), dt=0.008)
        inc_pts_js = rk4_incoming_traj(srv["launch_pos_m"], srv["launch_vel_mps"], float(j_ep["contact_time_s"]), dt=0.008)

        is_hero = (idx_c == 0)
        inc_d = inc_pts_full[:, 0] - NET_X_M
        inc_y = inc_pts_full[:, 1]
        inc_z = inc_pts_full[:, 2]

        # Incoming high clear (dashed silver-gray up to Jump-Smash contact; darker drop segment between JS & GH)
        n_js = len(inc_pts_js)
        ax2d.plot(inc_d[:n_js], inc_z[:n_js], color=c_inc, lw=1.05 if not is_hero else 1.7, ls="--", alpha=0.42 if not is_hero else 0.78, zorder=3)
        ax2d.plot(inc_d[max(0, n_js - 1):], inc_z[max(0, n_js - 1):], color="#556270", lw=1.2 if not is_hero else 1.8, ls=":", alpha=0.65, zorder=4)

        # Return curves (exact 16 kHz PhysX!)
        gd, gy, gz = g_ret[:, 1] - NET_X_M, g_ret[:, 2], g_ret[:, 3]
        jd, jy, jz = j_ret[:, 1] - NET_X_M, j_ret[:, 2], j_ret[:, 3]
        ax2d.plot(gd, gz, color=c_gh, lw=1.15 if not is_hero else 2.0, alpha=0.58 if not is_hero else 0.92, zorder=5)
        ax2d.plot(jd, jz, color=c_js, lw=1.25 if not is_hero else 2.2, alpha=0.66 if not is_hero else 0.95, zorder=6)

        # Contact points
        ax2d.scatter([gd[0]], [gz[0]], color=c_gh, marker="o", s=20, alpha=0.72, edgecolors="white", lw=0.3, zorder=8)
        ax2d.scatter([jd[0]], [jz[0]], color=c_js, marker="^", s=26, alpha=0.80, edgecolors="white", lw=0.3, zorder=9)
        # Landing dots on floor
        ax2d.scatter([gd[-1]], [0.02], color=c_gh, marker="o", s=16, alpha=0.75, zorder=7)
        ax2d.scatter([jd[-1]], [0.02], color=c_js, marker="^", s=20, alpha=0.82, zorder=8)

        # 3D subplot (panel b)
        ax3d.plot(inc_d[:n_js], inc_y[:n_js], inc_z[:n_js], color=c_inc, lw=0.85, ls="--", alpha=0.36, zorder=2)
        ax3d.plot(inc_d[max(0, n_js - 1):], inc_y[max(0, n_js - 1):], inc_z[max(0, n_js - 1):], color="#556270", lw=1.0, ls=":", alpha=0.55, zorder=3)
        ax3d.plot(gd, gy, gz, color=c_gh, lw=1.1, alpha=0.62, zorder=5)
        ax3d.plot(jd, jy, jz, color=c_js, lw=1.25, alpha=0.75, zorder=6)
        ax3d.scatter([gd[0]], [gy[0]], [gz[0]], color=c_gh, marker="o", s=16, alpha=0.78, edgecolors="white", lw=0.25, zorder=8)
        ax3d.scatter([jd[0]], [jy[0]], [jz[0]], color=c_js, marker="^", s=20, alpha=0.85, edgecolors="white", lw=0.25, zorder=9)
        ax3d.scatter([gd[-1]], [gy[-1]], [0.02], color=c_gh, marker="o", s=12, alpha=0.75, zorder=7)
        ax3d.scatter([jd[-1]], [jy[-1]], [0.02], color=c_js, marker="^", s=15, alpha=0.82, zorder=8)

    # Highlight the EXACT highest contact point of EACH strategy right at its contact point!
    js_max_d = float(max_js_pt[0]) - NET_X_M
    gh_max_d = float(max_gh_pt[0]) - NET_X_M
    ax2d.scatter([js_max_d], [max_js_z], marker="*", s=150, facecolor="#FFD54F", edgecolor=c_js, lw=1.3, zorder=12)
    ax2d.scatter([gh_max_d], [max_gh_z], marker="*", s=150, facecolor="#FFD54F", edgecolor=c_gh, lw=1.3, zorder=12)

    # DIRECT ANNOTATIONS right next to the contact points (requested explicitly by user!)
    ax2d.annotate(
        f"Ours — Jump-Smash\nMax $z_{{\\mathrm{{hit}}}} = {max_js_z:.2f}$ m\n(mean $1.83$ m, $+0.37$ m above net)",
        xy=(js_max_d, max_js_z),
        xytext=(-1.35, 3.35),
        fontsize=8.8, fontweight="bold", color=c_js, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=c_js, alpha=0.95, lw=1.1),
        arrowprops=dict(arrowstyle="-|>", color=c_js, lw=1.4, connectionstyle="arc3,rad=0.14"),
        zorder=15,
    )
    ax2d.annotate(
        f"Grounded Whole-Body Hit\nMax $z_{{\\mathrm{{hit}}}} = {max_gh_z:.2f}$ m\n(mean $1.23$ m, $-0.25$ m below net)",
        xy=(gh_max_d, max_gh_z),
        xytext=(-1.35, 0.48),
        fontsize=8.8, fontweight="bold", color=c_gh, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=c_gh, alpha=0.95, lw=1.1),
        arrowprops=dict(arrowstyle="-|>", color=c_gh, lw=1.4, connectionstyle="arc3,rad=-0.16"),
        zorder=15,
    )

    # Incoming serve arrow annotation & opponent launch marker
    ax2d.annotate(
        "Incoming High-Clear Serves\n($L = 4.1$ m, apex $5.3$–$6.4$ m)",
        xy=(2.25, 5.45), xytext=(3.15, 5.75),
        fontsize=8.6, color="#495461", fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#8A96A3", alpha=0.92, lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color="#5E6B78", lw=1.2),
        zorder=12,
    )
    ax2d.annotate("", xy=(0.75, 4.35), xytext=(1.55, 5.05),
                  arrowprops=dict(arrowstyle="-|>", color="#5E6B78", lw=1.4, alpha=0.8), zorder=10)
    ax2d.text(5.35, 1.05, "Serve Launch\n($t = 0$)", fontsize=8.3, color="#495461", ha="center", va="top")

    # Return trajectory callouts
    ax2d.annotate(
        "Downward Smash ($\\theta_{\\mathrm{out}} < 0^\\circ$)\n$T_{\\mathrm{total}} = 2268$–$2341$ ms",
        xy=(0.95, 1.55), xytext=(2.85, 3.85),
        fontsize=8.5, color=c_js, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c_js, alpha=0.92, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=c_js, lw=1.2, connectionstyle="arc3,rad=0.18"),
        zorder=12,
    )
    ax2d.annotate(
        "Forced High Lob ($\\theta_{\\mathrm{out}} > 40^\\circ$)\n$T_{\\mathrm{total}} = 2955$–$3007$ ms",
        xy=(1.20, 2.38), xytext=(3.10, 2.55),
        fontsize=8.5, color=c_gh, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c_gh, alpha=0.92, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=c_gh, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        zorder=12,
    )

    ax2d.set_xlim(-1.55, 6.25)
    ax2d.set_ylim(-0.74, 6.55)
    ax2d.axhline(0.0, color="#333333", lw=1.0, zorder=2)
    ax2d.set_xlabel("Longitudinal Distance from Net $d = x - 1.50$ (m)", fontsize=10.5)
    ax2d.set_ylabel("Height $z$ (m)", fontsize=10.5)
    ax2d.set_title("(a) Full Serve-to-Landing Side Profile & Contact Height Comparison", fontsize=11.4, fontweight="bold", pad=10)
    ax2d.grid(True, ls=":", lw=0.6, alpha=0.55, color="#B0B8C0", zorder=0)
    ax2d.spines["top"].set_visible(False)
    ax2d.spines["right"].set_visible(False)
    ax2d.tick_params(labelsize=9.2)

    # ================= PANEL (b): Full 3D Incoming-to-Return Trajectories over Net =================
    ax3d.set_facecolor("white")
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.975, 0.980, 0.985, 0.7))
        axis.pane.set_edgecolor("#CCCCCC")

    # 3D Net at d = 0
    ny_lo, ny_hi = -1.65, 1.65
    net_verts = [[(0.0, ny_lo, 0.0), (0.0, ny_hi, 0.0), (0.0, ny_hi, NET_TOP_Z_M), (0.0, ny_lo, NET_TOP_Z_M)]]
    ax3d.add_collection3d(Poly3DCollection(net_verts, facecolor="#B8C0C8", alpha=0.34, edgecolor="#555E68", linewidth=1.0))
    ax3d.plot([0.0, 0.0], [ny_lo, ny_hi], [NET_TOP_Z_M, NET_TOP_Z_M], color="#222831", lw=2.2, zorder=10)

    # 3D Panel A & Panel B Floor Target Boxes
    for bname, box, col, ls in [("Panel A", box_a, c_pa, "-"), ("Panel B", box_b, c_pb, "--")]:
        d0, d1 = box["d_land_min"], box["d_land_max"]
        y0, y1 = box["y_min"], box["y_max"]
        verts = [[(d0, y0, 0.01), (d1, y0, 0.01), (d1, y1, 0.01), (d0, y1, 0.01)]]
        ax3d.add_collection3d(Poly3DCollection(verts, facecolor=col, alpha=0.14, edgecolor=col, linewidth=1.5, linestyle=ls))
        ax3d.plot([d0, d1, d1, d0, d0], [y0, y0, y1, y1, y0], [0.02] * 5, color=col, lw=1.6, ls=ls, zorder=6)

    # Star markers & direct contact-point height annotations in 3D (cleanly offset beside contact points)
    ax3d.scatter([js_max_d], [float(max_js_pt[1])], [max_js_z], marker="*", s=135, facecolor="#FFD54F", edgecolor=c_js, lw=1.1, zorder=15)
    ax3d.scatter([gh_max_d], [float(max_gh_pt[1])], [max_gh_z], marker="*", s=135, facecolor="#FFD54F", edgecolor=c_gh, lw=1.1, zorder=15)
    ax3d.text2D(0.03, 0.62, f"Jump-Smash\nMax $z_{{\\mathrm{{hit}}}} = {max_js_z:.2f}$ m",
                transform=ax3d.transAxes, color=c_js, fontsize=8.3, fontweight="bold", ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=c_js, alpha=0.93, lw=0.9), zorder=20)
    ax3d.text2D(0.03, 0.36, f"Grounded Hit\nMax $z_{{\\mathrm{{hit}}}} = {max_gh_z:.2f}$ m",
                transform=ax3d.transAxes, color=c_gh, fontsize=8.3, fontweight="bold", ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=c_gh, alpha=0.93, lw=0.9), zorder=20)
    ax3d.text(0.0, 1.55, 1.78, "Net\n(1.524 m)", color="#333A42", fontsize=8.0, ha="center", fontweight="bold")
    ax3d.text(1.55, -1.25, 0.05, "Panel A", color=c_pa, fontsize=8.4, fontweight="bold", ha="center")
    ax3d.text(3.12, -1.25, 0.05, "Panel B", color=c_pb, fontsize=8.4, fontweight="bold", ha="center")

    ax3d.set_xlim(-1.05, 6.20)
    ax3d.set_ylim(-1.70, 1.70)
    ax3d.set_zlim(0.0, 6.40)
    ax3d.set_xlabel("Distance from Net $d$ (m)", fontsize=10.0, labelpad=6)
    ax3d.set_ylabel("Lateral $y$ (m)", fontsize=10.0, labelpad=5)
    ax3d.set_zlabel("Height $z$ (m)", fontsize=10.0, labelpad=4)
    ax3d.tick_params(labelsize=8.6, pad=1)
    ax3d.view_init(elev=18, azim=-62)
    ax3d.set_title("(b) 3D Full Rally Trajectories over Net ($L = 4.1\\,\\mathrm{m}$)", fontsize=11.4, fontweight="bold", pad=10)

    # Shared top legend inside Panel (b)
    leg_handles = [
        Line2D([0], [0], color=c_inc, lw=1.4, ls="--", label="Incoming Serve ($t=0 \\rightarrow t_{\\mathrm{hit}}$)"),
        Line2D([0], [0], color=c_js, lw=1.8, marker="^", markersize=5.5, label="Ours — Jump-Smash Return"),
        Line2D([0], [0], color=c_gh, lw=1.8, marker="o", markersize=5.5, label="Grounded Whole-Body Hit Return"),
    ]
    ax3d.legend(handles=leg_handles, loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    fig.savefig(BASE_DIR / "fig1_exp2_new_full_trajectory.png", dpi=300)
    fig.savefig(BASE_DIR / "fig1_exp2_new_full_trajectory.pdf")
    plt.close(fig)
    print(f"[DONE] Saved Figure 1 -> {BASE_DIR / 'fig1_exp2_new_full_trajectory.png'} (max z_hit: JS={max_js_z:.4f}m, GH={max_gh_z:.4f}m)")


def plot_figure2_theta_v_total_scatter(data: dict[str, Any], audit: dict[str, Any]) -> None:
    """Figure 2: Single unified scatter plot (θ_out vs v_out), circle = Grounded, triangle = Jump-Smash, color = T_total."""
    gh_th, gh_v, gh_tot, gh_pan = [], [], [], []
    js_th, js_v, js_tot, js_pan = [], [], [], []

    for pk in ("PanelA", "PanelB"):
        pd_obj = data[pk]
        p_keys = [
            k for k in sorted(pd_obj["gh_map"])
            if pd_obj["gh_map"][k]["in_target"] and pd_obj["js_map"][k]["in_target"]
        ]
        for k in p_keys:
            g, j = pd_obj["gh_map"][k], pd_obj["js_map"][k]
            gh_th.append(g["theta_out_deg"]); gh_v.append(g["v_out_mps"]); gh_tot.append(g["T_total_ms"]); gh_pan.append(pk)
            js_th.append(j["theta_out_deg"]); js_v.append(j["v_out_mps"]); js_tot.append(j["T_total_ms"]); js_pan.append(pk)

    gh_th, gh_v, gh_tot = np.array(gh_th), np.array(gh_v), np.array(gh_tot)
    js_th, js_v, js_tot = np.array(js_th), np.array(js_v), np.array(js_tot)
    all_tot = np.concatenate([gh_tot, js_tot])

    # Sequential perceptually uniform colormap: deeper/darker = shorter T_total (faster!), lighter/brighter = longer T_total
    cmap = plt.get_cmap("viridis")
    vmin = float(np.floor(np.percentile(all_tot, 1) / 50.0) * 50.0)
    vmax = float(np.ceil(np.percentile(all_tot, 99) / 50.0) * 50.0)
    norm = colors.Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(8.8, 5.7), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.095, right=0.845, top=0.90, bottom=0.125)
    ax.set_facecolor("#FAFBFD")

    # Subtle shaded phase regions separated at θ_out = 0°
    ax.axvspan(-34, 0.0, color="#F3F0FA", alpha=0.45, zorder=0)
    ax.axvspan(0.0, 68, color="#EFF8F5", alpha=0.45, zorder=0)
    ax.axvline(0.0, color="#333A42", lw=1.25, ls="--", zorder=2)

    # Scatter: Circles = Grounded Whole-Body Hit, Triangles = Ours — Jump-Smash; color = T_total (ms)
    ax.scatter(
        gh_th, gh_v, c=gh_tot, cmap=cmap, norm=norm,
        marker="o", s=34, alpha=0.84, edgecolors="#263238", linewidths=0.35, zorder=4,
    )
    sc = ax.scatter(
        js_th, js_v, c=js_tot, cmap=cmap, norm=norm,
        marker="^", s=44, alpha=0.88, edgecolors="#1A102E", linewidths=0.35, zorder=5,
    )

    # Plot clean 1-sigma covariance ellipses or centroid markers for Panel A & Panel B sub-clusters (subtle!)
    def draw_cluster_callout(mask_a: np.ndarray, th_arr: np.ndarray, v_arr: np.ndarray, tot_arr: np.ndarray,
                             text: str, xy_text: tuple[float, float], col: str, rad: float) -> None:
        mx, my = float(th_arr[mask_a].mean()), float(v_arr[mask_a].mean())
        ax.scatter([mx], [my], marker="D", s=52, facecolor="white", edgecolor=col, lw=1.6, zorder=8)
        ax.annotate(
            text, xy=(mx, my), xytext=xy_text,
            fontsize=8.3, fontweight="bold", color=col, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec=col, alpha=0.93, lw=0.95),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.15, connectionstyle=f"arc3,rad={rad}"),
            zorder=10,
        )

    js_pan_arr = np.array(js_pan)
    gh_pan_arr = np.array(gh_pan)
    pa_j, pb_j = audit["PanelA"]["paired_metrics"]["Ours"], audit["PanelB"]["paired_metrics"]["Ours"]
    pa_g, pb_g = audit["PanelA"]["paired_metrics"]["Grounded"], audit["PanelB"]["paired_metrics"]["Grounded"]

    draw_cluster_callout(
        js_pan_arr == "PanelA", js_th, js_v, js_tot,
        f"Jump-Smash · Panel A\n$T_{{\\mathrm{{total}}}} = {pa_j['T_total_ms']['mean']:.0f}$ ms",
        (-22.0, 5.25), "#3E1E68", rad=-0.16,
    )
    draw_cluster_callout(
        js_pan_arr == "PanelB", js_th, js_v, js_tot,
        f"Jump-Smash · Panel B\n$T_{{\\mathrm{{total}}}} = {pb_j['T_total_ms']['mean']:.0f}$ ms",
        (13.5, 9.45), "#3E1E68", rad=0.14,
    )
    draw_cluster_callout(
        gh_pan_arr == "PanelB", gh_th, gh_v, gh_tot,
        f"Grounded · Panel B\n$T_{{\\mathrm{{total}}}} = {pb_g['T_total_ms']['mean']:.0f}$ ms",
        (25.0, 8.20), "#1B7A5C", rad=-0.15,
    )
    draw_cluster_callout(
        gh_pan_arr == "PanelA", gh_th, gh_v, gh_tot,
        f"Grounded · Panel A\n$T_{{\\mathrm{{total}}}} = {pa_g['T_total_ms']['mean']:.0f}$ ms",
        (24.0, 4.78), "#1B7A5C", rad=0.16,
    )

    # Top phase labels
    ax.text(-17.0, 10.48, "Downward Smash ($\\theta_{\\mathrm{out}} < 0^\\circ$)", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#3E1E68")
    ax.text(35.0, 10.48, "Net-Constrained Upward Arc ($\\theta_{\\mathrm{out}} > 0^\\circ$)", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#1B7A5C")

    # Clean shape legend
    leg_handles = [
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#3B2378", markeredgecolor="#1A102E",
               markersize=8.0, label=f"Ours — Jump-Smash ($n = {len(js_th)}$ matched pairs)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#67C27C", markeredgecolor="#263238",
               markersize=7.5, label=f"Grounded Whole-Body Hit ($n = {len(gh_th)}$ matched pairs)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor="#444444",
               markeredgewidth=1.4, markersize=6.2, label="Target-Region Mean (Panel A / Panel B)"),
    ]
    ax.legend(handles=leg_handles, loc="upper right", bbox_to_anchor=(0.99, 0.925), fontsize=8.3,
              frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

    # Colorbar for T_total
    cax = fig.add_axes([0.868, 0.125, 0.024, 0.775])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Serve-to-Landing Time $T_{\\mathrm{total}}$ (ms)", fontsize=10.5, labelpad=8)
    cb.ax.tick_params(labelsize=9.2)

    ax.set_xlim(-32.5, 67.5)
    ax.set_ylim(4.25, 10.95)
    ax.set_xlabel("Outgoing Elevation Angle $\\theta_{\\mathrm{out}}$ ($^\\circ$)", fontsize=11.0, labelpad=6)
    ax.set_ylabel("Outgoing Speed $v_{\\mathrm{out}} \\uparrow$ (m/s)", fontsize=11.0, labelpad=6)
    ax.set_title("Outgoing Kinematics & End-to-End Time $T_{\\mathrm{total}}$ on Shared Targets (Panel A & Panel B, $L = 4.1$ m)",
                 fontsize=11.2, fontweight="bold", pad=11)
    ax.grid(True, ls=":", lw=0.6, alpha=0.58, color="#B0B8C0", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9.5)

    fig.savefig(BASE_DIR / "fig2_exp2_new_theta_v_total_scatter.png", dpi=300)
    fig.savefig(BASE_DIR / "fig2_exp2_new_theta_v_total_scatter.pdf")
    plt.close(fig)
    print(f"[DONE] Saved Figure 2 -> {BASE_DIR / 'fig2_exp2_new_theta_v_total_scatter.png'} (n={len(js_th)} pairs, T_total range=[{all_tot.min():.0f}, {all_tot.max():.0f}] ms)")


def main() -> None:
    proto = json.loads((BASE_DIR / "frozen_protocol.json").read_text())
    audit = json.loads((BASE_DIR / "exp2_new_audit_and_stats.json").read_text())
    data = load_all_data()
    plot_figure1_full_trajectories(data, proto)
    plot_figure2_theta_v_total_scatter(data, audit)


if __name__ == "__main__":
    main()
