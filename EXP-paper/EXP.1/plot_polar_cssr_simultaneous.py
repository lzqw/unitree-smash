#!/usr/bin/env python3
"""Plot publication-grade polar smooth continuous CSSR (%) heatmaps for Exp. 1
under the physically self-consistent t = 0 Simultaneous Launch & Move contract
(HighClear128, exact 16 kHz PhysX, unified 21.4696 kg Go2+PiPER).

Key physical & visual upgrades over Sequential Exp. 1A:
  1. Polar coordinates strictly locked to initial court-plane spawn offset:
       Delta_p0 = p_base^(0) - p_anchor*,   p_anchor* = (0.7924, 0.0098) m (0.0 mm bias)
       X_plot = r cos(phi) = -Delta_y0,   Y_plot = r sin(phi) = +Delta_x0
       *  90 deg (Top):    Near-Net Spawn (Backward Retreat)
       * 270 deg (Bottom): Rear-Court Spawn (Forward Approach)
       *   0 deg (Right):  Right-Court Spawn (Left Strafe)
       * 180 deg (Left):   Left-Court Spawn (Right Strafe)
  2. Explicit physical Badminton Net Plane chord at Delta_x0 = +0.4026 m
     (x_spawn = 1.195 m -> Head_lower = 1.488 m < 1.500 m net plane), masking the
     upper cross-net cap as "Net Plane / Opponent Half (Blocked)" with zero color bleed.
  3. True measured Zone C2 outer decay (r = 1.55 m -> 0.00% CSSR) eliminating hard
     1.25 m cutoff artifacts and revealing the physical forward-approach teardrop lobe
     along 270 deg (Rear-Court Spawn -> Forward Approach).
  4. Editorial botanical emerald gradient (EditorialEmerald, 512-level smooth shading),
     identical light-gray dashed rings for Zone A / B / C1, light-gray styling throughout
     (zero harsh black), and right colorbar labeled "CSSR (%)".
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.patches import Circle, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np

SIM_SRC = Path("/home/autodrive/LZQW/EXP.1/results_sim_highclear")
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/EXP.1")

NET_CLEAR_DX_M = 1.195 - 0.792375  # +0.402625 m legal forward clearance to x=1.500 m net

# Refined light-gray palette (zero harsh black anywhere!)
GRAY_RING_DASH = "#9BA6AF"       # Unified crisp light-medium slate gray for ALL 3 dashed rings (visible over both ivory & jade)
GRAY_SPOKE = "#C6CFD6"           # Refined light gray for 45-deg radial dashed spokes
GRAY_OUTER_FRAME = "#A6B0B8"     # Soft light-medium gray for outer circular frame & colorbar box
GRAY_TEXT_INNER = "#F0F4F6"      # Luminous soft off-white/light-gray for text over deep emerald
GRAY_TEXT_OUTER = "#7A848D"      # Refined light-medium gray for labels over pale ivory / white
GRAY_NET_LINE = "#95A0AA"        # Soft slate-gray boundary line for physical net plane
GRAY_NET_HATCH = "#D2DAE0"       # Subtle diagonal hatch over cross-net blocked cap
GRAY_ARROW = "#8B959E"           # Light-gray directional arrows
GRAY_DOT = "#EEF3F5"             # Center anchor dot


def build_editorial_emerald_cmap() -> mcolors.LinearSegmentedColormap:
    """High-end editorial botanical sage-to-deep-emerald continuous colormap (Nature/Science style)."""
    stops = [
        (0.00, "#FAFBF7"),  # Warm alabaster ivory (0%)
        (0.12, "#EEF5EC"),  # Pale mist sage
        (0.26, "#D3E7D6"),  # Soft celadon
        (0.42, "#A6D0B7"),  # Muted sage-jade
        (0.58, "#6BB092"),  # Refined eucalyptus-emerald
        (0.74, "#398A6E"),  # Rich jade-pine
        (0.88, "#1E6954"),  # Deep botanical emerald-teal
        (1.00, "#0D4336"),  # Luxurious deep evergreen (100%)
    ]
    return mcolors.LinearSegmentedColormap.from_list("EditorialEmerald", stops, N=512)


def load_episodes_xy(json_path: Path, metric_key: str = "CSSR_rel", weight: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load real legal court-plane spawn offsets (X_plot = -dy, Y_plot = +dx) & binary outcomes."""
    eps = json.loads(json_path.read_text())["episodes"]
    xs, ys_plot, vals, ws = [], [], [], []
    for e in eps:
        if e.get("net_blocked", False):
            continue
        dx, dy = float(e["delta_xy_m"][0]), float(e["delta_xy_m"][1])
        xs.append(-dy)      # Right-Court (-dy > 0 -> +X_plot), Left-Court (-dy < 0 -> -X_plot)
        ys_plot.append(dx)  # Near-Net (+dx > 0 -> +Y_plot), Rear-Court (+dx < 0 -> -Y_plot)
        vals.append(100.0 if e[metric_key] else 0.0)
        ws.append(weight)
    return np.array(xs), np.array(ys_plot), np.array(vals), np.array(ws)


def evaluate_cartesian_nw_kde(
    xs: np.ndarray,
    ys_p: np.ndarray,
    vals: np.ndarray,
    ws: np.ndarray,
    *,
    r_max: float = 1.60,
    n_r: int = 240,
    n_th: int = 361,
    sigma_xy: float = 0.21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Isotropic 2D Gaussian Nadaraya-Watson kernel regression directly in court-plane (X, Y) coordinates.

    Evaluating in true Euclidean (Delta_x0, Delta_y0) automatically avoids any origin pinch AND
    naturally respects Euclidean distance across both polar rings and net-projected samples!
    """
    r_grid = np.linspace(0.0, r_max, n_r)
    th_grid = np.linspace(0.0, 2.0 * math.pi, n_th)
    R, TH = np.meshgrid(r_grid, th_grid, indexing="ij")
    GX = R * np.cos(TH)
    GY = R * np.sin(TH)

    # Chunk over radial slices to keep RAM tiny & vectorized speed < 0.2 s
    Z = np.zeros_like(R)
    inv_2s2 = 0.5 / (sigma_xy * sigma_xy)
    for ir in range(n_r):
        dx = GX[ir][:, None] - xs[None, :]
        dy = GY[ir][:, None] - ys_p[None, :]
        W = np.exp(-(dx * dx + dy * dy) * inv_2s2) * ws[None, :]
        Z[ir, :] = (W @ vals) / np.maximum(W.sum(axis=1), 1e-12)
    return R, TH, np.clip(Z, 0.0, 100.0)


def draw_simultaneous_polar_panel(
    ax: plt.Axes,
    R: np.ndarray,
    TH: np.ndarray,
    Z: np.ndarray,
    *,
    cmap,
    norm,
    title: str | None = None,
    r_outer: float = 1.60,
    show_sample_nodes: np.ndarray | None = None,
    dark_center: bool = True,
) -> Any:
    """Render one publication polar heatmap panel with physical net plane & unambiguous spawn labels."""
    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    # 1. Warm alabaster base disk
    bg_circle = Circle((0.0, 0.0), r_outer, facecolor="#FAFBF7", edgecolor="none", zorder=0)
    ax.add_patch(bg_circle)

    # 2. Silky continuous Gouraud-shaded CSSR field across the entire own-half domain (r <= 1.60 m, Y <= NET_CLEAR_DX_M)
    mesh = ax.pcolormesh(X, Y, Z, cmap=cmap, norm=norm, shading="gouraud", rasterized=True, zorder=1)
    # Clip cleanly to legal own-half region: intersection of disk (r <= r_outer) and half-plane (Y <= NET_CLEAR_DX_M)
    th_clip = np.linspace(0.0, 2.0 * math.pi, 720)
    cx = r_outer * np.cos(th_clip)
    cy = np.minimum(r_outer * np.sin(th_clip), NET_CLEAR_DX_M)
    own_half_poly = Polygon(np.column_stack((cx, cy)), closed=True, transform=ax.transData)
    mesh.set_clip_path(own_half_poly)

    # Subtle hairline iso-contours inside own-half legal region
    Z_masked = np.where(Y <= NET_CLEAR_DX_M + 0.005, Z, np.nan)
    ax.contour(
        X, Y, Z_masked,
        levels=[15, 30, 45, 60],
        colors=["#6E8579"],
        linewidths=0.55,
        alpha=0.22,
        zorder=2,
    )

    # 3. Physical Badminton Net Plane Cap (Y > NET_CLEAR_DX_M): soft light-silver hatched mask (zero color bleed!)
    x_chord = math.sqrt(max(0.0, r_outer * r_outer - NET_CLEAR_DX_M * NET_CLEAR_DX_M))
    th_a = math.asin(NET_CLEAR_DX_M / r_outer)
    th_cap = np.linspace(th_a, math.pi - th_a, 240)
    cap_pts = np.column_stack((r_outer * np.cos(th_cap), r_outer * np.sin(th_cap)))
    cap_poly = Polygon(
        cap_pts,
        closed=True,
        facecolor="#F4F6F8",
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(cap_poly)
    cap_hatch = Polygon(
        cap_pts,
        closed=True,
        facecolor="none",
        edgecolor=GRAY_NET_HATCH,
        hatch="////",
        linewidth=0.0,
        zorder=3.2,
    )
    ax.add_patch(cap_hatch)

    # 4. 8 radial 45-degree light-gray dashed spokes
    for deg in range(0, 360, 45):
        rad = math.radians(deg)
        ax.plot(
            [0.0, r_outer * math.cos(rad)],
            [0.0, r_outer * math.sin(rad)],
            linestyle="--",
            linewidth=1.0,
            color=GRAY_SPOKE,
            alpha=0.80,
            zorder=4,
        )

    # 5. ALL THREE concentric distance rings (Zone A: 0.30, Zone B: 0.80, Zone C1: 1.25 m) — IDENTICAL light-gray dashed style!
    for r_ring in (0.30, 0.80, 1.25):
        circ = Circle(
            (0.0, 0.0),
            r_ring,
            fill=False,
            linestyle=(0, (5.5, 3.4)),
            linewidth=1.65,
            edgecolor=GRAY_RING_DASH,
            alpha=0.92,
            zorder=5,
        )
        ax.add_patch(circ)

    # 6. Physical Net Clearance Boundary Chord line (x_spawn = 1.195 m -> Head_lower <= 1.488 m < 1.500 m Net Plane)
    ax.plot(
        [-x_chord, x_chord],
        [NET_CLEAR_DX_M, NET_CLEAR_DX_M],
        linestyle="-.",
        linewidth=1.75,
        color=GRAY_NET_LINE,
        zorder=6,
    )
    # Clean pill-backed light-gray net label neatly centered inside blocked upper cap (zero overlap!)
    ax.text(
        0.0,
        1.01,
        "Net Plane / Opponent Half\n(Blocked, x > 1.50 m)",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#7C8791",
        style="italic",
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4F6F8", edgecolor="none", alpha=0.88),
        zorder=8,
    )

    # Optional tiny subtle dots showing exact legal polar41 lattice nodes
    if show_sample_nodes is not None and len(show_sample_nodes):
        ax.scatter(
            show_sample_nodes[:, 0],
            show_sample_nodes[:, 1],
            s=8.5,
            facecolor="none",
            edgecolor="#8FA0A8",
            linewidths=0.65,
            alpha=0.55,
            zorder=6.5,
        )

    # 7. Outer thick circular frame (soft light-medium gray, zero black)
    outer_ring = Circle(
        (0.0, 0.0),
        r_outer,
        fill=False,
        linestyle="-",
        linewidth=2.1,
        edgecolor=GRAY_OUTER_FRAME,
        zorder=7,
    )
    ax.add_patch(outer_ring)

    # 8. Center takeoff anchor dot + label cleanly positioned
    dot_col = GRAY_DOT if dark_center else GRAY_TEXT_OUTER
    ctr_txt = GRAY_TEXT_INNER if dark_center else GRAY_TEXT_OUTER
    ax.plot(0.0, 0.0, marker="o", markersize=4.6, color=dot_col, markeredgecolor="#7E8D88", markeredgewidth=0.6, zorder=8)
    ax.text(
        0.0,
        -0.068,
        "Takeoff\nAnchor",
        ha="center",
        va="top",
        fontsize=7.6,
        color=ctr_txt,
        linespacing=1.06,
        zorder=9,
    )

    # 9. Zone labels placed cleanly in unobstructed lower-right / right quadrants, strictly off spokes & rings
    ax.text(
        0.47,
        0.18,
        "Zone A\n(0–0.30 m)",
        ha="center",
        va="center",
        fontsize=8.2,
        color=GRAY_TEXT_OUTER,
        linespacing=1.10,
        zorder=9,
    )
    ax.text(
        0.52,
        -0.23,
        "Zone B\n(0.30–0.80 m)",
        ha="center",
        va="center",
        fontsize=8.2,
        color=GRAY_TEXT_OUTER,
        linespacing=1.10,
        zorder=9,
    )
    ax.text(
        0.92,
        -0.46,
        "Zone C1\n(0.80–1.25 m)",
        ha="center",
        va="center",
        fontsize=8.2,
        color=GRAY_TEXT_OUTER,
        linespacing=1.10,
        zorder=9,
    )
    ax.text(
        1.27,
        -0.67,
        "Zone C2\n(>1.25 m)",
        ha="center",
        va="center",
        fontsize=8.2,
        color=GRAY_TEXT_OUTER,
        linespacing=1.10,
        zorder=9,
    )

    # 10. Four cardinal arrows + UNAMBIGUOUS Court-Plane Spawn Semantics (ZERO 180-deg ambiguity!)
    arrow_kw = dict(
        arrowstyle="-|>,head_length=0.52,head_width=0.28",
        lw=1.20,
        edgecolor=GRAY_ARROW,
        facecolor="#FAFBF7",
    )
    # Top (90 deg): Near-Net Spawn (Backward Retreat)
    ax.annotate("", xy=(0.0, 1.54), xytext=(0.0, 1.29), arrowprops=arrow_kw, zorder=7.5)
    # Bottom (270 deg): Rear-Court Spawn (Forward Approach)
    ax.annotate("", xy=(0.0, -1.54), xytext=(0.0, -1.29), arrowprops=arrow_kw, zorder=7.5)
    # Right (0 deg): Right-Court Spawn (Left Strafe)
    ax.annotate("", xy=(1.54, 0.0), xytext=(1.29, 0.0), arrowprops=arrow_kw, zorder=7.5)
    # Left (180 deg): Left-Court Spawn (Right Strafe)
    ax.annotate("", xy=(-1.54, 0.0), xytext=(-1.29, 0.0), arrowprops=arrow_kw, zorder=7.5)

    # Degree + unambiguous semantic spawn labels neatly placed outside perimeter (zero crowding!)
    ax.text(0.0, r_outer + 0.06, "90°  Near-Net Spawn (Backward Retreat)", ha="center", va="bottom", fontsize=9.6, color=GRAY_TEXT_OUTER, zorder=9)
    ax.text(0.0, -(r_outer + 0.06), "270°  Rear-Court Spawn (Forward Approach)", ha="center", va="top", fontsize=9.6, color=GRAY_TEXT_OUTER, zorder=9)
    ax.text(r_outer + 0.055, 0.0, "0°\nRight-Court\n(Left Strafe)", ha="left", va="center", fontsize=8.8, color=GRAY_TEXT_OUTER, linespacing=1.12, zorder=9)
    ax.text(-(r_outer + 0.055), 0.0, "180°\nLeft-Court\n(Right Strafe)", ha="right", va="center", fontsize=8.8, color=GRAY_TEXT_OUTER, linespacing=1.12, zorder=9)

    for deg in (45, 135, 225, 315):
        rad = math.radians(deg)
        rr = r_outer + 0.115
        ax.text(rr * math.cos(rad), rr * math.sin(rad), f"{deg}°", ha="center", va="center", fontsize=9.6, color=GRAY_TEXT_OUTER, zorder=9)

    if title:
        ax.set_title(title, fontsize=10.8, color="#677078", fontweight="bold", pad=22)

    ax.set_xlim(-(r_outer + 0.56), r_outer + 0.56)
    ax.set_ylim(-(r_outer + 0.28), r_outer + 0.28)
    ax.set_aspect("equal")
    ax.axis("off")
    return mesh


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
    })

    cmap = build_editorial_emerald_cmap()
    norm = mcolors.Normalize(vmin=0.0, vmax=100.0, clip=True)

    # 1. Load Pure 41-Node (+3 Near-Net) Mirror-Paired Polar Sweep (1,088 legal + 320 blocked = 1,408 exact 16 kHz)
    xp41, yp41, vp41, wp41 = load_episodes_xy(SIM_SRC / "polar41_ours_sim/episodes.json", "CSSR_rel", weight=1.0)
    unique_nodes = np.unique(np.column_stack((np.round(xp41, 4), np.round(yp41, 4))), axis=0)
    R, TH, Z_p41 = evaluate_cartesian_nw_kde(xp41, yp41, vp41, wp41, sigma_xy=0.22)

    # 2. Load Combined Ours Simultaneous (polar41 1,088 + M_ours_sim 512 + M0_d0_anchor 128 = 1,728 legal exact 16 kHz!)
    xm, ym, vm, wm = load_episodes_xy(SIM_SRC / "M_ours_sim/episodes.json", "CSSR_rel", weight=1.0)
    x0, y0, v0, w0 = load_episodes_xy(SIM_SRC / "M0_d0_anchor/episodes.json", "CSSR_rel", weight=0.5)
    xc = np.concatenate((xp41, xm, x0))
    yc = np.concatenate((yp41, ym, y0))
    vc = np.concatenate((vp41, vm, v0))
    wc = np.concatenate((wp41, wm, w0))
    _, _, Z_comb = evaluate_cartesian_nw_kde(xc, yc, vc, wc, sigma_xy=0.23)

    # 3. Load Static Jump Baseline (M_static_jump N=512, exact 16 kHz)
    xs_st, ys_st, vs_st, ws_st = load_episodes_xy(SIM_SRC / "M_static_jump/episodes.json", "CSSR_rel", weight=1.0)
    _, _, Z_static = evaluate_cartesian_nw_kde(xs_st, ys_st, vs_st, ws_st, sigma_xy=0.20)

    print("=== Simultaneous t=0 Polar CSSR Field Verification ===")
    for tag, Zf in [("Combined (N=1,728 legal)", Z_comb), ("Pure Polar41 (N=1,088 legal)", Z_p41)]:
        print(f"  [{tag}]")
        for lbl, deg in [("Right 0°", 0), ("Near-Net 90°", 90), ("Left 180°", 180), ("Rear-Court 270°", 270)]:
            it = int(round(deg))
            pts = [f"r={rc:.2f}:{Zf[int(np.argmin(np.abs(R[:, 0] - rc))), it]:.1f}%" for rc in (0.00, 0.20, 0.55, 0.95, 1.25, 1.55)]
            print(f"    {lbl:16s}: " + " | ".join(pts))

    def save_single(Z_field: np.ndarray, stem: str, nodes: np.ndarray | None = None) -> None:
        fig = plt.figure(figsize=(9.6, 7.0), facecolor="white")
        ax = fig.add_axes([0.02, 0.04, 0.80, 0.92])
        cax = fig.add_axes([0.855, 0.12, 0.028, 0.76])
        cf = draw_simultaneous_polar_panel(ax, R, TH, Z_field, cmap=cmap, norm=norm, show_sample_nodes=nodes, dark_center=True)
        cbar = fig.colorbar(cf, cax=cax, ticks=[0, 20, 40, 60, 80, 100])
        cbar.ax.minorticks_off()
        cbar.set_label("CSSR (%)", fontsize=11.5, color=GRAY_TEXT_OUTER, labelpad=10)
        cbar.ax.tick_params(labelsize=10.2, colors=GRAY_TEXT_OUTER, length=4.5, width=1.0)
        for spine in cbar.ax.spines.values():
            spine.set_edgecolor(GRAY_OUTER_FRAME)
            spine.set_linewidth(1.1)
        fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, facecolor="white")
        fig.savefig(OUT_DIR / f"{stem}.pdf", facecolor="white")
        plt.close(fig)

    # PRIMARY: Full Continuous Simultaneous Ours (N = 1,728 legal + 320 net-blocked, 16 kHz)
    save_single(Z_comb, "polar_cssr_heatmap_ours", nodes=None)
    # COMPANION: Pure 41-Node (+3 Near-Net) Identical-Serve Mirror-Paired Grid (N = 1,408)
    save_single(Z_p41, "polar_cssr_heatmap_ours_polar41_matched", nodes=unique_nodes)

    # SIDE-BY-SIDE COMPARISON: Static Jump (No-Move) vs Ours (Simultaneous t=0 + Causal Handoff)
    fig2 = plt.figure(figsize=(16.2, 6.8), facecolor="white")
    ax_l = fig2.add_axes([0.01, 0.04, 0.44, 0.84])
    ax_r = fig2.add_axes([0.46, 0.04, 0.44, 0.84])
    cax2 = fig2.add_axes([0.922, 0.12, 0.018, 0.72])

    draw_simultaneous_polar_panel(
        ax_l, R, TH, Z_static, cmap=cmap, norm=norm,
        title="(a) Static Jump Baseline (No-Move, A+B+C1 CSSR = 7.81%)",
        dark_center=False,
    )
    cf2 = draw_simultaneous_polar_panel(
        ax_r, R, TH, Z_comb, cmap=cmap, norm=norm,
        title="(b) Ours (Simultaneous t = 0 + Causal Handoff, A+B+C1 CSSR = 32.81%)",
        dark_center=True,
    )
    cbar2 = fig2.colorbar(cf2, cax=cax2, ticks=[0, 20, 40, 60, 80, 100])
    cbar2.ax.minorticks_off()
    cbar2.set_label("CSSR (%)", fontsize=11.5, color=GRAY_TEXT_OUTER, labelpad=9)
    cbar2.ax.tick_params(labelsize=10.2, colors=GRAY_TEXT_OUTER, length=4.5, width=1.0)
    for spine in cbar2.ax.spines.values():
        spine.set_edgecolor(GRAY_OUTER_FRAME)
        spine.set_linewidth(1.1)

    fig2.savefig(OUT_DIR / "polar_cssr_heatmap_static_vs_ours.png", dpi=300, facecolor="white")
    fig2.savefig(OUT_DIR / "polar_cssr_heatmap_static_vs_ours.pdf", facecolor="white")
    plt.close(fig2)

    print(f"[DONE] Saved simultaneous polar CSSR heatmaps (PNG + PDF) to {OUT_DIR}")


if __name__ == "__main__":
    main()
