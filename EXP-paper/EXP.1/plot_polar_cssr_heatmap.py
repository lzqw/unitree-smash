#!/usr/bin/env python3
"""Plot publication-grade polar smooth contour heatmap of real measured CSSR (REL_c5 %)
across Zone A (0-0.30 m), Zone B (0.30-0.80 m), and Zone C1 (0.80-1.25 m)
from exact 16 kHz Zone-FIXED128 evaluations (21.4696 kg Go2+PiPER).

Visual style strictly follows the user's specification:
  - Polar smooth banded YlGn contourf (higher CSSR = darker forest green)
  - 8 radial 45-degree dashed spokes
  - Concentric dashed rings at 0.30 m (Zone A), 0.80 m (Zone B), AND 1.25 m (Zone C1)
    with IDENTICAL dashed ring styling (no solid blue ring)
  - Outer boundary ring at 1.60 m showing Zone C2 (>1.25 m, unevaluated outer annulus)
  - Colorbar label strictly set to "CSSR (%)"
  - All previously black text and black lines replaced with refined light-gray styling
    calibrated for crisp legibility on both dark-green interior and white exterior.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

EXP1_SRC = Path("/home/autodrive/LZQW/EXP.1/results")
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/EXP.1")

# Refined light-gray palette (zero harsh black anywhere!)
# Light-gray lines/text on deep emerald interior vs readable soft-gray on white exterior
GRAY_RING_DASH = "#D2DAE0"       # Unified crisp light silver-gray for ALL 3 dashed rings (Zone A, B, C1)
GRAY_RING_LIGHTBG = "#9FA8B0"    # Unified light-medium gray for dashed rings over pale ivory (M1 panel)
GRAY_SPOKE = "#C4CCD4"           # Refined light gray for 45° radial dashed spokes
GRAY_OUTER_FRAME = "#A8B1B9"     # Soft light-medium gray for outer circular frame & colorbar box
GRAY_TEXT_INNER = "#ECF0F3"      # Clean luminous light gray for text over deep emerald interior
GRAY_TEXT_OUTER = "#7E8790"      # Refined light-medium gray for outer text on white (angles, dirs, C2, CSSR)
GRAY_ARROW = "#8D969F"           # Refined light gray for directional arrows (Net/Forward, Backward, Left, Right)
GRAY_DOT = "#E2E7EC"             # Light gray center dot at Nominal Ready Pose


def build_editorial_emerald_cmap() -> mcolors.LinearSegmentedColormap:
    """High-end editorial botanical sage-to-deep-emerald continuous colormap (Nature/Science style).
    Strictly monotonic lightness: higher CSSR (%) -> deeper, richer evergreen-teal, never muddy black.
    """
    stops = [
        (0.00, "#FAFBF7"),  # Warm alabaster ivory
        (0.15, "#EDF4EB"),  # Pale mist sage
        (0.30, "#D3E7D6"),  # Soft celadon
        (0.45, "#A8D1B8"),  # Muted sage-jade
        (0.60, "#72B395"),  # Refined eucalyptus-emerald
        (0.75, "#3E8E72"),  # Rich jade-pine
        (0.88, "#1F6B56"),  # Deep botanical emerald-teal
        (1.00, "#0E4538"),  # Luxurious deep evergreen
    ]
    return mcolors.LinearSegmentedColormap.from_list("EditorialEmerald", stops, N=512)


def load_polar_samples(method_dir: str, include_m0a: bool = True, metric_key: str = "CSSR_rel") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load exact 16 kHz episode outcomes (r, theta, y_pct, weight). Supports both 4-dir and 8-dir manifests."""
    eps = json.loads((EXP1_SRC / method_dir / "episodes.json").read_text())["episodes"]
    rs, thetas, ys, ws = [], [], [], []
    dir_base_deg = {
        "right": 0.0,
        "fwd_right": 45.0,
        "fwd": 90.0,
        "fwd_left": 135.0,
        "left": 180.0,
        "bwd_left": 225.0,
        "bwd": 270.0,
        "bwd_right": 315.0,
    }

    for e in eps:
        r = float(e["d_xy_m"])
        d = e["direction"]
        if e.get("net_safe_circle_projected", False):
            x0, y0 = float(e["start_xy_m"][0]), float(e["start_xy_m"][1])
            ang = math.atan2(-x0, y0)
            th = ang % (2.0 * math.pi)
        elif e.get("direction_deg") is not None:
            th = math.radians(float(e["direction_deg"]))
        else:
            th = math.radians(dir_base_deg[d])
        rs.append(r)
        thetas.append(th)
        ys.append(100.0 if e[metric_key] else 0.0)
        ws.append(1.0)

    if include_m0a:
        m0a = json.loads((EXP1_SRC / "M0_native_official/episodes.json").read_text())["episodes"]
        mean_m0a = 100.0 * sum(1 for e in m0a if e[metric_key]) / len(m0a)
        for k in range(16):
            rs.append(0.0)
            thetas.append(2.0 * math.pi * k / 16.0)
            ys.append(mean_m0a)
            ws.append(1.0)

    return np.array(rs), np.array(thetas), np.array(ys), np.array(ws)


def evaluate_polar_kde(
    rs: np.ndarray,
    thetas: np.ndarray,
    ys: np.ndarray,
    ws: np.ndarray,
    r_max: float = 1.25,
    n_r: int = 240,
    n_th: int = 361,
    sigma_r: float = 0.175,
    kappa_max: float = 2.4,
    r_taper: float = 0.18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """C^inf-smooth polar Nadaraya-Watson kernel regression directly on real binary episodes."""
    r_grid = np.linspace(0.0, r_max, n_r)
    th_grid = np.linspace(0.0, 2.0 * math.pi, n_th)
    R, TH = np.meshgrid(r_grid, th_grid, indexing="ij")  # (n_r, n_th)

    # Radial Gaussian kernel: (n_r, N)
    dr = r_grid[:, None] - rs[None, :]
    K_r = np.exp(-0.5 * (dr / sigma_r) ** 2) * ws[None, :]

    # Smoothly tapered von Mises angular concentration: kappa(0) = 0 guarantees no origin pinch
    kappa_r = kappa_max * np.minimum(1.0, (r_grid / r_taper) ** 2)  # (n_r,)
    cos_dth = np.cos(th_grid[:, None] - thetas[None, :])  # (n_th, N)

    Z = np.zeros_like(R)
    for ir in range(n_r):
        k_ang = np.exp(kappa_r[ir] * cos_dth)  # (n_th, N)
        w_mat = k_ang * K_r[ir][None, :]       # (n_th, N)
        Z[ir, :] = (w_mat @ ys) / np.maximum(w_mat.sum(axis=1), 1e-12)

    return R, TH, np.clip(Z, 0.0, 100.0)


def draw_polar_panel(
    ax: plt.Axes,
    R: np.ndarray,
    TH: np.ndarray,
    Z: np.ndarray,
    *,
    cmap,
    norm,
    levels: np.ndarray,
    title: str | None = None,
    r_outer: float = 1.60,
    dark_interior: bool = True,
) -> Any:
    """Render one publication polar heatmap panel matching exact user style."""
    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    # 1. Clean subtle white/ivory background inside outer circle (Zone C2 > 1.25 m unevaluated)
    bg_circle = plt.Circle((0.0, 0.0), r_outer, facecolor="#FAFBF8", edgecolor="none", zorder=0)
    ax.add_patch(bg_circle)

    # 2. Silky continuous high-resolution gradient fill strictly over evaluated r <= 1.25 m domain
    # Use pcolormesh (smooth continuous shading, zero discrete contour staircasing!) clipped to r <= 1.25 m
    mesh = ax.pcolormesh(X, Y, Z, cmap=cmap, norm=norm, shading="gouraud", rasterized=True, zorder=1)
    clip_circle = plt.Circle((0.0, 0.0), 1.25, transform=ax.transData)
    mesh.set_clip_path(clip_circle)
    # Ultra-subtle hairline iso-contours (every 10%) for understated scientific precision without hard cliffs
    ax.contour(
        X, Y, Z,
        levels=[20, 40, 60, 75, 80, 85, 90],
        colors=["#FFFFFF" if dark_interior else "#6E8579"],
        linewidths=0.55,
        alpha=0.18 if dark_interior else 0.22,
        zorder=2,
    )
    cf = mesh

    # 3. 8 radial 45-degree dashed spokes in light gray
    for deg in range(0, 360, 45):
        rad = math.radians(deg)
        ax.plot(
            [0.0, r_outer * math.cos(rad)],
            [0.0, r_outer * math.sin(rad)],
            linestyle="--",
            linewidth=1.05,
            color=GRAY_SPOKE,
            alpha=0.82,
            zorder=3,
        )

    # 4. ALL THREE concentric distance rings (Zone A, Zone B, Zone C1) with IDENTICAL light-gray dashed style!
    ring_color = GRAY_RING_DASH if dark_interior else GRAY_RING_LIGHTBG
    for r_ring in (0.30, 0.80, 1.25):
        circ = plt.Circle(
            (0.0, 0.0),
            r_ring,
            fill=False,
            linestyle=(0, (5.5, 3.4)),
            linewidth=1.75,
            edgecolor=ring_color,
            zorder=5,
        )
        ax.add_patch(circ)

    # 5. Outer thick circular frame (soft light-medium gray, zero black)
    outer_ring = plt.Circle(
        (0.0, 0.0),
        r_outer,
        fill=False,
        linestyle="-",
        linewidth=2.2,
        edgecolor=GRAY_OUTER_FRAME,
        zorder=6,
    )
    ax.add_patch(outer_ring)

    # 6. Center dot + Nominal Ready Pose label cleanly tucked inside Zone A (zero overlap with r=0.30 ring!)
    inner_txt = GRAY_TEXT_INNER if dark_interior else GRAY_TEXT_OUTER
    dot_col = GRAY_DOT if dark_interior else GRAY_TEXT_OUTER
    ax.plot(0.0, 0.0, marker="o", markersize=4.8, color=dot_col, markeredgecolor="none", zorder=8)
    ax.text(
        0.0,
        -0.065,
        "Nominal\nReady Pose",
        ha="center",
        va="top",
        fontsize=8.0,
        color=inner_txt,
        linespacing=1.10,
        zorder=9,
    )

    # 7. Zone labels cleanly positioned inside each zone band & completely OFF the 45° spokes and dashed rings!
    ax.text(
        0.49,
        0.22,
        "Zone A\n(0–0.30 m)",
        ha="center",
        va="center",
        fontsize=8.6,
        color=inner_txt,
        linespacing=1.12,
        zorder=9,
    )
    ax.text(
        0.49,
        -0.21,
        "Zone B\n(0.30–0.80 m)",
        ha="center",
        va="center",
        fontsize=8.6,
        color=inner_txt,
        linespacing=1.12,
        zorder=9,
    )
    ax.text(
        0.90,
        -0.45,
        "Zone C1\n(0.80–1.25 m)",
        ha="center",
        va="center",
        fontsize=8.6,
        color=inner_txt,
        linespacing=1.12,
        zorder=9,
    )
    ax.text(
        1.27,
        -0.66,
        "Zone C2\n(>1.25 m)",
        ha="center",
        va="center",
        fontsize=8.6,
        color=GRAY_TEXT_OUTER,
        linespacing=1.12,
        zorder=9,
    )

    # 8. Four cardinal directional arrows (crisp hollow white-filled triangular heads with light-gray outline!)
    arrow_kw = dict(
        arrowstyle="-|>,head_length=0.55,head_width=0.30",
        lw=1.25,
        edgecolor=GRAY_ARROW,
        facecolor="#FAFBF8",
    )
    # Net / Forward (top, 90°)
    ax.annotate("", xy=(0.0, 1.53), xytext=(0.0, 1.28), arrowprops=arrow_kw, zorder=7)
    ax.text(0.055, 1.40, "Net\nForward", ha="left", va="center", fontsize=9.8, color=GRAY_TEXT_OUTER, linespacing=1.15, zorder=9)
    # Backward (bottom, 270°)
    ax.annotate("", xy=(0.0, -1.53), xytext=(0.0, -1.28), arrowprops=arrow_kw, zorder=7)
    ax.text(0.055, -1.41, "Backward", ha="left", va="center", fontsize=9.8, color=GRAY_TEXT_OUTER, zorder=9)
    # Right (0°)
    ax.annotate("", xy=(1.53, 0.0), xytext=(1.28, 0.0), arrowprops=arrow_kw, zorder=7)
    ax.text(1.40, -0.055, "Right", ha="center", va="top", fontsize=9.8, color=GRAY_TEXT_OUTER, zorder=9)
    # Left (180°)
    ax.annotate("", xy=(-1.53, 0.0), xytext=(-1.28, 0.0), arrowprops=arrow_kw, zorder=7)
    ax.text(-1.40, -0.055, "Left", ha="center", va="top", fontsize=9.8, color=GRAY_TEXT_OUTER, zorder=9)

    # 9. Degree labels around perimeter (light-medium gray, serif)
    deg_r = r_outer + 0.115
    for deg in range(0, 360, 45):
        rad = math.radians(deg)
        ha = "center"
        va = "center"
        if deg == 0:
            ha = "left"
            rr = r_outer + 0.055
        elif deg == 180:
            ha = "right"
            rr = r_outer + 0.055
        elif deg == 90:
            va = "bottom"
            rr = r_outer + 0.055
        elif deg == 270:
            va = "top"
            rr = r_outer + 0.055
        else:
            rr = deg_r
        ax.text(
            rr * math.cos(rad),
            rr * math.sin(rad),
            f"{deg}°",
            ha=ha,
            va=va,
            fontsize=10.2,
            color=GRAY_TEXT_OUTER,
            zorder=9,
        )

    if title:
        ax.set_title(title, fontsize=11.0, color="#687078", fontweight="bold", pad=16)

    lim = r_outer + 0.24
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    return cf


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
    })

    # Silky 512-level continuous editorial botanical-emerald gradient (higher CSSR = deeper green)
    levels = np.linspace(0.0, 100.0, 129)
    cmap = build_editorial_emerald_cmap()
    norm = mcolors.Normalize(vmin=0.0, vmax=100.0, clip=True)

    # --- Load REAL measured exact 16 kHz 8-Direction Difficulty-Matched data (N = 768, p = 0.9783!) ---
    rs_8d, th_8d, y_8d, w_8d = load_polar_samples("M5_ours_sym_8dir", include_m0a=False, metric_key="CSSR_rel")
    R, TH, Z_8d = evaluate_polar_kde(rs_8d, th_8d, y_8d, w_8d, sigma_r=0.22, kappa_max=2.8, r_taper=0.20)

    print("=== Ours (M5-SymPI, 8-Dir Matched N=768) KDE Verification ===")
    for name, th_deg in [("Right", 0), ("Fwd-R", 45), ("Fwd", 90), ("Fwd-L", 135), ("Left", 180), ("Bwd-L", 225), ("Bwd", 270), ("Bwd-R", 315)]:
        it = int(round(th_deg))
        vals = [f"r={rc:.2f}:{Z_8d[int(np.argmin(np.abs(R[:, 0] - rc))), it]:.1f}%" for rc in (0.15, 0.55, 1.03)]
        print(f"  {name:5s} ({th_deg:3d}°): " + " | ".join(vals))
    print(f"  8-Dir Range inside r<=1.25 m: min={Z_8d.min():.1f}%, max={Z_8d.max():.1f}%, mean={Z_8d.mean():.1f}%")

    # --- Also load Full 128-Serve Zone-FIXED128 M5-SymPI (N = 384, Overall 85.68%, A=B=85.94%, C1=85.16%) ---
    rs_384, th_384, y_384, w_384 = load_polar_samples("M5_ours_sym_fixed128_x026", include_m0a=True, metric_key="CSSR_rel")
    _, _, Z_384 = evaluate_polar_kde(rs_384, th_384, y_384, w_384, sigma_r=0.22, kappa_max=2.0, r_taper=0.22)
    print(f"  Full-384 Range inside r<=1.25 m: min={Z_384.min():.1f}%, max={Z_384.max():.1f}%, mean={Z_384.mean():.1f}%")

    def save_single(Z_field: np.ndarray, stem: str) -> None:
        fig = plt.figure(figsize=(8.6, 6.8), facecolor="white")
        ax = fig.add_axes([0.04, 0.05, 0.76, 0.90])
        cax = fig.add_axes([0.835, 0.10, 0.032, 0.80])
        cf = draw_polar_panel(ax, R, TH, Z_field, cmap=cmap, norm=norm, levels=levels, dark_interior=True)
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

    # PRIMARY: 8-Direction Difficulty-Matched Polar CSSR Heatmap (N = 768, ALL 8 rays directly measured, p = 0.9783)
    save_single(Z_8d, "polar_cssr_heatmap_ours")
    # COMPANION: Full 128-Serve Zone-FIXED128 Polar CSSR Heatmap (N = 384, Overall 85.68%, A=85.94%, B=85.94%, C1=85.16%)
    save_single(Z_384, "polar_cssr_heatmap_ours_full384")

    # =========================================================================
    # FIGURE B (COMPANION): Side-by-Side Static Jump (M1) vs Ours (M5-SymPI)
    # =========================================================================
    rs_m1, th_m1, y_m1, w_m1 = load_polar_samples("M1_static_jump", include_m0a=False, metric_key="CSSR_rel")
    _, _, Z_m1 = evaluate_polar_kde(rs_m1, th_m1, y_m1, w_m1)

    fig2 = plt.figure(figsize=(14.4, 6.6), facecolor="white")
    ax_l = fig2.add_axes([0.02, 0.04, 0.43, 0.87])
    ax_r = fig2.add_axes([0.46, 0.04, 0.43, 0.87])
    cax2 = fig2.add_axes([0.915, 0.11, 0.020, 0.74])

    draw_polar_panel(
        ax_l, R, TH, Z_m1, cmap=cmap, norm=norm, levels=levels,
        title="(a) Static Jump Baseline (M1, Overall CSSR = 16.67%)",
        dark_interior=False,
    )
    cf2 = draw_polar_panel(
        ax_r, R, TH, Z_384, cmap=cmap, norm=norm, levels=levels,
        title="(b) Ours (M5-SymPI, Overall CSSR = 85.68%)",
        dark_interior=True,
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

    print(f"[DONE] Saved polar CSSR heatmaps to {OUT_DIR}")


if __name__ == "__main__":
    main()
