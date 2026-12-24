#!/usr/bin/env python3
"""Plot publication-grade polar smooth continuous CSSR (%) heatmaps for
`/home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/` (strictly isolated from prior EXP.1 outputs!).

Style guarantees (matching user's exact specification):
  - Editorial botanical emerald continuous colormap (EditorialEmerald, higher CSSR = darker)
  - 8 radial 45-deg light-gray dashed spokes
  - ALL THREE concentric distance rings (Zone A, Zone B, Zone C1) in IDENTICAL light-gray dashed style
  - Light-gray text, lines, frame, arrows, and colorbar throughout (zero harsh black!)
  - Right colorbar labeled "CSSR (%)"
  - Explicit physical Badminton Net Plane hatched cap (x > 1.50 m)
  - Unambiguous court-plane spawn-offset coordinates (Delta_p0 = p_base^(0) - p_anchor*):
      90 deg (Top):    Near-Net Spawn (Backward Retreat)
     270 deg (Bottom): Rear-Court Spawn (Forward Approach)
       0 deg (Right):  Right-Court Spawn (Left Strafe)
     180 deg (Left):   Left-Court Spawn (Right Strafe)
  - Auto-scaled non-overlapping callouts for wider Zone A / B / C1 rings.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.patches import Circle, Polygon
import matplotlib.pyplot as plt
import numpy as np

SIM_SRC = Path("/home/autodrive/LZQW/EXP-paper/EXP1_correct_v2/data")
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/EXP1_correct_v2")
NET_SAFE_MAX_X_M = 1.155

GRAY_RING_DASH = "#B8C2CA"
GRAY_SPOKE = "#C8D1D8"
GRAY_OUTER_FRAME = "#A8B2BA"
GRAY_TEXT_INNER = "#EDF2F4"
GRAY_TEXT_OUTER = "#7E8891"
GRAY_NET_LINE = "#9BA6AF"
GRAY_NET_HATCH = "#D2DAE0"
GRAY_ARROW = "#949FA8"
GRAY_DOT = "#EEF3F5"
GRAY_LEADER = "#C6D0D6"


def build_editorial_emerald_cmap() -> mcolors.LinearSegmentedColormap:
    stops = [
        (0.00, "#FAFBF7"),
        (0.12, "#EEF5EC"),
        (0.26, "#D3E7D6"),
        (0.42, "#A6D0B7"),
        (0.58, "#6BB092"),
        (0.74, "#398A6E"),
        (0.88, "#1E6954"),
        (1.00, "#0D4336"),
    ]
    return mcolors.LinearSegmentedColormap.from_list("EditorialEmerald", stops, N=512)


def load_episodes_xy(json_path: Path, metric_key: str = "CSSR_rel", weight: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = json.loads(json_path.read_text())
    eps = raw["episodes"] if isinstance(raw, dict) else raw
    xs, ys_plot, vals, ws = [], [], [], []
    for e in eps:
        if e.get("net_blocked", False):
            continue
        dx, dy = float(e["delta_xy_m"][0]), float(e["delta_xy_m"][1])
        xs.append(-dy)
        ys_plot.append(dx)
        vals.append(100.0 if e[metric_key] else 0.0)
        ws.append(weight)
    return np.array(xs), np.array(ys_plot), np.array(vals), np.array(ws)


def evaluate_cartesian_nw_kde(
    xs: np.ndarray,
    ys_p: np.ndarray,
    vals: np.ndarray,
    ws: np.ndarray,
    *,
    r_max: float = 1.20,
    n_r: int = 240,
    n_th: int = 361,
    sigma_xy: float = 0.145,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_grid = np.linspace(0.0, r_max, n_r)
    th_grid = np.linspace(0.0, 2.0 * math.pi, n_th)
    R, TH = np.meshgrid(r_grid, th_grid, indexing="ij")
    GX = R * np.cos(TH)
    GY = R * np.sin(TH)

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
    zone_bounds: tuple[float, float, float, float],
    net_clear_dx: float,
    title: str | None = None,
    show_sample_nodes: np.ndarray | None = None,
    dark_center: bool = True,
) -> Any:
    za, zb, zc1, r_outer = zone_bounds
    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    bg_circle = Circle((0.0, 0.0), r_outer, facecolor="#FAFBF7", edgecolor="none", zorder=0)
    ax.add_patch(bg_circle)

    mesh = ax.pcolormesh(X, Y, Z, cmap=cmap, norm=norm, shading="gouraud", rasterized=True, zorder=1)
    th_clip = np.linspace(0.0, 2.0 * math.pi, 720)
    cx = r_outer * np.cos(th_clip)
    cy = np.minimum(r_outer * np.sin(th_clip), net_clear_dx)
    own_half_poly = Polygon(np.column_stack((cx, cy)), closed=True, transform=ax.transData)
    mesh.set_clip_path(own_half_poly)

    Z_masked = np.where(Y <= net_clear_dx + 0.004, Z, np.nan)
    ax.contour(
        X, Y, Z_masked,
        levels=[20, 40, 60, 80],
        colors=["#6E8579"],
        linewidths=0.55,
        alpha=0.24,
        zorder=2,
    )

    x_chord = math.sqrt(max(0.0, r_outer * r_outer - net_clear_dx * net_clear_dx))
    th_a = math.asin(min(1.0, max(-1.0, net_clear_dx / r_outer)))
    th_cap = np.linspace(th_a, math.pi - th_a, 240)
    cap_pts = np.column_stack((r_outer * np.cos(th_cap), r_outer * np.sin(th_cap)))
    cap_poly = Polygon(cap_pts, closed=True, facecolor="#F4F6F8", edgecolor="none", zorder=3)
    ax.add_patch(cap_poly)
    cap_hatch = Polygon(
        cap_pts, closed=True, facecolor="none", edgecolor=GRAY_NET_HATCH,
        hatch="////", linewidth=0.0, zorder=3.2,
    )
    ax.add_patch(cap_hatch)

    for deg in range(0, 360, 45):
        rad = math.radians(deg)
        ax.plot(
            [0.0, r_outer * math.cos(rad)],
            [0.0, r_outer * math.sin(rad)],
            linestyle="--", linewidth=0.95, color=GRAY_SPOKE, alpha=0.78, zorder=4,
        )

    # Identical light-gray dashed concentric rings for Zone A, Zone B, Zone C1
    for r_ring in (za, zb, zc1):
        circ = Circle(
            (0.0, 0.0), r_ring, fill=False,
            linestyle=(0, (5.0, 3.2)), linewidth=1.55,
            edgecolor=GRAY_RING_DASH, alpha=0.92, zorder=5,
        )
        ax.add_patch(circ)

    ax.plot(
        [-x_chord, x_chord], [net_clear_dx, net_clear_dx],
        linestyle="-.", linewidth=1.65, color=GRAY_NET_LINE, zorder=6,
    )
    net_lbl_y = 0.5 * (net_clear_dx + r_outer)
    ax.text(
        0.0, net_lbl_y,
        "Net Plane / Opponent Half\n(Blocked, x > 1.50 m)",
        ha="center", va="center", fontsize=8.6, color="#7E8993",
        style="italic", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F6F8", edgecolor="none", alpha=0.88),
        zorder=8,
    )

    if show_sample_nodes is not None and len(show_sample_nodes):
        ax.scatter(
            show_sample_nodes[:, 0], show_sample_nodes[:, 1],
            s=9.0, facecolor="none", edgecolor="#8FA0A8",
            linewidths=0.65, alpha=0.55, zorder=6.5,
        )

    outer_ring = Circle(
        (0.0, 0.0), r_outer, fill=False, linestyle="-",
        linewidth=2.0, edgecolor=GRAY_OUTER_FRAME, zorder=7,
    )
    ax.add_patch(outer_ring)

    # Auto-positioned clean callouts outside zc1 in the open ivory wedges (zero overlap!)
    x_callout_top = max(0.74, zc1 + 0.14)
    x_callout_bot = max(0.76, zc1 + 0.16)
    y_callout_top = min(0.24, max(0.16, net_clear_dx - 0.15))
    y_callout_bot = -0.26

    dot_col = GRAY_DOT if dark_center else GRAY_TEXT_OUTER
    ax.plot(0.0, 0.0, marker="o", markersize=4.6, color=dot_col, markeredgecolor="#7E8D88", markeredgewidth=0.65, zorder=8)
    ax.annotate(
        "Takeoff Anchor\n(d = 0 m)",
        xy=(-0.020, 0.008),
        xytext=(-x_callout_top, y_callout_top),
        ha="right", va="center", fontsize=8.0, color=GRAY_TEXT_OUTER, linespacing=1.08,
        arrowprops=dict(arrowstyle="-", color=GRAY_LEADER, lw=0.95, shrinkA=2, shrinkB=2),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FAFBF7", edgecolor="none", alpha=0.82),
        zorder=9,
    )

    r_a_pt = 0.72 * za
    ax.annotate(
        f"Zone A\n(0–{za:.2f} m)",
        xy=(r_a_pt * math.cos(math.radians(22)), r_a_pt * math.sin(math.radians(22))),
        xytext=(x_callout_top, y_callout_top),
        ha="left", va="center", fontsize=8.0, color=GRAY_TEXT_OUTER, linespacing=1.08,
        arrowprops=dict(arrowstyle="-", color=GRAY_LEADER, lw=0.95, shrinkA=2, shrinkB=1),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FAFBF7", edgecolor="none", alpha=0.82),
        zorder=9,
    )

    r_b_mid = 0.50 * (za + zb)
    ax.annotate(
        f"Zone B\n({za:.2f}–{zb:.2f} m)",
        xy=(r_b_mid * math.cos(math.radians(202)), r_b_mid * math.sin(math.radians(202))),
        xytext=(-x_callout_bot, y_callout_bot),
        ha="right", va="center", fontsize=8.0, color=GRAY_TEXT_OUTER, linespacing=1.08,
        arrowprops=dict(arrowstyle="-", color=GRAY_LEADER, lw=0.95, shrinkA=2, shrinkB=1),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FAFBF7", edgecolor="none", alpha=0.82),
        zorder=9,
    )

    r_c1_mid = 0.50 * (zb + zc1)
    ax.annotate(
        f"Zone C1\n({zb:.2f}–{zc1:.2f} m)",
        xy=(r_c1_mid * math.cos(math.radians(-22)), r_c1_mid * math.sin(math.radians(-22))),
        xytext=(x_callout_bot, y_callout_bot),
        ha="left", va="center", fontsize=8.0, color=GRAY_TEXT_OUTER, linespacing=1.08,
        arrowprops=dict(arrowstyle="-", color=GRAY_LEADER, lw=0.95, shrinkA=2, shrinkB=1),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FAFBF7", edgecolor="none", alpha=0.82),
        zorder=9,
    )

    r_c2_lbl = 0.54 * (zc1 + r_outer)
    ax.text(
        r_c2_lbl * math.cos(math.radians(-58)), r_c2_lbl * math.sin(math.radians(-58)),
        f"Zone C2\n(>{zc1:.2f} m)",
        ha="center", va="center", fontsize=8.2, color=GRAY_TEXT_OUTER, linespacing=1.10, zorder=9,
    )

    arrow_kw = dict(
        arrowstyle="-|>,head_length=0.50,head_width=0.26",
        lw=1.15, edgecolor=GRAY_ARROW, facecolor="#FAFBF7",
    )
    a_in = r_outer * 0.81
    a_out = r_outer * 0.965
    ax.annotate("", xy=(0.0, a_out), xytext=(0.0, a_in), arrowprops=arrow_kw, zorder=7.5)
    ax.annotate("", xy=(0.0, -a_out), xytext=(0.0, -a_in), arrowprops=arrow_kw, zorder=7.5)
    ax.annotate("", xy=(a_out, 0.0), xytext=(a_in, 0.0), arrowprops=arrow_kw, zorder=7.5)
    ax.annotate("", xy=(-a_out, 0.0), xytext=(-a_in, 0.0), arrowprops=arrow_kw, zorder=7.5)

    pad_v = r_outer * 0.042
    pad_h = r_outer * 0.040
    ax.text(0.0, r_outer + pad_v, "90°  Near-Net Spawn (Backward Retreat)", ha="center", va="bottom", fontsize=9.4, color=GRAY_TEXT_OUTER, zorder=9)
    ax.text(0.0, -(r_outer + pad_v), "270°  Rear-Court Spawn (Forward Approach)", ha="center", va="top", fontsize=9.4, color=GRAY_TEXT_OUTER, zorder=9)
    ax.text(r_outer + pad_h, 0.0, "0°\nRight-Court\n(Left Strafe)", ha="left", va="center", fontsize=8.6, color=GRAY_TEXT_OUTER, linespacing=1.12, zorder=9)
    ax.text(-(r_outer + pad_h), 0.0, "180°\nLeft-Court\n(Right Strafe)", ha="right", va="center", fontsize=8.6, color=GRAY_TEXT_OUTER, linespacing=1.12, zorder=9)

    for deg in (45, 135, 225, 315):
        rad = math.radians(deg)
        rr = r_outer * 1.08
        ax.text(rr * math.cos(rad), rr * math.sin(rad), f"{deg}°", ha="center", va="center", fontsize=9.2, color=GRAY_TEXT_OUTER, zorder=9)

    if title:
        ax.set_title(title, fontsize=10.5, color="#737D86", fontweight="bold", pad=22)

    ax.set_xlim(-(r_outer * 1.38), r_outer * 1.38)
    ax.set_ylim(-(r_outer * 1.19), r_outer * 1.19)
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

    p41_sum = json.loads((SIM_SRC / "polar41_ours_sim/summary.json").read_text())
    ours_sum = json.loads((SIM_SRC / "M_ours_sim/summary.json").read_text())
    zb_raw = p41_sum.get("zone_bounds_m", ours_sum.get("zone_bounds_m", [0.20, 0.45, 0.65, 1.20]))
    zone_bounds = (float(zb_raw[0]), float(zb_raw[1]), float(zb_raw[2]), float(zb_raw[3]))
    r_outer = zone_bounds[3]
    anchor_xy = p41_sum.get("anchor_xy_m", [0.78637, 0.00983])
    net_clear_dx = NET_SAFE_MAX_X_M - float(anchor_xy[0])

    cmap = build_editorial_emerald_cmap()
    norm = mcolors.Normalize(vmin=0.0, vmax=100.0, clip=True)

    xp41, yp41, vp41, wp41 = load_episodes_xy(SIM_SRC / "polar41_ours_sim/episodes.json", "CSSR_rel", weight=1.0)
    unique_nodes = np.unique(np.column_stack((np.round(xp41, 4), np.round(yp41, 4))), axis=0)
    R, TH, Z_p41 = evaluate_cartesian_nw_kde(xp41, yp41, vp41, wp41, r_max=r_outer, sigma_xy=0.15)

    xm, ym, vm, wm = load_episodes_xy(SIM_SRC / "M_ours_sim/episodes.json", "CSSR_rel", weight=1.0)
    x0, y0, v0, w0 = load_episodes_xy(SIM_SRC / "M0_d0_anchor/episodes.json", "CSSR_rel", weight=0.5)
    xc = np.concatenate((xp41, xm, x0))
    yc = np.concatenate((yp41, ym, y0))
    vc = np.concatenate((vp41, vm, v0))
    wc = np.concatenate((wp41, wm, w0))
    _, _, Z_comb = evaluate_cartesian_nw_kde(xc, yc, vc, wc, r_max=r_outer, sigma_xy=0.155)

    print(f"=== EXP1_correct Simultaneous t=0 Polar CSSR Field (bounds={zone_bounds}, net_dx={net_clear_dx:.4f}m) ===")
    for tag, Zf in [(f"Combined (N={len(xc)} legal)", Z_comb), (f"Pure Polar41 (N={len(xp41)} legal)", Z_p41)]:
        print(f"  [{tag}]")
        for lbl, deg in [("Right 0°", 0), ("Near-Net 90°", 90), ("Left 180°", 180), ("Rear-Court 270°", 270)]:
            it = int(round(deg))
            pts = [f"r={rc:.2f}:{Zf[int(np.argmin(np.abs(R[:, 0] - rc))), it]:.1f}%" for rc in (0.00, 0.14, 0.30, 0.50, 0.65, 0.90, 1.20)]
            print(f"    {lbl:16s}: " + " | ".join(pts))

    def save_single(Z_field: np.ndarray, stem: str, nodes: np.ndarray | None = None) -> None:
        fig = plt.figure(figsize=(9.6, 7.0), facecolor="white")
        ax = fig.add_axes([0.02, 0.04, 0.80, 0.92])
        cax = fig.add_axes([0.855, 0.12, 0.028, 0.76])
        cf = draw_simultaneous_polar_panel(
            ax, R, TH, Z_field, cmap=cmap, norm=norm,
            zone_bounds=zone_bounds, net_clear_dx=net_clear_dx,
            show_sample_nodes=nodes, dark_center=True,
        )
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

    save_single(Z_comb, "polar_cssr_heatmap_ours", nodes=None)
    save_single(Z_p41, "polar_cssr_heatmap_ours_polar41_matched", nodes=unique_nodes)

    static_ep = SIM_SRC / "M_static_jump/episodes.json"
    static_sum_p = SIM_SRC / "M_static_jump/summary.json"
    if static_ep.exists() and static_sum_p.exists():
        static_sum = json.loads(static_sum_p.read_text())
        xs_st, ys_st, vs_st, ws_st = load_episodes_xy(static_ep, "CSSR_rel", weight=1.0)
        _, _, Z_static = evaluate_cartesian_nw_kde(xs_st, ys_st, vs_st, ws_st, r_max=r_outer, sigma_xy=0.14)
        st_abc1 = (static_sum.get("overall_abc1_384") or static_sum["overall_abc1"])["CSSR_rel"]["pct"]
        ours_abc1 = (ours_sum.get("overall_abc1_384") or ours_sum["overall_abc1"])["CSSR_rel"]["pct"]

        fig2 = plt.figure(figsize=(16.2, 6.8), facecolor="white")
        ax_l = fig2.add_axes([0.01, 0.04, 0.44, 0.84])
        ax_r = fig2.add_axes([0.46, 0.04, 0.44, 0.84])
        cax2 = fig2.add_axes([0.922, 0.12, 0.018, 0.72])

        draw_simultaneous_polar_panel(
            ax_l, R, TH, Z_static, cmap=cmap, norm=norm,
            zone_bounds=zone_bounds, net_clear_dx=net_clear_dx,
            title=f"(a) Static Jump Baseline (No-Move, A+B+C1 CSSR = {st_abc1:.2f}%)",
            dark_center=st_abc1 >= 40.0,
        )
        cf2 = draw_simultaneous_polar_panel(
            ax_r, R, TH, Z_comb, cmap=cmap, norm=norm,
            zone_bounds=zone_bounds, net_clear_dx=net_clear_dx,
            title=f"(b) Ours (Action Corrector V2 + Stage-4, A+B+C1 CSSR = {ours_abc1:.2f}%)",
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
        print("[DONE] Also saved polar_cssr_heatmap_static_vs_ours.{png,pdf}")

    print(f"[DONE] Saved simultaneous polar CSSR heatmaps (PNG + PDF) to {OUT_DIR}")


if __name__ == "__main__":
    main()
