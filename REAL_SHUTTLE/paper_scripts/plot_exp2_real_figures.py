#!/usr/bin/env python3
"""Generate publication-grade Exp. 2 Real Feathered Shuttlecock (L = 4.1 m) Figures in
/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.2/:
  1. `fig_exp2_spatiotemporal_scatter.{png,pdf}`:
       Twin-panel Fig. 2-style minimalist continuous-colorbar scatter (Initial Offset d_xy vs
       Available Time T_avail) comparing Ours (Jump-Smash DSR %) vs Ground Hit (LRS %, 0% DSR)
       on matched exact 16 kHz real-shuttle episodes.
  2. `fig_exp2_spatiotemporal_envelope_ours.{png,pdf}`:
       Standalone single-panel Spatiotemporal Reachability Envelope (Ours, 1,792 × 16 kHz episodes)
       with empirical >80% DSR / 50% DSR / Kinematic Limit haloed contours.
  3. `fig_exp2_tactical_kinematics_scatter.{png,pdf}`:
       Twin-panel minimalist scatter proving the geometric tactical advantage of jumping on real
       feathered shuttlecock physics (L = 4.1 m):
         (a) Contact Height z_hit (m) vs Outgoing Elevation Angle theta_out (deg), colored by T_opp (s)
         (b) Opponent Landing Distance d_land (m) vs Outgoing Speed v_out (m/s), colored by T_opp (s)
  4. `fig_exp2_spatial_lrs_vs_dsr.{png,pdf}`:
         (a) Zone-wise LRS vs DSR grouped bar chart (d=0, Zone A, B, C1, Overall A+B+C1)
         (b) Opponent half-court (x_land, y_land) real landing footprint scatter.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.2/data")
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.2")


def nw_smooth_2d(
    x: np.ndarray, y: np.ndarray, v: np.ndarray,
    gx: np.ndarray, gy: np.ndarray, sx: float, sy: float,
) -> np.ndarray:
    """2D Gaussian Nadaraya-Watson smoother for empirical iso-rate contours."""
    GX, GY = np.meshgrid(gx, gy, indexing="xy")
    Z = np.zeros_like(GX, dtype=np.float64)
    for j in range(GX.shape[0]):
        dx = (GX[j][:, None] - x[None, :]) / sx
        dy = (GY[j][:, None] - y[None, :]) / sy
        W = np.exp(-0.5 * (dx * dx + dy * dy))
        Z[j, :] = (W @ v) / np.maximum(W.sum(axis=1), 1e-12)
    return np.clip(Z, 0.0, 100.0)


def nw_at_points(x: np.ndarray, y: np.ndarray, v: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Evaluate local empirical probability (%) at each scatter point for Fig. 2-style coloring."""
    dx = (x[:, None] - x[None, :]) / sx
    dy = (y[:, None] - y[None, :]) / sy
    W = np.exp(-0.5 * (dx * dx + dy * dy))
    return np.clip((W @ v) / np.maximum(W.sum(axis=1), 1e-12), 0.0, 100.0)


def style_fig2_axes(ax: plt.Axes) -> None:
    """Clean minimalist scatter axes matching Fig. 2 (no top/right spines, crisp ticks)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4A525A")
    ax.spines["bottom"].set_color("#4A525A")
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.tick_params(colors="#3D454D", labelsize=9.5, length=3.8, width=0.85)
    ax.grid(True, linestyle=":", linewidth=0.55, color="#D8DFE5", alpha=0.75, zorder=0)


def draw_crisp_contours(
    ax: plt.Axes, gx: np.ndarray, gy: np.ndarray, Z: np.ndarray,
    levels: list[float], labels: dict[float, str],
    colors: list[str], styles: list[str], manual=None,
) -> None:
    """Draw high-contrast contours with subtle white halo so curves pop over scatter dots."""
    valid_idx = [i for i, lv in enumerate(levels) if float(Z.min()) < lv < float(Z.max())]
    if not valid_idx:
        return
    use_levels = [levels[i] for i in valid_idx]
    use_colors = [colors[i] for i in valid_idx]
    use_styles = [styles[i] for i in valid_idx]
    use_lws = [[1.85, 1.60, 1.60][min(i, 2)] for i in valid_idx]
    use_manual = [manual[i] for i in valid_idx] if manual is not None else False

    cs = ax.contour(gx, gy, Z, levels=use_levels, colors=use_colors, linewidths=use_lws,
                    linestyles=use_styles, zorder=4)
    halo = [pe.withStroke(linewidth=3.2, foreground="white", alpha=0.92)]
    cs.set_path_effects(halo)
    clbls = ax.clabel(cs, fmt=labels, inline=True, inline_spacing=4, fontsize=8.3, manual=use_manual)
    for txt in clbls:
        txt.set_fontweight("bold")
        txt.set_path_effects([pe.withStroke(linewidth=2.8, foreground="white", alpha=0.95)])


def plot_spatiotemporal_figures(js_sweep: dict[str, Any], gh_sweep: dict[str, Any]) -> None:
    js_all = js_sweep["episodes"]
    gh_m = gh_sweep["episodes"]
    max_gh_dt = max(float(e["dt_clear_s"]) for e in gh_m)
    js_m = [e for e in js_all if float(e["dt_clear_s"]) <= max_gh_dt + 0.02]

    jx_m = np.array([e["d_xy_m"] for e in js_m], dtype=np.float64)
    jy_m = np.array([e["T_avail_s"] for e in js_m], dtype=np.float64)
    jv_m = np.array([100.0 if e["DSR"] else 0.0 for e in js_m], dtype=np.float64)
    jc_m = nw_at_points(jx_m, jy_m, jv_m, sx=0.14, sy=0.16)

    gx_pts = np.array([e["d_xy_m"] for e in gh_m], dtype=np.float64)
    gy_pts = np.array([e["T_avail_s"] for e in gh_m], dtype=np.float64)
    gv_m = np.array([100.0 if e["LRS"] else 0.0 for e in gh_m], dtype=np.float64)
    gc_m = nw_at_points(gx_pts, gy_pts, gv_m, sx=0.14, sy=0.16)

    y_lo_m = max(0.60, float(min(jy_m.min(), gy_pts.min())) - 0.03)
    y_hi_m = float(max(jy_m.max(), gy_pts.max())) + 0.04
    grid_x = np.linspace(0.0, 1.50, 130)
    grid_y_m = np.linspace(y_lo_m, y_hi_m, 120)
    Z_js_m = nw_smooth_2d(jx_m, jy_m, jv_m, grid_x, grid_y_m, sx=0.15, sy=0.17)
    Z_gh_m = nw_smooth_2d(gx_pts, gy_pts, gv_m, grid_x, grid_y_m, sx=0.16, sy=0.18)

    cmap = plt.get_cmap("viridis")
    norm = mcolors.Normalize(vmin=0.0, vmax=100.0)

    # 1. Twin-Panel Fig. 2-Style Scatter: Jump-Smash DSR vs Ground Hit LRS (Matched 5 bands, N=1,280 each)
    fig = plt.figure(figsize=(11.5, 4.6), facecolor="white")
    ax1 = fig.add_axes([0.072, 0.16, 0.375, 0.74])
    ax2 = fig.add_axes([0.505, 0.16, 0.375, 0.74])
    cax = fig.add_axes([0.902, 0.19, 0.018, 0.68])

    ord_j = np.argsort(jc_m)
    sc1 = ax1.scatter(jx_m[ord_j], jy_m[ord_j], c=jc_m[ord_j], cmap=cmap, norm=norm,
                      s=14.0, alpha=0.88, linewidths=0.0, rasterized=True, zorder=2)
    draw_crisp_contours(
        ax1, grid_x, grid_y_m, Z_js_m,
        levels=[10.0, 50.0, 80.0],
        labels={10.0: "Kinematic Limit", 50.0: "50% DSR", 80.0: ">80% DSR"},
        colors=["#1F2429", "#0F5C91", "#0D4336"],
        styles=["-", "--", "-"],
        manual=[(0.80, y_lo_m + 0.58 * (y_hi_m - y_lo_m)),
                (0.55, y_lo_m + 0.62 * (y_hi_m - y_lo_m)),
                (0.28, y_lo_m + 0.76 * (y_hi_m - y_lo_m))],
    )
    style_fig2_axes(ax1)
    ax1.set_xlim(-0.03, 1.53)
    ax1.set_ylim(y_lo_m - 0.02, y_hi_m + 0.03)
    ax1.set_xlabel(r"Initial Offset $d_{xy}$ (m)", fontsize=10.5, color="#262C32", labelpad=5)
    ax1.set_ylabel(r"Available Time $T_{\mathrm{avail}}$ (s)", fontsize=10.5, color="#262C32", labelpad=5)
    ax1.set_title(r"Ours (Jump-Smash, $L=4.1$ m) — Downward Smash (DSR)", fontsize=10.0, color="#1F2429", pad=9)

    ord_g = np.argsort(gc_m)
    ax2.scatter(gx_pts[ord_g], gy_pts[ord_g], c=gc_m[ord_g], cmap=cmap, norm=norm,
                s=14.0, alpha=0.88, linewidths=0.0, rasterized=True, zorder=2)
    draw_crisp_contours(
        ax2, grid_x, grid_y_m, Z_gh_m,
        levels=[50.0, 80.0],
        labels={50.0: "50% LRS", 80.0: "80% LRS"},
        colors=["#0F5C91", "#0D4336"],
        styles=["--", "-"],
        manual=[(0.85, y_lo_m + 0.48 * (y_hi_m - y_lo_m)),
                (0.32, y_lo_m + 0.72 * (y_hi_m - y_lo_m))],
    )
    ax2.text(
        0.97, 0.06, "Downward Smash Rate\nDSR = 0.00% everywhere\n" + r"($z_{\mathrm{hit}} < 1.524\,\mathrm{m}$ net)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.2, color="#8C2D19", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF8F5", edgecolor="#D89B8F", linewidth=0.9, alpha=0.95),
        zorder=6,
    )
    style_fig2_axes(ax2)
    ax2.set_xlim(-0.03, 1.53)
    ax2.set_ylim(y_lo_m - 0.02, y_hi_m + 0.03)
    ax2.set_xlabel(r"Initial Offset $d_{xy}$ (m)", fontsize=10.5, color="#262C32", labelpad=5)
    ax2.set_title(r"Ground Hit (eth_normal_hit, $L=4.1$ m) — Legal Return (LRS)", fontsize=10.0, color="#1F2429", pad=9)

    cbar = fig.colorbar(sc1, cax=cax, ticks=[0, 20, 40, 60, 80, 100])
    cbar.set_label("Local Empirical Rate (%)", fontsize=10.0, color="#262C32", labelpad=8)
    cbar.ax.tick_params(labelsize=9.0, colors="#3D454D", length=3.5)
    cbar.outline.set_edgecolor("#7A848D")
    cbar.outline.set_linewidth(0.85)

    fig.savefig(OUT_DIR / "fig_exp2_spatiotemporal_scatter.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "fig_exp2_spatiotemporal_scatter.pdf", facecolor="white")
    plt.close(fig)

    # 2. Standalone Single-Panel Fig. 1B-style Scatter for Ours (matched physical badminton envelope: 1,280 x 16 kHz, T_avail in [0.74, 1.91] s, apex <= 6.0 m)
    fig_s = plt.figure(figsize=(6.5, 4.8), facecolor="white")
    ax = fig_s.add_axes([0.13, 0.15, 0.69, 0.75])
    cax_s = fig_s.add_axes([0.845, 0.18, 0.030, 0.69])
    scs = ax.scatter(jx_m[ord_j], jy_m[ord_j], c=jc_m[ord_j], cmap=cmap, norm=norm,
                     s=14.5, alpha=0.88, linewidths=0.0, rasterized=True, zorder=2)
    draw_crisp_contours(
        ax, grid_x, grid_y_m, Z_js_m,
        levels=[10.0, 50.0, 80.0],
        labels={10.0: "Kinematic Limit", 50.0: "50% DSR", 80.0: ">80% DSR"},
        colors=["#1F2429", "#0F5C91", "#0D4336"],
        styles=["-", "--", "-"],
        manual=[(0.82, 1.38), (0.56, 1.42), (0.34, 1.44)],
    )
    style_fig2_axes(ax)
    ax.set_xlim(-0.03, 1.53)
    ax.set_ylim(y_lo_m - 0.01, y_hi_m + 0.02)
    ax.set_xlabel(r"Initial Offset $d_{xy}$ (m)", fontsize=11.0, color="#222222", labelpad=5)
    ax.set_ylabel(r"Available Time $T_{\mathrm{avail}}$ (s)", fontsize=11.0, color="#222222", labelpad=5)
    ax.set_title(r"Spatiotemporal Reachability Envelope (Ours, $L=4.1$ m, 1,280 $\times$ 16 kHz)", fontsize=10.1, color="#1F2429", pad=10)
    cb_s = fig_s.colorbar(scs, cax=cax_s, ticks=[0, 20, 40, 60, 80, 100])
    cb_s.set_label("Downward Smash Rate — DSR (%)", fontsize=10.0, color="#222222", labelpad=7)
    cb_s.ax.tick_params(labelsize=9.2, colors="#3D454D", length=3.5)
    cb_s.outline.set_edgecolor("#7A848D")
    cb_s.outline.set_linewidth(0.85)
    fig_s.savefig(OUT_DIR / "fig_exp2_spatiotemporal_envelope_ours.png", dpi=300, facecolor="white")
    fig_s.savefig(OUT_DIR / "fig_exp2_spatiotemporal_envelope_ours.pdf", facecolor="white")
    plt.close(fig_s)


def plot_tactical_kinematics_scatter(js_eps: list[dict[str, Any]], opt_eps: list[dict[str, Any]], nom_eps: list[dict[str, Any]]) -> None:
    """Twin-panel minimalist Fig. 2-style scatter proving the geometric tactical law on real shuttlecock (L=4.1 m)."""
    abc1 = {"zone_a_micro", "zone_b_approach", "zone_c1_extend", "d0_anchor"}

    def filt(eps: list[dict[str, Any]], req: str = "LRS") -> list[dict[str, Any]]:
        return [e for e in eps if e["zone_key"] in abc1 and e[req] and e["T_opp_s"] is not None and e["theta_out_deg"] is not None]

    j_lrs = filt(js_eps, "LRS")
    o_lrs = filt(opt_eps, "LRS")
    n_lrs = filt(nom_eps, "LRS")

    fig = plt.figure(figsize=(11.4, 4.6), facecolor="white")
    ax1 = fig.add_axes([0.075, 0.16, 0.37, 0.74])
    ax2 = fig.add_axes([0.515, 0.16, 0.36, 0.74])
    cax = fig.add_axes([0.900, 0.19, 0.018, 0.68])

    cmap = plt.get_cmap("viridis_r")
    all_topp = [e["T_opp_s"] for e in j_lrs + o_lrs + n_lrs]
    norm_t = mcolors.Normalize(vmin=max(0.30, min(all_topp) - 0.02), vmax=min(1.25, max(all_topp) + 0.02))

    # Panel 1: z_hit vs theta_out colored by T_opp (s)
    for arr, mk, lbl in [
        (j_lrs, "o", "Ours (Jump-Smash, Step 32B)"),
        (o_lrs, "^", "Ground Hit (Optimal Aim 4.30 m)"),
        (n_lrs, "s", "Ground Hit (Nominal Aim 3.90 m)"),
    ]:
        xs = np.array([e["z_hit_m"] for e in arr])
        ys = np.array([e["theta_out_deg"] for e in arr])
        cs = np.array([e["T_opp_s"] for e in arr])
        sc = ax1.scatter(xs, ys, c=cs, cmap=cmap, norm=norm_t, marker=mk, s=16, alpha=0.82, linewidths=0.0, label=lbl, zorder=3)

    ax1.axvline(1.524, color="#8C2D19", linestyle="--", linewidth=1.25, alpha=0.85, zorder=2)
    ax1.axhline(0.0, color="#0F5C91", linestyle="--", linewidth=1.15, alpha=0.80, zorder=2)
    ax1.text(1.538, 63.0, "Net Height\n(1.524 m)", ha="left", va="top", fontsize=8.2, color="#8C2D19", style="italic")
    ax1.text(1.13, 3.0, r"Upward Lift ($\theta_{\mathrm{out}} > 0^\circ$)", ha="left", va="bottom", fontsize=8.0, color="#0F5C91")
    ax1.text(1.13, -3.5, r"Downward Smash ($\theta_{\mathrm{out}} < 0^\circ$)", ha="left", va="top", fontsize=8.0, color="#1B6B53", fontweight="bold")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D8DFE5", fontsize=7.8, markerscale=1.25)
    style_fig2_axes(ax1)
    ax1.set_xlim(1.10, 1.98)
    ax1.set_ylim(-50.0, 68.0)
    ax1.set_xlabel(r"Contact Height $z_{\mathrm{hit}}$ (m)", fontsize=10.5, color="#262C32", labelpad=5)
    ax1.set_ylabel(r"Outgoing Elevation Angle $\theta_{\mathrm{out}}$ ($^\circ$)", fontsize=10.5, color="#262C32", labelpad=4)
    ax1.set_title(r"(a) Geometric Law ($L=4.1$ m): Height Unlocks $\theta_{\mathrm{out}} < 0^\circ$ Smash", fontsize=9.8, color="#1F2429", pad=9)

    # Panel 2: d_land vs v_out colored by T_opp (s)
    for arr, mk, lbl in [
        (j_lrs, "o", "Ours (Jump-Smash)"),
        (o_lrs, "^", "Ground Hit (Optimal)"),
        (n_lrs, "s", "Ground Hit (Nominal)"),
    ]:
        xs = np.array([e["d_land_m"] for e in arr])
        ys = np.array([e["v_out_mps"] for e in arr])
        cs = np.array([e["T_opp_s"] for e in arr])
        ax2.scatter(xs, ys, c=cs, cmap=cmap, norm=norm_t, marker=mk, s=16, alpha=0.82, linewidths=0.0, label=lbl, zorder=3)

    ax2.axvspan(0.50, 2.50, color="#E8F4EE", alpha=0.55, zorder=1)
    ax2.text(1.50, 9.75, "Target Smash Box\n" + r"($d_{\mathrm{land}} \in [0.5,\,2.5]\,\mathrm{m}$)",
             ha="center", va="top", fontsize=7.9, color="#1B6B53", style="italic")
    style_fig2_axes(ax2)
    ax2.set_xlim(0.45, 3.80)
    ax2.set_ylim(4.3, 10.0)
    ax2.set_xlabel(r"Opponent-Side Landing Distance $d_{\mathrm{land}} = x_{\mathrm{land}} - 1.50$ (m)", fontsize=10.2, color="#262C32", labelpad=5)
    ax2.set_ylabel(r"Outgoing Shuttle Speed $v_{\mathrm{out}}$ (m/s)", fontsize=10.5, color="#262C32", labelpad=4)
    ax2.set_title(r"(b) Attack Penetration ($d_{\mathrm{land}}$) & Speed ($v_{\mathrm{out}}$)", fontsize=10.0, color="#1F2429", pad=9)

    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label(r"Opponent Reaction Time $T_{\mathrm{opp}}$ (s)", fontsize=10.0, color="#262C32", labelpad=8)
    cbar.ax.tick_params(labelsize=9.0, colors="#3D454D", length=3.5)
    cbar.outline.set_edgecolor("#7A848D")
    cbar.outline.set_linewidth(0.85)

    fig.savefig(OUT_DIR / "fig_exp2_tactical_kinematics_scatter.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "fig_exp2_tactical_kinematics_scatter.pdf", facecolor="white")
    plt.close(fig)


def plot_spatial_lrs_vs_dsr(js_d: dict[str, Any], opt_d: dict[str, Any]) -> None:
    """Left: Zone-wise LRS vs DSR grouped bars; Right: Opponent-court (x_land, y_land) landing footprint."""
    js_s, js_e = js_d["summary"], js_d["episodes"]
    opt_s, opt_e = opt_d["summary"], opt_d["episodes"]

    fig = plt.figure(figsize=(11.6, 4.7), facecolor="white")
    ax1 = fig.add_axes([0.07, 0.16, 0.44, 0.72])
    ax2 = fig.add_axes([0.58, 0.16, 0.39, 0.72])

    labels = ["Anchor\n(d = 0)", "Zone A\n[0, 0.06)", "Zone B\n[0.06, 0.34)", "Zone C1\n[0.34, 0.50]", "Overall\nA+B+C1"]
    blocks_js = [js_s["by_zone"]["d0_anchor"], js_s["by_zone"]["zone_a_micro"], js_s["by_zone"]["zone_b_approach"], js_s["by_zone"]["zone_c1_extend"], js_s["overall_abc1_384"]]
    blocks_opt = [opt_s["by_zone"]["d0_anchor"], opt_s["by_zone"]["zone_a_micro"], opt_s["by_zone"]["zone_b_approach"], opt_s["by_zone"]["zone_c1_extend"], opt_s["overall_abc1_384"]]

    x = np.arange(len(labels))
    w = 0.20
    vals_gh_lrs = [b["LRS"]["pct"] for b in blocks_opt]
    vals_js_lrs = [b["LRS"]["pct"] for b in blocks_js]
    vals_js_dsr = [b["DSR"]["pct"] for b in blocks_js]
    vals_gh_dsr = [b["DSR"]["pct"] for b in blocks_opt]

    b1 = ax1.bar(x - 1.5 * w, vals_gh_lrs, width=w, color="#8FB3D4", edgecolor="#5B84AA", linewidth=0.7, label="Ground Hit — LRS (%)", zorder=3)
    b2 = ax1.bar(x - 0.5 * w, vals_js_lrs, width=w, color="#6BB092", edgecolor="#3B7E63", linewidth=0.7, label="Ours (Jump-Smash) — LRS (%)", zorder=3)
    b3 = ax1.bar(x + 0.5 * w, vals_js_dsr, width=w, color="#1B6953", edgecolor="#0E4436", linewidth=0.7, label="Ours (Jump-Smash) — DSR (%)", zorder=3)
    b4 = ax1.bar(x + 1.5 * w, vals_gh_dsr, width=w, color="#D97A64", edgecolor="#A4432D", linewidth=0.7, label="Ground Hit — DSR (0.0%)", zorder=3)

    for bars, col in [(b1, "#41678B"), (b2, "#2F6C54"), (b3, "#0D4336")]:
        for rect in bars:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2.0, h + 1.6, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold")
    for rect in b4:
        ax1.text(rect.get_x() + rect.get_width() / 2.0, 1.8, "0", ha="center", va="bottom", fontsize=7.4, color="#A4432D", fontweight="bold")

    ax1.axhline(80.0, color="#9BA6AF", linestyle="--", linewidth=0.9, zorder=2)
    style_fig2_axes(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0.0, 126.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Success Rate (%)", fontsize=10.5, color="#262C32")
    ax1.set_title(r"(a) Spatial Efficacy ($L=4.1$ m): High LRS vs. Downward Smash (DSR)", fontsize=9.8, color="#1F2429", pad=9)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#D8DFE5", fontsize=7.5)

    abc1 = {"zone_a_micro", "zone_b_approach", "zone_c1_extend"}
    j_pts = np.array([e["first_landing_m"] for e in js_e if e["zone_key"] in abc1 and e["LRS"] and e["first_landing_m"]])
    o_pts = np.array([e["first_landing_m"] for e in opt_e if e["zone_key"] in abc1 and e["LRS"] and e["first_landing_m"]])

    ax2.add_patch(Rectangle((1.50, -2.59), 6.70, 5.18, facecolor="#FAFBF7", edgecolor="#8F9BA4", linewidth=1.2, zorder=1))
    ax2.add_patch(Rectangle((2.00, -1.00), 2.00, 2.00, facecolor="#E6F4EC", edgecolor="#2E7D5E", linestyle="--", linewidth=1.0, zorder=2))
    ax2.axvline(1.50, color="#8C2D19", linewidth=2.2, zorder=3)
    ax2.text(1.58, 2.40, "Net (x = 1.50 m)", ha="left", va="top", fontsize=7.8, color="#8C2D19", fontweight="bold")
    ax2.text(3.00, -1.16, "Smash Target Box\n" + r"$[2.0, 4.0] \times [-1.0, 1.0]$ m", ha="center", va="top", fontsize=7.4, color="#1B6B53", style="italic")

    ax2.scatter(o_pts[:, 0], o_pts[:, 1], c="#5A89B8", s=15, alpha=0.60, linewidths=0.0,
                label=rf"Ground Hit ($N={len(o_pts)}$, $\bar d_{{\mathrm{{land}}}}={np.mean(o_pts[:,0]-1.5):.2f}$ m)", zorder=4)
    ax2.scatter(j_pts[:, 0], j_pts[:, 1], c="#1B6953", s=16, alpha=0.72, linewidths=0.0,
                label=rf"Ours Jump-Smash ($N={len(j_pts)}$, $\bar d_{{\mathrm{{land}}}}={np.mean(j_pts[:,0]-1.5):.2f}$ m)", zorder=5)
    style_fig2_axes(ax2)
    ax2.set_xlim(1.30, 6.30)
    ax2.set_ylim(-2.85, 2.85)
    ax2.set_xlabel(r"Opponent-Court Longitudinal Position $x_{\mathrm{land}}$ (m)", fontsize=10.2, color="#262C32", labelpad=5)
    ax2.set_ylabel(r"Lateral Position $y_{\mathrm{land}}$ (m)", fontsize=10.2, color="#262C32", labelpad=4)
    ax2.set_title("(b) Opponent-Court Landing Footprint (A+B+C1 Legal Returns)", fontsize=10.0, color="#1F2429", pad=9)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.985, 0.91), frameon=True, facecolor="white", edgecolor="#D8DFE5", fontsize=7.6, markerscale=1.2)

    fig.savefig(OUT_DIR / "fig_exp2_spatial_lrs_vs_dsr.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "fig_exp2_spatial_lrs_vs_dsr.pdf", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kinematics-only", action="store_true", help="Plot only Figs 3 & 4 before spatiotemporal sweeps finish")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
    })

    js_d = json.loads((DATA_DIR / "exp2_jump_smash_ours/episodes.json").read_text())
    opt_d = json.loads((DATA_DIR / "exp2_ground_hit_optimal/episodes.json").read_text())
    nom_d = json.loads((DATA_DIR / "exp2_ground_hit_nominal/episodes.json").read_text())

    plot_tactical_kinematics_scatter(js_d["episodes"], opt_d["episodes"], nom_d["episodes"])
    plot_spatial_lrs_vs_dsr(js_d, opt_d)

    if not args.kinematics_only:
        js_sweep = json.loads((DATA_DIR / "spatiotemporal/spatiotemporal_sweep_jump_smash.json").read_text())
        gh_sweep = json.loads((DATA_DIR / "spatiotemporal/spatiotemporal_sweep_ground_hit.json").read_text())
        plot_spatiotemporal_figures(js_sweep, gh_sweep)
        print(f"[DONE] Saved ALL 4 Exp. 2 real-shuttle figures (PNG + PDF) to {OUT_DIR}")
    else:
        print(f"[DONE] Saved kinematics & spatial Exp. 2 real-shuttle figures (PNG + PDF) to {OUT_DIR}")


if __name__ == "__main__":
    main()
