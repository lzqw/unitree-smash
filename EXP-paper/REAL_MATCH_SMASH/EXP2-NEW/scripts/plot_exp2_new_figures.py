#!/usr/bin/env python3
"""RealMatchSmash128 EXP2-NEW: 3-Panel Common-Target & Paired Landing-Distance Audit Figures (L = 4.1 m)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import colors, cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

BASE_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW")
DATA_DIR = BASE_DIR / "data"
NET_X_M = 1.50
NET_TOP_Z_M = 1.524

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#111111",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_panel_data(panel_key: str) -> dict[str, Any]:
    gh = json.loads((DATA_DIR / f"grounded_{panel_key}/episodes.json").read_text())
    js = json.loads((DATA_DIR / f"jumpsmash_{panel_key}/episodes.json").read_text())
    gh_tr = json.loads((DATA_DIR / f"grounded_{panel_key}/trajectories_3d.json").read_text())
    js_tr = json.loads((DATA_DIR / f"jumpsmash_{panel_key}/trajectories_3d.json").read_text())
    return {
        "gh_eps": gh["episodes"], "js_eps": js["episodes"],
        "gh_map": {int(e["trial_global_idx"]): e for e in gh["episodes"]},
        "js_map": {int(e["trial_global_idx"]): e for e in js["episodes"]},
        "gh_tr": gh_tr, "js_tr": js_tr,
    }


def plot_main_3panel(pa_d: dict[str, Any], pb_d: dict[str, Any], audit: dict[str, Any], proto: dict[str, Any]) -> None:
    box_a = proto["target_regions"]["PanelA"]
    box_b = proto["target_regions"]["PanelB"]

    cmap = plt.get_cmap("viridis")
    norm = colors.Normalize(vmin=0.45, vmax=1.20)

    fig = plt.figure(figsize=(16.0, 5.55), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 5, width_ratios=[1.42, 0.08, 1.0, 1.0, 0.055], wspace=0.14, left=0.018, right=0.932, top=0.87, bottom=0.13)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax_gh = fig.add_subplot(gs[0, 2])
    ax_js = fig.add_subplot(gs[0, 3], sharex=ax_gh, sharey=ax_gh)
    cax = fig.add_subplot(gs[0, 4])

    ax3d.set_facecolor("white")
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.975, 0.980, 0.985, 0.7))
        axis.pane.set_edgecolor("#CCCCCC")

    ny_lo, ny_hi = -1.65, 1.65
    net_verts = [[(0.0, ny_lo, 0.0), (0.0, ny_hi, 0.0), (0.0, ny_hi, NET_TOP_Z_M), (0.0, ny_lo, NET_TOP_Z_M)]]
    ax3d.add_collection3d(Poly3DCollection(net_verts, facecolor="#B8C0C8", alpha=0.32, edgecolor="#555E68", linewidth=1.0))
    ax3d.plot([0.0, 0.0], [ny_lo, ny_hi], [NET_TOP_Z_M, NET_TOP_Z_M], color="#333A42", lw=2.0, zorder=10)

    for bname, box, col, ls in [("Panel A", box_a, "#1F6FA8", "-"), ("Panel B", box_b, "#C85A17", "--")]:
        d0, d1 = box["d_land_min"], box["d_land_max"]
        y0, y1 = box["y_min"], box["y_max"]
        verts = [[(d0, y0, 0.01), (d1, y0, 0.01), (d1, y1, 0.01), (d0, y1, 0.01)]]
        ax3d.add_collection3d(Poly3DCollection(verts, facecolor=col, alpha=0.12, edgecolor=col, linewidth=1.4, linestyle=ls))
        ax3d.plot([d0, d1, d1, d0, d0], [y0, y0, y1, y1, y0], [0.015] * 5, color=col, lw=1.5, ls=ls, zorder=6)

    rng = np.random.default_rng(20261225)
    for pd_obj, n_draw in [(pa_d, 14), (pb_d, 14)]:
        p_keys = [
            k for k in sorted(pd_obj["gh_map"])
            if pd_obj["gh_map"][k]["in_target"] and pd_obj["js_map"][k]["in_target"]
            and str(k) in pd_obj["gh_tr"] and str(k) in pd_obj["js_tr"]
        ]
        p_keys.sort(key=lambda k: abs(pd_obj["js_map"][k]["d_land_m"] - pd_obj["gh_map"][k]["d_land_m"]))
        pool = p_keys[: min(50, len(p_keys))]
        chosen = rng.choice(pool, size=min(n_draw, len(pool)), replace=False).tolist()
        for k in chosen:
            for tr_dict, ep_map, lw, alpha in [
                (pd_obj["gh_tr"], pd_obj["gh_map"], 1.15, 0.72),
                (pd_obj["js_tr"], pd_obj["js_map"], 1.35, 0.86),
            ]:
                pts = np.asarray(tr_dict[str(k)], dtype=np.float64)
                if len(pts) < 4:
                    continue
                t_s = float(ep_map[k]["T_flight_ms"]) / 1000.0
                col = cmap(norm(t_s))
                dx, dy, dz = pts[:, 1] - NET_X_M, pts[:, 2], pts[:, 3]
                ax3d.plot(dx, dy, dz, color=col, lw=lw, alpha=alpha, zorder=8)
                ax3d.scatter([dx[-1]], [dy[-1]], [0.02], color=col, s=11, edgecolors="none", alpha=0.92, zorder=9)

    ax3d.set_xlim(-1.45, 2.95)
    ax3d.set_ylim(-1.65, 1.65)
    ax3d.set_zlim(0.0, 2.85)
    ax3d.set_xlabel("Distance from Net $d$ (m)", fontsize=10.2, labelpad=6)
    ax3d.set_ylabel("Lateral $y$ (m)", fontsize=10.2, labelpad=5)
    ax3d.set_zlabel("Height $z$ (m)", fontsize=10.2, labelpad=4)
    ax3d.tick_params(labelsize=8.6, pad=1)
    ax3d.view_init(elev=19, azim=-68)
    ax3d.set_title("(a) 3D Trajectories to Shared Targets ($L = 4.1\\,\\mathrm{m}$)", fontsize=11.5, fontweight="bold", pad=10)

    js_z = audit["PanelA"]["paired_metrics"]["Ours"]["z_hit_m"]["mean"]
    gh_z = audit["PanelA"]["paired_metrics"]["Grounded"]["z_hit_m"]["mean"]
    ax3d.text2D(0.03, 0.90, f"Jump-Smash (Ours)\n$z_{{\\mathrm{{hit}}}} \\approx {js_z:.2f}\\,\\mathrm{{m}},\\ \\theta_{{\\mathrm{{out}}}} < 0^\\circ$",
                transform=ax3d.transAxes, color="#3E1E68", fontsize=8.6, fontweight="bold", ha="left", va="top",
                bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#3E1E68", alpha=0.92, lw=0.9), zorder=20)
    ax3d.text2D(0.97, 0.90, f"Grounded Hit\n$z_{{\\mathrm{{hit}}}} \\approx {gh_z:.2f}\\,\\mathrm{{m}},\\ \\theta_{{\\mathrm{{out}}}} > 30^\\circ$",
                transform=ax3d.transAxes, color="#1B7A5C", fontsize=8.6, fontweight="bold", ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#1B7A5C", alpha=0.92, lw=0.9), zorder=20)
    ax3d.text(-0.18, -1.52, 1.56, "Net (1.524 m)", color="#333A42", fontsize=8.1, ha="right", fontweight="bold")
    ax3d.text(box_a["center_d_land_m"], -1.15, 0.04, "Panel A", color="#1F6FA8", fontsize=8.6, fontweight="bold", ha="center")
    ax3d.text(box_b["center_d_land_m"] + 0.35, 1.28, 0.04, "Panel B", color="#C85A17", fontsize=8.6, fontweight="bold", ha="center")

    def draw_topdown(ax: plt.Axes, title: str, is_ours: bool) -> None:
        ax.set_facecolor("#FAFBFD")
        ax.axvline(0.0, color="#B8C2CC", lw=0.85, ls=":", zorder=1)
        ax.axhline(0.0, color="#333A42", lw=2.2, zorder=2)

        for box, col, ls in [(box_a, "#1F6FA8", "-"), (box_b, "#C85A17", "--")]:
            ax.add_patch(patches.Rectangle(
                (box["y_min"], box["d_land_min"]), box["y_max"] - box["y_min"], box["d_land_max"] - box["d_land_min"],
                linewidth=1.7, edgecolor=col, facecolor=col, alpha=0.07, linestyle=ls, zorder=2,
            ))
            ax.add_patch(patches.Rectangle(
                (box["y_min"], box["d_land_min"]), box["y_max"] - box["y_min"], box["d_land_max"] - box["d_land_min"],
                linewidth=1.6, edgecolor=col, facecolor="none", linestyle=ls, zorder=6,
            ))

        for pd_obj, m_attr, marker, p_key in [
            (pa_d, "js_eps" if is_ours else "gh_eps", "o", "PanelA"),
            (pb_d, "js_eps" if is_ours else "gh_eps", "^", "PanelB"),
        ]:
            eps = pd_obj[m_attr]
            in_eps = [e for e in eps if e["in_target"] and e["T_flight_ms"] is not None]
            out_eps = [e for e in eps if e["LRS"] and (not e["in_target"]) and e["T_flight_ms"] is not None]
            if out_eps:
                ax.scatter([e["first_landing_m"][1] for e in out_eps], [e["d_land_m"] for e in out_eps],
                           c=[cmap(norm(e["T_flight_ms"] / 1000.0)) for e in out_eps],
                           marker=marker, s=13, alpha=0.22, edgecolors="none", zorder=3)
            if in_eps:
                ax.scatter([e["first_landing_m"][1] for e in in_eps], [e["d_land_m"] for e in in_eps],
                           c=[cmap(norm(e["T_flight_ms"] / 1000.0)) for e in in_eps],
                           marker=marker, s=19, alpha=0.82, edgecolors="white", linewidths=0.25, zorder=4)
            pm = audit[p_key]["paired_metrics"]["Ours" if is_ours else "Grounded"]
            ec = "#1F6FA8" if p_key == "PanelA" else "#C85A17"
            ax.scatter([pm["y_land_m"]["mean"]], [pm["d_land_m"]["mean"]], marker="D", s=58, facecolor="white", edgecolor=ec, linewidth=1.7, zorder=8)

        pma = audit["PanelA"]["paired_metrics"]["Ours" if is_ours else "Grounded"]
        pmb = audit["PanelB"]["paired_metrics"]["Ours" if is_ours else "Grounded"]
        if is_ours:
            ra = audit["PanelA"]["paired_metrics"]["Grounded"]["T_flight_ms"]["mean"] / pma["T_flight_ms"]["mean"]
            rb = audit["PanelB"]["paired_metrics"]["Grounded"]["T_flight_ms"]["mean"] / pmb["T_flight_ms"]["mean"]
            txt_a = f"Panel A ($\\circ$): {pma['T_flight_ms']['mean']:.0f} ms ({ra:.2f}$\\times$)\n$d = {pma['d_land_m']['mean']:.2f}$ m, $\\theta = {pma['theta_out_deg']['mean']:+.1f}^\\circ$"
            txt_b = f"Panel B ($\\triangle$): {pmb['T_flight_ms']['mean']:.0f} ms ({rb:.2f}$\\times$)\n$d = {pmb['d_land_m']['mean']:.2f}$ m, $\\theta = {pmb['theta_out_deg']['mean']:+.1f}^\\circ$"
        else:
            txt_a = f"Panel A ($\\circ$): {pma['T_flight_ms']['mean']:.0f} ms\n$d = {pma['d_land_m']['mean']:.2f}$ m, $\\theta = {pma['theta_out_deg']['mean']:+.1f}^\\circ$"
            txt_b = f"Panel B ($\\triangle$): {pmb['T_flight_ms']['mean']:.0f} ms\n$d = {pmb['d_land_m']['mean']:.2f}$ m, $\\theta = {pmb['theta_out_deg']['mean']:+.1f}^\\circ$"

        ax.text(0.0, 0.85, txt_a, fontsize=8.4, ha="center", va="center", color="#144E78", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#1F6FA8", alpha=0.93, lw=1.0), zorder=9)
        ax.text(0.0, 2.98, txt_b, fontsize=8.4, ha="center", va="center", color="#8F3C0A", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#C85A17", alpha=0.93, lw=1.0), zorder=9)
        ax.text(-1.26, box_a["center_d_land_m"], "Panel A", fontsize=8.4, color="#1F6FA8", fontweight="bold", ha="left", va="center")
        ax.text(-1.26, box_b["center_d_land_m"], "Panel B", fontsize=8.4, color="#C85A17", fontweight="bold", ha="left", va="center")

        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(0.50, 3.35)
        ax.set_xlabel("Lateral Position $y$ (m)", fontsize=10.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.55, color="#B0B8C0", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9.2)

    draw_topdown(ax_gh, "(b) Grounded Whole-Body Hit", is_ours=False)
    draw_topdown(ax_js, "(c) Ours — Jump-Smash", is_ours=True)
    ax_gh.set_ylabel("Distance from Net $d_{\\mathrm{land}}$ (m)", fontsize=10.5)
    plt.setp(ax_js.get_yticklabels(), visible=False)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Flight Time $T_{\\mathrm{flight}} = t_{\\mathrm{land}} - t_{\\mathrm{release}}$ (s)", fontsize=10.5, labelpad=8)
    cb.ax.tick_params(labelsize=9.2)

    fig.savefig(BASE_DIR / "fig_exp2_new_common_target_3panel.png", dpi=300)
    fig.savefig(BASE_DIR / "fig_exp2_new_common_target_3panel.pdf")
    plt.close(fig)
    print(f"[DONE] Saved 3-panel figure -> {BASE_DIR / 'fig_exp2_new_common_target_3panel.png'}")


def plot_paired_audit_figure(pa_d: dict[str, Any], pb_d: dict[str, Any], audit: dict[str, Any], proto: dict[str, Any]) -> None:
    box_a = proto["target_regions"]["PanelA"]
    box_b = proto["target_regions"]["PanelB"]

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.35), dpi=300, facecolor="white")
    plt.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.15, wspace=0.28)
    c_gh, c_js, c_pa, c_pb = "#1B9E77", "#4B2991", "#1F6FA8", "#C85A17"

    ax = axes[0]
    for pd_obj, mk, lbl_suf in [(pa_d, "o", "Panel A"), (pb_d, "^", "Panel B")]:
        p_keys = [k for k in sorted(pd_obj["gh_map"]) if pd_obj["gh_map"][k]["in_target"] and pd_obj["js_map"][k]["in_target"]]
        ax.scatter([pd_obj["gh_map"][k]["d_land_m"] for k in p_keys], [pd_obj["gh_map"][k]["T_flight_ms"] for k in p_keys],
                   color=c_gh, marker=mk, s=18, alpha=0.55, edgecolors="none", label=f"Grounded ({lbl_suf})")
        ax.scatter([pd_obj["js_map"][k]["d_land_m"] for k in p_keys], [pd_obj["js_map"][k]["T_flight_ms"] for k in p_keys],
                   color=c_js, marker=mk, s=18, alpha=0.62, edgecolors="none", label=f"Jump-Smash ({lbl_suf})")
    ax.axvline(box_a["d_land_max"], color="#666666", lw=1.0, ls="--", alpha=0.75)
    ax.text(box_a["center_d_land_m"], 790, f"Panel A\n[{box_a['d_land_min']:.2f}, {box_a['d_land_max']:.2f}] m", ha="center", va="center", fontsize=8.4, color=c_pa, fontweight="bold")
    ax.text(box_b["center_d_land_m"], 790, f"Panel B\n[{box_b['d_land_min']:.2f}, {box_b['d_land_max']:.2f}] m", ha="center", va="center", fontsize=8.4, color=c_pb, fontweight="bold")
    ax.set_xlabel("Actual Landing Distance $d_{\\mathrm{land}}$ (m)", fontsize=10.2)
    ax.set_ylabel("Flight Time $T_{\\mathrm{flight}}$ (ms)", fontsize=10.2)
    ax.set_title("(a) $T_{\\mathrm{flight}}$ vs. $d_{\\mathrm{land}}$ (Matched Pairs)", fontsize=11.0, fontweight="bold")
    ax.set_ylim(450, 1380)
    ax.legend(fontsize=7.6, loc="upper center", ncol=2, frameon=True, framealpha=0.92, columnspacing=0.8, handletextpad=0.3)
    ax.grid(True, ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax = axes[1]
    for pd_obj, col, mk, pname in [(pa_d, c_pa, "o", "Panel A"), (pb_d, c_pb, "^", "Panel B")]:
        p_keys = [k for k in sorted(pd_obj["gh_map"]) if pd_obj["gh_map"][k]["in_target"] and pd_obj["js_map"][k]["in_target"]]
        dd = np.array([pd_obj["js_map"][k]["d_land_m"] - pd_obj["gh_map"][k]["d_land_m"] for k in p_keys])
        dt_save = np.array([pd_obj["gh_map"][k]["T_flight_ms"] - pd_obj["js_map"][k]["T_flight_ms"] for k in p_keys])
        ax.scatter(dd, dt_save, color=col, marker=mk, s=20, alpha=0.62, edgecolors="white", lw=0.25,
                   label=f"{pname} ($n$={len(p_keys)}, mean +{dt_save.mean():.0f} ms)")
    ax.axvline(0.0, color="#333333", lw=1.0, ls="--")
    ax.axvspan(0.0, 0.65, color="#EFEFF5", alpha=0.55, zorder=0)
    ax.text(0.32, 165, "Ours lands DEEPER\nyet still 250–550 ms faster", ha="center", fontsize=8.0, color="#333344",
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#888899", alpha=0.92, lw=0.7))
    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(0, 720)
    ax.set_xlabel("Landing-Distance Diff. $d_{\\mathrm{Ours}} - d_{\\mathrm{Grounded}}$ (m)", fontsize=10.2)
    ax.set_ylabel("Flight-Time Saved $T_{\\mathrm{Grounded}} - T_{\\mathrm{Ours}}$ (ms)", fontsize=10.2)
    ax.set_title("(b) Paired Time Savings vs. Distance Offset", fontsize=11.0, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax = axes[2]
    for pd_obj, mk, lbl_suf in [(pa_d, "o", "Panel A"), (pb_d, "^", "Panel B")]:
        p_keys = [k for k in sorted(pd_obj["gh_map"]) if pd_obj["gh_map"][k]["in_target"] and pd_obj["js_map"][k]["in_target"]]
        ax.scatter([pd_obj["gh_map"][k]["theta_out_deg"] for k in p_keys], [pd_obj["gh_map"][k]["v_out_mps"] for k in p_keys],
                   color=c_gh, marker=mk, s=18, alpha=0.55, edgecolors="none", label=f"Grounded ({lbl_suf})")
        ax.scatter([pd_obj["js_map"][k]["theta_out_deg"] for k in p_keys], [pd_obj["js_map"][k]["v_out_mps"] for k in p_keys],
                   color=c_js, marker=mk, s=18, alpha=0.62, edgecolors="none", label=f"Jump-Smash ({lbl_suf})")
    ax.axvline(0.0, color="#333333", lw=1.0, ls="--")
    ax.set_ylim(4.4, 9.4)
    ax.text(-10, 8.85, "Downward Smash\n($\\theta_{\\mathrm{out}} < 0^\\circ$)", ha="center", va="center", fontsize=8.3, color=c_js, fontweight="bold")
    ax.text(38, 8.85, "Upward Arc Over Net\n($\\theta_{\\mathrm{out}} > 0^\\circ$)", ha="center", va="center", fontsize=8.3, color=c_gh, fontweight="bold")
    ax.set_xlabel("Outgoing Elevation Angle $\\theta_{\\mathrm{out}}$ ($^\\circ$)", fontsize=10.2)
    ax.set_ylabel("Outgoing Speed $v_{\\mathrm{out}}$ (m/s)", fontsize=10.2)
    ax.set_title("(c) Outgoing Kinematics Separation", fontsize=11.0, fontweight="bold")
    ax.legend(fontsize=7.6, loc="lower left", frameon=True, framealpha=0.9)
    ax.grid(True, ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.savefig(BASE_DIR / "fig_exp2_new_paired_audit.png", dpi=300)
    fig.savefig(BASE_DIR / "fig_exp2_new_paired_audit.pdf")
    plt.close(fig)
    print(f"[DONE] Saved paired audit figure -> {BASE_DIR / 'fig_exp2_new_paired_audit.png'}")


def main() -> None:
    proto = json.loads((BASE_DIR / "frozen_protocol.json").read_text())
    audit = json.loads((BASE_DIR / "exp2_new_audit_and_stats.json").read_text())
    pa_d = load_panel_data("PanelA")
    pb_d = load_panel_data("PanelB")
    plot_main_3panel(pa_d, pb_d, audit, proto)
    plot_paired_audit_figure(pa_d, pb_d, audit, proto)


if __name__ == "__main__":
    main()
