#!/usr/bin/env python3
"""Generate Publication Side-View Comparison: Legacy FIXED128 vs. RealMatchSmash128 (v2).

Shows:
  Panel A: Legacy FIXED128 (L=4.1 m, x*=1.10 m, d_net=0.40 m, apex +1.66 m / z=5.81 m, -80.8 deg plunge,
           unhit landing 0.63 m — far short of 1.98 m short service line, Ground Hit only +8 cm behind).
  Panel B: New RealMatchSmash128 (4 authentic match archetypes, x* in [0.47, 0.70] m, d_net ~ 0.91 m,
           flatter -59 to -73 deg match arcs, unhit landing ~1.51 m up to 1.73 m, robot takeoff anchor
           ~1.22 m from net [0% net cutout], Ground Hit forced +25-32 cm farther back & +132 ms later,
           outgoing Jump-Smash downward cone vs Ground-Hit upward lift cone).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
for _p in (str(REAL_ROOT / "real_match_smash"), str(REAL_ROOT), "/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike", "/home/autodrive/supermimic_e1_v2_recovery_scale"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from real_match_trajectories import (
    NET_CENTER_TOP_M, NET_PLANE_X_M, SHORT_SERVICE_LINE_OWN_X_M,
    crossing_at_z, solve_fastest_legal_return, trace_full_trajectory,
)
from real_shuttle_trajectories import convert_cases_to_real_highclear_batch


def main():
    out_dir = Path("/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load legacy FIXED128 (exact protocol_sha256 from supermimic_independent_panel)
    val256 = json.loads(Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json").read_text())["cases"]
    f128_raw = [c for c in val256 if c["panel"] == "A"][:64] + [c for c in val256 if c["panel"] == "B"][:64]
    old_cases = convert_cases_to_real_highclear_batch(f128_raw, dt_clear_s=1.05, handoff_slice_rem_s=None, drag_k=1.0 / 4.1)

    # Load new RealMatchSmash128 (v2)
    new_spec = json.loads((out_dir / "real_match_smash128_spec.json").read_text())
    new_cases = new_spec["cases"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.6), dpi=240, sharey=True)
    fig.patch.set_facecolor("white")

    # Helper to draw court landmarks (x_rel = x - NET_PLANE_X_M, so Net=0, Own Court < 0, Opp Court > 0)
    def draw_court(ax, title):
        ax.set_facecolor("#FAFBFC")
        # Floor
        ax.axhline(0.0, color="#334155", lw=1.8, zorder=2)
        # Net at x_rel = 0
        ax.plot([0.0, 0.0], [0.0, NET_CENTER_TOP_M], color="#0F172A", lw=3.0, zorder=8)
        ax.scatter([0.0], [NET_CENTER_TOP_M], color="#0F172A", s=24, zorder=9)
        ax.text(0.08, 0.95, "Net\n(1.524 m)", fontsize=8.2, color="#0F172A", fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.80))
        # Own short service line at -1.98 m
        ax.axvline(-1.98, color="#64748B", ls="--", lw=1.2, alpha=0.85, zorder=2)
        ax.text(-2.02, 5.55, "Own Short\nService Line\n(-1.98 m)", fontsize=8, color="#475569", ha="right", va="top")
        # Opponent target box [0.50, 2.50] m past net
        ax.axvspan(0.50, 2.50, ymin=0.0, ymax=0.045, color="#10B981", alpha=0.35, zorder=2)
        ax.text(1.50, 0.14, "Target Box\n[0.5, 2.5] m", fontsize=7.8, color="#047857", ha="center", va="bottom", fontweight="bold")
        # Opponent short service line at +1.98 m
        ax.axvline(1.98, color="#CBD5E1", ls=":", lw=1.0, zorder=1)
        ax.set_xlim(-2.6, 6.8)
        ax.set_ylim(0.0, 6.2)
        ax.set_xlabel("Court Longitudinal Position Relative to Net  $x - x_{\\mathrm{net}}$ (m)   [← Own Court | Opponent Court →]", fontsize=9.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
        ax.grid(True, linestyle=":", alpha=0.35, color="#94A3B8")

    # === Panel A: Legacy FIXED128 ===
    ax = axes[0]
    draw_court(ax, "A. Legacy FIXED128 (Near-Net High Plunge)")
    ax.set_ylabel("Height $z$ (m)", fontsize=10)
    old_lands, old_js_x, old_gh_x = [], [], []
    for idx in range(0, len(old_cases), 4):
        c = old_cases[idx]
        p0 = np.array(c["launch"]["position_m"], dtype=np.float64)
        v0 = np.array(c["launch"]["velocity_mps"], dtype=np.float64)
        tr = trace_full_trajectory(p0, v0)
        xr = tr["p"][:, 0] - NET_PLANE_X_M
        zr = tr["p"][:, 2]
        ax.plot(xr, zr, color="#94A3B8", lw=1.0, alpha=0.45, zorder=3)
        old_lands.append(tr["unhit_land_xy_m"][0] - NET_PLANE_X_M)
        cjs = crossing_at_z(tr, 1.82)
        cgh = crossing_at_z(tr, 1.24)
        if cjs: old_js_x.append(cjs["p_m"][0] - NET_PLANE_X_M)
        if cgh: old_gh_x.append(cgh["p_m"][0] - NET_PLANE_X_M)
    # Highlight one representative trajectory
    c0 = old_cases[0]
    tr0 = trace_full_trajectory(np.array(c0["launch"]["position_m"]), np.array(c0["launch"]["velocity_mps"]))
    ax.plot(tr0["p"][:, 0] - NET_PLANE_X_M, tr0["p"][:, 2], color="#475569", lw=2.3, zorder=5, label="Legacy High Clear (1 archetype)")
    ax.scatter([np.mean(old_js_x)], [1.82], color="#DC2626", s=70, zorder=10, edgecolors="white", lw=1.2, label="Jump-Smash ($d_{\\mathrm{net}}$=0.40 m)")
    ax.scatter([np.mean(old_gh_x)], [1.24], color="#2563EB", s=65, marker="s", zorder=10, edgecolors="white", lw=1.2, label="Ground Hit ($d_{\\mathrm{net}}$=0.48 m)")
    ax.scatter([np.mean(old_lands)], [0.04], color="#64748B", s=65, marker="x", lw=2.2, zorder=10, label="Unhit Landing (0.63 m)")
    ax.annotate(
        "Apex: +1.66 m over opp.\n$z_{\\mathrm{apex}}$ = 5.81 m\nEntry: -80.8° (near-vertical!)",
        xy=(1.66, 5.75), xytext=(2.85, 3.65), fontsize=8.4, color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F1F5F9", ec="#94A3B8"),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.1),
    )
    ax.annotate(
        "Only +8 cm gap!\nUnhit lands 0.63 m\n(1.35 m short of SSL)",
        xy=(-0.48, 1.24), xytext=(-2.45, 2.75), fontsize=8.5, color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
    )
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # === Panel B: New RealMatchSmash128 (v2) ===
    ax = axes[1]
    draw_court(ax, "B. RealMatchSmash128 (4 Match Archetypes + Joint Planner)")
    arch_styles = {
        "defensive_net_lift":   ("#0EA5E9", "Defensive Net Lift (apex ~ net)"),
        "short_flick_serve":    ("#F59E0B", "Short Flick Serve (BWF z≤1.15 m)"),
        "mid_court_half_clear": ("#8B5CF6", "Mid-Court Half-Clear"),
        "rear_attack_clear":    ("#EC4899", "Rear-Court Attack Clear"),
    }
    seen = set()
    js_xs, gh_xs, new_lands = [], [], []
    for idx in range(0, len(new_cases), 4):
        c = new_cases[idx]
        arch = c["archetype"]
        col, lab = arch_styles[arch]
        p0 = np.array(c["launch"]["position_m"], dtype=np.float64)
        v0 = np.array(c["launch"]["velocity_mps"], dtype=np.float64)
        tr = trace_full_trajectory(p0, v0)
        xr = tr["p"][:, 0] - NET_PLANE_X_M
        zr = tr["p"][:, 2]
        is_first = arch not in seen
        seen.add(arch)
        ax.plot(xr, zr, color=col, lw=(2.2 if is_first else 0.9), alpha=(0.95 if is_first else 0.30),
                zorder=(5 if is_first else 3), label=(lab if is_first else None))
        jp = c["real_match_meta"]["joint_plan"]
        js_xs.append(jp["p_hit_star_m"][0] - NET_PLANE_X_M)
        if jp.get("ground_hit_z124") and jp["ground_hit_z124"].get("p_hit_m"):
            gh_xs.append(jp["ground_hit_z124"]["p_hit_m"][0] - NET_PLANE_X_M)
        new_lands.append(tr["unhit_land_xy_m"][0] - NET_PLANE_X_M)

    # Draw representative outgoing trajectories (Jump-Smash downward vs Ground-Hit upward)
    x_js_m = float(np.mean(js_xs)) + NET_PLANE_X_M
    x_gh_m = float(np.mean(gh_xs)) + NET_PLANE_X_M
    for (x_s, z_s, th_deg, v_s, col, lbl) in [
        (x_js_m, 1.84, -11.0, 7.2, "#DC2626", "Jump-Smash Out ($\\theta_{\\mathrm{out}}\\approx -11^\\circ$, $T_{\\mathrm{opp}}\\approx 0.45$ s)"),
        (x_gh_m, 1.24, +34.0, 6.2, "#2563EB", "Ground-Hit Out ($\\theta_{\\mathrm{out}}\\approx +34^\\circ$, $T_{\\mathrm{opp}}\\approx 0.85$ s)"),
    ]:
        th = np.radians(th_deg)
        tr_o = trace_full_trajectory(np.array([x_s, 0.0, z_s]), np.array([v_s * np.cos(th), 0.0, v_s * np.sin(th)]))
        ax.plot(tr_o["p"][:, 0] - NET_PLANE_X_M, tr_o["p"][:, 2], color=col, lw=2.6, ls="--", zorder=9, label=lbl)

    ax.scatter([np.mean(js_xs)], [1.84], color="#DC2626", s=80, zorder=11, edgecolors="white", lw=1.3)
    ax.scatter([np.mean(gh_xs)], [1.24], color="#2563EB", s=70, marker="s", zorder=11, edgecolors="white", lw=1.3)
    ax.scatter([np.mean(new_lands)], [0.04], color="#0F172A", s=65, marker="x", lw=2.2, zorder=11)
    ax.annotate(
        f"Joint Strike Zone: $d_{{\\mathrm{{net}}}}^*$ = {-np.mean(js_xs):.2f} m\n"
        f"Robot Anchor: 1.22 m from net (0% cutout)\n"
        f"Lead vs Ground Hit: +{(np.mean(js_xs)-np.mean(gh_xs))*100:.0f} cm, -132 ms!",
        xy=(np.mean(js_xs), 1.84), xytext=(-2.50, 4.45), fontsize=8.5, color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec="#6EE7B7"),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
    )
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    plt.tight_layout()
    out_png = out_dir / "fig_trajectory_redesign_comparison.png"
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
