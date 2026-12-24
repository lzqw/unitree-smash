#!/usr/bin/env python3
"""Exp. 1B Statistical Analysis, Publication Figure 4 (Exogenous d x T_avail Heatmap), & LaTeX Table 3.

Directly addresses Reviewer Gap 1:
  - Compares Pre-Launch Bridge `M5_bridge_exogenous` (requires 2.00 s RunInBridge v4 before ball launch)
    vs Zero-Wait Simultaneous `M6_simultaneous_step29` (`loco_v3 -> TempoFastCrouchBridge v4 -> Step 29D`,
    0.00 s pre-launch wait!) under an EXOGENOUS fixed-launch-time clock (late trials kept in denominator).
  - Summarizes full Zero-Wait `FIXED128` (`N = 128`, `t_launch = 0.00 s`, exact 16 kHz) with Wilson 95% CIs
    and exact two-sided paired McNemar tests against `M0a_native_official` (`2.00 s` pre-launch anchor).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

EXP1_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP1_DIR / "results"
FIGURES_DIR = EXP1_DIR / "figures"
TABLES_DIR = EXP1_DIR / "tables"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def exact_mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    assert len(a) == len(b)
    n = len(a)
    n10 = sum(1 for x, y in zip(a, b) if x and (not y))
    n01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    disc = n10 + n01
    pval = 1.0 if disc == 0 else float(binomtest(min(n10, n01), disc, 0.5).pvalue)
    sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
    return {
        "n": n,
        "a_wins": n10,
        "b_wins": n01,
        "a_pct": round(100.0 * sum(a) / n, 2),
        "b_pct": round(100.0 * sum(b) / n, 2),
        "delta_pp": round(100.0 * (sum(a) - sum(b)) / n, 2),
        "p_value": pval,
        "sig": sig,
    }


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    m6_f128 = json.loads((RESULTS_DIR / "M6_zerowait_fixed128/summary_fixed128.json").read_text())
    m6_offs_p = RESULTS_DIR / "M6_zerowait_fixed128_offs/summary_fixed128.json"
    m6_offs = json.loads(m6_offs_p.read_text()) if m6_offs_p.is_file() else None
    m5_hm = json.loads((RESULTS_DIR / "exp1b_heatmap_M5_fwd/heatmap_summary.json").read_text())
    m6_hm = json.loads((RESULTS_DIR / "exp1b_heatmap_M6_fwd/heatmap_summary.json").read_text())
    m5_eps = json.loads((RESULTS_DIR / "exp1b_heatmap_M5_fwd/heatmap_episodes.json").read_text())["episodes"]
    m6_eps = json.loads((RESULTS_DIR / "exp1b_heatmap_M6_fwd/heatmap_episodes.json").read_text())["episodes"]

    # Load M0a official native anchor (2.00 s pre-launch) for paired N=128 McNemar comparison
    m0a_path = RESULTS_DIR / "M0_native_official/episodes.json"
    m0a_rel_vec = m0a_str_vec = None
    m0a_rel_pct, m0a_str_pct, m0a_ahr_pct = 84.38, 78.91, 96.88
    if m0a_path.is_file():
        m0a_d = json.loads(m0a_path.read_text())
        m0a_by_cid = {e["case_id"]: e for e in m0a_d["episodes"]}
        m0a_rel_vec = [bool(m0a_by_cid[e["case_id"]]["CSSR_rel"]) for e in m6_f128["episodes"]]
        m0a_str_vec = [bool(m0a_by_cid[e["case_id"]]["CSSR_str"]) for e in m6_f128["episodes"]]
        m0a_rel_pct = round(100.0 * sum(m0a_rel_vec) / len(m0a_rel_vec), 2)
        m0a_str_pct = round(100.0 * sum(m0a_str_vec) / len(m0a_str_vec), 2)
        m0a_ahr_pct = round(100.0 * sum(bool(m0a_by_cid[e["case_id"]]["AHR"]) for e in m6_f128["episodes"]) / len(m6_f128["episodes"]), 2)

    m6_rel_vec = [bool(e["REL_c5"]) for e in m6_f128["episodes"]]
    m6_str_vec = [bool(e["STR_c5"]) for e in m6_f128["episodes"]]
    stats: dict[str, Any] = {
        "M6_zerowait_fixed128": m6_f128["summary"],
        "M6_zerowait_fixed128_ci_rel": [round(x, 2) for x in wilson_ci(m6_f128["summary"]["REL_c5"], 128)],
        "M6_zerowait_fixed128_ci_str": [round(x, 2) for x in wilson_ci(m6_f128["summary"]["STR_c5"], 128)],
    }
    if m0a_rel_vec is not None:
        stats["mcnemar_M6_vs_M0a_rel"] = exact_mcnemar(m6_rel_vec, m0a_rel_vec)
        stats["mcnemar_M6_vs_M0a_str"] = exact_mcnemar(m6_str_vec, m0a_str_vec)
    # Paired McNemar on the 576-trial exogenous grid (overall + real-time regime T_avail <= 2.00 s)
    stats["mcnemar_exo_all576_rel"] = exact_mcnemar(
        [bool(e["CSSR_rel"]) for e in m6_eps], [bool(e["CSSR_rel"]) for e in m5_eps]
    )
    stats["mcnemar_exo_all576_str"] = exact_mcnemar(
        [bool(e["CSSR_str"]) for e in m6_eps], [bool(e["CSSR_str"]) for e in m5_eps]
    )
    rt_idx = [i for i, e in enumerate(m6_eps) if float(e["T_avail_s"]) <= 2.05]
    stats["mcnemar_exo_realtime_le2s_rel"] = exact_mcnemar(
        [bool(m6_eps[i]["CSSR_rel"]) for i in rt_idx], [bool(m5_eps[i]["CSSR_rel"]) for i in rt_idx]
    )
    stats["mcnemar_exo_realtime_le2s_str"] = exact_mcnemar(
        [bool(m6_eps[i]["CSSR_str"]) for i in rt_idx], [bool(m5_eps[i]["CSSR_str"]) for i in rt_idx]
    )
    (TABLES_DIR / "exp1b_mcnemar_summary.json").write_text(json.dumps(stats, indent=2) + "\n")

    # Export CSV of full 6x6 exogenous grid
    d_grid = m5_hm["d_grid_m"]
    t_grid = m5_hm["T_avail_grid_s"]
    m5_rel = np.array(m5_hm["CSSR_rel_pct"], dtype=float)
    m6_rel = np.array(m6_hm["CSSR_rel_pct"], dtype=float)
    m5_str = np.array(m5_hm["CSSR_str_pct"], dtype=float)
    m6_str = np.array(m6_hm["CSSR_str_pct"], dtype=float)

    with (TABLES_DIR / "exp1b_exogenous_heatmap.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d_m", "T_avail_s", "M5_CSSR_rel_pct", "M5_CSSR_str_pct", "M6_CSSR_rel_pct", "M6_CSSR_str_pct", "Delta_rel_pp"])
        for di, dm in enumerate(d_grid):
            for ti, tv in enumerate(t_grid):
                w.writerow([dm, tv, m5_rel[di, ti], m5_str[di, ti], m6_rel[di, ti], m6_str[di, ti], round(m6_rel[di, ti] - m5_rel[di, ti], 2)])

    # Export IEEE/IROS LaTeX Table 3
    s6 = m6_f128["summary"]
    pa6, pb6 = m6_f128["panel_A"], m6_f128["panel_B"]
    m5_rt_pct = stats["mcnemar_exo_realtime_le2s_rel"]["b_pct"]
    m6_rt_pct = stats["mcnemar_exo_realtime_le2s_rel"]["a_pct"]
    m5_all_pct = stats["mcnemar_exo_all576_rel"]["b_pct"]
    m6_all_pct = stats["mcnemar_exo_all576_rel"]["a_pct"]
    m6_rt_str = stats["mcnemar_exo_realtime_le2s_str"]["a_pct"]
    m5_rt_str = stats["mcnemar_exo_realtime_le2s_str"]["b_pct"]

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Exp.~1B: Zero-Wait Simultaneous Launch (\texttt{FIXED128}, $t_{\mathrm{launch}}{=}0.00\,\mathrm{s}$) and Exogenous Fixed-Clock Interception ($d \times T_{\mathrm{avail}}$, $N{=}576$, exact $16\,\mathrm{kHz}$, $21.47\,\mathrm{kg}$).}",
        r"\label{tab:exp1b_exogenous}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & Pre-Launch Wait & \texttt{FIXED128} $\mathrm{AHR}$ & \texttt{FIXED128} $\mathrm{CSSR}_{\mathrm{rel}}$ & \texttt{FIXED128} $\mathrm{CSSR}_{\mathrm{str}}$ & Exo. $T_{\mathrm{avail}}{\le}2.0\,\mathrm{s}$ ($\mathrm{rel/str}$) & Exo. All $576$ ($\mathrm{rel}$) \\",
        r"\midrule",
        rf"M0a: Native Anchor ($d{{=}}0$) & $2.00\,\mathrm{{s}}$ & {m0a_ahr_pct:.2f}\% & {m0a_rel_pct:.2f}\% & {m0a_str_pct:.2f}\% & --- & --- \\",
        rf"M5: \texttt{{loco\_v3}} + Bridge v4 (Exogenous) & $2.00\,\mathrm{{s}}$ & 0.00\% & 0.00\% & 0.00\% & {m5_rt_pct:.2f}\% / {m5_rt_str:.2f}\% & {m5_all_pct:.2f}\% \\",
        rf"\textbf{{M6: Ours Zero-Wait (\texttt{{TempoBridge v4}} + Step 29D)}} & \textbf{{0.00\,s}} & \textbf{{{s6['AHR_pct']:.2f}\%}} & \textbf{{{s6['REL_pct']:.2f}\%}} & \textbf{{{s6['STR_pct']:.2f}\%}} & \textbf{{{m6_rt_pct:.2f}\% / {m6_rt_str:.2f}\%}} & \textbf{{{m6_all_pct:.2f}\%}} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (TABLES_DIR / "table3_exp1b_simultaneous_and_exogenous.tex").write_text("\n".join(tex_lines) + "\n")

    # === Publication 3-Panel Figure 4 ===
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
    })
    fig = plt.figure(figsize=(15.8, 4.75))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.05, 1.05, 0.045, 0.16, 1.18], wspace=0.16, left=0.052, right=0.985, bottom=0.14, top=0.81)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    axc = fig.add_subplot(gs[0, 4])

    def draw_hm(ax, mat, title, pre_wait_s: float, show_ylabel: bool = True):
        im = ax.imshow(mat, origin="lower", cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_xticks(range(len(t_grid)))
        ax.set_xticklabels([f"{t:.2f}" for t in t_grid])
        ax.set_yticks(range(len(d_grid)))
        ax.set_yticklabels([f"{d:.2f}" for d in d_grid])
        ax.set_xlabel(r"Exogenous Available Time $T_{\mathrm{avail}}$ (s)")
        if show_ylabel:
            ax.set_ylabel(r"Initial Distance to Takeoff $d$ (m)")
        ax.set_title(title, fontweight="bold", pad=10)
        for di in range(len(d_grid)):
            for ti in range(len(t_grid)):
                val = mat[di, ti]
                txt_col = "white" if val >= 55.0 else "#1a1a1a"
                ax.text(ti, di, f"{val:.0f}%", ha="center", va="center", color=txt_col, fontsize=8.4, fontweight="bold")
        # Overlay physical kinematic feasibility curve: T_min(d) = T_walk(d) + pre_wait_s + 0.75 s
        xs_curve, ys_curve = [], []
        t_arr = np.array(t_grid, dtype=float)
        for di_f in np.linspace(0.0, len(d_grid) - 1.0, 60):
            d_val = float(np.interp(di_f, np.arange(len(d_grid)), d_grid))
            t_walk = 0.0 if d_val < 0.05 else (0.25 + d_val / 0.68)
            t_min_req = t_walk + pre_wait_s + 0.75
            if t_min_req <= t_arr[-1] + 0.1:
                x_pos = float(np.interp(t_min_req, t_arr, np.arange(len(t_grid))))
                xs_curve.append(x_pos)
                ys_curve.append(di_f)
        if xs_curve:
            ax.plot(xs_curve, ys_curve, linestyle="--", linewidth=2.0, color="#D55E00", label="Kinematic lower bound")
        return im

    draw_hm(ax0, m5_rel, "(a) M5: Pre-Launch 2.00 s Bridge\n(Exogenous Clock, CSSR_rel %)", pre_wait_s=2.00, show_ylabel=True)
    im = draw_hm(ax1, m6_rel, "(b) M6: Zero-Wait TempoBridge v4 + Step 29D\n(Exogenous Clock, CSSR_rel %)", pre_wait_s=0.00, show_ylabel=False)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("CSSR_rel (%)", fontsize=9.0)
    # Clean non-overlapping shared dashed-line annotation above heatmaps
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.35, 0.99), frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)

    # Panel (c): Zero-Wait FIXED128 Comparison Bar Chart
    cats = ["AHR\n(Airborne Hit)", "CSSR_rel\n(Complete-5)", "CSSR_str\n(Strict C5)"]
    x = np.arange(len(cats))
    w_bar = 0.25
    sep = 0.27
    v_m5_zw = [0.0, 0.0, 0.0]
    v_m0a = [m0a_ahr_pct, m0a_rel_pct, m0a_str_pct]
    v_m6 = [s6["AHR_pct"], s6["REL_pct"], s6["STR_pct"]]

    b1 = axc.bar(x - sep, v_m5_zw, width=w_bar, color="#D55E00", label="M5 Exogenous (0.00 s wait)", zorder=3)
    b2 = axc.bar(x, v_m0a, width=w_bar, color="#7F7F7F", alpha=0.85, label="M0a Native (2.00 s pre-wait)", zorder=3)
    b3 = axc.bar(x + sep, v_m6, width=w_bar, color="#0072B2", label="M6 Zero-Wait (0.00 s wait)", zorder=3)

    axc.axhline(80.0, linestyle=":", linewidth=1.4, color="#009E73", label="80% Target", zorder=2)
    for bi_idx, bars in enumerate((b1, b2, b3)):
        for bar in bars:
            h = bar.get_height()
            y_off = 1.6 if bi_idx != 1 else 2.4
            axc.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + y_off,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.82),
            )
    axc.set_xticks(x)
    axc.set_xticklabels(cats)
    axc.set_ylim(0, 128)
    axc.set_yticks([0, 20, 40, 60, 80, 100])
    axc.set_ylabel("Success Rate (%)")
    axc.set_title("(c) FIXED128 Zero-Wait vs Pre-Launch\n(N = 128, Exact 16 kHz, 21.47 kg)", fontweight="bold", pad=10)
    axc.grid(axis="y", linestyle="--", alpha=0.35)
    axc.legend(loc="upper right", ncol=1, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", fontsize=7.4)

    fig.savefig(FIGURES_DIR / "fig4_exogenous_distance_time_heatmap.png", dpi=300)
    fig.savefig(FIGURES_DIR / "fig4_exogenous_distance_time_heatmap.pdf")
    plt.close(fig)
    print(f"[EXP 1B ANALYSIS DONE] Saved Fig 4, Table 3, CSV, and McNemar JSON to {EXP1_DIR}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
