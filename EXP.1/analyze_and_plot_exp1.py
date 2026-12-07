#!/usr/bin/env python3
"""Exp. 1 (Zone-FIXED128) Statistical Analysis, Reuse Asset Binning, LaTeX Tables & Publication Plots.

Reads exact 16 kHz evaluation results from `/home/autodrive/LZQW/EXP.1/results/`:
  - M0_native_official  (d=0 m Official SuperMimicEnvV1 Native Anchor, N=128)
  - M0_anchors          (anchor_bridge_060m Standard 0.60 m Run-In Bridge Anchor, N=128)
  - M1_static_jump      (No-Move Static Takeoff Baseline, N=384)
  - M2_vendor_walk_bridge (Unadapted 15 kg Bare-Go2 Vendor Walk + Bridge + Step 28, N=384)
  - M3_walk_stop_jump   (Decoupled loco_v3 Walk-Stop-Jump w/o Bridge, N=384)
  - M4_prior_26j_bridge (Unadapted Handoff Step 26J + Bridge, N=384)
  - M5_ours_full        (Ours: loco_v3 + RunInBridge v4 + Step 28, N=384)

Outputs into `/home/autodrive/LZQW/EXP.1/tables/` and `/home/autodrive/LZQW/EXP.1/figures/`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
from scipy.stats import binomtest

EXP1_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP1_DIR / "results"
TABLES_DIR = EXP1_DIR / "tables"
FIGURES_DIR = EXP1_DIR / "figures"
MANIFEST_PATH = EXP1_DIR / "zone_fixed128_manifest.json"
STEP28_SUITE_PATH = Path(
    "/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/"
    "step28_final_official_fixed128_move_suite/detailed_results.json"
)

EXPECTED_V33D_SHA256 = "a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b"

ZONE_KEYS = ["zone_a_micro", "zone_b_approach", "zone_c1_extend"]
ZONE_SHORT = {
    "zone_a_micro": "Zone A\n[0, 0.30) m",
    "zone_b_approach": "Zone B\n[0.30, 0.80) m",
    "zone_c1_extend": "Zone C1\n[0.80, 1.25] m",
}
ZONE_TABLE_NAME = {
    "zone_a_micro": "Zone A (0–0.30 m)",
    "zone_b_approach": "Zone B (0.30–0.80 m)",
    "zone_c1_extend": "Zone C1 (0.80–1.25 m)",
}
DIRECTIONS = ["fwd", "bwd", "left", "right"]
DIR_LABEL = {"fwd": "Forward (+X)", "bwd": "Backward (-X)", "left": "Left (+Y)", "right": "Right (-Y)"}

METHODS_ORDER = [
    "M1_static_jump",
    "M2_vendor_walk_bridge",
    "M3_walk_stop_jump",
    "M3b_walk_stop_t0",
    "M4_prior_26j_bridge",
    "M5_ours_full",
]
METHOD_SHORT = {
    "M1_static_jump": "M1: Static Jump (No-Move)",
    "M2_vendor_walk_bridge": "M2: 15kg Vendor Walk + Bridge",
    "M3_walk_stop_jump": "M3a: Walk-Stop Direct t=2s (No Bridge)",
    "M3b_walk_stop_t0": "M3b: Walk-Stop to Origin t=0s (No Bridge)",
    "M4_prior_26j_bridge": "M4: Prior 26J + Bridge",
    "M5_ours_full": "M5: Ours (loco_v3 + Bridge v4 + Step 28)",
}
METHOD_TEX = {
    "M1_static_jump": r"M1: Static Jump (No-Move)",
    "M2_vendor_walk_bridge": r"M2: 15\,kg Vendor Walk + Bridge",
    "M3_walk_stop_jump": r"M3a: Walk-Stop Direct $t{=}2\,\mathrm{s}$ (No Bridge)",
    "M3b_walk_stop_t0": r"M3b: Walk-Stop to Origin $t{=}0\,\mathrm{s}$ (No Bridge)",
    "M4_prior_26j_bridge": r"M4: Prior 26J + Bridge",
    "M5_ours_full": r"\textbf{M5: Ours (Full System)}",
}
METHOD_COLOR = {
    "M1_static_jump": "#7F7F7F",        # neutral slate grey
    "M2_vendor_walk_bridge": "#D55E00", # vermilion
    "M3_walk_stop_jump": "#E69F00",     # amber
    "M3b_walk_stop_t0": "#CC79A7",      # muted purple-magenta
    "M4_prior_26j_bridge": "#56B4E9",   # sky blue
    "M5_ours_full": "#0072B2",          # deep royal blue (hero)
}
METHOD_MARKER = {
    "M1_static_jump": "s",
    "M2_vendor_walk_bridge": "v",
    "M3_walk_stop_jump": "^",
    "M3b_walk_stop_t0": "P",
    "M4_prior_26j_bridge": "D",
    "M5_ours_full": "o",
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (pct, lo_pct, hi_pct) using Wilson score 95% CI."""
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def exact_mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes (a = Ours, b = Comparator)."""
    assert len(a) == len(b)
    n = len(a)
    n11 = sum(1 for x, y in zip(a, b) if x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and (not y))  # a wins
    n01 = sum(1 for x, y in zip(a, b) if (not x) and y)  # b wins
    n00 = sum(1 for x, y in zip(a, b) if (not x) and (not y))
    disc = n10 + n01
    if disc == 0:
        pval = 1.0
    else:
        pval = float(binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue)
    rate_a = 100.0 * (n11 + n10) / n if n else 0.0
    rate_b = 100.0 * (n11 + n01) / n if n else 0.0
    return {
        "n": n,
        "a_k": n11 + n10,
        "b_k": n11 + n01,
        "a_pct": round(rate_a, 2),
        "b_pct": round(rate_b, 2),
        "delta_pp": round(rate_a - rate_b, 2),
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "p_value": pval,
        "sig_stars": sig_stars(pval),
    }


def sig_stars(p: float) -> str:
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


def load_result(method_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    s_path = method_dir / "summary.json"
    e_path = method_dir / "episodes.json"
    if not (s_path.exists() and e_path.exists()):
        return None
    summary = json.loads(s_path.read_text())
    episodes = json.loads(e_path.read_text())["episodes"]
    return summary, episodes


def failure_autopsy(eps: list[dict[str, Any]]) -> dict[str, Any]:
    """Mutually exclusive sequential failure breakdown of Track B strict smash pipeline."""
    n = len(eps)
    move_fail = 0
    move_fall = 0
    move_timeout = 0
    no_ahr = 0
    frame_hit = 0
    ball_fault = 0
    ball_snet = 0
    ball_loob = 0
    ball_woob = 0
    ball_other = 0
    rec_fail = 0
    rec_body_fall = 0
    rec_bms_fail = 0
    rec_other = 0
    cssr_str = 0
    cssr_rel = 0

    for r in eps:
        if r.get("CSSR_rel", False):
            cssr_rel += 1
        if not r.get("move_arrived", True):
            move_fail += 1
            if r.get("move_fall", False):
                move_fall += 1
            elif r.get("move_timed_out", False):
                move_timeout += 1
            continue
        if not r.get("AHR", False):
            no_ahr += 1
            if r.get("frame_only_hit", False):
                frame_hit += 1
            continue
        if not r.get("TSR_str", False):
            ball_fault += 1
            if r.get("shuttle_net_contact", False):
                ball_snet += 1
            elif r.get("loob", False):
                ball_loob += 1
            elif r.get("woob", False):
                ball_woob += 1
            else:
                ball_other += 1
            continue
        if not r.get("SRR_str", False):
            rec_fail += 1
            if not r.get("bms_safe", True):
                rec_bms_fail += 1
            elif r.get("body_landing", False):
                rec_body_fall += 1
            else:
                rec_other += 1
            continue
        if r.get("CSSR_str", False):
            cssr_str += 1
        else:
            # Rare edge case (e.g. robot_net_fault when TSR_str & SRR_str both true)
            ball_fault += 1
            ball_other += 1

    assert move_fail + no_ahr + ball_fault + rec_fail + cssr_str == n, (
        f"Autopsy sum mismatch: {move_fail}+{no_ahr}+{ball_fault}+{rec_fail}+{cssr_str} != {n}"
    )
    pct = lambda k: round(100.0 * k / n, 2) if n else 0.0
    return {
        "n": n,
        "move_fail": move_fail,
        "move_fail_pct": pct(move_fail),
        "move_fall": move_fall,
        "move_timeout": move_timeout,
        "no_ahr": no_ahr,
        "no_ahr_pct": pct(no_ahr),
        "frame_hit_sub": frame_hit,
        "ball_fault": ball_fault,
        "ball_fault_pct": pct(ball_fault),
        "ball_snet_sub": ball_snet,
        "ball_loob_sub": ball_loob,
        "ball_woob_sub": ball_woob,
        "ball_other_sub": ball_other,
        "rec_fail": rec_fail,
        "rec_fail_pct": pct(rec_fail),
        "rec_body_fall_sub": rec_body_fall,
        "rec_bms_fail_sub": rec_bms_fail,
        "rec_other_sub": rec_other,
        "cssr_str": cssr_str,
        "cssr_str_pct": pct(cssr_str),
        "cssr_rel": cssr_rel,
        "cssr_rel_pct": pct(cssr_rel),
        "rel_margin_gain": cssr_rel - cssr_str,
    }


def subset_metrics(eps: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(eps)
    def rate(key: str) -> dict[str, Any]:
        k = sum(1 for r in eps if bool(r.get(key, False)))
        p, lo, hi = wilson_ci(k, n)
        return {"k": k, "n": n, "pct": round(p, 2), "ci95": [round(lo, 2), round(hi, 2)]}

    def stat(key: str) -> dict[str, Any]:
        vals = [float(r[key]) for r in eps if r.get(key) is not None and math.isfinite(float(r[key]))]
        if not vals:
            return {"n": 0, "mean": None, "std": None, "median": None, "p95": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "median": round(float(np.median(arr)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
        }

    return {
        "n": n,
        "move_arrived": rate("move_arrived"),
        "AHR": rate("AHR"),
        "TSR_str": rate("TSR_str"),
        "TSR_rel": rate("TSR_rel"),
        "SRR_str": rate("SRR_str"),
        "SRR_rel": rate("SRR_rel"),
        "CSSR_str": rate("CSSR_str"),
        "CSSR_rel": rate("CSSR_rel"),
        "LRS": rate("LRS"),
        "bms_safe": rate("bms_safe"),
        "body_falls": sum(1 for r in eps if r.get("body_landing", False)),
        "move_falls": sum(1 for r in eps if r.get("move_fall", False)),
        "move_timeouts": sum(1 for r in eps if r.get("move_timed_out", False)),
        "robot_net_faults": sum(1 for r in eps if r.get("robot_net_fault", False)),
        "numerical_failures": sum(int(r.get("numerical_failures", 0)) for r in eps),
        "z_hit_m": stat("z_hit_m"),
        "theta_out_deg": stat("theta_out_deg"),
        "v_out_mps": stat("v_out_mps"),
        "T_opp_s": stat("T_opp_s"),
        "T_0A_s": stat("T_0A_s"),
        "T_0B_s": stat("T_0B_s"),
        "T_pre_total_s": stat("T_pre_total_s"),
        "T_jump_s": stat("T_jump_s"),
        "handoff_pos_err_cm": stat("handoff_pos_err_cm"),
        "handoff_vel_mps": stat("handoff_vel_mps"),
        "peak_base_z_m": stat("peak_base_z_m"),
        "peak_racket_z_m": stat("peak_racket_z_m"),
        "peak_sum12_tau_nm": stat("peak_sum12_tau_nm"),
        "max_cont_gt230nm_ms": round(max((float(r.get("max_cont_gt230nm_ms", 0.0)) for r in eps), default=0.0), 1),
        "max_body_x_move_m": round(max((float(r.get("max_body_x_move_m", 0.0)) for r in eps), default=0.0), 4),
    }


def compute_reuse_asset_binning() -> dict[str, Any]:
    """Bin existing Step 28 randomized-pose 16 kHz evaluation suite into Zone A / B / C1."""
    if not STEP28_SUITE_PATH.exists():
        return {"available": False, "path": str(STEP28_SUITE_PATH)}
    raw = json.loads(STEP28_SUITE_PATH.read_text())
    out: dict[str, Any] = {
        "available": True,
        "source_path": str(STEP28_SUITE_PATH),
        "panel_sha256": raw.get("panel_identity", {}).get("panel_sha256"),
        "v33d_disk_sha256": raw.get("v33d_disk_sha256"),
        "groups": {},
    }
    bins = [
        ("zone_a_micro", "[0.00, 0.30) m", 0.0, 0.30),
        ("zone_b_approach", "[0.30, 0.80) m", 0.30, 0.80),
        ("zone_c1_extend", "[0.80, 1.25] m", 0.80, 1.30),
    ]
    for gname, g in raw.get("groups", {}).items():
        eps = g.get("episodes_detail", [])
        n = len(eps)
        p_str, lo_str, hi_str = wilson_ci(int(g["str_c5"]), n)
        p_rel, lo_rel, hi_rel = wilson_ci(int(g["rel_c5"]), n)
        d_origin = [math.hypot(e["move_stage"]["start_root_xy_m"][0], e["move_stage"]["start_root_xy_m"][1]) for e in eps]
        d_handoff = [
            math.hypot(
                e["move_stage"]["move_target_xy_m"][0] - e["move_stage"]["start_root_xy_m"][0],
                e["move_stage"]["move_target_xy_m"][1] - e["move_stage"]["start_root_xy_m"][1],
            )
            for e in eps
        ]

        def bin_by(dists: list[float]) -> dict[str, Any]:
            res = {}
            for key, label, lo, hi in bins:
                sub = [e for e, d in zip(eps, dists) if lo <= d < hi]
                if not sub:
                    continue
                k_arr = sum(1 for e in sub if e["move_stage"]["move_arrived"])
                k_s = sum(1 for e in sub if e["str_c5"])
                k_r = sum(1 for e in sub if e["rel_c5"])
                ps, los, his = wilson_ci(k_s, len(sub))
                pr, lor, hir = wilson_ci(k_r, len(sub))
                res[key] = {
                    "range": label,
                    "n": len(sub),
                    "arrived": k_arr,
                    "str_c5": {"k": k_s, "pct": round(ps, 2), "ci95": [round(los, 2), round(his, 2)]},
                    "rel_c5": {"k": k_r, "pct": round(pr, 2), "ci95": [round(lor, 2), round(hir, 2)]},
                }
            return res

        out["groups"][gname] = {
            "n": n,
            "move_arrived": int(g["move_arrived"]),
            "move_falls": int(g["move_falls"]),
            "bg": int(g["bg"]),
            "rnet": int(g["rnet"]),
            "str_c5": {"k": int(g["str_c5"]), "pct": round(p_str, 2), "ci95": [round(lo_str, 2), round(hi_str, 2)]},
            "rel_c5": {"k": int(g["rel_c5"]), "pct": round(p_rel, 2), "ci95": [round(lo_rel, 2), round(hi_rel, 2)]},
            "d_origin_range_m": [round(min(d_origin), 3), round(max(d_origin), 3)],
            "d_handoff_range_m": [round(min(d_handoff), 3), round(max(d_handoff), 3)],
            "by_d_origin": bin_by(d_origin),
            "by_d_handoff": bin_by(d_handoff),
        }
    return out


def setup_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def plot_fig1_zone_cssr(
    loaded: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]],
    native_eps: list[dict[str, Any]] | None,
    bridge060_eps: list[dict[str, Any]] | None,
    out_dir: Path,
) -> None:
    setup_pub_style()
    avail_methods = [m for m in METHODS_ORDER if m in loaded]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), sharey=True)

    x_labels = [ZONE_SHORT[z] for z in ZONE_KEYS] + ["Overall\n(N=384)"]
    x_pos = np.arange(len(x_labels))
    n_m = len(avail_methods)
    width = 0.76 / max(n_m, 1)

    for ax_idx, (metric, title) in enumerate([
        ("CSSR_str", "(a) Complete Strict Smash Success Rate (CSSR_str)"),
        ("CSSR_rel", "(b) Complete Relaxed Smash Success Rate (CSSR_rel)"),
    ]):
        ax = axes[ax_idx]
        # Reference horizontal lines for d=0 anchors (labeled cleanly in legend, no bar collision)
        if native_eps:
            nm = subset_metrics(native_eps)[metric]
            ax.axhline(
                nm["pct"], color="#111111", linestyle="--", linewidth=1.25, alpha=0.82, zorder=1,
                label=f"M0a: d=0 Native Anchor ({nm['pct']:.1f}%)" if ax_idx == 0 else None,
            )
            ax.axhspan(nm["ci95"][0], nm["ci95"][1], color="#111111", alpha=0.05, zorder=0)
            ax.text(
                len(x_labels) - 0.50, 99.5,
                f"M0a Native d=0: {nm['pct']:.1f}%",
                fontsize=7.6, color="#222222", ha="right", va="top", fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.90},
            )
        if bridge060_eps:
            bm = subset_metrics(bridge060_eps)[metric]
            ax.axhline(
                bm["pct"], color="#009E73", linestyle=":", linewidth=1.45, alpha=0.90, zorder=1,
                label=f"M0b: 0.60m Bridge Anchor ({bm['pct']:.1f}%)" if ax_idx == 0 else None,
            )
            ax.text(
                -0.46, 99.5,
                f"M0b 0.60m Bridge: {bm['pct']:.1f}%",
                fontsize=7.6, color="#007A59", ha="left", va="top", fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#99D5C2", "alpha": 0.90},
            )

        for mi, m in enumerate(avail_methods):
            _, eps = loaded[m]
            vals, err_lo, err_hi = [], [], []
            for z in ZONE_KEYS:
                sub = [r for r in eps if r["zone_key"] == z]
                st = subset_metrics(sub)[metric]
                vals.append(st["pct"])
                err_lo.append(max(0.0, st["pct"] - st["ci95"][0]))
                err_hi.append(max(0.0, st["ci95"][1] - st["pct"]))
            st_all = subset_metrics(eps)[metric]
            vals.append(st_all["pct"])
            err_lo.append(max(0.0, st_all["pct"] - st_all["ci95"][0]))
            err_hi.append(max(0.0, st_all["ci95"][1] - st_all["pct"]))

            offset = (mi - (n_m - 1) / 2.0) * width
            is_hero = (m == "M5_ours_full")
            bars = ax.bar(
                x_pos + offset, vals, width=width * 0.90,
                color=METHOD_COLOR[m],
                edgecolor="#111111" if is_hero else "#333333",
                linewidth=1.1 if is_hero else 0.5,
                alpha=0.95 if is_hero else 0.85,
                yerr=[err_lo, err_hi],
                capsize=2.2,
                error_kw={"elinewidth": 0.85, "ecolor": "#222222"},
                label=METHOD_SHORT[m],
                zorder=3,
            )
            for bi, (bar, v) in enumerate(zip(bars, vals)):
                if is_hero or bi == len(vals) - 1 or v >= 5.0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + err_hi[bi] + 1.0,
                        f"{v:.1f}",
                        ha="center", va="bottom",
                        fontsize=7.0 if is_hero else 6.4,
                        fontweight="bold" if is_hero else "normal",
                        color="#003E63" if is_hero else "#333333",
                    )

        ax.set_title(title, pad=8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        if ax_idx == 0:
            ax.set_ylabel("Success Rate (%) with 95% Wilson CI")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.11),
        ncol=4, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "fig1_zone_cssr_comparison.png")
    fig.savefig(out_dir / "fig1_zone_cssr_comparison.pdf")
    plt.close(fig)


def plot_fig2_funnel_and_directions(
    loaded: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]],
    out_dir: Path,
) -> None:
    setup_pub_style()
    avail_methods = [m for m in METHODS_ORDER if m in loaded]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left: Monotonic End-to-End Track B Control Funnel across N=384
    stages = [
        ("move_arrived", "1. Move\nArrived"),
        ("AHR", "2. Airborne\nHit (AHR)"),
        ("TSR_str", "3. Target\nSmash (TSR)"),
        ("CSSR_str", "4. Complete\nStrict (CSSR)"),
    ]
    xs = np.arange(len(stages))
    for m in avail_methods:
        _, eps = loaded[m]
        st = subset_metrics(eps)
        ys = [st[k]["pct"] for k, _ in stages]
        is_hero = (m == "M5_ours_full")
        ax_l.plot(
            xs, ys,
            marker=METHOD_MARKER[m],
            color=METHOD_COLOR[m],
            linewidth=2.6 if is_hero else 1.7,
            markersize=7.2 if is_hero else 5.6,
            label=METHOD_SHORT[m],
            zorder=4 if is_hero else 3,
        )
        for xi, yi in zip(xs, ys):
            if is_hero:
                ax_l.annotate(
                    f"{yi:.1f}%", (xi, yi),
                    textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7.8, fontweight="bold", color="#004C78",
                )
    ax_l.set_title("(a) Monotonic Track B Control Funnel (N=384)", pad=8)
    ax_l.set_xticks(xs)
    ax_l.set_xticklabels([lbl for _, lbl in stages])
    ax_l.set_ylim(-3, 109)
    ax_l.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_l.set_ylabel("Cumulative Pass Rate (%)")
    ax_l.legend(loc="center right", bbox_to_anchor=(0.99, 0.48), frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.5)

    # Right: M5_ours_full Zone x Direction Heatmap (CSSR_str & CSSR_rel)
    if "M5_ours_full" in loaded:
        _, m5_eps = loaded["M5_ours_full"]
        mat_str = np.zeros((len(ZONE_KEYS), len(DIRECTIONS)))
        mat_rel = np.zeros((len(ZONE_KEYS), len(DIRECTIONS)))
        counts_str = np.zeros((len(ZONE_KEYS), len(DIRECTIONS)), dtype=int)
        counts_rel = np.zeros((len(ZONE_KEYS), len(DIRECTIONS)), dtype=int)
        counts_n = np.zeros((len(ZONE_KEYS), len(DIRECTIONS)), dtype=int)
        for zi, z in enumerate(ZONE_KEYS):
            for di, d in enumerate(DIRECTIONS):
                sub = [r for r in m5_eps if r["zone_key"] == z and r["direction"] == d]
                counts_n[zi, di] = len(sub)
                counts_str[zi, di] = sum(1 for r in sub if r["CSSR_str"])
                counts_rel[zi, di] = sum(1 for r in sub if r["CSSR_rel"])
                mat_str[zi, di] = 100.0 * counts_str[zi, di] / len(sub) if sub else 0.0
                mat_rel[zi, di] = 100.0 * counts_rel[zi, di] / len(sub) if sub else 0.0

        im = ax_r.imshow(mat_str, cmap="YlGnBu", vmin=55.0, vmax=100.0, aspect="auto")
        ax_r.grid(False)
        ax_r.set_xticks(np.arange(len(DIRECTIONS)))
        ax_r.set_xticklabels(["Fwd\n(+X)", "Bwd\n(-X)", "Left\n(+Y)", "Right\n(-Y)"])
        ax_r.set_yticks(np.arange(len(ZONE_KEYS)))
        ax_r.set_yticklabels(["Zone A\n(0–0.30m)", "Zone B\n(0.30–0.80m)", "Zone C1\n(0.80–1.25m)"])
        for zi in range(len(ZONE_KEYS)):
            for di in range(len(DIRECTIONS)):
                val = mat_str[zi, di]
                txt_col = "white" if val >= 80.0 else "#111111"
                ax_r.text(
                    di, zi,
                    f"STR: {val:.1f}%\n({counts_str[zi,di]}/{counts_n[zi,di]})\nREL: {mat_rel[zi,di]:.1f}%",
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color=txt_col,
                )
        cbar = fig.colorbar(im, ax=ax_r, fraction=0.046, pad=0.04)
        cbar.set_label("CSSR_str (%)", fontsize=8.5)
        ax_r.set_title("(b) Ours (M5): Orthogonal Zone × Direction Isotropy", pad=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_control_funnel_and_directions.png")
    fig.savefig(out_dir / "fig2_control_funnel_and_directions.pdf")
    plt.close(fig)


def plot_fig3_distance_and_timing(
    loaded: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]],
    native_eps: list[dict[str, Any]] | None,
    out_dir: Path,
) -> None:
    setup_pub_style()
    avail_methods = [m for m in METHODS_ORDER if m in loaded]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    # Panel (a): Continuous CSSR_str vs d_xy^(0) (6 bins + d=0 anchor)
    ax0 = axes[0]
    bin_edges = [0.0, 0.15, 0.30, 0.55, 0.80, 1.02, 1.26]
    for m in avail_methods:
        _, eps = loaded[m]
        bx, by = [], []
        if m == "M5_ours_full" and native_eps:
            bx.append(0.0)
            by.append(subset_metrics(native_eps)["CSSR_str"]["pct"])
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            sub = [r for r in eps if lo <= float(r["d_xy_m"]) < hi]
            if not sub:
                continue
            bx.append(float(np.mean([r["d_xy_m"] for r in sub])))
            by.append(subset_metrics(sub)["CSSR_str"]["pct"])
        is_hero = (m == "M5_ours_full")
        ax0.plot(
            bx, by,
            marker=METHOD_MARKER[m],
            color=METHOD_COLOR[m],
            linewidth=2.4 if is_hero else 1.5,
            markersize=6.2 if is_hero else 4.8,
            label=METHOD_SHORT[m].split(":")[0] + (" (Ours)" if is_hero else ""),
            zorder=4 if is_hero else 3,
        )
    # Also overlay LRS for Ours
    if "M5_ours_full" in loaded:
        _, m5_eps = loaded["M5_ours_full"]
        bx, by = [], []
        if native_eps:
            bx.append(0.0)
            by.append(subset_metrics(native_eps)["LRS"]["pct"])
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            sub = [r for r in m5_eps if lo <= float(r["d_xy_m"]) < hi]
            if sub:
                bx.append(float(np.mean([r["d_xy_m"] for r in sub])))
                by.append(subset_metrics(sub)["LRS"]["pct"])
        ax0.plot(bx, by, linestyle="--", marker="x", color="#009E73", linewidth=1.7, markersize=5.5, label="M5 LRS (Track A)")

    for zv in (0.30, 0.80):
        ax0.axvline(zv, color="#999999", linestyle=":", linewidth=1.0)
    ax0.text(0.15, 97, "Zone A", ha="center", fontsize=7.5, color="#555555")
    ax0.text(0.55, 97, "Zone B", ha="center", fontsize=7.5, color="#555555")
    ax0.text(1.03, 97, "Zone C1", ha="center", fontsize=7.5, color="#555555")
    ax0.set_xlim(-0.04, 1.28)
    ax0.set_ylim(-2, 103)
    ax0.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax0.set_xlabel(r"Initial Offset Distance $d_{xy}^{(0)}$ (m)")
    ax0.set_ylabel("Success Rate (%)")
    ax0.set_title("(a) Spatial Invariance Profile", pad=8)
    ax0.legend(loc="center right", bbox_to_anchor=(0.99, 0.37), fontsize=7.2, frameon=True, framealpha=0.94, ncol=2)

    # Panel (b): Pre-positioning Time T_0A vs d_xy^(0) by direction (M5 Ours)
    ax1 = axes[1]
    dir_colors = {"fwd": "#0072B2", "bwd": "#D55E00", "left": "#009E73", "right": "#CC79A7"}
    if "M5_ours_full" in loaded:
        _, m5_eps = loaded["M5_ours_full"]
        for d in DIRECTIONS:
            sub = [r for r in m5_eps if r["direction"] == d and r["move_arrived"]]
            ds = np.array([r["d_xy_m"] for r in sub])
            ts = np.array([r["T_0A_s"] for r in sub])
            ax1.scatter(ds, ts, s=14, alpha=0.58, color=dir_colors[d], label=DIR_LABEL[d], edgecolors="none")
            if len(ds) >= 2:
                coef = np.polyfit(ds, ts, 1)
                xline = np.linspace(0.02, 1.25, 50)
                ax1.plot(xline, np.polyval(coef, xline), color=dir_colors[d], linewidth=1.6, alpha=0.9)
        ax1.axhspan(0.0, 0.70, color="#E69F00", alpha=0.10)
        ax1.text(0.62, 0.28, "Single-shot reactive budget\n(T_avail - T_jump <= 0.70 s)", ha="center", fontsize=7.3, color="#8A5A00")
    ax1.set_xlim(0.0, 1.28)
    ax1.set_ylim(0.0, 5.6)
    ax1.set_xlabel(r"Initial Offset Distance $d_{xy}^{(0)}$ (m)")
    ax1.set_ylabel(r"Pre-Positioning Walk Time $T_{\mathrm{0A}}$ (s)")
    ax1.set_title("(b) Locomotion Kinematics (21.47 kg)", pad=8)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel (c): Handoff Error (cm) & Peak Sum-12 Torque (Nm) vs d_xy^(0) (M5 Ours)
    ax2 = axes[2]
    if "M5_ours_full" in loaded:
        _, m5_eps = loaded["M5_ours_full"]
        ds = np.array([r["d_xy_m"] for r in m5_eps])
        errs = np.array([r["handoff_pos_err_cm"] for r in m5_eps])
        taus = np.array([r["peak_sum12_tau_nm"] for r in m5_eps])
        c1 = "#0072B2"
        c2 = "#D55E00"
        ax2.scatter(ds, errs, s=12, alpha=0.45, color=c1, label="Handoff pos err (cm)")
        ax2.axhline(float(np.mean(errs)), color=c1, linestyle="--", linewidth=1.3, label=f"Mean err: {np.mean(errs):.2f} cm")
        ax2.set_ylim(0.0, 5.6)
        ax2.set_xlabel(r"Initial Offset Distance $d_{xy}^{(0)}$ (m)")
        ax2.set_ylabel("Handoff Position Error (cm)", color=c1)
        ax2.tick_params(axis="y", labelcolor=c1)

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.scatter(ds, taus, s=11, alpha=0.32, marker="^", color=c2, label="Peak Σ|τ₁₂| (Nm)")
        ax2_r.axhline(230.0, color="#CC0000", linestyle=":", linewidth=1.2, label="BMS 230 Nm ref (<=40ms)")
        ax2_r.axhline(288.1, color="#880000", linestyle="-.", linewidth=1.1, label="HW cap 288.1 Nm")
        ax2_r.set_ylim(130, 340)
        ax2_r.set_ylabel("Peak Sum-12 Leg Torque (Nm)", color=c2)
        ax2_r.tick_params(axis="y", labelcolor=c2)
        ax2_r.grid(False)

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, fontsize=6.6, frameon=True, framealpha=0.94)
    ax2.set_xlim(0.0, 1.28)
    ax2.set_title("(c) Handoff Precision & BMS Safety", pad=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_distance_vs_performance_and_timing.png")
    fig.savefig(out_dir / "fig3_distance_vs_performance_and_timing.pdf")
    plt.close(fig)


def write_latex_tables(
    loaded: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]],
    native_eps: list[dict[str, Any]] | None,
    bridge060_eps: list[dict[str, Any]] | None,
    mcnemar_res: dict[str, Any],
    out_dir: Path,
) -> None:
    # Table 1: Track B Main Comparison (CSSR_str / CSSR_rel across Zones + Overall + Anchors)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Exp.~1 Main Results on \texttt{Zone-FIXED128} ($21.47\,\mathrm{kg}$ calibrated Go2+PiPER, exact $16\,\mathrm{kHz}$ PhysX, $N=384$ trials/method). Primary metrics are Complete Strict/Relaxed Smash Success Rate ($\mathrm{CSSR}_{\mathrm{str}} / \mathrm{CSSR}_{\mathrm{rel}}$, \%) with 95\% Wilson confidence intervals. Significance vs.\ Ours (M5) is computed via exact two-sided McNemar paired tests on identical trials ($^{***}p<0.001$, $^{**}p<0.01$, $^{*}p<0.05$, $^{\mathrm{ns}}p\ge 0.05$).}",
        r"\label{tab:exp1_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Zone A} $[0,0.30)\,\mathrm{m}$ & \textbf{Zone B} $[0.30,0.80)\,\mathrm{m}$ & \textbf{Zone C1} $[0.80,1.25]\,\mathrm{m}$ & \textbf{Overall} ($N{=}384$) & \textbf{AHR} & \textbf{SRR}$_{\mathrm{str}}$ & \textbf{BMS Safe} \\",
        r" & $\mathrm{CSSR}_{\mathrm{str}}$ / $\mathrm{CSSR}_{\mathrm{rel}}$ (\%) & $\mathrm{CSSR}_{\mathrm{str}}$ / $\mathrm{CSSR}_{\mathrm{rel}}$ (\%) & $\mathrm{CSSR}_{\mathrm{str}}$ / $\mathrm{CSSR}_{\mathrm{rel}}$ (\%) & $\mathrm{CSSR}_{\mathrm{str}}$ / $\mathrm{CSSR}_{\mathrm{rel}}$ (\%) & (\%) & (\%) & (\%) \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Zero-Offset Reference Anchors ($d_{xy}^{(0)} = 0\,\mathrm{m}$, Canonical FIXED128, $N=128$)}} \\",
    ]
    if native_eps:
        st = subset_metrics(native_eps)
        lines.append(
            f"M0a: Official Native Takeoff ($d=0$) & \\multicolumn{{3}}{{c}}{{--- Zero-Offset Stationary Reference ---}} "
            f"& {st['CSSR_str']['pct']:.2f} / {st['CSSR_rel']['pct']:.2f} & {st['AHR']['pct']:.2f} & {st['SRR_str']['pct']:.2f} & {st['bms_safe']['pct']:.1f} \\\\"
        )
    if bridge060_eps:
        st = subset_metrics(bridge060_eps)
        lines.append(
            f"M0b: Standard $0.60\\,\\mathrm{{m}}$ Run-In Bridge & \\multicolumn{{3}}{{c}}{{--- Zero-Offset Standard Bridge Reference ---}} "
            f"& {st['CSSR_str']['pct']:.2f} / {st['CSSR_rel']['pct']:.2f} & {st['AHR']['pct']:.2f} & {st['SRR_str']['pct']:.2f} & {st['bms_safe']['pct']:.1f} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\textit{Dynamic Zone-FIXED128 Comparison ($N=128$ per Zone, $N=384$ Total per Method)}} \\")

    for m in METHODS_ORDER:
        if m not in loaded:
            continue
        _, eps = loaded[m]
        st_all = subset_metrics(eps)
        cells = []
        for z in ZONE_KEYS:
            sub = [r for r in eps if r["zone_key"] == z]
            st_z = subset_metrics(sub)
            star = ""
            if m != "M5_ours_full" and m in mcnemar_res.get("vs_baselines", {}):
                s_tag = mcnemar_res["vs_baselines"][m]["by_zone"][z]["CSSR_str"]["sig_stars"]
                star = f"$^{{{s_tag}}}$"
            txt = f"{st_z['CSSR_str']['pct']:.2f}{star} / {st_z['CSSR_rel']['pct']:.2f}"
            if m == "M5_ours_full":
                txt = f"\\textbf{{{st_z['CSSR_str']['pct']:.2f} / {st_z['CSSR_rel']['pct']:.2f}}}"
            cells.append(txt)
        star_all = ""
        if m != "M5_ours_full" and m in mcnemar_res.get("vs_baselines", {}):
            s_tag = mcnemar_res["vs_baselines"][m]["overall"]["CSSR_str"]["sig_stars"]
            star_all = f"$^{{{s_tag}}}$"
        all_txt = (
            f"\\textbf{{{st_all['CSSR_str']['pct']:.2f} / {st_all['CSSR_rel']['pct']:.2f}}}"
            if m == "M5_ours_full"
            else f"{st_all['CSSR_str']['pct']:.2f}{star_all} / {st_all['CSSR_rel']['pct']:.2f}"
        )
        lines.append(
            f"{METHOD_TEX[m]} & {' & '.join(cells)} & {all_txt} & "
            f"{st_all['AHR']['pct']:.2f} & {st_all['SRR_str']['pct']:.2f} & {st_all['bms_safe']['pct']:.1f} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (out_dir / "table1_exp1_main.tex").write_text("\n".join(lines) + "\n")

    # Table 2: Track A Cross-Modal Tactical Metrics for M5_ours_full + Anchors (reusable in Exp. 2)
    t2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Track~A Cross-Modal Tactical Quality of Ours (M5) across \texttt{Zone-FIXED128} (no airborne requirement; directly reusable for Exp.~2 tactical comparison). Means $\pm$ SD are computed over valid string-bed hits ($n_{\mathrm{hit}}$) and legal returns ($n_{\mathrm{LRS}}$).}",
        r"\label{tab:exp1_track_a}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Zone / Anchor} & \textbf{LRS (\%)} & $z_{\mathrm{hit}}\,(\mathrm{m})$ & $\theta_{\mathrm{out}}\,(^\circ)$ & $v_{\mathrm{out}}\,(\mathrm{m/s})$ & $T_{\mathrm{opp}}\,(\mathrm{s})$ \\",
        r"\midrule",
    ]
    rows_t2: list[tuple[str, list[dict[str, Any]]]] = []
    if native_eps:
        rows_t2.append((r"Anchor: Native ($d=0$)", native_eps))
    if bridge060_eps:
        rows_t2.append((r"Anchor: $0.60\,\mathrm{m}$ Bridge", bridge060_eps))
    if "M5_ours_full" in loaded:
        _, m5_eps = loaded["M5_ours_full"]
        for z in ZONE_KEYS:
            rows_t2.append((ZONE_TABLE_NAME[z], [r for r in m5_eps if r["zone_key"] == z]))
        rows_t2.append((r"\textbf{Overall ($N=384$)}", m5_eps))

    for lbl, sub in rows_t2:
        st = subset_metrics(sub)
        fmt_ms = lambda d, dec: (f"${d['mean']:.{dec}f} \\pm {d['std']:.{dec}f}$" if d["mean"] is not None else "---")
        t2.append(
            f"{lbl} & {st['LRS']['pct']:.2f} & {fmt_ms(st['z_hit_m'], 3)} & "
            f"{fmt_ms(st['theta_out_deg'], 2)} & {fmt_ms(st['v_out_mps'], 2)} & {fmt_ms(st['T_opp_s'], 3)} \\\\"
        )
    t2 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    (out_dir / "table2_exp1_track_a.tex").write_text("\n".join(t2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-partial", action="store_true", help="Allow missing baseline folders (for dry-testing).")
    args = ap.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load anchors
    native_res = load_result(RESULTS_DIR / "M0_native_official")
    anchors_res = load_result(RESULTS_DIR / "M0_anchors")
    native_eps = native_res[1] if native_res else None
    bridge060_eps = [r for r in anchors_res[1] if r["zone_key"] == "anchor_bridge_060m"] if anchors_res else None

    loaded: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    missing = []
    for m in METHODS_ORDER:
        res = load_result(RESULTS_DIR / m)
        if res is None:
            missing.append(m)
        else:
            loaded[m] = res
    if native_res is None:
        missing.append("M0_native_official")
    if anchors_res is None:
        missing.append("M0_anchors")

    if missing and not args.allow_partial:
        raise SystemExit(f"ERROR: Missing required result folders: {missing}. Run with --allow-partial to dry-test.")
    if missing:
        print(f"[PARTIAL MODE] Missing folders (skipped for dry test): {missing}")

    # 1. Integrity & Hardware Audit
    integrity: dict[str, Any] = {"all_passed": True, "runs": {}}
    all_runs_to_audit: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    if native_res:
        all_runs_to_audit.append(("M0_native_official", native_res[0], native_res[1]))
    if anchors_res:
        all_runs_to_audit.append(("M0_anchors", anchors_res[0], anchors_res[1]))
    for m in METHODS_ORDER:
        if m in loaded:
            all_runs_to_audit.append((m, loaded[m][0], loaded[m][1]))

    for name, summ, eps in all_runs_to_audit:
        fwa = summ.get("frozen_weight_audit") or {}
        st = subset_metrics(eps)
        v33d_ok = (summ.get("v33d_disk_sha256") == EXPECTED_V33D_SHA256)
        mass_ok = abs(float(summ.get("robot_mass_kg", 0.0)) - 21.4696) < 1e-3
        dt_ok = abs(float(summ.get("physics_dt_s", 0.0)) - 6.25e-5) < 1e-9
        num_ok = (st["numerical_failures"] == 0)
        frozen_ok = bool(fwa.get("all_bitwise_unchanged", True))
        run_ok = v33d_ok and mass_ok and dt_ok and num_ok and frozen_ok
        if not run_ok:
            integrity["all_passed"] = False
        integrity["runs"][name] = {
            "total_trials": len(eps),
            "wall_s": summ.get("wall_s"),
            "robot_mass_kg": summ.get("robot_mass_kg"),
            "physics_dt_s": summ.get("physics_dt_s"),
            "v33d_sha256_ok": v33d_ok,
            "frozen_bitwise_unchanged": frozen_ok,
            "numerical_failures": st["numerical_failures"],
            "robot_net_faults": st["robot_net_faults"],
            "max_body_x_move_m": st["max_body_x_move_m"],
            "bms_safe_k": st["bms_safe"]["k"],
            "bms_safe_n": st["bms_safe"]["n"],
            "max_cont_gt230nm_ms": st["max_cont_gt230nm_ms"],
            "peak_sum12_tau_p95_nm": st["peak_sum12_tau_nm"]["p95"],
            "passed": run_ok,
        }
    (TABLES_DIR / "exp1_integrity_audit.json").write_text(json.dumps(integrity, indent=2) + "\n")

    # 2. Main CSV Tables (Track B + Track A + Autopsy + Direction/Panel)
    tb_rows, ta_rows, aut_rows, dp_rows = [], [], [], []

    def add_summary_row(method_id: str, scope: str, eps: list[dict[str, Any]]) -> None:
        st = subset_metrics(eps)
        tb_rows.append({
            "method": method_id, "scope": scope, "n": st["n"],
            "move_arrived_k": st["move_arrived"]["k"], "move_arrived_pct": st["move_arrived"]["pct"],
            "move_falls": st["move_falls"], "move_timeouts": st["move_timeouts"],
            "AHR_k": st["AHR"]["k"], "AHR_pct": st["AHR"]["pct"], "AHR_ci95": st["AHR"]["ci95"],
            "TSR_str_k": st["TSR_str"]["k"], "TSR_str_pct": st["TSR_str"]["pct"],
            "TSR_rel_k": st["TSR_rel"]["k"], "TSR_rel_pct": st["TSR_rel"]["pct"],
            "SRR_str_k": st["SRR_str"]["k"], "SRR_str_pct": st["SRR_str"]["pct"],
            "CSSR_str_k": st["CSSR_str"]["k"], "CSSR_str_pct": st["CSSR_str"]["pct"], "CSSR_str_ci95": st["CSSR_str"]["ci95"],
            "CSSR_rel_k": st["CSSR_rel"]["k"], "CSSR_rel_pct": st["CSSR_rel"]["pct"], "CSSR_rel_ci95": st["CSSR_rel"]["ci95"],
            "body_falls": st["body_falls"], "robot_net_faults": st["robot_net_faults"],
            "bms_safe_pct": st["bms_safe"]["pct"], "max_cont_gt230nm_ms": st["max_cont_gt230nm_ms"],
            "handoff_err_cm_mean": st["handoff_pos_err_cm"]["mean"],
            "T_0A_mean_s": st["T_0A_s"]["mean"], "T_pre_mean_s": st["T_pre_total_s"]["mean"],
            "T_jump_mean_s": st["T_jump_s"]["mean"], "max_body_x_move_m": st["max_body_x_move_m"],
        })
        ta_rows.append({
            "method": method_id, "scope": scope, "n": st["n"],
            "LRS_k": st["LRS"]["k"], "LRS_pct": st["LRS"]["pct"], "LRS_ci95": st["LRS"]["ci95"],
            "z_hit_mean_m": st["z_hit_m"]["mean"], "z_hit_std_m": st["z_hit_m"]["std"],
            "theta_out_mean_deg": st["theta_out_deg"]["mean"], "theta_out_std_deg": st["theta_out_deg"]["std"],
            "v_out_mean_mps": st["v_out_mps"]["mean"], "v_out_std_mps": st["v_out_mps"]["std"],
            "T_opp_mean_s": st["T_opp_s"]["mean"], "T_opp_std_s": st["T_opp_s"]["std"],
        })
        aut = failure_autopsy(eps)
        aut_rows.append({"method": method_id, "scope": scope, **aut})

    if native_eps:
        add_summary_row("M0_native_official", "anchor_native_d0", native_eps)
    if bridge060_eps:
        add_summary_row("M0_bridge_060m", "anchor_bridge_060m", bridge060_eps)

    for m in METHODS_ORDER:
        if m not in loaded:
            continue
        _, eps = loaded[m]
        for z in ZONE_KEYS:
            z_eps = [r for r in eps if r["zone_key"] == z]
            add_summary_row(m, z, z_eps)
            for d in DIRECTIONS:
                sub = [r for r in z_eps if r["direction"] == d]
                st = subset_metrics(sub)
                dp_rows.append({
                    "method": m, "zone": z, "slice_type": "direction", "slice_val": d, "n": st["n"],
                    "arr_pct": st["move_arrived"]["pct"], "AHR_pct": st["AHR"]["pct"],
                    "CSSR_str_k": st["CSSR_str"]["k"], "CSSR_str_pct": st["CSSR_str"]["pct"],
                    "CSSR_rel_k": st["CSSR_rel"]["k"], "CSSR_rel_pct": st["CSSR_rel"]["pct"],
                    "LRS_pct": st["LRS"]["pct"], "T_0A_mean_s": st["T_0A_s"]["mean"],
                    "handoff_err_cm": st["handoff_pos_err_cm"]["mean"], "body_falls": st["body_falls"],
                })
            for p in ("A", "B"):
                sub = [r for r in z_eps if r["panel"] == p]
                st = subset_metrics(sub)
                dp_rows.append({
                    "method": m, "zone": z, "slice_type": "panel", "slice_val": f"Panel_{p}", "n": st["n"],
                    "arr_pct": st["move_arrived"]["pct"], "AHR_pct": st["AHR"]["pct"],
                    "CSSR_str_k": st["CSSR_str"]["k"], "CSSR_str_pct": st["CSSR_str"]["pct"],
                    "CSSR_rel_k": st["CSSR_rel"]["k"], "CSSR_rel_pct": st["CSSR_rel"]["pct"],
                    "LRS_pct": st["LRS"]["pct"], "T_0A_mean_s": st["T_0A_s"]["mean"],
                    "handoff_err_cm": st["handoff_pos_err_cm"]["mean"], "body_falls": st["body_falls"],
                })
        add_summary_row(m, "overall_384", eps)

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(TABLES_DIR / "exp1_main_track_b.csv", tb_rows)
    write_csv(TABLES_DIR / "exp1_main_track_a.csv", ta_rows)
    write_csv(TABLES_DIR / "exp1_failure_autopsy.csv", aut_rows)
    write_csv(TABLES_DIR / "exp1_direction_panel_breakdown.csv", dp_rows)

    # 3. Exact Paired McNemar Tests
    mcnemar_out: dict[str, Any] = {"vs_baselines": {}, "spatial_invariance_m5": {}, "net_projected_audit_m5": {}}
    if "M5_ours_full" in loaded:
        _, m5_eps = loaded["M5_ours_full"]
        m5_by_tid = {int(r["trial_global_idx"]): r for r in m5_eps}

        # 3a. Ours vs each baseline (exact paired on trial_global_idx)
        for m in METHODS_ORDER:
            if m == "M5_ours_full" or m not in loaded:
                continue
            _, b_eps = loaded[m]
            b_by_tid = {int(r["trial_global_idx"]): r for r in b_eps}
            tids = sorted(set(m5_by_tid) & set(b_by_tid))
            entry: dict[str, Any] = {"overall": {}, "by_zone": {}}
            for metric in ("CSSR_str", "CSSR_rel", "LRS", "AHR", "SRR_str"):
                entry["overall"][metric] = exact_mcnemar(
                    [bool(m5_by_tid[t][metric]) for t in tids],
                    [bool(b_by_tid[t][metric]) for t in tids],
                )
            for z in ZONE_KEYS:
                ztids = [t for t in tids if m5_by_tid[t]["zone_key"] == z]
                entry["by_zone"][z] = {}
                for metric in ("CSSR_str", "CSSR_rel", "LRS"):
                    entry["by_zone"][z][metric] = exact_mcnemar(
                        [bool(m5_by_tid[t][metric]) for t in ztids],
                        [bool(b_by_tid[t][metric]) for t in ztids],
                    )
            mcnemar_out["vs_baselines"][m] = entry

        # 3b. Spatial invariance of M5 across Zones and vs d=0 anchors (exact paired on case_idx 0..127)
        m5_by_zone_case = {
            z: {int(r["case_idx"]): r for r in m5_eps if r["zone_key"] == z}
            for z in ZONE_KEYS
        }
        cids = list(range(128))
        pairs_to_test: list[tuple[str, dict[int, dict[str, Any]], dict[int, dict[str, Any]]]] = [
            ("zone_a_vs_zone_b", m5_by_zone_case["zone_a_micro"], m5_by_zone_case["zone_b_approach"]),
            ("zone_a_vs_zone_c1", m5_by_zone_case["zone_a_micro"], m5_by_zone_case["zone_c1_extend"]),
            ("zone_b_vs_zone_c1", m5_by_zone_case["zone_b_approach"], m5_by_zone_case["zone_c1_extend"]),
        ]
        if native_eps:
            nat_by_cid = {int(r["case_idx"]): r for r in native_eps}
            for z in ZONE_KEYS:
                pairs_to_test.append((f"{z}_vs_native_d0", m5_by_zone_case[z], nat_by_cid))
        if bridge060_eps:
            br_by_cid = {int(r["case_idx"]): r for r in bridge060_eps}
            for z in ZONE_KEYS:
                pairs_to_test.append((f"{z}_vs_bridge_060m", m5_by_zone_case[z], br_by_cid))

        for pname, dict_a, dict_b in pairs_to_test:
            mcnemar_out["spatial_invariance_m5"][pname] = {
                metric: exact_mcnemar(
                    [bool(dict_a[c][metric]) for c in cids],
                    [bool(dict_b[c][metric]) for c in cids],
                )
                for metric in ("CSSR_str", "CSSR_rel", "LRS")
            }

        # 3c. Audit of the 9 net-safe circle-projected Zone C1 Bwd trials vs unprojected Zone C1 Bwd
        c1_bwd = [r for r in m5_eps if r["zone_key"] == "zone_c1_extend" and r["direction"] == "bwd"]
        proj = [r for r in c1_bwd if r.get("net_safe_circle_projected", False)]
        unproj = [r for r in c1_bwd if not r.get("net_safe_circle_projected", False)]
        mcnemar_out["net_projected_audit_m5"] = {
            "projected": subset_metrics(proj),
            "unprojected_c1_bwd": subset_metrics(unproj),
        }

    (TABLES_DIR / "exp1_mcnemar_significance.json").write_text(json.dumps(mcnemar_out, indent=2) + "\n")

    # 4. Reuse Asset Binning
    reuse = compute_reuse_asset_binning()
    (TABLES_DIR / "exp1_reuse_asset_binning.json").write_text(json.dumps(reuse, indent=2) + "\n")

    # 5. LaTeX Tables
    write_latex_tables(loaded, native_eps, bridge060_eps, mcnemar_out, TABLES_DIR)

    # 6. Publication Plots
    plot_fig1_zone_cssr(loaded, native_eps, bridge060_eps, FIGURES_DIR)
    plot_fig2_funnel_and_directions(loaded, FIGURES_DIR)
    plot_fig3_distance_and_timing(loaded, native_eps, FIGURES_DIR)

    # Console digest
    print("=== EXP. 1 ANALYSIS SUMMARY ===")
    print(f"Integrity audit all_passed={integrity['all_passed']} (checked {len(integrity['runs'])} runs)")
    for row in tb_rows:
        if row["scope"] in ("overall_384", "anchor_native_d0", "anchor_bridge_060m"):
            print(
                f"  {row['method']:24s} [{row['scope']:18s}] "
                f"Arr={row['move_arrived_pct']:5.1f}% AHR={row['AHR_pct']:5.1f}% "
                f"TSR_str={row['TSR_str_pct']:5.1f}% SRR_str={row['SRR_str_pct']:5.1f}% "
                f"CSSR_str={row['CSSR_str_k']:3d}/{row['n']}({row['CSSR_str_pct']:5.2f}%) "
                f"CSSR_rel={row['CSSR_rel_k']:3d}/{row['n']}({row['CSSR_rel_pct']:5.2f}%) "
                f"bg={row['body_falls']} rnet={row['robot_net_faults']} BMS={row['bms_safe_pct']:.1f}%"
            )
    if mcnemar_out["vs_baselines"]:
        print("\nPaired McNemar vs M5_ours_full (Overall N=384, CSSR_str):")
        for m, v in mcnemar_out["vs_baselines"].items():
            ov = v["overall"]["CSSR_str"]
            print(
                f"  vs {m:24s}: {ov['a_pct']:.2f}% vs {ov['b_pct']:.2f}% "
                f"(Δ={ov['delta_pp']:+.2f} pp, M5-only={ov['n10_a_only']}, Base-only={ov['n01_b_only']}, p={fmt_p(ov['p_value'])} {ov['sig_stars']})"
            )
    if mcnemar_out["spatial_invariance_m5"]:
        print("\nSpatial Invariance Paired McNemar for M5_ours_full (N=128 canonical serves, CSSR_str):")
        for k, v in mcnemar_out["spatial_invariance_m5"].items():
            ov = v["CSSR_str"]
            print(
                f"  {k:28s}: {ov['a_pct']:.2f}% vs {ov['b_pct']:.2f}% "
                f"(Δ={ov['delta_pp']:+.2f} pp, p={fmt_p(ov['p_value'])} {ov['sig_stars']})"
            )
    print(f"\nSaved tables -> {TABLES_DIR}")
    print(f"Saved figures -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()
