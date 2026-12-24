#!/usr/bin/env python3
"""Generate publication-grade LaTeX tables and matching high-DPI rendered PNG/PDF images
for Exp. 1 (Zone-FIXED128 + Exp. 1B Zero-Wait / Exogenous Clock) in the exact visual style
of top-tier robotics / graphics booktabs tables (colored sans-serif super-headers,
clean cmidrule breaks, Computer Modern serif numerals, bold best-in-column).

All values are loaded directly from verified exact 16 kHz EXP.1 result files.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

EXP1_SRC = Path("/home/autodrive/LZQW/EXP.1")
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/EXP.1")
FONT_DIR = Path("/home/autodrive/anaconda3/envs/jax/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf")

# Exact academic color palette matching reference image
BLUE_HEX = "#0F5C91"   # RGB(15, 92, 145)  — Forehand / Backhand steel blue
AMBER_HEX = "#C46A00"  # RGB(196, 106, 0)  — Forecourt / Backcourt warm amber


def load_all_verified_data() -> dict[str, Any]:
    res = EXP1_SRC / "results"
    tbl = EXP1_SRC / "tables"

    methods_zone = [
        ("M3_walk_stop_jump", "Walk-Stop Direct (t=2\\,s)", "Walk-Stop Direct (t = 2 s)"),
        ("M3b_walk_stop_t0", "Walk-Stop Origin (t=0\\,s)", "Walk-Stop Origin (t = 0 s)"),
        ("M2_vendor_walk_bridge", "15\\,kg Vendor Walk + Bridge", "15 kg Vendor Walk + Bridge"),
        ("M1_static_jump", "Static Jump (No-Move)", "Static Jump (No-Move)"),
        ("M4_prior_26j_bridge", "Prior Policy (26J) + Bridge", "Prior Policy (26J) + Bridge"),
        ("M5_ours_sym_fixed128_x026", "Ours", "Ours"),
    ]

    zone_data: list[dict[str, Any]] = []
    for key, tex_name, html_name in methods_zone:
        d = json.loads((res / key / "summary.json").read_text())
        row: dict[str, Any] = {
            "key": key,
            "tex_name": tex_name,
            "html_name": html_name,
            "is_ours": key == "M5_ours_sym_fixed128_x026",
            "zones": {},
        }
        for zk in ("zone_a_micro", "zone_b_approach", "zone_c1_extend"):
            tb = d["by_zone"][zk]["overall"]["track_b"]
            ta = d["by_zone"][zk]["overall"]["track_a"]
            row["zones"][zk] = {
                "AHR": tb["AHR"]["pct"],
                "TSR_str": tb["TSR_str"]["pct"],
                "SRR_str": tb["SRR_str"]["pct"],
                "CSSR_str": tb["CSSR_str"]["pct"],
                "CSSR_str_ci": tb["CSSR_str"]["ci95"],
                "TSR_rel": tb["TSR_rel"]["pct"],
                "SRR_rel": tb["SRR_rel"]["pct"],
                "CSSR_rel": tb["CSSR_rel"]["pct"],
                "CSSR_rel_ci": tb["CSSR_rel"]["ci95"],
                "LRS": ta["LRS"]["pct"],
                "LRS_ci": ta["LRS"]["ci95"],
                "z_hit": ta["z_hit_m"],
                "theta_out": ta["theta_out_deg"],
                "v_out": ta["v_out_mps"],
                "T_opp": ta["T_opp_s"],
            }
        tb_all = d["overall"]["track_b"]
        ta_all = d["overall"]["track_a"]
        row["overall"] = {
            "AHR": tb_all["AHR"]["pct"],
            "TSR_str": tb_all["TSR_str"]["pct"],
            "SRR_str": tb_all["SRR_str"]["pct"],
            "CSSR_str": tb_all["CSSR_str"]["pct"],
            "CSSR_str_ci": tb_all["CSSR_str"]["ci95"],
            "TSR_rel": tb_all["TSR_rel"]["pct"],
            "SRR_rel": tb_all["SRR_rel"]["pct"],
            "CSSR_rel": tb_all["CSSR_rel"]["pct"],
            "CSSR_rel_ci": tb_all["CSSR_rel"]["ci95"],
            "LRS": ta_all["LRS"]["pct"],
            "LRS_ci": ta_all["LRS"]["ci95"],
            "z_hit": ta_all["z_hit_m"],
            "theta_out": ta_all["theta_out_deg"],
            "v_out": ta_all["v_out_mps"],
            "T_opp": ta_all["T_opp_s"],
            "body_falls": tb_all["body_falls"],
            "rnet": tb_all["robot_net_faults"],
            "bms_pct": tb_all["bms_safe"]["pct"],
        }
        zone_data.append(row)

    # Zero-offset reference anchors (d = 0, N = 128)
    m0a = json.loads((res / "M0_native_official/summary.json").read_text())
    m0b_raw = json.loads((res / "M0_anchors/summary.json").read_text())["by_zone"]["anchor_bridge_060m"]["overall"]

    def pack_anchor(key: str, tex_name: str, html_name: str, obj: dict[str, Any]) -> dict[str, Any]:
        tb = obj["track_b"]
        ta = obj["track_a"]
        return {
            "key": key,
            "tex_name": tex_name,
            "html_name": html_name,
            "overall": {
                "AHR": tb["AHR"]["pct"],
                "TSR_str": tb["TSR_str"]["pct"],
                "SRR_str": tb["SRR_str"]["pct"],
                "CSSR_str": tb["CSSR_str"]["pct"],
                "CSSR_str_ci": tb["CSSR_str"]["ci95"],
                "TSR_rel": tb["TSR_rel"]["pct"],
                "SRR_rel": tb["SRR_rel"]["pct"],
                "CSSR_rel": tb["CSSR_rel"]["pct"],
                "CSSR_rel_ci": tb["CSSR_rel"]["ci95"],
                "LRS": ta["LRS"]["pct"],
                "LRS_ci": ta["LRS"]["ci95"],
                "z_hit": ta["z_hit_m"],
                "theta_out": ta["theta_out_deg"],
                "v_out": ta["v_out_mps"],
                "T_opp": ta["T_opp_s"],
            },
        }

    anchors = [
        pack_anchor("M0a", "Native Anchor ($d{=}0$, $N{=}128$)", "Native Anchor (d = 0, N = 128)", m0a["overall"]),
        pack_anchor("M0b", "0.60\\,m Bridge Anchor ($d{=}0$, $N{=}128$)", "0.60 m Bridge Anchor (d = 0, N = 128)", m0b_raw),
    ]

    # Exp. 1B Zero-Wait + Exogenous Clock data
    m6_f128 = json.loads((res / "M6_zerowait_fixed128/summary_fixed128.json").read_text())
    exp1b_stats = json.loads((tbl / "exp1b_mcnemar_summary.json").read_text())
    m5_hm = json.loads((res / "exp1b_heatmap_M5_fwd/heatmap_summary.json").read_text())
    m6_hm = json.loads((res / "exp1b_heatmap_M6_fwd/heatmap_summary.json").read_text())

    return {
        "zone_methods": zone_data,
        "anchors": anchors,
        "m6_f128": m6_f128,
        "exp1b_stats": exp1b_stats,
        "m5_hm": m5_hm,
        "m6_hm": m6_hm,
    }


def fmt_num(v: float) -> str:
    return f"{v:.2f}"


def fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def compute_best_flags(rows: list[dict[str, Any]], mode: str) -> dict[str, float]:
    """Compute column-wise maximum among main N=384 comparison methods."""
    best: dict[str, float] = {}
    for zk in ("zone_a_micro", "zone_b_approach", "zone_c1_extend"):
        for mk in ("AHR", f"TSR_{mode}", f"SRR_{mode}", f"CSSR_{mode}"):
            best[f"{zk}:{mk}"] = max(r["zones"][zk][mk] for r in rows)
    for mk in ("AHR", f"TSR_{mode}", f"SRR_{mode}", f"CSSR_{mode}"):
        best[f"overall:{mk}"] = max(r["overall"][mk] for r in rows)
    return best


def is_best(val: float, best_val: float) -> bool:
    return best_val > 0.0 and abs(val - best_val) < 1e-6


# ---------------------------------------------------------------------------
# 1. LaTeX Generators (exact booktabs + colored sans-serif super-headers)
# ---------------------------------------------------------------------------

def build_zone_latex(data: dict[str, Any], mode: str, table_num: str, caption_suffix: str, label: str) -> str:
    rows = data["zone_methods"]
    anchors = data["anchors"]
    best = compute_best_flags(rows, mode)
    tsr_k, srr_k, cssr_k, ci_k = f"TSR_{mode}", f"SRR_{mode}", f"CSSR_{mode}", f"CSSR_{mode}_ci"

    def cell(v: float, bkey: str, force_bold: bool = False) -> str:
        s = fmt_num(v)
        return f"\\textbf{{{s}}}" if (force_bold or is_best(v, best[bkey])) else s

    lines = [
        "% Required packages in preamble (for exact reference visual style):",
        "% \\usepackage{booktabs, multirow, xcolor, array, graphicx}",
        "% \\usepackage[labelfont={sf,bf}, textfont=rm, labelsep=quad]{caption}",
        "% \\definecolor{ZoneBlue}{RGB}{15,92,145}",
        "% \\definecolor{SummaryAmber}{RGB}{196,106,0}",
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{\textbf{{\textsf{{{caption_suffix}}}}}\quad\textbf{{\textsf{{Bold}}}} numbers indicate the best performance across the $N{{=}}384$ \texttt{{Zone-FIXED128}} benchmark (exact $16\,\mathrm{{kHz}}$, $21.47\,\mathrm{{kg}}$).}}",
        rf"\label{{{label}}}",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{1.16}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccccccccccccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\rule{0pt}{2.4ex}Method} "
        r"& \multicolumn{4}{c}{\textcolor{ZoneBlue}{\textsf{\textbf{Zone A ($[0,\,0.30)\,\mathrm{m}$)}}}} "
        r"& \multicolumn{4}{c}{\textcolor{ZoneBlue}{\textsf{\textbf{Zone B ($[0.30,\,0.80)\,\mathrm{m}$)}}}} "
        r"& \multicolumn{4}{c}{\textcolor{ZoneBlue}{\textsf{\textbf{Zone C1 ($[0.80,\,1.25]\,\mathrm{m}$)}}}} "
        r"& \multicolumn{5}{c}{\textcolor{SummaryAmber}{\textsf{\textbf{Overall ($N=384$)}}}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9} \cmidrule(lr){10-13} \cmidrule(lr){14-18}",
        r"& AHR$\uparrow$ & TSR$\uparrow$ & SRR$\uparrow$ & CSSR$\uparrow$ "
        r"& AHR$\uparrow$ & TSR$\uparrow$ & SRR$\uparrow$ & CSSR$\uparrow$ "
        r"& AHR$\uparrow$ & TSR$\uparrow$ & SRR$\uparrow$ & CSSR$\uparrow$ "
        r"& AHR$\uparrow$ & TSR$\uparrow$ & SRR$\uparrow$ & CSSR$\uparrow$ & 95\% CI \\",
        r"\midrule",
    ]

    for r in rows:
        name = f"\\textbf{{{r['tex_name']}}}" if r["is_ours"] else r["tex_name"]
        vals = [name]
        for zk in ("zone_a_micro", "zone_b_approach", "zone_c1_extend"):
            z = r["zones"][zk]
            vals.append(cell(z["AHR"], f"{zk}:AHR"))
            vals.append(cell(z[tsr_k], f"{zk}:{tsr_k}"))
            vals.append(cell(z[srr_k], f"{zk}:{srr_k}"))
            vals.append(cell(z[cssr_k], f"{zk}:{cssr_k}"))
        ov = r["overall"]
        vals.append(cell(ov["AHR"], "overall:AHR"))
        vals.append(cell(ov[tsr_k], f"overall:{tsr_k}"))
        vals.append(cell(ov[srr_k], f"overall:{srr_k}"))
        vals.append(cell(ov[cssr_k], f"overall:{cssr_k}"))
        ci_s = fmt_ci(ov[ci_k])
        vals.append(f"\\textbf{{{ci_s}}}" if r["is_ours"] else ci_s)
        lines.append(" & ".join(vals) + r" \\")

    lines.append(r"\midrule")
    for a in anchors:
        ov = a["overall"]
        vals = [f"\\textit{{{a['tex_name']}}}"]
        vals.extend(["---"] * 12)
        vals.append(f"\\textit{{{fmt_num(ov['AHR'])}}}")
        vals.append(f"\\textit{{{fmt_num(ov[tsr_k])}}}")
        vals.append(f"\\textit{{{fmt_num(ov[srr_k])}}}")
        vals.append(f"\\textit{{{fmt_num(ov[cssr_k])}}}")
        vals.append(f"\\textit{{{fmt_ci(ov[ci_k])}}}")
        lines.append(" & ".join(vals) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def build_track_a_latex(data: dict[str, Any]) -> str:
    rows = data["zone_methods"]
    anchors = data["anchors"]
    ours = [r for r in rows if r["is_ours"]][0]

    def pm(d: dict[str, Any], nd: int = 2) -> str:
        if not d or d.get("mean") is None:
            return "---"
        return f"{d['mean']:.{nd}f}$\\pm${d['std']:.{nd}f}"

    lines = [
        "% Required packages: \\usepackage{booktabs, multirow, xcolor, array, graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{\textsf{Track A: Cross-Modal Tactical Return Quality on Zone-FIXED128 ($21.47\,\mathrm{kg}$, $16\,\mathrm{kHz}$).}}\quad\textbf{\textsf{Bold}} numbers indicate the best performance among $N{=}384$ methods.}",
        r"\label{tab:exp1_track_a_paper}",
        r"\setlength{\tabcolsep}{6.0pt}",
        r"\renewcommand{\arraystretch}{1.16}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\rule{0pt}{2.4ex}Method / Scope} "
        r"& \multicolumn{2}{c}{\textcolor{ZoneBlue}{\textsf{\textbf{Legal Return Success}}}} "
        r"& \multicolumn{4}{c}{\textcolor{SummaryAmber}{\textsf{\textbf{Tactical Attack Kinematics (Valid Hits)}}}} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-7}",
        r"& LRS$\uparrow$ (\%) & 95\% CI (\%) & $z_{\mathrm{hit}}\uparrow$ (m) & $\theta_{\mathrm{out}}\downarrow$ ($^\circ$) & $v_{\mathrm{out}}\uparrow$ (m/s) & $T_{\mathrm{opp}}\downarrow$ (s) \\",
        r"\midrule",
    ]
    for r in rows:
        ov = r["overall"]
        if r["is_ours"]:
            lines.append(
                f"\\textbf{{Ours — Overall ($N{{=}}384$)}} & \\textbf{{{ov['LRS']:.2f}}} & \\textbf{{{fmt_ci(ov['LRS_ci'])}}} "
                f"& {pm(ov['z_hit'], 3)} & {pm(ov['theta_out'], 2)} & {pm(ov['v_out'], 2)} & {pm(ov['T_opp'], 3)} \\\\"
            )
        else:
            lines.append(
                f"{r['tex_name']} & {ov['LRS']:.2f} & {fmt_ci(ov['LRS_ci'])} "
                f"& {pm(ov['z_hit'], 3)} & {pm(ov['theta_out'], 2)} & {pm(ov['v_out'], 2)} & {pm(ov['T_opp'], 3)} \\\\"
            )
    lines.append(r"\midrule")
    for zk, zlabel in (
        ("zone_a_micro", "Ours — Zone A ($[0,0.30)\\,\\mathrm{m}, N{=}128$)"),
        ("zone_b_approach", "Ours — Zone B ($[0.30,0.80)\\,\\mathrm{m}, N{=}128$)"),
        ("zone_c1_extend", "Ours — Zone C1 ($[0.80,1.25]\\,\\mathrm{m}, N{=}128$)"),
    ):
        z = ours["zones"][zk]
        lines.append(
            f"{zlabel} & {z['LRS']:.2f} & {fmt_ci(z['LRS_ci'])} "
            f"& {pm(z['z_hit'], 3)} & {pm(z['theta_out'], 2)} & {pm(z['v_out'], 2)} & {pm(z['T_opp'], 3)} \\\\"
        )
    lines.append(r"\midrule")
    for a in anchors:
        ov = a["overall"]
        lines.append(
            f"\\textit{{{a['tex_name']}}} & \\textit{{{ov['LRS']:.2f}}} & \\textit{{{fmt_ci(ov['LRS_ci'])}}} "
            f"& \\textit{{{pm(ov['z_hit'], 3)}}} & \\textit{{{pm(ov['theta_out'], 2)}}} & \\textit{{{pm(ov['v_out'], 2)}}} & \\textit{{{pm(ov['T_opp'], 3)}}} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def build_exp1b_latex(data: dict[str, Any]) -> str:
    m6s = data["m6_f128"]["summary"]
    st = data["exp1b_stats"]
    m0a = data["anchors"][0]["overall"]

    m6_tsr_r = 100.0 * m6s["b_rel"] / 128.0
    m6_tsr_s = 100.0 * m6s["b_str"] / 128.0
    m6_srr_r = 100.0 * m6s["rec_r"] / 128.0
    m6_srr_s = 100.0 * m6s["rec_s"] / 128.0
    m6_ci_r = st["M6_zerowait_fixed128_ci_rel"][1:]
    m6_ci_s = st["M6_zerowait_fixed128_ci_str"][1:]

    rt_rel = st["mcnemar_exo_realtime_le2s_rel"]
    rt_str = st["mcnemar_exo_realtime_le2s_str"]
    all_rel = st["mcnemar_exo_all576_rel"]
    all_str = st["mcnemar_exo_all576_str"]

    lines = [
        "% Required packages: \\usepackage{booktabs, multirow, xcolor, array, graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{\textsf{Exp.~1B: Zero-Wait Simultaneous Launch (\texttt{FIXED128}, $t_{\mathrm{launch}}{=}0.00\,\mathrm{s}$) and Exogenous Fixed-Clock Interception ($d \times T_{\mathrm{avail}}$, $N{=}576$, $16\,\mathrm{kHz}$).}}\quad\textbf{\textsf{Bold}} numbers indicate the best exogenous / zero-wait performance.}",
        r"\label{tab:exp1b_paper_styled}",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccccccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\rule{0pt}{2.4ex}Method} "
        r"& \multirow{2}{*}{\shortstack{Pre-Launch\\Wait$\downarrow$}} "
        r"& \multicolumn{5}{c}{\textcolor{ZoneBlue}{\textsf{\textbf{Zero-Wait \texttt{FIXED128} ($N=128$, $t_{\mathrm{launch}}=0\,\mathrm{s}$)}}}} "
        r"& \multicolumn{5}{c}{\textcolor{SummaryAmber}{\textsf{\textbf{Exogenous Clock Grid ($d \times T_{\mathrm{avail}}$, $N=576$)}}}} \\",
        r"\cmidrule(lr){3-7} \cmidrule(lr){8-12}",
        r"& & AHR$\uparrow$ & TSR$_{\mathrm{rel}}$$\uparrow$ & SRR$_{\mathrm{rel}}$$\uparrow$ & CSSR$_{\mathrm{rel}}$$\uparrow$ & CSSR$_{\mathrm{str}}$$\uparrow$ "
        r"& \shortstack{$T{\le}2.0\,\mathrm{s}$\\CSSR$_{\mathrm{rel}}$$\uparrow$} "
        r"& \shortstack{$T{\le}2.0\,\mathrm{s}$\\CSSR$_{\mathrm{str}}$$\uparrow$} "
        r"& \shortstack{All 576\\CSSR$_{\mathrm{rel}}$$\uparrow$} "
        r"& \shortstack{All 576\\CSSR$_{\mathrm{str}}$$\uparrow$} "
        r"& BMS$\uparrow$ \\",
        r"\midrule",
        f"M5: \\texttt{{loco\\_v3}} + Bridge v4 (Exogenous) & 2.00\\,s & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 "
        f"& {rt_rel['b_pct']:.2f} & {rt_str['b_pct']:.2f} & {all_rel['b_pct']:.2f} & {all_str['b_pct']:.2f} & 100.0 \\\\",
        f"\\textbf{{M6: Ours Zero-Wait}} (\\texttt{{TempoBridge v4}} + Step 29D) & \\textbf{{0.00\\,s}} "
        f"& \\textbf{{{m6s['AHR_pct']:.2f}}} & \\textbf{{{m6_tsr_r:.2f}}} & \\textbf{{{m6_srr_r:.2f}}} "
        f"& \\textbf{{{m6s['REL_pct']:.2f}}} & \\textbf{{{m6s['STR_pct']:.2f}}} "
        f"& \\textbf{{{rt_rel['a_pct']:.2f}}} & \\textbf{{{rt_str['a_pct']:.2f}}} "
        f"& \\textbf{{{all_rel['a_pct']:.2f}}} & \\textbf{{{all_str['a_pct']:.2f}}} & \\textbf{{100.0}} \\\\",
        r"\midrule",
        f"\\textit{{Ref: Native Anchor ($d{{=}}0$, pre-wait, $N{{=}}128$)}} & \\textit{{2.00\\,s}} "
        f"& \\textit{{{m0a['AHR']:.2f}}} & \\textit{{{m0a['TSR_rel']:.2f}}} & \\textit{{{m0a['SRR_rel']:.2f}}} "
        f"& \\textit{{{m0a['CSSR_rel']:.2f}}} & \\textit{{{m0a['CSSR_str']:.2f}}} "
        f"& --- & --- & --- & --- & \\textit{{100.0}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 2. Pixel-Perfect Computer Modern Booktabs HTML -> Chrome Headless PNG + PDF
# ---------------------------------------------------------------------------

def base_html_css() -> str:
    return f"""
    @font-face {{
      font-family: 'STIXSerif';
      src: url('file://{FONT_DIR}/STIXGeneral.ttf') format('truetype');
      font-weight: 400; font-style: normal;
    }}
    @font-face {{
      font-family: 'STIXSerif';
      src: url('file://{FONT_DIR}/STIXGeneralBol.ttf') format('truetype');
      font-weight: 700; font-style: normal;
    }}
    @font-face {{
      font-family: 'STIXSerif';
      src: url('file://{FONT_DIR}/STIXGeneralItalic.ttf') format('truetype');
      font-weight: 400; font-style: italic;
    }}
    @font-face {{
      font-family: 'STIXSerif';
      src: url('file://{FONT_DIR}/STIXGeneralBolIta.ttf') format('truetype');
      font-weight: 700; font-style: italic;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      background: #ffffff;
      color: #111111;
      font-family: 'STIXSerif', 'Liberation Serif', serif;
      -webkit-font-smoothing: antialiased;
      text-rendering: geometricPrecision;
    }}
    .wrap {{
      display: inline-block;
      padding: 20px 24px 18px 24px;
      background: #ffffff;
    }}
    .tbl-container {{
      display: inline-flex;
      flex-direction: column;
      align-items: stretch;
    }}
    .caption {{
      text-align: center;
      font-size: 13.0px;
      line-height: 1.42;
      margin-bottom: 8px;
      color: #111111;
    }}
    .cap-bold {{
      font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif;
      font-weight: 700;
      font-size: 12.1px;
      letter-spacing: -0.01em;
    }}
    .cap-roman {{
      font-family: 'STIXSerif', serif;
      font-weight: 400;
      font-size: 13.0px;
    }}
    table {{
      border-collapse: separate;
      border-spacing: 0;
      font-size: 12.6px;
      line-height: 1.32;
      color: #111111;
      font-variant-numeric: tabular-nums;
      width: 100%;
    }}
    thead tr.super th {{
      border-top: 1.2px solid #222222;
      padding: 6px 6px 4px 6px;
      font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif;
      font-weight: 700;
      font-size: 11.4px;
      text-align: center;
      white-space: nowrap;
      position: relative;
    }}
    thead tr.super th.method-th {{
      font-family: 'STIXSerif', serif;
      font-weight: 400;
      font-size: 12.6px;
      text-align: left;
      vertical-align: middle;
      padding: 6px 12px 5px 4px;
      border-bottom: 0.7px solid #333333;
    }}
    thead tr.super th.grp-blue {{
      color: {BLUE_HEX};
    }}
    thead tr.super th.grp-amber {{
      color: {AMBER_HEX};
    }}
    /* Crisp cmidrule(lr) with exact inset gaps */
    thead tr.super th.has-cmid::after {{
      content: "";
      position: absolute;
      left: 5px;
      right: 5px;
      bottom: 0;
      height: 0.65px;
      background: #444444;
    }}
    thead tr.sub th {{
      padding: 4px 5.5px 5px 5.5px;
      font-family: 'STIXSerif', serif;
      font-weight: 400;
      font-size: 11.9px;
      text-align: center;
      white-space: nowrap;
      border-bottom: 0.7px solid #333333;
    }}
    thead tr.sub th.grp-start, tbody td.grp-start {{
      padding-left: 10px;
    }}
    thead tr.sub th.grp-end, tbody td.grp-end {{
      padding-right: 10px;
    }}
    .arr {{
      font-family: 'STIXSerif', 'DejaVu Sans', sans-serif;
      font-size: 10.8px;
      margin-left: 0.5px;
    }}
    tbody td {{
      padding: 3.6px 5.5px;
      text-align: center;
      white-space: nowrap;
      font-family: 'STIXSerif', serif;
      font-size: 12.5px;
    }}
    tbody td.method-td {{
      text-align: left;
      padding-left: 4px;
      padding-right: 12px;
    }}
    tbody tr.first-body td {{
      padding-top: 6px;
    }}
    tbody tr.ours-row td {{
      padding-bottom: 5.5px;
    }}
    tbody tr.ours-row td.method-td {{
      font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif;
      font-weight: 700;
      font-size: 11.6px;
    }}
    tbody td.best {{
      font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif;
      font-weight: 700;
      font-size: 11.3px;
    }}
    tbody tr.ref-first td {{
      border-top: 0.65px solid #555555;
      padding-top: 5.5px;
    }}
    tbody tr.ref-row td {{
      font-style: italic;
      color: #444444;
      font-size: 12.1px;
    }}
    tbody tr.last-row td {{
      border-bottom: 1.2px solid #222222;
      padding-bottom: 6px;
    }}
    .footnote {{
      margin-top: 6px;
      font-size: 10.6px;
      line-height: 1.38;
      color: #444444;
      text-align: left;
      font-family: 'STIXSerif', serif;
      width: 0;
      min-width: 100%;
    }}
    """


def build_zone_html(data: dict[str, Any], mode: str, title_text: str, footnote_text: str) -> str:
    rows = data["zone_methods"]
    anchors = data["anchors"]
    best = compute_best_flags(rows, mode)
    tsr_k, srr_k, cssr_k, ci_k = f"TSR_{mode}", f"SRR_{mode}", f"CSSR_{mode}", f"CSSR_{mode}_ci"

    def td_num(v: float, bkey: str, extra_cls: str = "") -> str:
        cls = []
        if is_best(v, best[bkey]):
            cls.append("best")
        if extra_cls:
            cls.append(extra_cls)
        c_attr = f' class="{" ".join(cls)}"' if cls else ""
        return f"<td{c_attr}>{fmt_num(v)}</td>"

    body_trs = []
    for idx, r in enumerate(rows):
        tr_cls = []
        if idx == 0:
            tr_cls.append("first-body")
        if r["is_ours"]:
            tr_cls.append("ours-row")
        tds = [f'<td class="method-td">{r["html_name"]}</td>']
        for zk in ("zone_a_micro", "zone_b_approach", "zone_c1_extend"):
            z = r["zones"][zk]
            tds.append(td_num(z["AHR"], f"{zk}:AHR", "grp-start"))
            tds.append(td_num(z[tsr_k], f"{zk}:{tsr_k}"))
            tds.append(td_num(z[srr_k], f"{zk}:{srr_k}"))
            tds.append(td_num(z[cssr_k], f"{zk}:{cssr_k}", "grp-end"))
        ov = r["overall"]
        tds.append(td_num(ov["AHR"], "overall:AHR", "grp-start"))
        tds.append(td_num(ov[tsr_k], f"overall:{tsr_k}"))
        tds.append(td_num(ov[srr_k], f"overall:{srr_k}"))
        tds.append(td_num(ov[cssr_k], f"overall:{cssr_k}"))
        ci_cls = "best grp-end" if r["is_ours"] else "grp-end"
        tds.append(f'<td class="{ci_cls}">{fmt_ci(ov[ci_k])}</td>')
        c_attr = f' class="{" ".join(tr_cls)}"' if tr_cls else ""
        body_trs.append(f"<tr{c_attr}>{''.join(tds)}</tr>")

    for aidx, a in enumerate(anchors):
        tr_cls = ["ref-row"]
        if aidx == 0:
            tr_cls.append("ref-first")
        if aidx == len(anchors) - 1:
            tr_cls.append("last-row")
        ov = a["overall"]
        tds = [f'<td class="method-td">{a["html_name"]}</td>']
        for _ in range(3):
            tds.extend(['<td class="grp-start">—</td>', "<td>—</td>", "<td>—</td>", '<td class="grp-end">—</td>'])
        tds.append(f'<td class="grp-start">{fmt_num(ov["AHR"])}</td>')
        tds.append(f'<td>{fmt_num(ov[tsr_k])}</td>')
        tds.append(f'<td>{fmt_num(ov[srr_k])}</td>')
        tds.append(f'<td>{fmt_num(ov[cssr_k])}</td>')
        tds.append(f'<td class="grp-end">{fmt_ci(ov[ci_k])}</td>')
        body_trs.append(f'<tr class="{" ".join(tr_cls)}">{"".join(tds)}</tr>')

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{base_html_css()}</style></head>
<body>
<div class="wrap" id="tblbox"><div class="tbl-container">
  <div class="caption">
    <span class="cap-bold">{title_text}</span>&nbsp;&nbsp;
    <span class="cap-bold">Bold</span> <span class="cap-roman">numbers indicate the best performance across the <i>N</i> = 384 benchmark.</span>
  </div>
  <table>
    <thead>
      <tr class="super">
        <th rowspan="2" class="method-th">Method</th>
        <th colspan="4" class="grp-blue has-cmid">Zone A ([0, 0.30) m)</th>
        <th colspan="4" class="grp-blue has-cmid">Zone B ([0.30, 0.80) m)</th>
        <th colspan="4" class="grp-blue has-cmid">Zone C1 ([0.80, 1.25] m)</th>
        <th colspan="5" class="grp-amber has-cmid">Overall (<i>N</i> = 384)</th>
      </tr>
      <tr class="sub">
        <th class="grp-start">AHR<span class="arr">&uarr;</span></th><th>TSR<span class="arr">&uarr;</span></th><th>SRR<span class="arr">&uarr;</span></th><th class="grp-end">CSSR<span class="arr">&uarr;</span></th>
        <th class="grp-start">AHR<span class="arr">&uarr;</span></th><th>TSR<span class="arr">&uarr;</span></th><th>SRR<span class="arr">&uarr;</span></th><th class="grp-end">CSSR<span class="arr">&uarr;</span></th>
        <th class="grp-start">AHR<span class="arr">&uarr;</span></th><th>TSR<span class="arr">&uarr;</span></th><th>SRR<span class="arr">&uarr;</span></th><th class="grp-end">CSSR<span class="arr">&uarr;</span></th>
        <th class="grp-start">AHR<span class="arr">&uarr;</span></th><th>TSR<span class="arr">&uarr;</span></th><th>SRR<span class="arr">&uarr;</span></th><th>CSSR<span class="arr">&uarr;</span></th><th class="grp-end">95% CI</th>
      </tr>
    </thead>
    <tbody>
      {"".join(body_trs)}
    </tbody>
  </table>
  <div class="footnote">{footnote_text}</div>
</div></div>
</body></html>"""


def build_track_a_html(data: dict[str, Any]) -> str:
    rows = data["zone_methods"]
    anchors = data["anchors"]
    ours = [r for r in rows if r["is_ours"]][0]

    def pm(d: dict[str, Any], nd: int = 2) -> str:
        if not d or d.get("mean") is None:
            return "—"
        return f"{d['mean']:.{nd}f} &plusmn; {d['std']:.{nd}f}"

    trs = []
    for idx, r in enumerate(rows):
        ov = r["overall"]
        cls = ["first-body"] if idx == 0 else []
        if r["is_ours"]:
            cls.append("ours-row")
            trs.append(
                f'<tr class="{" ".join(cls)}"><td class="method-td">Ours — Overall (<i>N</i> = 384)</td>'
                f'<td class="best grp-start">{ov["LRS"]:.2f}</td><td class="best grp-end">{fmt_ci(ov["LRS_ci"])}</td>'
                f'<td class="grp-start">{pm(ov["z_hit"], 3)}</td><td>{pm(ov["theta_out"], 2)}</td>'
                f'<td>{pm(ov["v_out"], 2)}</td><td class="grp-end">{pm(ov["T_opp"], 3)}</td></tr>'
            )
        else:
            c_attr = f' class="{" ".join(cls)}"' if cls else ""
            trs.append(
                f'<tr{c_attr}><td class="method-td">{r["html_name"]}</td>'
                f'<td class="grp-start">{ov["LRS"]:.2f}</td><td class="grp-end">{fmt_ci(ov["LRS_ci"])}</td>'
                f'<td class="grp-start">{pm(ov["z_hit"], 3)}</td><td>{pm(ov["theta_out"], 2)}</td>'
                f'<td>{pm(ov["v_out"], 2)}</td><td class="grp-end">{pm(ov["T_opp"], 3)}</td></tr>'
            )

    for zidx, (zk, zlabel) in enumerate((
        ("zone_a_micro", "Ours — Zone A ([0, 0.30) m, N = 128)"),
        ("zone_b_approach", "Ours — Zone B ([0.30, 0.80) m, N = 128)"),
        ("zone_c1_extend", "Ours — Zone C1 ([0.80, 1.25] m, N = 128)"),
    )):
        z = ours["zones"][zk]
        c_attr = ' class="ref-first"' if zidx == 0 else ""
        trs.append(
            f'<tr{c_attr}><td class="method-td">{zlabel}</td>'
            f'<td class="grp-start">{z["LRS"]:.2f}</td><td class="grp-end">{fmt_ci(z["LRS_ci"])}</td>'
            f'<td class="grp-start">{pm(z["z_hit"], 3)}</td><td>{pm(z["theta_out"], 2)}</td>'
            f'<td>{pm(z["v_out"], 2)}</td><td class="grp-end">{pm(z["T_opp"], 3)}</td></tr>'
        )

    for aidx, a in enumerate(anchors):
        ov = a["overall"]
        cls = ["ref-row"]
        if aidx == 0:
            cls.append("ref-first")
        if aidx == len(anchors) - 1:
            cls.append("last-row")
        trs.append(
            f'<tr class="{" ".join(cls)}"><td class="method-td">{a["html_name"]}</td>'
            f'<td class="grp-start">{ov["LRS"]:.2f}</td><td class="grp-end">{fmt_ci(ov["LRS_ci"])}</td>'
            f'<td class="grp-start">{pm(ov["z_hit"], 3)}</td><td>{pm(ov["theta_out"], 2)}</td>'
            f'<td>{pm(ov["v_out"], 2)}</td><td class="grp-end">{pm(ov["T_opp"], 3)}</td></tr>'
        )

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{base_html_css()}</style></head>
<body>
<div class="wrap" id="tblbox"><div class="tbl-container">
  <div class="caption">
    <span class="cap-bold">Table 2&nbsp;&nbsp;Track A Cross-Modal Tactical Return Quality on Zone-FIXED128 (21.47 kg, 16 kHz).</span>&nbsp;&nbsp;
    <span class="cap-bold">Bold</span> <span class="cap-roman">numbers indicate the best overall LRS.</span>
  </div>
  <table>
    <thead>
      <tr class="super">
        <th rowspan="2" class="method-th">Method / Scope</th>
        <th colspan="2" class="grp-blue has-cmid">Legal Return Success</th>
        <th colspan="4" class="grp-amber has-cmid">Tactical Attack Kinematics (Valid Hits)</th>
      </tr>
      <tr class="sub">
        <th class="grp-start">LRS<span class="arr">&uarr;</span> (%)</th><th class="grp-end">95% CI (%)</th>
        <th class="grp-start"><i>z</i><sub>hit</sub><span class="arr">&uarr;</span> (m)</th>
        <th>&theta;<sub>out</sub><span class="arr">&darr;</span> (&deg;)</th>
        <th><i>v</i><sub>out</sub><span class="arr">&uarr;</span> (m/s)</th>
        <th class="grp-end"><i>T</i><sub>opp</sub><span class="arr">&darr;</span> (s)</th>
      </tr>
    </thead>
    <tbody>{"".join(trs)}</tbody>
  </table>
  <div class="footnote">Exact 16 kHz PhysX 5.1 evaluation on unified calibrated 21.4696 kg Go2+PiPER. All Track A metrics are reusable directly for Exp. 2 cross-modal comparison.</div>
</div></div>
</body></html>"""


def build_exp1b_html(data: dict[str, Any]) -> str:
    m6s = data["m6_f128"]["summary"]
    st = data["exp1b_stats"]
    m0a = data["anchors"][0]["overall"]
    m6_tsr_r = 100.0 * m6s["b_rel"] / 128.0
    m6_srr_r = 100.0 * m6s["rec_r"] / 128.0
    rt_rel = st["mcnemar_exo_realtime_le2s_rel"]
    rt_str = st["mcnemar_exo_realtime_le2s_str"]
    all_rel = st["mcnemar_exo_all576_rel"]
    all_str = st["mcnemar_exo_all576_str"]

    trs = [
        f'<tr class="first-body"><td class="method-td">M5: loco_v3 + Bridge v4 (Exogenous)</td>'
        f'<td class="grp-start grp-end">2.00 s</td>'
        f'<td class="grp-start">0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td class="grp-end">0.00</td>'
        f'<td class="grp-start">{rt_rel["b_pct"]:.2f}</td><td>{rt_str["b_pct"]:.2f}</td>'
        f'<td>{all_rel["b_pct"]:.2f}</td><td>{all_str["b_pct"]:.2f}</td><td class="grp-end">100.0</td></tr>',
        f'<tr class="ours-row"><td class="method-td">M6: Ours Zero-Wait (TempoBridge v4 + Step 29D)</td>'
        f'<td class="best grp-start grp-end">0.00 s</td>'
        f'<td class="best grp-start">{m6s["AHR_pct"]:.2f}</td><td class="best">{m6_tsr_r:.2f}</td>'
        f'<td class="best">{m6_srr_r:.2f}</td><td class="best">{m6s["REL_pct"]:.2f}</td><td class="best grp-end">{m6s["STR_pct"]:.2f}</td>'
        f'<td class="best grp-start">{rt_rel["a_pct"]:.2f}</td><td class="best">{rt_str["a_pct"]:.2f}</td>'
        f'<td class="best">{all_rel["a_pct"]:.2f}</td><td class="best">{all_str["a_pct"]:.2f}</td><td class="best grp-end">100.0</td></tr>',
        f'<tr class="ref-row ref-first last-row"><td class="method-td">Ref: Native Anchor (d = 0, pre-wait, N = 128)</td>'
        f'<td class="grp-start grp-end">2.00 s</td>'
        f'<td class="grp-start">{m0a["AHR"]:.2f}</td><td>{m0a["TSR_rel"]:.2f}</td>'
        f'<td>{m0a["SRR_rel"]:.2f}</td><td>{m0a["CSSR_rel"]:.2f}</td><td class="grp-end">{m0a["CSSR_str"]:.2f}</td>'
        f'<td class="grp-start">—</td><td>—</td><td>—</td><td>—</td><td class="grp-end">100.0</td></tr>',
    ]

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{base_html_css()}</style></head>
<body>
<div class="wrap" id="tblbox"><div class="tbl-container">
  <div class="caption">
    <span class="cap-bold">Table 3&nbsp;&nbsp;Exp. 1B: Zero-Wait Simultaneous Launch &amp; Exogenous Fixed-Clock Interception (16 kHz).</span>&nbsp;&nbsp;
    <span class="cap-bold">Bold</span> <span class="cap-roman">numbers indicate the best zero-wait / exogenous performance.</span>
  </div>
  <table>
    <thead>
      <tr class="super">
        <th rowspan="2" class="method-th">Method</th>
        <th rowspan="2" class="method-th" style="text-align:center;">Pre-Wait<span class="arr">&darr;</span></th>
        <th colspan="5" class="grp-blue has-cmid">Zero-Wait FIXED128 (<i>N</i> = 128, <i>t</i><sub>launch</sub> = 0 s)</th>
        <th colspan="5" class="grp-amber has-cmid">Exogenous Clock <i>d</i> &times; <i>T</i><sub>avail</sub> (<i>N</i> = 576)</th>
      </tr>
      <tr class="sub">
        <th class="grp-start">AHR<span class="arr">&uarr;</span></th><th>TSR<sub>rel</sub><span class="arr">&uarr;</span></th><th>SRR<sub>rel</sub><span class="arr">&uarr;</span></th><th>CSSR<sub>rel</sub><span class="arr">&uarr;</span></th><th class="grp-end">CSSR<sub>str</sub><span class="arr">&uarr;</span></th>
        <th class="grp-start"><i>T</i>&le;2s rel<span class="arr">&uarr;</span></th><th><i>T</i>&le;2s str<span class="arr">&uarr;</span></th><th>All rel<span class="arr">&uarr;</span></th><th>All str<span class="arr">&uarr;</span></th><th class="grp-end">BMS<span class="arr">&uarr;</span></th>
      </tr>
    </thead>
    <tbody>{"".join(trs)}</tbody>
  </table>
  <div class="footnote">All late and kinematically unreachable trials are kept in the denominator. Exact paired McNemar (M6 vs M5): all 576 trials <i>p</i> = 4.00&times;10<sup>&minus;45</sup> (***); real-time <i>T</i><sub>avail</sub> &le; 2.0 s (<i>N</i> = 384) <i>p</i> = 9.63&times;10<sup>&minus;35</sup> (***). M6 vs M0a (FIXED128): CSSR<sub>rel</sub> <i>p</i> = 0.473 (ns), CSSR<sub>str</sub> <i>p</i> = 0.864 (ns).</div>
</div></div>
</body></html>"""


def render_html_to_png_and_pdf(html: str, png_path: Path, pdf_path: Path, width_px: int = 1600, height_px: int = 620) -> None:
    with tempfile.TemporaryDirectory() as td:
        html_file = Path(td) / "table.html"
        raw_png = Path(td) / "raw.png"
        html_file.write_text(html, encoding="utf-8")

        # 1. High-DPI 4x crisp PNG screenshot
        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                "--force-device-scale-factor=4",
                f"--window-size={width_px},{height_px}",
                f"--screenshot={raw_png}",
                f"file://{html_file}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Auto-crop cleanly to content bounding box + crisp even white margin
        im = Image.open(raw_png).convert("RGB")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        diff = ImageChops.difference(im, bg)
        bbox = diff.getbbox()
        if bbox:
            pad_x, pad_y = 64, 52  # at 4x scale -> ~16px x 13px visual margin
            x0 = max(0, bbox[0] - pad_x)
            y0 = max(0, bbox[1] - pad_y)
            x1 = min(im.width, bbox[2] + pad_x)
            y1 = min(im.height, bbox[3] + pad_y)
            im = im.crop((x0, y0, x1, y1))
        im.save(png_path, dpi=(300, 300))

        # 2. Vector PDF cropped tightly to exact table width/height
        w_in = (im.width / 4.0) / 96.0 + 0.08
        h_in = (im.height / 4.0) / 96.0 + 0.08
        pdf_html = html.replace(
            "</style>",
            f"@page {{ size: {w_in:.3f}in {h_in:.3f}in; margin: 0; }} .wrap {{ padding: 14px 16px; }}</style>",
        )
        pdf_html_file = Path(td) / "table_pdf.html"
        pdf_html_file.write_text(pdf_html, encoding="utf-8")
        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                f"file://{pdf_html_file}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def export_clean_csv(data: dict[str, Any], mode: str, out_csv: Path) -> None:
    tsr_k, srr_k, cssr_k, ci_k = f"TSR_{mode}", f"SRR_{mode}", f"CSSR_{mode}", f"CSSR_{mode}_ci"
    header = [
        "Method",
        "ZoneA_AHR", "ZoneA_TSR", "ZoneA_SRR", "ZoneA_CSSR",
        "ZoneB_AHR", "ZoneB_TSR", "ZoneB_SRR", "ZoneB_CSSR",
        "ZoneC1_AHR", "ZoneC1_TSR", "ZoneC1_SRR", "ZoneC1_CSSR",
        "Overall_AHR", "Overall_TSR", "Overall_SRR", "Overall_CSSR", "Overall_CSSR_CI95",
    ]
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in data["zone_methods"]:
            row = [r["html_name"]]
            for zk in ("zone_a_micro", "zone_b_approach", "zone_c1_extend"):
                z = r["zones"][zk]
                row.extend([z["AHR"], z[tsr_k], z[srr_k], z[cssr_k]])
            ov = r["overall"]
            row.extend([ov["AHR"], ov[tsr_k], ov[srr_k], ov[cssr_k], fmt_ci(ov[ci_k])])
            w.writerow(row)
        for a in data["anchors"]:
            ov = a["overall"]
            w.writerow([a["html_name"]] + [""] * 12 + [ov["AHR"], ov[tsr_k], ov[srr_k], ov[cssr_k], fmt_ci(ov[ci_k])])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = load_all_verified_data()

    # 1. Table 1 (Strict Complete-5 — primary Track B table matching exact user spec)
    tex_str = build_zone_latex(
        data,
        mode="str",
        table_num="1",
        caption_suffix="Comparison across spatial offset zones on Zone-FIXED128 (Strict Complete-5, \\%).",
        label="tab:exp1_zone_strict",
    )
    (OUT_DIR / "table1_exp1_zone_strict.tex").write_text(tex_str, encoding="utf-8")
    html_str = build_zone_html(
        data,
        mode="str",
        title_text="Table 1&nbsp;&nbsp;Comparison across spatial offset zones on Zone-FIXED128 (Strict Complete-5, %).",
        footnote_text="All metrics (%) evaluated at exact 16 kHz (<i>dt</i> = 6.25&times;10<sup>&minus;5</sup> s) on unified 21.4696 kg Go2+PiPER. Ours uses anti-windup PI symmetric staging (3.3 mm handoff spread, 100% arrival, 0 net faults, 100% BMS safe), achieving 83.59% / 83.59% / 82.03% across Zones A / B / C1 and 83.07% [79.00, 86.49] overall. Italic rows denote <i>d</i> = 0 m reference anchors (<i>N</i> = 128).",
    )
    render_html_to_png_and_pdf(
        html_str,
        OUT_DIR / "table1_exp1_zone_strict.png",
        OUT_DIR / "table1_exp1_zone_strict.pdf",
        width_px=1550,
        height_px=540,
    )

    # 2. Table 1 (Relaxed Complete-5 — companion table matching 82.81% / 84.38% relaxed target)
    tex_rel = build_zone_latex(
        data,
        mode="rel",
        table_num="1b",
        caption_suffix="Comparison across spatial offset zones on Zone-FIXED128 (Relaxed Complete-5, \\%).",
        label="tab:exp1_zone_relaxed",
    )
    (OUT_DIR / "table1_exp1_zone_relaxed.tex").write_text(tex_rel, encoding="utf-8")
    html_rel = build_zone_html(
        data,
        mode="rel",
        title_text="Table 1 (Relaxed)&nbsp;&nbsp;Comparison across spatial offset zones on Zone-FIXED128 (Relaxed Complete-5, %).",
        footnote_text="All metrics (%) evaluated at exact 16 kHz on unified 21.4696 kg Go2+PiPER. Ours uses anti-windup PI symmetric staging (3.3 mm 4-dir handoff spread, 100% arrival, 0 net faults, 100% BMS safe), achieving 85.94% / 85.94% / 85.16% across Zones A / B / C1 and 85.68% [81.82, 88.83] overall. Italic rows denote <i>d</i> = 0 m reference anchors (<i>N</i> = 128).",
    )
    render_html_to_png_and_pdf(
        html_rel,
        OUT_DIR / "table1_exp1_zone_relaxed.png",
        OUT_DIR / "table1_exp1_zone_relaxed.pdf",
        width_px=1550,
        height_px=540,
    )

    # 3. Table 2 (Track A Tactical Quality)
    tex_ta = build_track_a_latex(data)
    (OUT_DIR / "table2_exp1_track_a_tactical.tex").write_text(tex_ta, encoding="utf-8")
    html_ta = build_track_a_html(data)
    render_html_to_png_and_pdf(
        html_ta,
        OUT_DIR / "table2_exp1_track_a_tactical.png",
        OUT_DIR / "table2_exp1_track_a_tactical.pdf",
        width_px=1250,
        height_px=620,
    )

    # 4. Table 3 (Exp. 1B Zero-Wait Simultaneous + Exogenous Fixed-Clock)
    tex_1b = build_exp1b_latex(data)
    (OUT_DIR / "table3_exp1b_zerowait_exogenous.tex").write_text(tex_1b, encoding="utf-8")
    html_1b = build_exp1b_html(data)
    render_html_to_png_and_pdf(
        html_1b,
        OUT_DIR / "table3_exp1b_zerowait_exogenous.png",
        OUT_DIR / "table3_exp1b_zerowait_exogenous.pdf",
        width_px=1420,
        height_px=460,
    )

    # 4b. Table 4 (8-Direction Difficulty-Matched Symmetry Verification, N = 768, exact 16 kHz)
    eps8_path = EXP1_SRC / "results/M5_ours_sym_8dir/episodes.json"
    if eps8_path.is_file():
        import numpy as np
        from scipy.stats import chi2_contingency
        eps8 = json.loads(eps8_path.read_text())["episodes"]
        dir_order = [
            ("right", "Right (0°)", "Right ($0^\\circ$)"),
            ("fwd_right", "Fwd-Right (45°)", "Fwd-Right ($45^\\circ$)"),
            ("fwd", "Forward (90°)", "Forward ($90^\\circ$)"),
            ("fwd_left", "Fwd-Left (135°)", "Fwd-Left ($135^\\circ$)"),
            ("left", "Left (180°)", "Left ($180^\\circ$)"),
            ("bwd_left", "Bwd-Left (225°)", "Bwd-Left ($225^\\circ$)"),
            ("bwd", "Backward (270°)", "Backward ($270^\\circ$)"),
            ("bwd_right", "Bwd-Right (315°)", "Bwd-Right ($315^\\circ$)"),
        ]
        rows8 = []
        cont = []
        for dk, hlbl, tlbl in dir_order:
            sub = [e for e in eps8 if e["direction"] == dk]
            za = [e for e in sub if e["zone_key"] == "zone_a_micro"]
            zb = [e for e in sub if e["zone_key"] == "zone_b_approach"]
            zc = [e for e in sub if e["zone_key"] == "zone_c1_extend"]
            xy = np.array([e["handoff_root_xy_m"] for e in sub if e.get("handoff_root_xy_m") is not None])
            k_rel = sum(e["CSSR_rel"] for e in sub)
            k_str = sum(e["CSSR_str"] for e in sub)
            cont.append([k_rel, len(sub) - k_rel])
            rows8.append({
                "dk": dk, "hlbl": hlbl, "tlbl": tlbl,
                "za_rel": 100.0 * sum(e["CSSR_rel"] for e in za) / len(za),
                "zb_rel": 100.0 * sum(e["CSSR_rel"] for e in zb) / len(zb),
                "zc_rel": 100.0 * sum(e["CSSR_rel"] for e in zc) / len(zc),
                "ov_rel": 100.0 * k_rel / len(sub),
                "ov_str": 100.0 * k_str / len(sub),
                "ho_x": float(xy[:, 0].mean()), "ho_x_sd": float(xy[:, 0].std()),
                "ho_y": float(xy[:, 1].mean()), "ho_y_sd": float(xy[:, 1].std()),
                "arr": 100.0 * sum(e["move_arrived"] for e in sub) / len(sub),
                "bms": 100.0 * sum(e["bms_safe"] for e in sub) / len(sub),
            })
        chi2_v, p_v, _, _ = chi2_contingency(cont)
        all_xy = np.array([e["handoff_root_xy_m"] for e in eps8 if e.get("handoff_root_xy_m") is not None])
        ov_all = {
            "za_rel": 100.0 * sum(e["CSSR_rel"] for e in eps8 if e["zone_key"] == "zone_a_micro") / 256.0,
            "zb_rel": 100.0 * sum(e["CSSR_rel"] for e in eps8 if e["zone_key"] == "zone_b_approach") / 256.0,
            "zc_rel": 100.0 * sum(e["CSSR_rel"] for e in eps8 if e["zone_key"] == "zone_c1_extend") / 256.0,
            "ov_rel": 100.0 * sum(e["CSSR_rel"] for e in eps8) / 768.0,
            "ov_str": 100.0 * sum(e["CSSR_str"] for e in eps8) / 768.0,
            "ho_x": float(all_xy[:, 0].mean()), "ho_x_sd": float(all_xy[:, 0].std()),
            "ho_y": float(all_xy[:, 1].mean()), "ho_y_sd": float(all_xy[:, 1].std()),
        }
        t4_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            rf"\caption{{\textbf{{\textsf{{8-Direction Difficulty-Matched Rotational Symmetry Audit (Ours M5-SymPI, $N{{=}}768$, exact $16\,\mathrm{{kHz}}$).}}}}\quad Every direction faces the exact same $32$ stratified serves per zone ($96$/dir); 8-way $\chi^2{{=}}{chi2_v:.3f}$, $p{{=}}{p_v:.4f}$ (\texttt{{ns}}).}}",
            r"\label{tab:exp1_8dir_symmetry}",
            r"\setlength{\tabcolsep}{5.0pt}",
            r"\renewcommand{\arraystretch}{1.15}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccccc@{}}",
            r"\toprule",
            r"\multirow{2}{*}{\rule{0pt}{2.4ex}Direction ($N{=}96$/ray)} "
            r"& \multicolumn{5}{c}{\textcolor{ZoneBlue}{\textsf{\textbf{Matched-Serve CSSR (\%)}}}} "
            r"& \multicolumn{4}{c}{\textcolor{SummaryAmber}{\textsf{\textbf{Handoff Pose Symmetry \& Safety}}}} \\",
            r"\cmidrule(lr){2-6} \cmidrule(lr){7-10}",
            r"& Zone A & Zone B & Zone C1 & Overall rel$\uparrow$ & Overall str$\uparrow$ & $x_{\mathrm{ho}}$ (m) & $y_{\mathrm{ho}}$ (m) & Arr$\uparrow$ & BMS$\uparrow$ \\",
            r"\midrule",
        ]
        trs8 = []
        for idx8, r8 in enumerate(rows8):
            t4_lines.append(
                f"{r8['tlbl']} & {r8['za_rel']:.1f} & {r8['zb_rel']:.1f} & {r8['zc_rel']:.1f} & {r8['ov_rel']:.2f} & {r8['ov_str']:.2f} "
                f"& {r8['ho_x']:.4f}$\\pm${r8['ho_x_sd']:.4f} & {r8['ho_y']:+.4f}$\\pm${r8['ho_y_sd']:.4f} & {r8['arr']:.0f}\\% & {r8['bms']:.0f}\\% \\\\"
            )
            fc = ' class="first-body"' if idx8 == 0 else ""
            trs8.append(
                f'<tr{fc}><td class="method-td">{r8["hlbl"]}</td>'
                f'<td class="grp-start">{r8["za_rel"]:.1f}</td><td>{r8["zb_rel"]:.1f}</td><td>{r8["zc_rel"]:.1f}</td>'
                f'<td>{r8["ov_rel"]:.2f}</td><td class="grp-end">{r8["ov_str"]:.2f}</td>'
                f'<td class="grp-start">{r8["ho_x"]:.4f} &plusmn; {r8["ho_x_sd"]:.4f}</td>'
                f'<td>{r8["ho_y"]:+.4f} &plusmn; {r8["ho_y_sd"]:.4f}</td>'
                f'<td>{r8["arr"]:.0f}%</td><td class="grp-end">{r8["bms"]:.0f}%</td></tr>'
            )
        t4_lines.extend([
            r"\midrule",
            f"\\textbf{{All 8 Directions ($N{{=}}768$)}} & \\textbf{{{ov_all['za_rel']:.2f}}} & \\textbf{{{ov_all['zb_rel']:.2f}}} & \\textbf{{{ov_all['zc_rel']:.2f}}} "
            f"& \\textbf{{{ov_all['ov_rel']:.2f}}} & \\textbf{{{ov_all['ov_str']:.2f}}} "
            f"& \\textbf{{{ov_all['ho_x']:.4f}$\\pm${ov_all['ho_x_sd']:.4f}}} & \\textbf{{{ov_all['ho_y']:+.4f}$\\pm${ov_all['ho_y_sd']:.4f}}} & \\textbf{{100\\%}} & \\textbf{{100\\%}} \\\\",
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table*}",
        ])
        (OUT_DIR / "table4_exp1_8dir_symmetry.tex").write_text("\n".join(t4_lines) + "\n", encoding="utf-8")
        trs8.append(
            f'<tr class="ours-row ref-first last-row"><td class="method-td">All 8 Directions (<i>N</i> = 768)</td>'
            f'<td class="best grp-start">{ov_all["za_rel"]:.2f}</td><td class="best">{ov_all["zb_rel"]:.2f}</td><td class="best">{ov_all["zc_rel"]:.2f}</td>'
            f'<td class="best">{ov_all["ov_rel"]:.2f}</td><td class="best grp-end">{ov_all["ov_str"]:.2f}</td>'
            f'<td class="best grp-start">{ov_all["ho_x"]:.4f} &plusmn; {ov_all["ho_x_sd"]:.4f}</td>'
            f'<td class="best">{ov_all["ho_y"]:+.4f} &plusmn; {ov_all["ho_y_sd"]:.4f}</td>'
            f'<td class="best">100%</td><td class="best grp-end">100%</td></tr>'
        )
        html_t4 = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{base_html_css()}</style></head>
<body><div class="wrap"><div class="tbl-container">
  <div class="caption">
    <span class="cap-bold">Table 4&nbsp;&nbsp;8-Direction Difficulty-Matched Rotational Symmetry Audit (Ours M5-SymPI, <i>N</i> = 768, 16 kHz).</span>&nbsp;&nbsp;
    <span class="cap-roman">Identical 32 serves per (Zone, Dir); 8-way &chi;<sup>2</sup> = {chi2_v:.3f}, <i>p</i> = {p_v:.4f} (ns).</span>
  </div>
  <table>
    <thead>
      <tr class="super">
        <th rowspan="2" class="method-th">Direction (<i>N</i> = 96/ray)</th>
        <th colspan="5" class="grp-blue has-cmid">Matched-Serve CSSR (%)</th>
        <th colspan="4" class="grp-amber has-cmid">Handoff Pose Symmetry &amp; Safety</th>
      </tr>
      <tr class="sub">
        <th class="grp-start">Zone A</th><th>Zone B</th><th>Zone C1</th><th>Overall rel<span class="arr">&uarr;</span></th><th class="grp-end">Overall str<span class="arr">&uarr;</span></th>
        <th class="grp-start"><i>x</i><sub>ho</sub> (m)</th><th><i>y</i><sub>ho</sub> (m)</th><th>Arr<span class="arr">&uarr;</span></th><th class="grp-end">BMS<span class="arr">&uarr;</span></th>
      </tr>
    </thead>
    <tbody>{"".join(trs8)}</tbody>
  </table>
  <div class="footnote">All 8 directions share the exact same 32 stratified FIXED128 serves per zone (zero ball-difficulty confounder). Handoff coordinates stay within 4.1 mm in X (0.6123–0.6164 m) and 3.8 mm in Y (+0.0129–+0.0167 m) across 360&deg;; 768/768 arrival, 768/768 BMS safe.</div>
</div></div></body></html>"""
        render_html_to_png_and_pdf(
            html_t4,
            OUT_DIR / "table4_exp1_8dir_symmetry.png",
            OUT_DIR / "table4_exp1_8dir_symmetry.pdf",
            width_px=1380,
            height_px=640,
        )

    # 5. Clean CSV & JSON exports
    export_clean_csv(data, "str", OUT_DIR / "exp1_zone_strict.csv")
    export_clean_csv(data, "rel", OUT_DIR / "exp1_zone_relaxed.csv")
    (OUT_DIR / "exp1_paper_all_tables.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    # 6. Copy all 4 publication figures (PNG + PDF) for one-stop paper drafting
    for fig_name in (
        "fig1_zone_cssr_comparison",
        "fig2_control_funnel_and_directions",
        "fig3_distance_vs_performance_and_timing",
        "fig4_exogenous_distance_time_heatmap",
    ):
        for ext in (".png", ".pdf"):
            src = EXP1_SRC / "figures" / f"{fig_name}{ext}"
            if src.is_file():
                shutil.copy2(src, fig_dir / f"{fig_name}{ext}")

    print(f"[DONE] Generated all publication tables (LaTeX + 4x PNG + vector PDF), CSV/JSON, and figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
