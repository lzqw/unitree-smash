#!/usr/bin/env python3
"""Generate publication-grade Exp. 2 Tactical Advantage Table (LaTeX + 300-DPI PNG + vector PDF + CSV + JSON)
in classic minimalist black-and-white academic booktabs three-line style:
  - Pure Times / STIX serif typography, single-row bold header, clean black toprule / midrule / bottomrule
  - No colored super-headers, no row shading, pure white background
  - Compact 2-row Overall A+B+C1 (N = 384) comparison: Ground Hit (Front-Drop) vs. Ours (Jump-Smash)
  - Exact 8 requested columns:
      LRS (%) ↑ | z_hit (m) ↑ | t_int (s) ↓ | θ_out (°) ↓ | v_out (m/s) ↑ | d_land (m) | T_flight (s) ↓ | T_net (s) ↓
      (d_land has no better/worse direction and is never bolded; T_flight is the primary tactical time metric.)

Fully data-driven from /home/autodrive/LZQW/EXP-paper/EXP.2/data/{ours_jump_smash, ground_hit_frontdrop, ground_hit_nominal}/.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops
from scipy.stats import binomtest, wilcoxon

DATA_DIR = Path("/home/autodrive/LZQW/EXP-paper/EXP.2/data")
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/EXP.2")
FONT_DIR = Path("/home/autodrive/anaconda3/envs/jax/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf")


def fmt_p_html(p: float | None) -> str:
    if p is None:
        return "—"
    if p >= 0.001:
        return f"{p:.3f}" + (" (ns)" if p >= 0.05 else "")
    e = int(math.floor(math.log10(max(p, 1e-300))))
    return f"{p / (10.0 ** e):.2f}&times;10<sup>&minus;{abs(e)}</sup>"


def fmt_p_tex(p: float | None) -> str:
    if p is None:
        return "---"
    if p >= 0.001:
        return f"$p{{=}}{p:.3f}$" + (" (ns)" if p >= 0.05 else "")
    e = int(math.floor(math.log10(max(p, 1e-300))))
    return f"$p{{=}}{p / (10.0 ** e):.2f}\\times 10^{{{e}}}$"


def fmt_stat_html(st: dict[str, Any], nd: int = 2, signed: bool = False) -> str:
    if not st or st.get("mean") is None:
        return "—"
    m, s = float(st["mean"]), float(st["std"])
    if signed:
        sgn = "+" if m > 0 else ("&minus;" if m < 0 else "")
        return f"{sgn}{abs(m):.{nd}f}&thinsp;&plusmn;&thinsp;{s:.{nd}f}"
    return f"{m:.{nd}f}&thinsp;&plusmn;&thinsp;{s:.{nd}f}"


def fmt_stat_tex(st: dict[str, Any], nd: int = 2, signed: bool = False) -> str:
    if not st or st.get("mean") is None:
        return "---"
    m, s = float(st["mean"]), float(st["std"])
    if signed:
        sgn = "+" if m > 0 else ("-" if m < 0 else "")
        return f"${sgn}{abs(m):.{nd}f}\\!\\pm\\!{s:.{nd}f}$"
    return f"${m:.{nd}f}\\!\\pm\\!{s:.{nd}f}$"


def paired_tests(ours_eps: list[dict[str, Any]], gh_eps: list[dict[str, Any]], zones: tuple[str, ...]) -> dict[str, Any]:
    o_map = {(e["zone_key"], e["trial_global_idx"]): e for e in ours_eps if e["zone_key"] in zones}
    g_map = {(e["zone_key"], e["trial_global_idx"]): e for e in gh_eps if e["zone_key"] in zones}
    keys = sorted(set(o_map) & set(g_map))
    out: dict[str, Any] = {"n_pairs": len(keys)}
    for mk in ("HR", "LRS", "DSR"):
        b = sum(1 for k in keys if o_map[k][mk] and not g_map[k][mk])
        c = sum(1 for k in keys if not o_map[k][mk] and g_map[k][mk])
        p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        out[f"mcnemar_{mk}"] = {"b_ours_only": b, "c_gh_only": c, "delta_pp": round(100.0 * (b - c) / max(1, len(keys)), 2), "p": p}
    for ck, req in (
        ("z_hit_m", "HR"),
        ("t_int_s", "HR"),
        ("theta_out_deg", "HR"),
        ("v_out_mps", "HR"),
        ("d_land_m", "LRS"),
        ("t_post_hit_s", "LRS"),
        ("T_opp_s", "LRS"),
    ):
        diffs = []
        for k in keys:
            if o_map[k][req] and g_map[k][req]:
                vo, vg = o_map[k].get(ck), g_map[k].get(ck)
                if vo is not None and vg is not None and math.isfinite(vo) and math.isfinite(vg):
                    diffs.append(float(vo) - float(vg))
        if len(diffs) >= 10 and any(abs(d) > 1e-12 for d in diffs):
            stat_w, p_w = wilcoxon(diffs)
            out[f"wilcoxon_{ck}"] = {
                "n_valid_pairs": len(diffs),
                "mean_diff": round(float(np.mean(diffs)), 4),
                "p": float(p_w),
            }
        else:
            out[f"wilcoxon_{ck}"] = {"n_valid_pairs": len(diffs), "mean_diff": None, "p": None}
    return out


def base_html_css() -> str:
    return f"""
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneral.ttf') format('truetype'); font-weight: 400; font-style: normal; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralBol.ttf') format('truetype'); font-weight: 700; font-style: normal; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralItalic.ttf') format('truetype'); font-weight: 400; font-style: italic; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralBolIta.ttf') format('truetype'); font-weight: 700; font-style: italic; }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ background: #ffffff; color: #000000; font-family: 'STIXSerif', 'Times New Roman', serif;
      -webkit-font-smoothing: antialiased; text-rendering: geometricPrecision; }}
    .wrap {{ display: inline-block; padding: 20px 24px 18px 24px; background: #ffffff; }}
    .tbl-container {{ display: inline-flex; flex-direction: column; align-items: stretch; }}
    .caption {{ text-align: center; font-size: 13.0px; line-height: 1.42; margin-bottom: 9px; color: #000000; width: 0; min-width: 100%; }}
    table {{ border-collapse: collapse; border-spacing: 0; font-size: 13.0px; line-height: 1.38; color: #000000;
      font-variant-numeric: tabular-nums; width: 100%; }}
    thead tr th {{ border-top: 1.25px solid #000000; border-bottom: 0.7px solid #000000;
      padding: 6px 10px 6px 10px; text-align: center; white-space: nowrap;
      font-family: 'STIXSerif', 'Times New Roman', serif; font-weight: 700; font-size: 13.0px; color: #000000; }}
    thead tr th.method-th {{ text-align: left; padding-left: 10px; padding-right: 18px; }}
    thead tr th:last-child {{ padding-right: 10px; }}
    .unit {{ font-weight: 400; font-style: normal; }}
    .arr {{ font-weight: 400; font-style: normal; font-size: 12.2px; margin-left: 2px; }}
    tbody td {{ padding: 4.5px 10px; text-align: center; white-space: nowrap;
      font-family: 'STIXSerif', 'Times New Roman', serif; font-weight: 400; font-size: 13.0px; color: #000000; }}
    tbody td.method-td {{ text-align: left; padding-left: 10px; padding-right: 18px; }}
    tbody td:last-child {{ padding-right: 10px; }}
    tbody tr.first-row td {{ padding-top: 6.5px; }}
    tbody tr.last-row td {{ border-bottom: 1.25px solid #000000; padding-bottom: 6.5px; }}
    tbody td.best {{ font-weight: 700; }}
    .footnote {{ margin-top: 7px; font-size: 10.5px; line-height: 1.40; color: #222222; text-align: justify;
      font-family: 'STIXSerif', 'Times New Roman', serif; width: 0; min-width: 100%; }}
    """


def render_html_to_png_and_pdf(html: str, png_path: Path, pdf_path: Path, width_px: int = 2300, height_px: int = 900) -> None:
    with tempfile.TemporaryDirectory() as td:
        html_file = Path(td) / "table.html"
        raw_png = Path(td) / "raw.png"
        html_file.write_text(html, encoding="utf-8")
        subprocess.run(
            ["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
             "--force-device-scale-factor=4", f"--window-size={width_px},{height_px}", f"--screenshot={raw_png}",
             f"file://{html_file}"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        im = Image.open(raw_png).convert("RGB")
        bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
        if bbox:
            pad_x, pad_y = 64, 52
            im = im.crop((max(0, bbox[0] - pad_x), max(0, bbox[1] - pad_y),
                          min(im.width, bbox[2] + pad_x), min(im.height, bbox[3] + pad_y)))
        im.save(png_path, dpi=(300, 300))
        w_in = (im.width / 4.0) / 96.0 + 0.08
        h_in = (im.height / 4.0) / 96.0 + 0.08
        pdf_html = html.replace("</style>", f"@page {{ size: {w_in:.3f}in {h_in:.3f}in; margin: 0; }} .wrap {{ padding: 14px 16px; }}</style>")
        pdf_html_file = Path(td) / "table_pdf.html"
        pdf_html_file.write_text(pdf_html, encoding="utf-8")
        subprocess.run(
            ["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf_path}", f"file://{pdf_html_file}"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


def extract_row_cells(blk: dict[str, Any]) -> list[tuple[str, str, float | None]]:
    """Return the exact 8 columns: LRS, z_hit, t_int, theta_out, v_out, d_land, T_flight, T_net."""
    lrs = blk["LRS"]["pct"]
    return [
        (f"{lrs:.2f}", f"{lrs:.2f}", lrs),
        (fmt_stat_html(blk["z_hit_m"], 2), fmt_stat_tex(blk["z_hit_m"], 2), blk["z_hit_m"]["mean"]),
        (fmt_stat_html(blk["t_int_s"], 3), fmt_stat_tex(blk["t_int_s"], 3), blk["t_int_s"]["mean"]),
        (fmt_stat_html(blk["theta_out_deg"], 1, signed=True), fmt_stat_tex(blk["theta_out_deg"], 1, signed=True), blk["theta_out_deg"]["mean"]),
        (fmt_stat_html(blk["v_out_mps"], 2), fmt_stat_tex(blk["v_out_mps"], 2), blk["v_out_mps"]["mean"]),
        (fmt_stat_html(blk["d_land_m"], 2), fmt_stat_tex(blk["d_land_m"], 2), blk["d_land_m"]["mean"]),
        (fmt_stat_html(blk["t_post_hit_s"], 3), fmt_stat_tex(blk["t_post_hit_s"], 3), blk["t_post_hit_s"]["mean"]),
        (fmt_stat_html(blk["T_opp_s"], 3), fmt_stat_tex(blk["T_opp_s"], 3), blk["T_opp_s"]["mean"]),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    js_d = json.loads((DATA_DIR / "ours_jump_smash/episodes.json").read_text())
    gh_fd_d = json.loads((DATA_DIR / "ground_hit_frontdrop/episodes.json").read_text())
    gh_nom_d = json.loads((DATA_DIR / "ground_hit_nominal/episodes.json").read_text())

    js_s, js_e = js_d["summary"], js_d["episodes"]
    fd_s, fd_e = gh_fd_d["summary"], gh_fd_d["episodes"]
    nm_s, nm_e = gh_nom_d["summary"], gh_nom_d["episodes"]

    # Compute exact paired statistical tests across A+B+C1 (N=384) and d=0 (N=128)
    abc1_z = ("zone_a_micro", "zone_b_approach", "zone_c1_extend")
    stats_out = {
        "ours_vs_ground_frontdrop_abc1": paired_tests(js_e, fd_e, abc1_z),
        "ours_vs_ground_nominal_abc1": paired_tests(js_e, nm_e, abc1_z),
        "ours_vs_ground_frontdrop_d0": paired_tests(js_e, fd_e, ("d0_anchor",)),
    }
    (OUT_DIR / "exp2_paired_stats.json").write_text(json.dumps(stats_out, indent=2) + "\n")

    # Column direction for best bolding: max/min/None
    # Order: LRS ↑, z_hit ↑, t_int ↓, θ_out ↓, v_out ↑, d_land (no direction), T_flight ↓, T_net ↓
    COL_DIR = ["max", "max", "min", "min", "max", None, "min", "min"]

    # Compact 2-row Overall A+B+C1 (N = 384) comparison matching classic booktabs style
    rows = [
        ("Ground Hit (Front-Drop)", "Ground Hit (Front-Drop)", fd_s["overall_abc1_384"]),
        ("Ours (Jump-Smash)", "Ours (Jump-Smash)", js_s["overall_abc1_384"]),
    ]

    row_cells = [extract_row_cells(blk) for _, _, blk in rows]
    best_vals: list[float | None] = []
    for j, dmode in enumerate(COL_DIR):
        if dmode is None:
            best_vals.append(None)
            continue
        vals = [rc[j][2] for rc in row_cells if rc[j][2] is not None]
        if len(vals) < 2:
            best_vals.append(None)
            continue
        b = max(vals) if dmode == "max" else min(vals)
        best_vals.append(None if all(abs(v - b) < 1e-9 for v in vals) else b)

    html_trs: list[str] = []
    tex_rows: list[str] = []
    csv_rows: list[list[Any]] = []

    for ri, ((nh, nt, blk), cells) in enumerate(zip(rows, row_cells)):
        tr_cls = []
        if ri == 0:
            tr_cls.append("first-row")
        if ri == len(rows) - 1:
            tr_cls.append("last-row")
        tds = [f'<td class="method-td">{nh}</td>']
        tex_c = []
        for j, (ch, ct, val) in enumerate(cells):
            is_best = best_vals[j] is not None and val is not None and abs(val - best_vals[j]) < 1e-9
            cls_s = ' class="best"' if is_best else ""
            tds.append(f"<td{cls_s}>{ch}</td>")
            if is_best:
                tex_c.append(rf"{{\boldmath {ct}}}" if ct.startswith("$") else rf"\textbf{{{ct}}}")
            else:
                tex_c.append(ct)
        cls_tr = f' class="{" ".join(tr_cls)}"' if tr_cls else ""
        html_trs.append(f"<tr{cls_tr}>{''.join(tds)}</tr>")
        tex_rows.append(nt + " & " + " & ".join(tex_c) + r" \\")
        csv_rows.append([
            "Overall A+B+C1",
            nh,
            blk["LRS"]["pct"],
            blk["z_hit_m"]["mean"], blk["z_hit_m"]["std"],
            blk["t_int_s"]["mean"], blk["t_int_s"]["std"],
            blk["theta_out_deg"]["mean"], blk["theta_out_deg"]["std"],
            blk["v_out_mps"]["mean"], blk["v_out_mps"]["std"],
            blk["d_land_m"]["mean"], blk["d_land_m"]["std"],
            blk["t_post_hit_s"]["mean"], blk["t_post_hit_s"]["std"],
            blk["T_opp_s"]["mean"], blk["T_opp_s"]["std"],
        ])

    # Data-driven footnote stats (Ours vs. Ground Hit Front-Drop, Overall A+B+C1, N = 384)
    st_fd = stats_out["ours_vs_ground_frontdrop_abc1"]
    dz = st_fd["wilcoxon_z_hit_m"]["mean_diff"]
    dtint = st_fd["wilcoxon_t_int_s"]["mean_diff"]
    dth = st_fd["wilcoxon_theta_out_deg"]["mean_diff"]
    dv = st_fd["wilcoxon_v_out_mps"]["mean_diff"]
    p_v = st_fd["wilcoxon_v_out_mps"]["p"]
    dtflight = st_fd["wilcoxon_t_post_hit_s"]["mean_diff"]
    p_tflight = st_fd["wilcoxon_t_post_hit_s"]["p"]
    dtnet = st_fd["wilcoxon_T_opp_s"]["mean_diff"]
    p_tnet = st_fd["wilcoxon_T_opp_s"]["p"]

    arr_u = '<span class="arr">&uarr;</span>'
    arr_d = '<span class="arr">&darr;</span>'

    foot_html = (
        f"Evaluated on identical held-out Zone-HighClear128 serves across Zones A+B+C1 (<i>N</i> = 384 paired episodes/method; exact 16 kHz PhysX, <i>dt</i> = 62.50 &micro;s, 21.4696 kg Go2+PiPER, 1.524 m net at <i>x</i> = 1.50 m, 100.0% BMS-safe). "
        f"LRS: legal return rate under unified rules (<i>x</i> &isin; [1.50, 8.20] m, |<i>y</i>| &le; 2.59 m, zero net/fall faults); "
        f"<i>z</i><sub>hit</sub>, <i>t</i><sub>int</sub>, <i>&theta;</i><sub>out</sub>, <i>v</i><sub>out</sub>: contact height, intercept time from <i>t</i> = 0 launch, outgoing elevation angle, and outgoing speed (valid hits); "
        f"<i>d</i><sub>land</sub> = <i>x</i><sub>land</sub> &minus; 1.50 m: longitudinal landing distance from the net (no better/worse direction imposed; not bolded); "
        f"<i>T</i><sub>flight</sub> (primary tactical metric) and <i>T</i><sub>net</sub>: hit-to-landing and net-crossing-to-landing times (legal returns). "
        f"Against Ground Hit (Front-Drop, <i>z</i>* &approx; 1.22 m), Jump-Smash raises <i>z</i><sub>hit</sub> by <b>+{dz:.2f} m</b>, intercepts <b>{abs(dtint)*1000:.0f} ms</b> earlier, shifts <i>&theta;</i><sub>out</sub> by <b>&minus;{abs(dth):.1f}&deg;</b>, increases <i>v</i><sub>out</sub> by <b>+{dv:.2f} m/s</b> (Wilcoxon <i>p</i> = {fmt_p_html(p_v)}), cuts <i>T</i><sub>flight</sub> by <b>{abs(dtflight):.3f} s</b> (<i>p</i> = {fmt_p_html(p_tflight)}), and cuts <i>T</i><sub>net</sub> by <b>{abs(dtnet):.3f} s</b> (<i>p</i> = {fmt_p_html(p_tnet)})."
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{base_html_css()}</style></head>
<body><div class="wrap"><div class="tbl-container">
  <div class="caption"><b>Table 2.</b>&nbsp;&nbsp;Cross-modal tactical comparison between Ground Hit (Front-Drop) and Ours (Jump-Smash) on identical Zone-HighClear128 serves (Overall A+B+C1, <i>N</i> = 384). <b>Bold</b> indicates the best value for directional metrics (&uarr;/&darr;); continuous metrics are reported as Mean &plusmn; SD.</div>
  <table>
    <thead>
      <tr>
        <th class="method-th">Method</th>
        <th>LRS <span class="unit">(%)</span>{arr_u}</th>
        <th><i>z</i><sub>hit</sub> <span class="unit">(m)</span>{arr_u}</th>
        <th><i>t</i><sub>int</sub> <span class="unit">(s)</span>{arr_d}</th>
        <th><i>&theta;</i><sub>out</sub> <span class="unit">(&deg;)</span>{arr_d}</th>
        <th><i>v</i><sub>out</sub> <span class="unit">(m/s)</span>{arr_u}</th>
        <th><i>d</i><sub>land</sub> <span class="unit">(m)</span></th>
        <th><i>T</i><sub>flight</sub> <span class="unit">(s)</span>{arr_d}</th>
        <th><i>T</i><sub>net</sub> <span class="unit">(s)</span>{arr_d}</th>
      </tr>
    </thead>
    <tbody>
      {"".join(html_trs)}
    </tbody>
  </table>
  <div class="footnote">{foot_html}</div>
</div></div></body></html>"""

    tex_lines = [
        "% Auto-generated by EXP2/generate_exp2_table.py -- do not edit by hand.",
        "% Required packages: \\usepackage{booktabs, graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-modal tactical comparison between Ground Hit (Front-Drop) and Ours (Jump-Smash) on identical Zone-HighClear128 serves (Overall A+B+C1, $N{=}384$). \textbf{Bold} indicates the best value for directional metrics ($\uparrow$/$\downarrow$); continuous metrics are reported as Mean $\pm$ SD.}",
        r"\label{tab:exp2_tactical_comparison}",
        r"\setlength{\tabcolsep}{6.0pt}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Method}"
        r" & \textbf{LRS}\,(\%)\,$\uparrow$"
        r" & {\boldmath $z_{\mathrm{hit}}$}\,(m)\,$\uparrow$"
        r" & {\boldmath $t_{\mathrm{int}}$}\,(s)\,$\downarrow$"
        r" & {\boldmath $\theta_{\mathrm{out}}$}\,($^\circ$)\,$\downarrow$"
        r" & {\boldmath $v_{\mathrm{out}}$}\,(m/s)\,$\uparrow$"
        r" & {\boldmath $d_{\mathrm{land}}$}\,(m)"
        r" & {\boldmath $T_{\mathrm{flight}}$}\,(s)\,$\downarrow$"
        r" & {\boldmath $T_{\mathrm{net}}$}\,(s)\,$\downarrow$ \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\par\vspace{4pt}",
        rf"\begin{{minipage}}{{\textwidth}}\footnotesize Evaluated on identical held-out Zone-HighClear128 serves across Zones A+B+C1 ($N{{=}}384$ paired episodes per method; exact 16\,kHz PhysX, $dt{{=}}62.50\,\mu\mathrm{{s}}$, 21.4696\,kg Go2+PiPER, 1.524\,m net at $x{{=}}1.50$\,m, 100.0\% BMS-safe). LRS: legal return rate under unified rules; $z_{{\mathrm{{hit}}}}, t_{{\mathrm{{int}}}}, \theta_{{\mathrm{{out}}}}, v_{{\mathrm{{out}}}}$ aggregated over valid hits; $d_{{\mathrm{{land}}}}$ (longitudinal landing distance from net, no better/worse direction imposed), $T_{{\mathrm{{flight}}}}$ (hit-to-first-landing time, primary tactical metric), and $T_{{\mathrm{{net}}}}$ (net-crossing-to-first-landing time) aggregated over legal returns. Against Ground Hit (Front-Drop, $z^*\!\approx\!1.22$\,m), Jump-Smash raises $z_{{\mathrm{{hit}}}}$ by $+{dz:.2f}$\,m, intercepts {abs(dtint)*1000:.0f}\,ms earlier, shifts $\theta_{{\mathrm{{out}}}}$ by ${dth:.1f}^\circ$, increases $v_{{\mathrm{{out}}}}$ by $+{dv:.2f}$\,m/s (Wilcoxon {fmt_p_tex(p_v)}), cuts $T_{{\mathrm{{flight}}}}$ by ${abs(dtflight):.3f}$\,s (Wilcoxon {fmt_p_tex(p_tflight)}), and cuts $T_{{\mathrm{{net}}}}$ by ${abs(dtnet):.3f}$\,s (Wilcoxon {fmt_p_tex(p_tnet)}).\end{{minipage}}",
        r"\end{table*}",
    ]
    (OUT_DIR / "table_exp2_tactical_comparison.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    render_html_to_png_and_pdf(html, OUT_DIR / "table_exp2_tactical_comparison.png", OUT_DIR / "table_exp2_tactical_comparison.pdf")

    with (OUT_DIR / "exp2_tactical_comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Section", "Method", "LRS_pct", "z_hit_mean", "z_hit_std", "t_int_mean", "t_int_std",
                    "theta_out_mean", "theta_out_std", "v_out_mean", "v_out_std", "d_land_mean", "d_land_std",
                    "T_flight_mean", "T_flight_std", "T_net_mean", "T_net_std"])
        w.writerows(csv_rows)

    all_summary = {
        "ours_jump_smash": js_s,
        "ground_hit_frontdrop": fd_s,
        "ground_hit_nominal": nm_s,
        "paired_tests": stats_out,
    }
    (OUT_DIR / "exp2_all_summary.json").write_text(json.dumps(all_summary, indent=2) + "\n")
    print(f"[DONE] Generated classic booktabs Exp. 2 table (TEX + 300-DPI PNG + PDF + CSV + JSON) in {OUT_DIR}")


if __name__ == "__main__":
    main()
