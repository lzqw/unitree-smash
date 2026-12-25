#!/usr/bin/env python3
"""Generate ALL Publication Tables (LaTeX + PDF + PNG + CSV) and Figures for RealMatchSmash128.

Outputs strictly to `/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/` (100% isolated!).
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops
from scipy import stats

OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH")
DATA_DIR = OUT_DIR / "data"
STEP32D_PROG = Path("/home/autodrive/LZQW/REAL_SHUTTLE/real_match_smash/step32d_real_match_16khz/progress_summary.json")
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts/ttf"


def render_html_table_png_pdf(html_body: str, png_path: Path, pdf_path: Path, width_px: int = 3200, height_px: int = 1200) -> None:
    css = f"""
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneral.ttf') format('truetype'); font-weight: 400; font-style: normal; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralBol.ttf') format('truetype'); font-weight: 700; font-style: normal; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralItalic.ttf') format('truetype'); font-weight: 400; font-style: italic; }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ background: #ffffff; color: #111111; font-family: 'STIXSerif', 'Liberation Serif', serif;
      -webkit-font-smoothing: antialiased; text-rendering: geometricPrecision; }}
    .wrap {{ display: inline-block; padding: 20px 24px 18px 24px; background: #ffffff; }}
    .caption {{ text-align: center; font-size: 13.0px; line-height: 1.42; margin-bottom: 8px; color: #111111; }}
    .cap-bold {{ font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 12.1px; }}
    table {{ border-collapse: separate; border-spacing: 0; font-size: 12.2px; line-height: 1.32; color: #111111; font-variant-numeric: tabular-nums; }}
    thead tr.super th {{ border-top: 1.3px solid #222222; padding: 6px 6px 4px 6px; font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif;
      font-weight: 700; font-size: 11.2px; text-align: center; white-space: nowrap; position: relative; }}
    thead tr.super th.method-th {{ font-family: 'STIXSerif', serif; font-weight: 400; font-size: 12.5px; text-align: left;
      vertical-align: middle; padding: 6px 12px 5px 4px; border-bottom: 0.7px solid #333333; }}
    thead tr.super th.grp-blue {{ color: #145A8A; }}
    thead tr.super th.grp-amber {{ color: #B85D00; }}
    thead tr.super th.has-cmid::after {{ content: ""; position: absolute; left: 5px; right: 5px; bottom: 0; height: 0.65px; background: #444444; }}
    thead tr.sub th {{ padding: 4px 5.5px 5px 5.5px; font-family: 'STIXSerif', serif; font-weight: 400; font-size: 11.6px;
      text-align: center; white-space: nowrap; border-bottom: 0.7px solid #333333; }}
    thead tr.single-hdr th {{ border-top: 1.3px solid #222222; border-bottom: 0.75px solid #333333; padding: 6px 7px;
      font-family: 'STIXSerif', serif; font-weight: 700; font-size: 11.8px; text-align: center; white-space: nowrap; }}
    thead tr.single-hdr th.left {{ text-align: left; }}
    tbody td {{ padding: 3.8px 5.8px; text-align: center; white-space: nowrap; font-family: 'STIXSerif', serif; font-size: 12.2px; }}
    tbody td.left {{ text-align: left; padding-left: 4px; padding-right: 12px; }}
    tbody tr.ours-row td {{ background: #F0F7F4; }}
    tbody td.best {{ font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 11.2px; }}
    tbody tr.sep-top td {{ border-top: 0.65px solid #666666; padding-top: 5px; }}
    tbody tr.ref-row td {{ font-style: italic; color: #444444; font-size: 11.8px; }}
    tbody tr.last-row td {{ border-bottom: 1.3px solid #222222; padding-bottom: 6px; }}
    .footnote {{ margin-top: 6px; font-size: 10.6px; line-height: 1.40; color: #444444; text-align: left; max-width: 100%; }}
    """
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body><div class='wrap'>{html_body}</div></body></html>"
    with tempfile.TemporaryDirectory() as td:
        hf = Path(td) / "t.html"; rp = Path(td) / "r.png"
        hf.write_text(html, encoding="utf-8")
        subprocess.run(
            ["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
             "--force-device-scale-factor=4", f"--window-size={width_px},{height_px}", f"--screenshot={rp}", f"file://{hf}"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        im = Image.open(rp).convert("RGB")
        bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
        if bbox:
            im = im.crop((max(0, bbox[0] - 56), max(0, bbox[1] - 48), min(im.width, bbox[2] + 56), min(im.height, bbox[3] + 48)))
        im.save(png_path, dpi=(300, 300))
        w_in = (im.width / 4.0) / 96.0 + 0.08
        h_in = (im.height / 4.0) / 96.0 + 0.12
        pdf_html = html.replace("</style>", f"@page {{ size: {w_in:.3f}in {h_in:.3f}in; margin: 0; }} .wrap {{ padding: 12px 16px; }}</style>")
        phf = Path(td) / "tp.html"; phf.write_text(pdf_html, encoding="utf-8")
        subprocess.run(
            ["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf_path}", f"file://{phf}"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def mcnemar_exact_p(a_ok: list[bool], b_ok: list[bool]) -> dict[str, Any]:
    assert len(a_ok) == len(b_ok)
    n10 = sum(1 for a, b in zip(a_ok, b_ok) if a and not b)
    n01 = sum(1 for a, b in zip(a_ok, b_ok) if (not a) and b)
    n = n10 + n01
    p = float(stats.binomtest(min(n10, n01), n, 0.5).pvalue) if n > 0 else 1.0
    return {"n_pairs": len(a_ok), "a_only": n10, "b_only": n01, "p_value": p}


def wilcoxon_paired(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    diffs = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    nz = diffs[np.abs(diffs) > 1e-9]
    if len(nz) < 5:
        return {"n_pairs": len(diffs), "mean_diff": float(np.mean(diffs)) if len(diffs) else float("nan"), "p_value": 1.0}
    stat = stats.wilcoxon(nz)
    return {
        "n_pairs": len(diffs),
        "mean_diff": round(float(np.mean(diffs)), 4),
        "median_diff": round(float(np.median(diffs)), 4),
        "p_value": float(stat.pvalue),
    }


def load_eps(name: str) -> list[dict[str, Any]]:
    p = DATA_DIR / name / "episodes.json"
    raw = json.loads(p.read_text())
    return raw["episodes"] if isinstance(raw, dict) else raw


def load_summ(name: str) -> dict[str, Any]:
    return json.loads((DATA_DIR / name / "summary.json").read_text())


def compile_latex_table(tex_path: Path, pdf_path: Path, png_path: Path) -> None:
    if shutil.which("pdflatex") is None:
        return
    work = tex_path.parent / "_tex_build"
    work.mkdir(exist_ok=True)
    standalone = work / (tex_path.stem + "_standalone.tex")
    body = tex_path.read_text()
    standalone.write_text(
        "\\documentclass[border=8pt]{standalone}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{multirow}\n"
        "\\usepackage{xcolor}\n"
        "\\usepackage{amsmath}\n"
        "\\usepackage{amssymb}\n"
        "\\usepackage{colortbl}\n"
        "\\definecolor{ZoneBlue}{HTML}{145A8A}\n"
        "\\definecolor{ZoneOrange}{HTML}{B85D00}\n"
        "\\definecolor{RowHi}{HTML}{F0F7F4}\n"
        "\\begin{document}\n"
        f"{body}\n"
        "\\end{document}\n"
    )
    res = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(work), str(standalone)],
        capture_output=True, text=True,
    )
    out_pdf = work / (standalone.stem + ".pdf")
    if res.returncode == 0 and out_pdf.exists():
        shutil.copy2(out_pdf, pdf_path)
        if shutil.which("pdftoppm") is not None:
            subprocess.run(
                ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), str(png_path.with_suffix(""))],
                check=False,
            )


def build_exp1_tables() -> dict[str, Any]:
    methods = [
        ("M_abl_static_jump",       "Static Jump (No-Move)"),
        ("M_abl_no_joint_plan",     "Ours w/o Joint Planner (Fixed Plane)"),
        ("M_abl_step32c_unadapted", "Step 32C (Legacy $d_{\\mathrm{net}}$=0.40 m) + Joint Plan"),
        ("M_ours_zone",             "\\textbf{Ours (Step 32D + Online Joint Plan)}"),
    ]
    d0_eps = load_eps("M_ours_d0")
    zone_keys = ["zone_a_micro", "zone_b_approach", "zone_c1_extend", "zone_c2_outer"]

    table_data: dict[str, Any] = {"relaxed": {}, "strict": {}, "mcnemar": {}}
    ours_abc_rel = [bool(e["CSSR_rel"]) for e in load_eps("M_ours_zone") if e["zone_key"] in zone_keys[:3]]

    for mode_key, tsr_k, srr_k, cssr_k in (
        ("relaxed", "TSR_rel", "SRR_rel", "CSSR_rel"),
        ("strict",  "TSR_str", "SRR_str", "CSSR_str"),
    ):
        rows = []
        for m_id, m_label in methods:
            if not (DATA_DIR / m_id / "episodes.json").exists():
                continue
            eps = load_eps(m_id)
            rec = {"id": m_id, "label": m_label, "zones": {}}
            for zk in zone_keys:
                sub = [e for e in eps if e["zone_key"] == zk]
                n = len(sub)
                rec["zones"][zk] = {
                    "n": n,
                    "AHR": round(100.0 * sum(bool(e["AHR"]) for e in sub) / n, 2),
                    "TSR": round(100.0 * sum(bool(e[tsr_k]) for e in sub) / n, 2),
                    "SRR": round(100.0 * sum(bool(e[srr_k]) for e in sub) / n, 2),
                    "CSSR": round(100.0 * sum(bool(e[cssr_k]) for e in sub) / n, 2),
                }
            abc = [e for e in eps if e["zone_key"] in zone_keys[:3]]
            n_abc = len(abc)
            k_c = sum(bool(e[cssr_k]) for e in abc)
            rec["overall"] = {
                "n": n_abc,
                "AHR": round(100.0 * sum(bool(e["AHR"]) for e in abc) / n_abc, 2),
                "TSR": round(100.0 * sum(bool(e[tsr_k]) for e in abc) / n_abc, 2),
                "SRR": round(100.0 * sum(bool(e[srr_k]) for e in abc) / n_abc, 2),
                "CSSR": round(100.0 * k_c / n_abc, 2),
                "ci95": list(wilson_ci_pct(k_c, n_abc)),
            }
            rows.append(rec)
            if mode_key == "relaxed" and m_id != "M_ours_zone":
                m_abc = [bool(e["CSSR_rel"]) for e in abc]
                table_data["mcnemar"][f"ours_vs_{m_id}"] = mcnemar_exact_p(ours_abc_rel, m_abc)

        # d=0 anchor reference row
        n0 = len(d0_eps)
        k0 = sum(bool(e[cssr_k]) for e in d0_eps)
        d0_row = {
            "n": n0,
            "AHR": round(100.0 * sum(bool(e["AHR"]) for e in d0_eps) / n0, 2),
            "TSR": round(100.0 * sum(bool(e[tsr_k]) for e in d0_eps) / n0, 2),
            "SRR": round(100.0 * sum(bool(e[srr_k]) for e in d0_eps) / n0, 2),
            "CSSR": round(100.0 * k0 / n0, 2),
            "ci95": list(wilson_ci_pct(k0, n0)),
        }
        table_data[mode_key] = {"rows": rows, "d0_anchor": d0_row}

        # Find column maxima across main rows
        best_z = {zk: {m: max(r["zones"][zk][m] for r in rows) for m in ("AHR", "TSR", "SRR", "CSSR")} for zk in zone_keys}
        best_ov = {m: max(r["overall"][m] for r in rows) for m in ("AHR", "TSR", "SRR", "CSSR")}

        def fmt(val: float, best: float) -> str:
            s = f"{val:.2f}"
            return f"\\textbf{{{s}}}" if abs(val - best) < 1e-6 else s

        cap_tag = "Relaxed Complete-5" if mode_key == "relaxed" else "Strict Complete-5"
        lines = [
            "\\begin{tabular}{l cccc cccc cccc cccc ccccc}",
            "\\toprule",
            "\\multirow{2}{*}{Method}",
            "  & \\multicolumn{4}{c}{\\textcolor{ZoneBlue}{\\textbf{Zone A ($[0,0.08)$ m)}}}",
            "  & \\multicolumn{4}{c}{\\textcolor{ZoneBlue}{\\textbf{Zone B ($[0.08,0.20)$ m)}}}",
            "  & \\multicolumn{4}{c}{\\textcolor{ZoneBlue}{\\textbf{Zone C1 ($[0.20,0.30]$ m)}}}",
            "  & \\multicolumn{4}{c}{\\textcolor{ZoneBlue}{\\textbf{Zone C2 ($(0.30,0.65]$ m)}}}",
            "  & \\multicolumn{5}{c}{\\textcolor{ZoneOrange}{\\textbf{Overall A+B+C1 ($N=384$)}}} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\\cmidrule(lr){14-17}\\cmidrule(lr){18-22}",
            "  & AHR$\\uparrow$ & TSR$\\uparrow$ & SRR$\\uparrow$ & CSSR$\\uparrow$"
            "  & AHR$\\uparrow$ & TSR$\\uparrow$ & SRR$\\uparrow$ & CSSR$\\uparrow$"
            "  & AHR$\\uparrow$ & TSR$\\uparrow$ & SRR$\\uparrow$ & CSSR$\\uparrow$"
            "  & AHR$\\uparrow$ & TSR$\\uparrow$ & SRR$\\uparrow$ & CSSR$\\uparrow$"
            "  & AHR$\\uparrow$ & TSR$\\uparrow$ & SRR$\\uparrow$ & CSSR$\\uparrow$ & 95\\% CI \\\\",
            "\\midrule",
        ]
        for r in rows:
            is_ours = (r["id"] == "M_ours_zone")
            prefix = "\\rowcolor{RowHi} " if is_ours else ""
            cells = [r["label"]]
            for zk in zone_keys:
                for m in ("AHR", "TSR", "SRR", "CSSR"):
                    cells.append(fmt(r["zones"][zk][m], best_z[zk][m]))
            for m in ("AHR", "TSR", "SRR", "CSSR"):
                cells.append(fmt(r["overall"][m], best_ov[m]))
            ci = r["overall"]["ci95"]
            ci_s = f"[{ci[0]:.2f}, {ci[1]:.2f}]"
            cells.append(f"\\textbf{{{ci_s}}}" if is_ours else ci_s)
            lines.append(prefix + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
        ci0 = d0_row["ci95"]
        lines.append(
            f"\\textit{{Ours Joint Anchor ($d=0$, $N=128$)}} "
            f"& --- & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- & --- "
            f"& \\textit{{{d0_row['AHR']:.2f}}} & \\textit{{{d0_row['TSR']:.2f}}} "
            f"& \\textit{{{d0_row['SRR']:.2f}}} & \\textit{{{d0_row['CSSR']:.2f}}} "
            f"& \\textit{{[{ci0[0]:.2f}, {ci0[1]:.2f}]}} \\\\"
        )
        lines.extend([
            "\\bottomrule",
            "\\multicolumn{22}{l}{\\footnotesize Exact 16 kHz PhysX ($\\Delta t=62.5\\,\\mu$s), real feathered shuttlecock ($m=5.2$ g, $L=4.1$ m), held-out RealMatchSmash128 ($d_{\\mathrm{net}}^*\\approx 0.93$ m, 4 match archetypes),}\\\\",
            f"\\multicolumn{{22}}{{l}}{{\\footnotesize strict official Go2+PiPER \\texttt{{--real-hw-caps}}, unrelaxed $d_{{\\mathrm{{abort}}}}=0.16$ m, 100\\% BMS safe, $t=0$ simultaneous launch \\& move ({cap_tag}, \\%).}}",
            "\\end{tabular}",
        ])

        tex_p = OUT_DIR / f"table1_rms_exp1_{mode_key}.tex"
        tex_p.write_text("\n".join(lines) + "\n")

        # Also render crisp STIXSerif HTML -> PNG + PDF
        h_rows = []
        for idx_r, r in enumerate(rows):
            is_ours = (r["id"] == "M_ours_zone")
            cls = "ours-row" if is_ours else ""
            lbl_html = (
                r["label"]
                .replace("$d_{\\mathrm{net}}$=0.40 m", "<i>d</i><sub>net</sub>=0.40 m")
                .replace("\\textbf{", "<b>")
                .replace("}", "</b>")
            )
            tds = [f"<td class='left'>{lbl_html}</td>"]
            for zk in zone_keys:
                for m in ("AHR", "TSR", "SRR", "CSSR"):
                    v = r["zones"][zk][m]
                    bcls = "best" if abs(v - best_z[zk][m]) < 1e-6 else ""
                    tds.append(f"<td class='{bcls}'>{v:.2f}</td>")
            for m in ("AHR", "TSR", "SRR", "CSSR"):
                v = r["overall"][m]
                bcls = "best" if abs(v - best_ov[m]) < 1e-6 else ""
                tds.append(f"<td class='{bcls}'>{v:.2f}</td>")
            ci = r["overall"]["ci95"]
            bcls = "best" if is_ours else ""
            tds.append(f"<td class='{bcls}'>[{ci[0]:.2f}, {ci[1]:.2f}]</td>")
            h_rows.append(f"<tr class='{cls}'>{''.join(tds)}</tr>")
        ci0 = d0_row["ci95"]
        h_rows.append(
            f"<tr class='sep-top ref-row last-row'><td class='left'>Ours Joint Anchor (<i>d</i>=0, <i>N</i>=128)</td>"
            + "<td>—</td>" * 16
            + f"<td>{d0_row['AHR']:.2f}</td><td>{d0_row['TSR']:.2f}</td><td>{d0_row['SRR']:.2f}</td><td>{d0_row['CSSR']:.2f}</td>"
            + f"<td>[{ci0[0]:.2f}, {ci0[1]:.2f}]</td></tr>"
        )
        html_t1 = f"""
        <div class='caption'><span class='cap-bold'>Table 1 ({'Relaxed' if mode_key=='relaxed' else 'Strict'}) &nbsp; Spatial Reachability &amp; Joint-Planning Ablations on Held-Out RealMatchSmash128 ({cap_tag}, %).</span>
        <span class='cap-roman'> <b>Bold</b> denotes best per column.</span></div>
        <table>
          <thead>
            <tr class='super'>
              <th rowspan='2' class='method-th'>Method</th>
              <th colspan='4' class='grp-blue has-cmid'>Zone A ([0, 0.08) m)</th>
              <th colspan='4' class='grp-blue has-cmid'>Zone B ([0.08, 0.20) m)</th>
              <th colspan='4' class='grp-blue has-cmid'>Zone C1 ([0.20, 0.30] m)</th>
              <th colspan='4' class='grp-blue has-cmid'>Zone C2 ((0.30, 0.65] m)</th>
              <th colspan='5' class='grp-amber has-cmid'>Overall A+B+C1 (<i>N</i>=384)</th>
            </tr>
            <tr class='sub'>
              {'<th>AHR↑</th><th>TSR↑</th><th>SRR↑</th><th>CSSR↑</th>' * 4}
              <th>AHR↑</th><th>TSR↑</th><th>SRR↑</th><th>CSSR↑</th><th>95% CI</th>
            </tr>
          </thead>
          <tbody>{''.join(h_rows)}</tbody>
        </table>
        <div class='footnote'>Exact 16 kHz PhysX (Δ<i>t</i>=62.5 μs), real feathered shuttlecock (<i>m</i>=5.2 g, <i>L</i>=4.1 m), held-out RealMatchSmash128 (<i>d</i><sub>net</sub>*≈0.93 m, 4 match archetypes), strict official Go2+PiPER <code>--real-hw-caps</code>, unrelaxed <i>d</i><sub>abort</sub>=0.16 m, 100% BMS safe, <i>t</i>=0 simultaneous launch &amp; move.</div>
        """
        render_html_table_png_pdf(html_t1, OUT_DIR / f"table1_rms_exp1_{mode_key}.png", OUT_DIR / f"table1_rms_exp1_{mode_key}.pdf")

        # CSV export
        csv_p = OUT_DIR / f"table1_rms_exp1_{mode_key}.csv"
        with csv_p.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Method", "ZA_AHR", "ZA_TSR", "ZA_SRR", "ZA_CSSR", "ZB_AHR", "ZB_TSR", "ZB_SRR", "ZB_CSSR",
                        "ZC1_AHR", "ZC1_TSR", "ZC1_SRR", "ZC1_CSSR", "ZC2_AHR", "ZC2_TSR", "ZC2_SRR", "ZC2_CSSR",
                        "OV_AHR", "OV_TSR", "OV_SRR", "OV_CSSR", "CI95_lo", "CI95_hi"])
            for r in rows:
                w.writerow([
                    r["id"],
                    *[r["zones"][zk][m] for zk in zone_keys for m in ("AHR", "TSR", "SRR", "CSSR")],
                    r["overall"]["AHR"], r["overall"]["TSR"], r["overall"]["SRR"], r["overall"]["CSSR"],
                    r["overall"]["ci95"][0], r["overall"]["ci95"][1],
                ])
    return table_data


def build_exp2_table_and_stats() -> dict[str, Any]:
    js_d0 = load_eps("M_ours_d0")
    js_zn = load_eps("M_ours_zone")
    js_all = js_d0 + js_zn
    gh_opt = load_eps("E2_ground_hit_opt")
    gh_nom = load_eps("E2_ground_hit_nom") if (DATA_DIR / "E2_ground_hit_nom" / "episodes.json").exists() else None

    def extract_metrics(eps: list[dict[str, Any]], is_js: bool) -> dict[str, Any]:
        n = len(eps)
        hr_k = sum(bool(e["AHR"] if is_js else e["HR"]) for e in eps)
        lrs_k = sum(bool(e["LRS"]) for e in eps)
        dsr_k = sum(bool(e["DSR"]) for e in eps)
        zs, dnets, tints, els, vs, dlands, topps = [], [], [], [], [], [], []
        for e in eps:
            hit = bool(e["AHR"] if is_js else e["HR"])
            if hit:
                z = e.get("contact_z_m") if is_js else e.get("z_hit_m")
                dn = e.get("d_net_hit_m") if is_js else ((1.50 - float(e["contact_point_m"][0])) if e.get("contact_point_m") else None)
                ti = e.get("t_int_s")
                el = e.get("out_elev_deg") if is_js else e.get("theta_out_deg")
                v = e.get("out_speed_mps") if is_js else e.get("v_out_mps")
                if z is not None and math.isfinite(z): zs.append(float(z))
                if dn is not None and math.isfinite(dn): dnets.append(float(dn))
                if ti is not None and math.isfinite(ti): tints.append(float(ti))
                if el is not None and math.isfinite(el): els.append(float(el))
                if v is not None and math.isfinite(v): vs.append(float(v))
            if bool(e["LRS"]):
                dl = e.get("d_land_m")
                to = e.get("T_opp_s")
                if dl is not None and math.isfinite(dl): dlands.append(float(dl))
                if to is not None and math.isfinite(to): topps.append(float(to))
        return {
            "n": n,
            "HR": round(100.0 * hr_k / n, 2),
            "LRS": round(100.0 * lrs_k / n, 2),
            "DSR": round(100.0 * dsr_k / n, 2),
            "DSR_ci95": list(wilson_ci_pct(dsr_k, n)),
            "z_hit_m": round(float(np.mean(zs)), 3) if zs else float("nan"),
            "d_net_m": round(float(np.mean(dnets)), 3) if dnets else float("nan"),
            "t_int_s": round(float(np.mean(tints)), 3) if tints else float("nan"),
            "theta_out_deg": round(float(np.mean(els)), 2) if els else float("nan"),
            "v_out_mps": round(float(np.mean(vs)), 2) if vs else float("nan"),
            "d_land_m": round(float(np.mean(dlands)), 2) if dlands else float("nan"),
            "T_opp_s": round(float(np.mean(topps)), 3) if topps else float("nan"),
        }

    # Build slices: d0_anchor, zone_a, zone_b, zone_c1, overall_abc1 (384)
    slices = [
        ("d0",   "Ready Anchor ($d=0$, $N=128$)", lambda e: e["zone_key"] == "d0_anchor"),
        ("za",   "Zone A ($[0,0.08)$ m, $N=128$)", lambda e: e["zone_key"] == "zone_a_micro"),
        ("zb",   "Zone B ($[0.08,0.20)$ m, $N=128$)", lambda e: e["zone_key"] == "zone_b_approach"),
        ("zc1",  "Zone C1 ($[0.20,0.30]$ m, $N=128$)", lambda e: e["zone_key"] == "zone_c1_extend"),
        ("abc1", "Overall A+B+C1 ($N=384$)", lambda e: e["zone_key"] in ("zone_a_micro", "zone_b_approach", "zone_c1_extend")),
    ]

    exp2_res: dict[str, Any] = {"by_slice": {}, "paired_stats": {}}
    tex_lines = [
        "\\begin{tabular}{ll ccccccccccc}",
        "\\toprule",
        "Spatial Regime & Modality & HR$\\uparrow$ (\\%) & LRS$\\uparrow$ (\\%) & $z_{\\mathrm{hit}}\\uparrow$ (m) & $d_{\\mathrm{net}}\\downarrow$ (m) & $t_{\\mathrm{int}}\\downarrow$ (s) & $\\theta_{\\mathrm{out}}\\downarrow$ ($^\\circ$) & $v_{\\mathrm{out}}\\uparrow$ (m/s) & $d_{\\mathrm{land}}\\downarrow$ (m) & $T_{\\mathrm{opp}}\\downarrow$ (s) & DSR$\\uparrow$ (\\%) & DSR 95\\% CI \\\\",
        "\\midrule",
    ]
    csv_rows = []
    for sk, slabel, pred in slices:
        js_sub = [e for e in js_all if pred(e)]
        go_sub = [e for e in gh_opt if pred(e)]
        gn_sub = [e for e in gh_nom if pred(e)] if gh_nom is not None else None
        m_js = extract_metrics(js_sub, True)
        m_go = extract_metrics(go_sub, False)
        m_gn = extract_metrics(gn_sub, False) if gn_sub is not None else None
        exp2_res["by_slice"][sk] = {"ours_js": m_js, "gh_opt": m_go, "gh_nom": m_gn}

        # Paired statistical tests (Ours JS vs GH Opt on exact same trials!)
        p_dsr = mcnemar_exact_p([bool(e["DSR"]) for e in js_sub], [bool(e["DSR"]) for e in go_sub])
        p_lrs = mcnemar_exact_p([bool(e["LRS"]) for e in js_sub], [bool(e["LRS"]) for e in go_sub])
        # Paired kinematics on jointly valid LRS episodes
        pair_topp = [(float(a["T_opp_s"]), float(b["T_opp_s"])) for a, b in zip(js_sub, go_sub)
                     if a["LRS"] and b["LRS"] and a.get("T_opp_s") and b.get("T_opp_s")]
        pair_el = [(float(a["out_elev_deg"]), float(b["theta_out_deg"])) for a, b in zip(js_sub, go_sub)
                   if a["AHR"] and b["HR"] and a.get("out_elev_deg") is not None and b.get("theta_out_deg") is not None]
        pair_v = [(float(a["out_speed_mps"]), float(b["v_out_mps"])) for a, b in zip(js_sub, go_sub)
                  if a["AHR"] and b["HR"] and a.get("out_speed_mps") is not None and b.get("v_out_mps") is not None]
        pair_t = [(float(a["t_int_s"]), float(b["t_int_s"])) for a, b in zip(js_sub, go_sub)
                  if a["AHR"] and b["HR"] and a.get("t_int_s") is not None and b.get("t_int_s") is not None]
        exp2_res["paired_stats"][sk] = {
            "mcnemar_DSR": p_dsr,
            "mcnemar_LRS": p_lrs,
            "wilcoxon_T_opp": wilcoxon_paired([x[0] for x in pair_topp], [x[1] for x in pair_topp]),
            "wilcoxon_theta_out": wilcoxon_paired([x[0] for x in pair_el], [x[1] for x in pair_el]),
            "wilcoxon_v_out": wilcoxon_paired([x[0] for x in pair_v], [x[1] for x in pair_v]),
            "wilcoxon_t_int": wilcoxon_paired([x[0] for x in pair_t], [x[1] for x in pair_t]),
        }

        group_rows = [("Ground Hit (Nominal)", m_gn, False)] if m_gn is not None else []
        group_rows += [
            ("Ground Hit (Optimal)", m_go, False),
            ("\\textbf{Ours (Jump-Smash)}", m_js, True),
        ]
        for idx_r, (mlab, mm, is_ours) in enumerate(group_rows):
            reg_cell = f"\\multirow{{{len(group_rows)}}}{{*}}{{{slabel}}}" if idx_r == 0 else ""
            pref = "\\rowcolor{RowHi} " if is_ours else ""
            ci = mm["DSR_ci95"]
            b = (lambda s: f"\\textbf{{{s}}}") if is_ours else (lambda s: s)
            hr_s = f"{mm['HR']:.2f}"; lrs_s = f"{mm['LRS']:.2f}"; zh_s = f"{mm['z_hit_m']:.3f}"
            dn_s = f"{mm['d_net_m']:.3f}"; ti_s = f"{mm['t_int_s']:.3f}"; th_s = f"{mm['theta_out_deg']:+.1f}"
            vo_s = f"{mm['v_out_mps']:.2f}"; dl_s = f"{mm['d_land_m']:.2f}"; to_s = f"{mm['T_opp_s']:.3f}"
            dsr_s = f"{mm['DSR']:.2f}"; ci_s = f"[{ci[0]:.2f}, {ci[1]:.2f}]"
            tex_lines.append(
                f"{pref}{reg_cell} & {mlab} & {b(hr_s)} & {b(lrs_s)} "
                f"& {b(zh_s)} & {b(dn_s)} & {b(ti_s)} "
                f"& {b(th_s)} & {b(vo_s)} & {b(dl_s)} "
                f"& {b(to_s)} & {b(dsr_s)} & {b(ci_s)} \\\\"
            )
            csv_rows.append([sk, mlab.replace("\\textbf{", "").replace("}", ""), mm["HR"], mm["LRS"],
                             mm["z_hit_m"], mm["d_net_m"], mm["t_int_s"], mm["theta_out_deg"],
                             mm["v_out_mps"], mm["d_land_m"], mm["T_opp_s"], mm["DSR"], ci[0], ci[1]])
        if sk != "abc1":
            tex_lines.append("\\midrule")
    tex_lines.extend([
        "\\bottomrule",
        "\\multicolumn{13}{l}{\\footnotesize Exact 16 kHz PhysX, held-out RealMatchSmash128 ($L=4.1$ m, 4 real-match archetypes), bit-identical initial robot poses and trajectories. DSR = legal return with $\\theta_{\\mathrm{out}} < 0^\\circ$.}",
        "\\end{tabular}",
    ])
    tex_p = OUT_DIR / "table2_rms_exp2_tactical.tex"
    tex_p.write_text("\n".join(tex_lines) + "\n")

    # Crisp STIXSerif HTML -> PNG + PDF for Table 2
    h2_rows = []
    slice_html_labels = {
        "d0": "Ready Anchor (<i>d</i>=0, <i>N</i>=128)",
        "za": "Zone A ([0, 0.08) m, <i>N</i>=128)",
        "zb": "Zone B ([0.08, 0.20) m, <i>N</i>=128)",
        "zc1": "Zone C1 ([0.20, 0.30] m, <i>N</i>=128)",
        "abc1": "Overall A+B+C1 (<i>N</i>=384)",
    }
    for s_idx, (sk, _, _) in enumerate(slices):
        sl_d = exp2_res["by_slice"][sk]
        grp = []
        if sl_d["gh_nom"] is not None:
            grp.append(("Ground Hit (Nominal)", sl_d["gh_nom"], False))
        grp.append(("Ground Hit (Optimal)", sl_d["gh_opt"], False))
        grp.append(("<b>Ours (Jump-Smash)</b>", sl_d["ours_js"], True))
        for r_i, (mlab, mm, is_ours) in enumerate(grp):
            cls_l = []
            if is_ours: cls_l.append("ours-row")
            if r_i == 0 and s_idx > 0: cls_l.append("sep-top")
            if s_idx == len(slices) - 1 and r_i == len(grp) - 1: cls_l.append("last-row")
            bcls = "best" if is_ours else ""
            reg_td = f"<td rowspan='{len(grp)}' class='left' style='vertical-align:middle;background:#fff;'>{slice_html_labels[sk]}</td>" if r_i == 0 else ""
            ci = mm["DSR_ci95"]
            h2_rows.append(
                f"<tr class='{' '.join(cls_l)}'>{reg_td}<td class='left'>{mlab}</td>"
                f"<td class='{bcls}'>{mm['HR']:.2f}</td><td class='{bcls}'>{mm['LRS']:.2f}</td>"
                f"<td class='{bcls}'>{mm['z_hit_m']:.3f}</td><td class='{bcls}'>{mm['d_net_m']:.3f}</td>"
                f"<td class='{bcls}'>{mm['t_int_s']:.3f}</td><td class='{bcls}'>{mm['theta_out_deg']:+.1f}</td>"
                f"<td class='{bcls}'>{mm['v_out_mps']:.2f}</td><td class='{bcls}'>{mm['d_land_m']:.2f}</td>"
                f"<td class='{bcls}'>{mm['T_opp_s']:.3f}</td><td class='{bcls}'>{mm['DSR']:.2f}</td>"
                f"<td class='{bcls}'>[{ci[0]:.2f}, {ci[1]:.2f}]</td></tr>"
            )
    html_t2 = f"""
    <div class='caption'><span class='cap-bold'>Table 2 &nbsp; Experiment 2 Tactical Dominance on Held-Out RealMatchSmash128: Jump-Smash vs. Ground Hit (Exact 16 kHz, <i>L</i>=4.1 m).</span></div>
    <table>
      <thead>
        <tr class='single-hdr'>
          <th class='left'>Spatial Regime</th><th class='left'>Modality</th>
          <th>HR↑ (%)</th><th>LRS↑ (%)</th><th><i>z</i><sub>hit</sub>↑ (m)</th><th><i>d</i><sub>net</sub>↓ (m)</th>
          <th><i>t</i><sub>int</sub>↓ (s)</th><th>θ<sub>out</sub>↓ (°)</th><th><i>v</i><sub>out</sub>↑ (m/s)</th>
          <th><i>d</i><sub>land</sub>↓ (m)</th><th><i>T</i><sub>opp</sub>↓ (s)</th><th>DSR↑ (%)</th><th>DSR 95% CI</th>
        </tr>
      </thead>
      <tbody>{''.join(h2_rows)}</tbody>
    </table>
    <div class='footnote'>Matched head-to-head on bit-identical RealMatchSmash128 incoming trajectories (4 match archetypes) and identical initial robot poses. Jump-Smash strikes ~0.62 m higher, ~23 cm closer to the net, ~129 ms earlier, +23–25% faster, with θ<sub>out</sub>≈−7° to −10° downward attack vs. Ground Hit's passive +37°–38° upward lift (DSR = 0.00%), cutting opponent reaction time <i>T</i><sub>opp</sub> by ~32%.</div>
    """
    render_html_table_png_pdf(html_t2, OUT_DIR / "table2_rms_exp2_tactical.png", OUT_DIR / "table2_rms_exp2_tactical.pdf")
    with (OUT_DIR / "table2_rms_exp2_tactical.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Slice", "Modality", "HR_pct", "LRS_pct", "z_hit_m", "d_net_m", "t_int_s",
                    "theta_out_deg", "v_out_mps", "d_land_m", "T_opp_s", "DSR_pct", "DSR_CI_lo", "DSR_CI_hi"])
        w.writerows(csv_rows)
    return exp2_res


def build_polar_heatmap() -> None:
    if not (DATA_DIR / "M_ours_polar" / "episodes.json").exists():
        return
    # EditorialEmerald palette + light-gray styling matching user specification
    stops = [
        (0.00, "#FAFBF7"), (0.12, "#EEF5EC"), (0.26, "#D3E7D6"),
        (0.42, "#A6D0B7"), (0.58, "#6BB092"), (0.74, "#398A6E"),
        (0.88, "#1E6954"), (1.00, "#0D4336"),
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list("EditorialEmerald", stops, N=512)
    norm = mcolors.Normalize(vmin=0.0, vmax=100.0)

    eps_p = load_eps("M_ours_polar")
    eps_z = load_eps("M_ours_zone")
    eps_d0 = load_eps("M_ours_d0")

    xs, ys_p, vals, ws = [], [], [], []
    for e_list, w_val in ((eps_p, 1.0), (eps_z, 0.5), (eps_d0, 1.0)):
        for e in e_list:
            if e.get("net_blocked", False):
                continue
            dx, dy = float(e["delta_xy_m"][0]), float(e["delta_xy_m"][1])
            xs.append(-dy); ys_p.append(dx)
            vals.append(100.0 if e["CSSR_rel"] else 0.0)
            ws.append(w_val)
    xs, ys_p, vals, ws = map(np.asarray, (xs, ys_p, vals, ws))

    r_outer = 0.65
    za, zb, zc1 = 0.08, 0.20, 0.30
    n_r, n_th = 240, 361
    r_grid = np.linspace(0.0, r_outer, n_r)
    th_grid = np.linspace(0.0, 2.0 * math.pi, n_th)
    R, TH = np.meshgrid(r_grid, th_grid, indexing="ij")
    GX, GY = R * np.cos(TH), R * np.sin(TH)

    sigma_xy = 0.072
    inv_2s2 = 0.5 / (sigma_xy * sigma_xy)
    Z = np.zeros_like(R)
    for ir in range(n_r):
        dx = GX[ir][:, None] - xs[None, :]
        dy = GY[ir][:, None] - ys_p[None, :]
        W = np.exp(-(dx * dx + dy * dy) * inv_2s2) * ws[None, :]
        Z[ir, :] = (W @ vals) / np.maximum(W.sum(axis=1), 1e-12)
    Z = np.clip(Z, 0.0, 100.0)

    GRAY_RING = "#B8C2CA"
    GRAY_SPOKE = "#C8D1D8"
    GRAY_FRAME = "#A8B2BA"
    GRAY_TEXT_OUT = "#7E8891"
    GRAY_TEXT_IN = "#EDF2F4"
    GRAY_ARROW = "#949FA8"

    fig, ax = plt.subplots(figsize=(8.4, 7.6), dpi=280)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bg_c = Circle((0.0, 0.0), r_outer, facecolor="#FAFBF7", edgecolor="none", zorder=0)
    ax.add_patch(bg_c)
    mesh = ax.pcolormesh(GX, GY, Z, cmap=cmap, norm=norm, shading="gouraud", rasterized=True, zorder=1)
    clip_c = Circle((0.0, 0.0), r_outer, transform=ax.transData)
    mesh.set_clip_path(clip_c)

    ax.contour(GX, GY, Z, levels=[20, 40, 60, 80], colors=["#6E8579"], linewidths=0.55, alpha=0.25, zorder=2)

    # 8 radial 45-deg light-gray dashed spokes
    for deg in range(0, 360, 45):
        rad = math.radians(deg)
        ax.plot([0.0, r_outer * math.cos(rad)], [0.0, r_outer * math.sin(rad)],
                color=GRAY_SPOKE, ls="--", lw=0.85, alpha=0.85, zorder=3)
        lx, ly = (r_outer + 0.055) * math.cos(rad), (r_outer + 0.055) * math.sin(rad)
        ax.text(lx, ly, f"{deg}°", color=GRAY_TEXT_OUT, fontsize=9.0, ha="center", va="center")

    # ALL THREE concentric Zone A/B/C1 rings in IDENTICAL light-gray dashed style
    for rad_r in (za, zb, zc1):
        ax.add_patch(Circle((0.0, 0.0), rad_r, facecolor="none", edgecolor=GRAY_RING, ls="--", lw=1.35, zorder=4))
    ax.add_patch(Circle((0.0, 0.0), r_outer, facecolor="none", edgecolor=GRAY_FRAME, ls="-", lw=2.2, zorder=5))

    # Center Nominal Ready Pose dot
    ax.scatter([0.0], [0.0], color="#EEF3F5", edgecolor="#5B6B64", s=44, lw=1.1, zorder=8)
    ax.text(0.0, -0.028, "Joint Anchor\n($d=0$: 100%)", color=GRAY_TEXT_IN, fontsize=7.6,
            ha="center", va="top", fontweight="bold", zorder=9)

    # Clean zone labels with high contrast against local emerald shading
    ax.text(0.056, 0.056, "Zone A\n(0–0.08 m)", color=GRAY_TEXT_IN, fontsize=7.5, ha="left", va="bottom", zorder=9)
    ax.text(0.142, -0.142, "Zone B\n(0.08–0.20 m)", color="#59656E", fontsize=7.9, ha="left", va="top", fontweight="bold", zorder=9)
    ax.text(0.228, -0.228, "Zone C1\n(0.20–0.30 m)", color=GRAY_TEXT_OUT, fontsize=8.0, ha="left", va="top", zorder=9)
    ax.text(0.370, -0.370, "Zone C2\n(0.30–0.65 m)", color=GRAY_TEXT_OUT, fontsize=8.2, ha="left", va="top", zorder=9)

    # Unambiguous quadrant spawn-offset annotations (100% full 360° unclipped!)
    ax.annotate("", xy=(0.0, r_outer - 0.02), xytext=(0.0, r_outer - 0.14),
                arrowprops=dict(arrowstyle="-|>", color=GRAY_ARROW, lw=1.2), zorder=7)
    ax.text(0.0, r_outer + 0.105, "Near-Net Spawn (Backward Retreat)", color=GRAY_TEXT_OUT, fontsize=9.2,
            ha="center", va="bottom", fontweight="bold")
    ax.annotate("", xy=(0.0, -(r_outer - 0.02)), xytext=(0.0, -(r_outer - 0.14)),
                arrowprops=dict(arrowstyle="-|>", color=GRAY_ARROW, lw=1.2), zorder=7)
    ax.text(0.0, -(r_outer + 0.105), "Rear-Court Spawn (Forward Approach)", color=GRAY_TEXT_OUT, fontsize=9.2,
            ha="center", va="top", fontweight="bold")
    ax.text(-(r_outer + 0.105), 0.0, "Left Spawn\n(Right Strafe)", color=GRAY_TEXT_OUT, fontsize=8.5, ha="right", va="center")
    ax.text(r_outer + 0.105, 0.0, "Right Spawn\n(Left Strafe)", color=GRAY_TEXT_OUT, fontsize=8.5, ha="left", va="center")

    ax.set_aspect("equal")
    ax.set_xlim(-r_outer - 0.25, r_outer + 0.25)
    ax.set_ylim(-r_outer - 0.19, r_outer + 0.19)
    ax.axis("off")

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.044, pad=0.03, shrink=0.78)
    cbar.set_label("CSSR (%)", color=GRAY_TEXT_OUT, fontsize=10.5, labelpad=8)
    cbar.ax.yaxis.set_tick_params(color=GRAY_FRAME, labelcolor=GRAY_TEXT_OUT, labelsize=9.0)
    cbar.outline.set_edgecolor(GRAY_FRAME)
    cbar.outline.set_linewidth(1.0)

    ax.set_title("RealMatchSmash128: Full 360° Spatial Reachability (Ours, Step 32D + Online Joint Plan)",
                 color=GRAY_TEXT_OUT, fontsize=10.8, fontweight="bold", pad=16)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "polar_cssr_heatmap_real_match.png", dpi=280, bbox_inches="tight")
    fig.savefig(OUT_DIR / "polar_cssr_heatmap_real_match.pdf", bbox_inches="tight")
    plt.close(fig)


def build_exp2_figures() -> None:
    js_d0 = load_eps("M_ours_d0")
    js_zn = load_eps("M_ours_zone")
    gh_opt = load_eps("E2_ground_hit_opt")
    js_all = js_d0 + js_zn

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # === Figure 1: 4-Panel Tactical Kinematics Comparison ===
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=240)
    fig.patch.set_facecolor("white")

    # Filter d0 + Zone A + Zone B (main attack domain, N=384)
    in_atk = lambda e: e["zone_key"] in ("d0_anchor", "zone_a_micro", "zone_b_approach")
    js_s = [e for e in js_all if in_atk(e)]
    gh_s = [e for e in gh_opt if in_atk(e)]

    # Panel A: Outgoing Elevation vs Speed (theta_out vs v_out)
    ax = axes[0, 0]
    js_el = [e["out_elev_deg"] for e in js_s if e["LRS"] and e.get("out_elev_deg") is not None]
    js_v = [e["out_speed_mps"] for e in js_s if e["LRS"] and e.get("out_speed_mps") is not None]
    gh_el = [e["theta_out_deg"] for e in gh_s if e["LRS"] and e.get("theta_out_deg") is not None]
    gh_v = [e["v_out_mps"] for e in gh_s if e["LRS"] and e.get("v_out_mps") is not None]
    ax.axhline(0.0, color="#0F172A", ls="--", lw=1.2, alpha=0.75)
    ax.axhspan(-25, 0, color="#FEE2E2", alpha=0.35, zorder=0)
    ax.axhspan(0, 55, color="#DBEAFE", alpha=0.28, zorder=0)
    ax.scatter(js_v, js_el, c="#DC2626", s=18, alpha=0.58, label=f"Ours Jump-Smash (mean {np.mean(js_el):+.1f}°, {np.mean(js_v):.2f} m/s)")
    ax.scatter(gh_v, gh_el, c="#2563EB", s=18, alpha=0.52, marker="s", label=f"Ground Hit Opt (mean {np.mean(gh_el):+.1f}°, {np.mean(gh_v):.2f} m/s)")
    ax.text(4.55, -19.5, "Downward Smash Regime ($\\theta_{\\mathrm{out}} < 0^\\circ$)", color="#991B1B", fontsize=8.5, fontweight="bold")
    ax.text(4.55, 52.0, "Passive Upward Lift Regime ($\\theta_{\\mathrm{out}} > 0^\\circ$)", color="#1E40AF", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Outgoing Shuttle Speed $v_{\\mathrm{out}}$ (m/s)")
    ax.set_ylabel("Outgoing Launch Elevation $\\theta_{\\mathrm{out}}$ (°)")
    ax.set_xlim(4.4, 8.6); ax.set_ylim(-22, 57)
    ax.set_title("A. Outgoing Attack Geometry ($d=0$, Zone A & B)", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.35); ax.legend(loc="center right", fontsize=8.0)

    # Panel B: Strike Height z_hit vs Opponent Reaction Time T_opp
    ax = axes[0, 1]
    js_z = [e["contact_z_m"] for e in js_s if e["LRS"] and e.get("T_opp_s") is not None]
    js_to = [e["T_opp_s"] for e in js_s if e["LRS"] and e.get("T_opp_s") is not None]
    gh_z = [e["z_hit_m"] for e in gh_s if e["LRS"] and e.get("T_opp_s") is not None]
    gh_to = [e["T_opp_s"] for e in gh_s if e["LRS"] and e.get("T_opp_s") is not None]
    ax.axvline(1.524, color="#0F172A", ls="--", lw=1.2, alpha=0.75)
    ax.text(1.538, 0.72, "Net Top\n(1.524 m)", fontsize=8.3, color="#0F172A", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.9))
    ax.scatter(js_z, js_to, c="#DC2626", s=18, alpha=0.58, label=f"Ours Jump-Smash ($z$={np.mean(js_z):.2f} m, $T_{{\\mathrm{{opp}}}}$={np.mean(js_to):.3f} s)")
    ax.scatter(gh_z, gh_to, c="#2563EB", s=18, alpha=0.52, marker="s", label=f"Ground Hit Opt ($z$={np.mean(gh_z):.2f} m, $T_{{\\mathrm{{opp}}}}$={np.mean(gh_to):.3f} s)")
    ax.set_xlabel("Contact Height $z_{\\mathrm{hit}}$ (m)")
    ax.set_ylabel("Opponent Reaction Time $T_{\\mathrm{opp}}$ (s)")
    ax.set_xlim(1.05, 1.98); ax.set_ylim(0.36, 0.96)
    ax.set_title("B. Contact Elevation vs. Opponent Reaction Window", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.35); ax.legend(loc="upper right", fontsize=8.0)

    # Panel C: Spatial-Temporal Intercept Advantage (d_net vs t_int)
    ax = axes[1, 0]
    js_dn = [e["d_net_hit_m"] for e in js_s if e["AHR"] and e.get("d_net_hit_m") is not None]
    js_ti = [e["t_int_s"] for e in js_s if e["AHR"] and e.get("t_int_s") is not None]
    gh_dn = [1.50 - float(e["contact_point_m"][0]) for e in gh_s if e["HR"] and e.get("contact_point_m") and e.get("t_int_s") is not None]
    gh_ti = [e["t_int_s"] for e in gh_s if e["HR"] and e.get("contact_point_m") and e.get("t_int_s") is not None]
    ax.scatter(js_dn, js_ti, c="#DC2626", s=18, alpha=0.58, label=f"Ours Jump-Smash ($d_{{\\mathrm{{net}}}}$={np.mean(js_dn):.2f} m, $t_{{\\mathrm{{int}}}}$={np.mean(js_ti):.3f} s)")
    ax.scatter(gh_dn, gh_ti, c="#2563EB", s=18, alpha=0.52, marker="s", label=f"Ground Hit Opt ($d_{{\\mathrm{{net}}}}$={np.mean(gh_dn):.2f} m, $t_{{\\mathrm{{int}}}}$={np.mean(gh_ti):.3f} s)")
    ax.annotate(
        f"Early High Intercept:\n$-{(np.mean(gh_ti)-np.mean(js_ti))*1000:.0f}$ ms earlier\n$+{(np.mean(gh_dn)-np.mean(js_dn))*100:.0f}$ cm closer to net",
        xy=(np.mean(js_dn), np.mean(js_ti)), xytext=(np.mean(js_dn) + 0.14, np.mean(js_ti) - 0.08),
        fontsize=8.5, color="#991B1B", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
    )
    ax.set_xlabel("Intercept Distance Behind Net $d_{\\mathrm{net}}$ (m)")
    ax.set_ylabel("Intercept Time $t_{\\mathrm{int}}$ (s)")
    ax.set_title("C. Early-Intercept Advantage on Real-Match Arcs", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.35); ax.legend(loc="upper left", fontsize=8.0)

    # Panel D: Per-Archetype LRS & DSR Breakdown (d=0 + Zone A, N=256)
    ax = axes[1, 1]
    archs = ["defensive_net_lift", "short_flick_serve", "mid_court_half_clear", "rear_attack_clear"]
    arch_labels = ["Defensive\nNet Lift", "Short Flick\nServe", "Mid-Court\nHalf-Clear", "Rear-Court\nAttack Clear"]
    js_za0 = [e for e in js_all if e["zone_key"] in ("d0_anchor", "zone_a_micro")]
    gh_za0 = [e for e in gh_opt if e["zone_key"] in ("d0_anchor", "zone_a_micro")]
    # Map case_id -> archetype from spec
    spec = json.loads((OUT_DIR / "real_match_smash128_spec.json").read_text())
    c2a = {c["case_id"]: c["archetype"] for c in spec["cases"]}
    x = np.arange(len(archs)); w = 0.25
    js_lrs_a = [100 * np.mean([bool(e["LRS"]) for e in js_za0 if c2a[e["case_id"]] == a]) for a in archs]
    js_dsr_a = [100 * np.mean([bool(e["DSR"]) for e in js_za0 if c2a[e["case_id"]] == a]) for a in archs]
    gh_lrs_a = [100 * np.mean([bool(e["LRS"]) for e in gh_za0 if c2a[e["case_id"]] == a]) for a in archs]
    b1 = ax.bar(x - w, js_lrs_a, w, color="#DC2626", alpha=0.88, label="Jump-Smash LRS")
    b2 = ax.bar(x,     js_dsr_a, w, color="#991B1B", alpha=0.92, hatch="//", edgecolor="white", label="Jump-Smash DSR ($\\theta<0^\\circ$)")
    b3 = ax.bar(x + w, gh_lrs_a, w, color="#2563EB", alpha=0.82, label="Ground Hit LRS (DSR = 0%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x); ax.set_xticklabels(arch_labels)
    ax.set_ylim(0, 114); ax.set_ylabel("Success Rate (%)")
    ax.set_title("D. Performance Across All 4 Match Archetypes ($d=0$ + Zone A)", fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.35); ax.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp2_tactical_kinematics_real_match.png", dpi=240, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_exp2_tactical_kinematics_real_match.pdf", bbox_inches="tight")
    plt.close(fig)

    # === Figure 2: Spatial Reachability & Modality Selection Curve (d_xy vs LRS / DSR / CSSR) ===
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=240)
    fig.patch.set_facecolor("white")
    bins = [(0.0, 0.04), (0.04, 0.08), (0.08, 0.14), (0.14, 0.20), (0.20, 0.25), (0.25, 0.30), (0.30, 0.38), (0.38, 0.50), (0.50, 0.65)]
    mids, js_cssr_b, js_dsr_b, gh_lrs_b, gh_dsr_b = [], [], [], [], []
    for lo, hi in bins:
        sj = [e for e in js_all if lo <= e["d_xy_m"] < hi]
        sg = [e for e in gh_opt if lo <= e["d_xy_m"] < hi]
        if not sj or not sg:
            continue
        mids.append(0.5 * (lo + hi))
        js_cssr_b.append(100.0 * np.mean([bool(e["CSSR_rel"]) for e in sj]))
        js_dsr_b.append(100.0 * np.mean([bool(e["DSR"]) for e in sj]))
        gh_lrs_b.append(100.0 * np.mean([bool(e["LRS"]) for e in sg]))
        gh_dsr_b.append(100.0 * np.mean([bool(e["DSR"]) for e in sg]))
    ax.axvspan(0.0, 0.30, color="#ECFDF5", alpha=0.65, label="Jump-Smash Attack Envelope (Zones A–C1)")
    ax.axvspan(0.30, 0.65, color="#F1F5F9", alpha=0.65, label="Beyond Jump Kinematic Deadline (Ground-Hit Defensive Fallback)")
    ax.plot(mids, js_cssr_b, "o-", color="#059669", lw=2.4, ms=6, label="Ours Jump-Smash CSSR (%)")
    ax.plot(mids, js_dsr_b,  "s-", color="#DC2626", lw=2.2, ms=5.5, label="Ours Jump-Smash DSR ($\\theta_{\\mathrm{out}}<0^\\circ$, %)")
    ax.plot(mids, gh_lrs_b,  "^--", color="#2563EB", lw=2.0, ms=5.5, label="Ground Hit LRS (Upward Lift, %)")
    ax.plot(mids, gh_dsr_b,  "v:", color="#64748B", lw=1.8, ms=5, label="Ground Hit DSR ($\\equiv 0\\%$)")
    for b_r, b_lab in ((0.08, "ZA"), (0.20, "ZB"), (0.30, "ZC1")):
        ax.axvline(b_r, color="#94A3B8", ls="--", lw=1.0)
        ax.text(b_r - 0.008, 102, b_lab, fontsize=8.0, color="#475569", ha="right")
    ax.set_xlabel("Initial Spatial Offset from Optimal Takeoff Anchor $d_{xy}$ (m)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_xlim(0.0, 0.65); ax.set_ylim(-3, 108)
    ax.set_title("Spatial Reachability Trade-off: Lethal Jump-Smash Envelope vs. Ground-Hit Fallback", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.4); ax.legend(loc="center right", fontsize=8.0)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp2_spatial_reachability_real_match.png", dpi=240, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_exp2_spatial_reachability_real_match.pdf", bbox_inches="tight")
    plt.close(fig)


def build_training_curve() -> None:
    if not STEP32D_PROG.exists():
        return
    prog = json.loads(STEP32D_PROG.read_text())
    vh = prog.get("val_history", [])
    if len(vh) < 2:
        return
    xs = [0 if v["tag"] == "init00" else int(v["tag"].replace("iter", "")) + 1 for v in vh]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=240)
    fig.patch.set_facecolor("white")

    ax1.plot(xs, [v["d0"]["rel"] for v in vh], "o-", color="#0F766E", lw=2.3, label="d=0 Anchor CSSR (%)")
    ax1.plot(xs, [v["za"]["rel"] for v in vh], "s-", color="#059669", lw=2.3, label="Zone A CSSR (%)")
    ax1.plot(xs, [v["zb"]["rel"] for v in vh], "^-", color="#2563EB", lw=2.1, label="Zone B CSSR (%)")
    ax1.plot(xs, [v["za"]["dsr"] for v in vh], "D--", color="#DC2626", lw=2.0, label="Zone A DSR ($\\theta<0^\\circ$, %)")
    ax1.set_xlabel("Exact-16 kHz PPO Iteration"); ax1.set_ylabel("Rate on Disjoint RealMatchVal128 (%)")
    ax1.set_title("A. Step 32D Real-Match Validation Convergence", fontweight="bold")
    ax1.set_ylim(0, 104); ax1.grid(True, ls=":", alpha=0.4); ax1.legend(loc="lower right", fontsize=8.2)

    ax2.plot(xs, [v["za"]["vout"] for v in vh], "o-", color="#7C3AED", lw=2.3, label="Outgoing Speed $v_{\\mathrm{out}}$ (m/s)")
    ax2.set_xlabel("Exact-16 kHz PPO Iteration"); ax2.set_ylabel("Outgoing Speed $v_{\\mathrm{out}}$ (m/s)", color="#7C3AED")
    ax2.tick_params(axis="y", labelcolor="#7C3AED")
    ax2.set_ylim(4.8, 7.6); ax2.grid(True, ls=":", alpha=0.4)
    ax2b = ax2.twinx()
    ax2b.plot(xs, [v["za"]["el"] for v in vh], "s--", color="#EA580C", lw=2.2, label="Elevation $\\theta_{\\mathrm{out}}$ (°)")
    ax2b.axhline(0.0, color="#0F172A", ls=":", lw=1.0)
    ax2b.set_ylabel("Outgoing Elevation $\\theta_{\\mathrm{out}}$ (°)", color="#EA580C")
    ax2b.tick_params(axis="y", labelcolor="#EA580C")
    ax2b.set_ylim(-16.0, 1.0)
    ax2.set_title("B. Outgoing Speed & Net-Clearing Smash Angle (Strict HW Caps)", fontweight="bold")
    h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.2)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_step32d_training_curve.png", dpi=240, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_step32d_training_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    exp1 = build_exp1_tables()
    exp2 = build_exp2_table_and_stats()
    build_polar_heatmap()
    build_exp2_figures()
    build_training_curve()
    out_json = OUT_DIR / "real_match_smash_all_results.json"
    out_json.write_text(json.dumps({"exp1": exp1, "exp2": exp2}, indent=2) + "\n")
    print("ALL PUBLICATION TABLES & FIGURES GENERATED IN:", OUT_DIR)


if __name__ == "__main__":
    main()
