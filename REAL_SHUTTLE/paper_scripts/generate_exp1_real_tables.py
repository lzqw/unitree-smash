#!/usr/bin/env python3
"""Generate publication-grade LaTeX tables + matching 300-DPI PNG / vector PDF images for
Exp. 1 (t = 0 simultaneous serve + move, held-out HighClear128, exact PhysX) -- v3 locked contract.

FULLY DATA-DRIVEN: every number, zone bound, sample size, physics rate and caption statistic is read
from the run directories under ``SIM_SRC`` (``summary.json`` + ``episodes.json``).  Run directories that
do not exist yet are skipped gracefully, so the script can be re-run while the suite is still producing.

Outputs (in ``OUT_DIR``):
  table1_exp1_zone_relaxed.{tex,png,pdf}     Main comparison (Relaxed Complete-5)
  table1_exp1_zone_strict.{tex,png,pdf}      Main comparison (Strict Complete-5)
  table2_exp1_ablation.{tex,png,pdf}         Component ablations + exact paired McNemar vs. Ours
  table3_exp1_polar_anisotropy.{tex,png,pdf} polar41 ring x direction CSSR, L-R mirror, front/back
  table4_exp1_version_progression.{tex,png,pdf}  v1 legacy -> v2 -> v3 final
  exp1_zone_relaxed.csv / exp1_zone_strict.csv / exp1_ablation.csv / exp1_polar_anisotropy.csv /
  exp1_version_progression.csv / exp1_sim_mcnemar_summary.json / exp1_paper_all_tables.json

Visual style: steel-blue (#0F5C91) zone super-headers, warm-amber (#C46A00) overall header, booktabs
rules, STIX serif numerals, bold best-per-column, italic d = 0 anchor reference row.
"""
from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops
from scipy.stats import binomtest

SIM_SRC = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.1/data")
VERSION_SRCS = [  # Table 4: Legacy low-drag -> Real feathered shuttlecock (L=4.1 m) zero-shot -> Step 32B adapted
    ("Low-Drag Ref (k=0.025/m)", Path("/home/autodrive/LZQW/EXP.1/results_sim_highclear_v3")),
    ("Real Shuttle L=4.1 m (Final)", SIM_SRC),
]
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.1")
FONT_DIR = Path("/home/autodrive/anaconda3/envs/jax/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf")

# Contract metadata (not results): nominal calibrated USD mass of the Go2+PiPER platform.
NOMINAL_MASS_KG = 21.4696

BLUE_HEX = "#0F5C91"
AMBER_HEX = "#C46A00"

ZONE_KEYS = ("zone_a_micro", "zone_b_approach", "zone_c1_extend", "zone_c2_outer")
ABC1_KEYS = ZONE_KEYS[:3]
ZONE_SHORT = {"zone_a_micro": "A", "zone_b_approach": "B", "zone_c1_extend": "C1", "zone_c2_outer": "C2"}
OURS_KEY = "M_ours_sim"
ANCHOR_KEY = "M0_d0_anchor"
POLAR_KEY = "polar41_ours_sim"

# Table 1 rows (baselines first, Ours last).  Names are descriptive labels only.
MAIN_SPECS = [
    ("M_static_jump", "Static Jump (No-Move)", "Static Jump (No-Move)"),
    ("M_vendor_walk", "15 kg Vendor Walk + Fast Bridge", r"15\,kg Vendor Walk + Fast Bridge"),
    ("M_no_bridge", "Walk-Stop Direct (No Bridge)", "Walk-Stop Direct (No Bridge)"),
    ("M_m5_2s_bridge", "Prior Sequential 2.0 s Bridge (M5)", r"Prior Sequential 2.0\,s Bridge (M5)"),
    ("M_step29d_unadapted", "Unadapted Step 29D + Fast Bridge", "Unadapted Step 29D + Fast Bridge"),
    (OURS_KEY, None, None),  # name generated from the actor checkpoint
]
ABLATION_KEYS = ["M_ours_vertical", "M_ours_single_gain", "M_ours_no_downaim", "M_step31v_unadapted", "M_step29d_unadapted", "M_ours_v1_stack"]

WARNINGS: list[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"[WARN] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def f2(v: float | None, nd: int = 2) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def fmt_ci(ci: list[float] | tuple[float, float] | None, nd: int = 2) -> str:
    return "—" if ci is None else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def fmt_b(x: float) -> str:  # bound formatting: 0 -> "0", 0.06 -> "0.06"
    return "0" if abs(x) < 1e-12 else f"{x:.2f}"


def fmt_p_tex(p: float | None) -> str:
    if p is None:
        return "---"
    if p >= 0.001:
        s = f"{p:.3f}"
        return s + (" (ns)" if p >= 0.05 else "")
    e = int(math.floor(math.log10(max(p, 1e-300))))
    return f"${p / 10.0 ** e:.2f}\\times 10^{{{e}}}$"


def fmt_p_html(p: float | None) -> str:
    if p is None:
        return "—"
    if p >= 0.001:
        s = f"{p:.3f}"
        return s + (" (ns)" if p >= 0.05 else "")
    e = int(math.floor(math.log10(max(p, 1e-300))))
    return f"{p / 10.0 ** e:.2f}&times;10<sup>&minus;{abs(e)}</sup>"


def fmt_signed(v: float | None, nd: int = 1) -> str:
    if v is None:
        return "—"
    return ("+" if v > 0 else ("&minus;" if v < 0 else "&plusmn;")) + f"{abs(v):.{nd}f}"


def fmt_signed_tex(v: float | None, nd: int = 1) -> str:
    if v is None:
        return "---"
    return ("$+$" if v > 0 else ("$-$" if v < 0 else "$\\pm$")) + f"{abs(v):.{nd}f}"


def html_to_tex(s: str) -> str:
    """Minimal converter for the generated caption/footnote HTML fragments."""
    rep = [
        ("<i>N</i>", "$N$"), ("<i>d</i>", "$d$"), ("<i>t</i>", "$t$"), ("<i>p</i>", "$p$"), ("<i>r</i>", "$r$"),
        ("<i>x</i>", "$x$"), ("<b>", "\\textbf{"), ("</b>", "}"), ("<i>", "\\textit{"), ("</i>", "}"),
        ("<sub>", "$_{\\mathrm{"), ("</sub>", "}}$"), ("<sup>", "$^{"), ("</sup>", "}$"),
        ("&times;", "$\\times$"), ("&minus;", "-"), ("&plusmn;", "$\\pm$"), ("&le;", "$\\le$"), ("&ge;", "$\\ge$"),
        ("&gt;", "$>$"), ("&lt;", "$<$"), ("&rarr;", "$\\rightarrow$"), ("&deg;", "$^\\circ$"), ("&Delta;", "$\\Delta$"),
        ("&phi;", "$\\phi$"), ("&isin;", "$\\in$"), ("&nbsp;", "~"), ("&ndash;", "--"), ("&mdash;", "---"),
        ("—", "---"), ("–", "--"), ("%", "\\%"), ("&amp;", "\\&"),
    ]
    for a, b in rep:
        s = s.replace(a, b)
    return s


def cls_attr(classes: list[str] | str) -> str:
    s = " ".join(c for c in classes if c) if isinstance(classes, list) else classes.strip()
    return f' class="{s}"' if s else ""


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(100 * max(0.0, c - h), 2), round(100 * min(1.0, c + h), 2))


def step_name(ckpt: str | None) -> str:
    if not ckpt:
        return "—"
    m = re.search(r"step(\d+)([a-z]*)", Path(ckpt).name, re.I)
    return f"Step {m.group(1)}{m.group(2).upper()}" if m else Path(ckpt).stem


def ckpt_short(ckpt: str | None) -> str:
    if not ckpt:
        return "loco_v3"
    s = Path(ckpt).stem
    s = re.sub(r"^step\d+[a-z]*_", "", s)
    s = re.sub(r"_(champion|sim2real)$", "", s)
    return s


# ---------------------------------------------------------------------------
# HTML / rendering pipeline (unchanged style)
# ---------------------------------------------------------------------------

def base_html_css() -> str:
    return f"""
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneral.ttf') format('truetype'); font-weight: 400; font-style: normal; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralBol.ttf') format('truetype'); font-weight: 700; font-style: normal; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralItalic.ttf') format('truetype'); font-weight: 400; font-style: italic; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralBolIta.ttf') format('truetype'); font-weight: 700; font-style: italic; }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ background: #ffffff; color: #111111; font-family: 'STIXSerif', 'Liberation Serif', serif;
      -webkit-font-smoothing: antialiased; text-rendering: geometricPrecision; }}
    .wrap {{ display: inline-block; padding: 20px 24px 18px 24px; background: #ffffff; }}
    .tbl-container {{ display: inline-flex; flex-direction: column; align-items: stretch; }}
    .caption {{ text-align: center; font-size: 13.0px; line-height: 1.42; margin-bottom: 8px; color: #111111;
      width: 0; min-width: 100%; }}
    .cap-bold {{ font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 12.1px; letter-spacing: -0.01em; }}
    .cap-roman {{ font-family: 'STIXSerif', serif; font-weight: 400; font-size: 13.0px; }}
    table {{ border-collapse: separate; border-spacing: 0; font-size: 12.5px; line-height: 1.32; color: #111111;
      font-variant-numeric: tabular-nums; width: 100%; }}
    thead tr.super th {{ border-top: 1.2px solid #222222; padding: 6px 6px 4px 6px;
      font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 11.4px;
      text-align: center; white-space: nowrap; position: relative; }}
    thead tr.super th.method-th {{ font-family: 'STIXSerif', serif; font-weight: 400; font-size: 12.6px; text-align: left;
      vertical-align: middle; padding: 6px 12px 5px 4px; border-bottom: 0.7px solid #333333; }}
    thead tr.super th.grp-blue {{ color: {BLUE_HEX}; }}
    thead tr.super th.grp-amber {{ color: {AMBER_HEX}; }}
    thead tr.super th.has-cmid::after {{ content: ""; position: absolute; left: 5px; right: 5px; bottom: 0; height: 0.65px; background: #444444; }}
    thead tr.sub th {{ padding: 4px 5.5px 5px 5.5px; font-family: 'STIXSerif', serif; font-weight: 400; font-size: 11.8px;
      text-align: center; white-space: nowrap; border-bottom: 0.7px solid #333333; }}
    thead tr.sub th.grp-start, tbody td.grp-start {{ padding-left: 10px; }}
    thead tr.sub th.grp-end, tbody td.grp-end {{ padding-right: 10px; }}
    .arr {{ font-family: 'STIXSerif', 'DejaVu Sans', sans-serif; font-size: 10.6px; margin-left: 0.5px; }}
    tbody td {{ padding: 3.6px 5.5px; text-align: center; white-space: nowrap; font-family: 'STIXSerif', serif; font-size: 12.4px; }}
    tbody td.method-td {{ text-align: left; padding-left: 4px; padding-right: 12px; }}
    tbody td.muted {{ color: #8B939B; font-style: italic; font-size: 11.5px; }}
    tbody tr.first-body td {{ padding-top: 6px; }}
    tbody tr.ours-row td {{ padding-bottom: 5.5px; background: #F3F8F6; }}
    tbody tr.ours-row td.method-td {{ font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 11.5px; }}
    tbody td.best {{ font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 11.2px; }}
    tbody tr.ref-first td {{ border-top: 0.65px solid #555555; padding-top: 5.5px; }}
    tbody tr.ref-row td {{ font-style: italic; color: #444444; font-size: 12.0px; }}
    tbody tr.last-row td {{ border-bottom: 1.2px solid #222222; padding-bottom: 6px; }}
    .footnote {{ margin-top: 6px; font-size: 10.6px; line-height: 1.40; color: #444444; text-align: left;
      font-family: 'STIXSerif', serif; width: 0; min-width: 100%; }}
    """


def render_html_to_png_and_pdf(html: str, png_path: Path, pdf_path: Path, width_px: int = 2400, height_px: int = 1100) -> None:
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
            if bbox[2] >= im.width - 2 or bbox[3] >= im.height - 2:
                warn(f"{png_path.name}: content touches the render window edge (possible clipping)")
            pad_x, pad_y = 64, 52
            im = im.crop((max(0, bbox[0] - pad_x), max(0, bbox[1] - pad_y),
                          min(im.width, bbox[2] + pad_x), min(im.height, bbox[3] + pad_y)))
        im.save(png_path, dpi=(300, 300))
        w_in = (im.width / 4.0) / 96.0 + 0.08
        h_in = (im.height / 4.0) / 96.0 + 0.08
        pdf_html = html.replace(
            "</style>", f"@page {{ size: {w_in:.3f}in {h_in:.3f}in; margin: 0; }} .wrap {{ padding: 14px 16px; }}</style>")
        pdf_html_file = Path(td) / "table_pdf.html"
        pdf_html_file.write_text(pdf_html, encoding="utf-8")
        subprocess.run(
            ["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf_path}", f"file://{pdf_html_file}"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


# ---------------------------------------------------------------------------
# Generic table model -> HTML + LaTeX
# ---------------------------------------------------------------------------

@dataclass
class Col:
    html: str
    tex: str
    better: str | None = "max"  # "max" | "min" | None (no bolding)


@dataclass
class Group:
    html: str
    tex: str
    color: str  # "blue" | "amber"
    cols: list[Col]


@dataclass
class Row:
    name_html: str
    name_tex: str
    cells: list[tuple[str, str, float | None]]  # (html, tex, numeric value for best-detection)
    kind: str = "normal"  # normal | ours | ref
    sep_before: bool = False


@dataclass
class Table:
    number: str
    title_html: str
    text_html: str
    label: str
    method_header: str
    groups: list[Group]
    rows: list[Row]
    footnote_html: str = ""
    extra_left: list[tuple[str, str]] = field(default_factory=list)  # unused hook


def table_best(tbl: Table) -> list[float | None]:
    cols = [c for g in tbl.groups for c in g.cols]
    best: list[float | None] = []
    for j, c in enumerate(cols):
        vals = [r.cells[j][2] for r in tbl.rows if r.kind != "ref" and r.cells[j][2] is not None]
        if c.better is None or len(vals) < 2:
            best.append(None)
            continue
        b = max(vals) if c.better == "max" else min(vals)
        # do not bold a column where all rows tie
        best.append(None if all(abs(v - b) < 1e-9 for v in vals) else b)
    return best


def render_table_html(tbl: Table) -> str:
    best = table_best(tbl)
    sup = [f'<th rowspan="2" class="method-th">{tbl.method_header}</th>']
    sub = []
    for g in tbl.groups:
        sup.append(f'<th colspan="{len(g.cols)}" class="grp-{g.color} has-cmid">{g.html}</th>')
        for i, c in enumerate(g.cols):
            cl = [("grp-start" if i == 0 else ""), ("grp-end" if i == len(g.cols) - 1 else "")]
            sub.append(f"<th{cls_attr(cl)}>{c.html}</th>")
    trs = []
    for ri, r in enumerate(tbl.rows):
        tc = ["first-body" if ri == 0 else "", "ours-row" if r.kind == "ours" else "",
              "ref-row" if r.kind == "ref" else "", "ref-first" if r.sep_before else "",
              "last-row" if ri == len(tbl.rows) - 1 else ""]
        tds = [f'<td class="method-td">{r.name_html}</td>']
        j = 0
        for g in tbl.groups:
            for i, _ in enumerate(g.cols):
                h, _t, v = r.cells[j]
                cl = [("grp-start" if i == 0 else ""), ("grp-end" if i == len(g.cols) - 1 else "")]
                if r.kind != "ref" and best[j] is not None and v is not None and abs(v - best[j]) < 1e-9:
                    cl.append("best")
                if h in ("—", "Net", "n/a"):
                    cl.append("muted")
                tds.append(f"<td{cls_attr(cl)}>{h}</td>")
                j += 1
        trs.append(f"<tr{cls_attr(tc)}>{''.join(tds)}</tr>")
    foot = f'<div class="footnote">{tbl.footnote_html}</div>' if tbl.footnote_html else ""
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{base_html_css()}</style></head>
<body><div class="wrap"><div class="tbl-container">
  <div class="caption"><span class="cap-bold">Table {tbl.number}&nbsp;&nbsp;{tbl.title_html}</span>&nbsp;&nbsp;<span class="cap-roman">{tbl.text_html}</span></div>
  <table>
    <thead><tr class="super">{''.join(sup)}</tr><tr class="sub">{''.join(sub)}</tr></thead>
    <tbody>{''.join(trs)}</tbody>
  </table>
  {foot}
</div></div></body></html>"""


def render_table_tex(tbl: Table) -> str:
    best = table_best(tbl)
    ncol = sum(len(g.cols) for g in tbl.groups)
    lines = [
        "% Auto-generated by generate_exp1_simultaneous_tables.py -- do not edit by hand.",
        "% Required packages: \\usepackage{booktabs, multirow, xcolor, array, graphicx}",
        "% \\definecolor{ZoneBlue}{RGB}{15,92,145}  \\definecolor{SummaryAmber}{RGB}{196,106,0}",
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{\textbf{{\textsf{{{html_to_tex(tbl.title_html)}}}}}\quad {html_to_tex(tbl.text_html)}}}",
        rf"\label{{{tbl.label}}}",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{1.16}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{@{{}}l{'c' * ncol}@{{}}}}",
        r"\toprule",
    ]
    hdr = [rf"\multirow{{2}}{{*}}{{\rule{{0pt}}{{2.4ex}}{html_to_tex(tbl.method_header)}}}"]
    cmid = []
    c0 = 2
    for g in tbl.groups:
        colr = "ZoneBlue" if g.color == "blue" else "SummaryAmber"
        hdr.append(rf"\multicolumn{{{len(g.cols)}}}{{c}}{{\textcolor{{{colr}}}{{\textsf{{\textbf{{{g.tex}}}}}}}}}")
        cmid.append(rf"\cmidrule(lr){{{c0}-{c0 + len(g.cols) - 1}}}")
        c0 += len(g.cols)
    lines.append(" & ".join(hdr) + r" \\")
    lines.append(" ".join(cmid))
    lines.append(" & " + " & ".join(c.tex for g in tbl.groups for c in g.cols) + r" \\")
    lines.append(r"\midrule")
    for r in tbl.rows:
        if r.sep_before:
            lines.append(r"\midrule")
        cells = []
        for j, (_h, t, v) in enumerate(r.cells):
            if r.kind == "ref":
                cells.append(rf"\textit{{{t}}}" if t != "---" else t)
            elif best[j] is not None and v is not None and abs(v - best[j]) < 1e-9:
                cells.append(rf"\textbf{{{t}}}")
            else:
                cells.append(t)
        name = rf"\textbf{{{r.name_tex}}}" if r.kind == "ours" else (rf"\textit{{{r.name_tex}}}" if r.kind == "ref" else r.name_tex)
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}"]
    if tbl.footnote_html:
        lines += [r"\par\vspace{3pt}", r"\begin{minipage}{\textwidth}\footnotesize " + html_to_tex(tbl.footnote_html) + r"\end{minipage}"]
    lines.append(r"\end{table*}")
    return "\n".join(lines) + "\n"


def emit_table(tbl: Table, stem: str) -> list[Path]:
    (OUT_DIR / f"{stem}.tex").write_text(render_table_tex(tbl), encoding="utf-8")
    render_html_to_png_and_pdf(render_table_html(tbl), OUT_DIR / f"{stem}.png", OUT_DIR / f"{stem}.pdf")
    return [OUT_DIR / f"{stem}.{e}" for e in ("tex", "png", "pdf")]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_run(src: Path, key: str) -> dict[str, Any] | None:
    d = src / key
    sp, ep = d / "summary.json", d / "episodes.json"
    if not (sp.is_file() and ep.is_file()):
        return None
    try:
        s = json.loads(sp.read_text())
        e = json.loads(ep.read_text())["episodes"]
    except Exception as exc:  # partially written file
        warn(f"{d}: unreadable ({exc}); skipped")
        return None
    return {"key": key, "dir": str(d), "summary": s, "episodes": e}


def blk_stats(blk: dict[str, Any] | None) -> dict[str, Any] | None:
    if not blk:
        return None
    out: dict[str, Any] = {"n": blk["n"]}
    for mk in ("AHR", "TSR_rel", "TSR_str", "SRR_rel", "SRR_str", "CSSR_rel", "CSSR_str", "LRS", "bms_safe"):
        if mk in blk:
            out[mk] = blk[mk]["pct"]
            out[mk + "_k"] = blk[mk]["k"]
            out[mk + "_ci"] = blk[mk]["ci95"]
    for mk in ("body_falls", "robot_net_faults", "shuttle_net_hits", "aborted_unreachable"):
        out[mk] = blk.get(mk)
    return out


def ep_stats(eps: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(eps)
    out: dict[str, Any] = {"n": n}
    for mk in ("AHR", "TSR_rel", "TSR_str", "SRR_rel", "SRR_str", "CSSR_rel", "CSSR_str", "LRS", "bms_safe"):
        k = sum(1 for e in eps if e.get(mk))
        out[mk] = round(100.0 * k / n, 2) if n else 0.0
        out[mk + "_k"] = k
        out[mk + "_ci"] = list(wilson(k, n))
    out["body_falls"] = sum(1 for e in eps if e.get("body_landing"))
    out["robot_net_faults"] = sum(1 for e in eps if e.get("robot_net_fault"))
    out["shuttle_net_hits"] = sum(1 for e in eps if e.get("shuttle_net_contact"))
    out["aborted_unreachable"] = sum(1 for e in eps if e.get("handoff_mode") == "aborted_unreachable")
    return out


def process_zone_run(run: dict[str, Any]) -> dict[str, Any]:
    s, eps = run["summary"], run["episodes"]
    zones = {}
    for zk in ZONE_KEYS:
        z_eps = [e for e in eps if e["zone_key"] == zk]
        st = blk_stats(s.get("by_zone", {}).get(zk)) if s.get("by_zone") else None
        if st is None and z_eps:
            st = ep_stats(z_eps)
        if st is not None:
            chk = ep_stats(z_eps)
            if chk["n"] and (chk["CSSR_rel_k"] != st.get("CSSR_rel_k") or chk["n"] != st["n"]):
                warn(f"{run['key']} {zk}: summary/episodes mismatch (summary k={st.get('CSSR_rel_k')}/{st['n']}, episodes k={chk['CSSR_rel_k']}/{chk['n']})")
        zones[zk] = st
    abc_eps = [e for e in eps if e["zone_key"] in ABC1_KEYS]
    ov = blk_stats(s.get("overall_abc1_384")) or (ep_stats(abc_eps) if abc_eps else None)
    ov_all = blk_stats(s.get("overall_all")) or ep_stats(eps)
    return {
        "key": run["key"], "dir": run["dir"], "zones": zones, "overall": ov, "overall_all": ov_all,
        "meta": {k: s.get(k) for k in ("mode", "method", "actor_ckpt", "bridge_ckpt", "loco_ckpt", "zone_bounds_m",
                                        "oblique_gain", "contact_normal_pitch_rad", "near_gain_radius_m",
                                        "physics_dt_s", "physx_mass_kg", "d_abort_m", "obs_delay_s", "anchor_xy_m",
                                        "serve_set", "wall_s")},
        "_eps": eps,
    }


def zone_bounds_of(run: dict[str, Any]) -> tuple[float, float, float, float] | None:
    zb = run["meta"].get("zone_bounds_m")
    if zb:
        return tuple(float(x) for x in zb)  # type: ignore[return-value]
    # Legacy runs: parse numbers from the per-episode zone labels written by the runner.
    lab = {}
    for e in run["_eps"]:
        lab.setdefault(e["zone_key"], e.get("zone_label", ""))
    try:
        nums = {zk: [float(x) for x in re.findall(r"\d+\.\d+|\d+", lab[zk].split("(", 1)[1])] for zk in ZONE_KEYS if zk in lab}
        a = nums["zone_a_micro"][-1]
        b = nums["zone_b_approach"][-1]
        c1 = nums["zone_c1_extend"][-1]
        c2 = nums["zone_c2_outer"][-1] if "zone_c2_outer" in nums else float("nan")
        return (a, b, c1, c2)
    except Exception:
        return None


def zone_label(zk: str, zb: tuple[float, float, float, float], fmt: str = "html") -> str:
    a, b, c1, c2 = zb
    lo, hi, lb, rb = {"zone_a_micro": (0.0, a, "[", ")"), "zone_b_approach": (a, b, "[", ")"),
                      "zone_c1_extend": (b, c1, "[", "]"), "zone_c2_outer": (c1, c2, "(", "]")}[zk]
    name = f"Zone {ZONE_SHORT[zk]}"
    if fmt == "tex":
        return rf"{name} (${lb}{fmt_b(lo)},\,{fmt_b(hi)}{rb}\,\mathrm{{m}}$)"
    return f"{name} ({lb}{fmt_b(lo)}, {fmt_b(hi)}{rb} m)"


def mcnemar(ours_eps: list[dict[str, Any]], base_eps: list[dict[str, Any]], metric: str, zones=ABC1_KEYS) -> dict[str, Any] | None:
    o = {e["trial_global_idx"]: e for e in ours_eps if e["zone_key"] in zones}
    x = {e["trial_global_idx"]: e for e in base_eps if e["zone_key"] in zones}
    common = sorted(set(o) & set(x))
    if not common:
        return None
    mism = sum(1 for i in common if o[i]["case_id"] != x[i]["case_id"] or abs(float(o[i]["d_xy_m"]) - float(x[i]["d_xy_m"])) > 1e-6)
    b = sum(1 for i in common if o[i][metric] and not x[i][metric])
    c = sum(1 for i in common if not o[i][metric] and x[i][metric])
    p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    return {"n_pairs": len(common), "pair_mismatch": mism, "b_ours_only": b, "c_base_only": c,
            "delta_pp": round(100.0 * (b - c) / len(common), 2), "p": p}


# ---------------------------------------------------------------------------
# Context (data-driven caption facts)
# ---------------------------------------------------------------------------

def contract_facts(ours: dict[str, Any]) -> dict[str, Any]:
    m = ours["meta"]
    eps = ours["_eps"]
    ft = [e["flight_time_s"] for e in eps if e.get("flight_time_s") is not None]
    dt = float(m.get("physics_dt_s") or 0.0)
    return {
        "khz": f"{1.0 / dt / 1000.0:.0f}" if dt else "?",
        "dt": dt,
        "mass": NOMINAL_MASS_KG,
        "physx_mass": m.get("physx_mass_kg"),
        "d_abort": float(m.get("d_abort_m") or 0.35),
        "obs_delay": float(m.get("obs_delay_s") or 0.04),
        "tflight": (min(ft), max(ft)) if ft else None,
        "n_zone": ours["zones"]["zone_a_micro"]["n"] if ours["zones"].get("zone_a_micro") else None,
        "n_abc1": ours["overall"]["n"] if ours["overall"] else None,
        "actor": step_name(m.get("actor_ckpt")),
    }


# ---------------------------------------------------------------------------
# TABLE 1
# ---------------------------------------------------------------------------

def build_table1(mode: str, rows: list[dict[str, Any]], anchor: dict[str, Any] | None, zb, facts, mc: dict[str, Any]) -> Table:
    tsr, srr, cssr = f"TSR_{mode}", f"SRR_{mode}", f"CSSR_{mode}"
    arr = '<span class="arr">&uarr;</span>'
    sub4 = [Col(f"AHR{arr}", r"AHR$\uparrow$"), Col(f"TSR{arr}", r"TSR$\uparrow$"),
            Col(f"SRR{arr}", r"SRR$\uparrow$"), Col(f"CSSR{arr}", r"CSSR$\uparrow$")]
    n_abc = facts["n_abc1"]
    groups = [Group(zone_label(zk, zb), r"\textsf{" + zone_label(zk, zb, "tex") + "}", "blue", [Col(c.html, c.tex) for c in sub4]) for zk in ABC1_KEYS]
    groups.append(Group(f"Zone C2 ({fmt_b(zb[2])}–{fmt_b(zb[3])} m)", rf"C2 (${fmt_b(zb[2])}$--${fmt_b(zb[3])}\,\mathrm{{m}}$)", "blue", [Col(f"CSSR{arr}", r"CSSR$\uparrow$")]))
    groups.append(Group(f"Overall A+B+C1 (N={n_abc})", rf"Overall A+B+C1 ($N{{=}}{n_abc}$)", "amber",
                        [Col(c.html, c.tex) for c in sub4] + [Col("95% CI", r"95\% CI", None)]))
    out_rows: list[Row] = []
    for r in rows:
        cells = []
        for zk in ABC1_KEYS:
            z = r["zones"].get(zk)
            for mk in ("AHR", tsr, srr, cssr):
                v = z[mk] if z else None
                cells.append((f2(v), f2(v).replace("—", "---"), v))
        z2 = r["zones"].get("zone_c2_outer")
        v = z2[cssr] if z2 else None
        cells.append((f2(v), f2(v).replace("—", "---"), v))
        ov = r["overall"]
        for mk in ("AHR", tsr, srr, cssr):
            cells.append((f2(ov[mk]), f2(ov[mk]), ov[mk]))
        cells.append((fmt_ci(ov[f"{cssr}_ci"]), fmt_ci(ov[f"{cssr}_ci"]), None))
        out_rows.append(Row(r["html_name"], r["tex_name"], cells, "ours" if r["key"] == OURS_KEY else "normal"))
    if anchor:
        ov0 = anchor["overall_all"]
        cells = [("—", "---", None)] * 13
        for mk in ("AHR", tsr, srr, cssr):
            cells.append((f2(ov0[mk]), f2(ov0[mk]), ov0[mk]))
        cells.append((fmt_ci(ov0[f"{cssr}_ci"]), fmt_ci(ov0[f"{cssr}_ci"]), None))
        out_rows.append(Row(f"Ours Anchor Reference (<i>d</i> = 0, <i>N</i> = {ov0['n']})",
                            rf"Ours Anchor Reference ($d{{=}}0$, $N{{=}}{ov0['n']}$)", cells, "ref", sep_before=True))

    label = "Relaxed" if mode == "rel" else "Strict"
    title = (f"({label}) Simultaneous <i>t</i> = 0 Serve &amp; Move Jump-Smash on Held-Out Real-Shuttle128 (L = 4.1 m, k = 0.244/m) "
             f"({label} Complete-5, %, exact {facts['khz']} kHz PhysX).")
    text = f"<b>Bold</b>: best per column; italic row: <i>d</i> = 0 anchor on identical serves."
    # Data-driven footnote
    ours = next((r for r in rows if r["key"] == OURS_KEY), None)
    parts = []
    tf = facts["tflight"]
    parts.append(
        f"Real feathered badminton shuttlecock (<i>m</i> = 5.2 g, <i>L</i> = 4.1 m, <i>k</i> = 0.2439 m<sup>&minus;1</sup>, <i>v</i><sub>T</sub> = 6.34 m/s). All metrics (%) at exact {facts['khz']} kHz PhysX (<i>dt</i> = {facts['dt'] * 1e6:.2f} &micro;s) on the {facts['mass']:.4f} kg Go2+PiPER; "
        f"ball launch and robot motion both start at <i>t</i> = 0 from rest"
        + (f" (<i>T</i><sub>flight</sub> &isin; [{tf[0]:.2f}, {tf[1]:.2f}] s)" if tf else "")
        + f"; {facts['obs_delay']:.2f} s causal observation delay; unreachable trials are safely aborted "
        f"(<i>d</i><sub>abort</sub> = {facts['d_abort']:.2f} m) and kept in the denominator. "
        f"<i>N</i> = {facts['n_zone']} serves per zone.")
    if ours:
        zs = [ours["zones"][zk][cssr] for zk in ZONE_KEYS if ours["zones"].get(zk)]
        falls = sum((ours["zones"][zk]["body_falls"] or 0) for zk in ABC1_KEYS)
        ov = ours["overall"]
        parts.append(
            f"Ours ({facts['actor']}) reaches {' / '.join(f'{v:.2f}%' for v in zs)} in Zones A / B / C1 / C2 and "
            f"<b>{ov[cssr]:.2f}%</b> {fmt_ci(ov[f'{cssr}_ci'])} over A+B+C1, with {falls} body falls in A+B+C1 and "
            f"{ours['overall_all']['bms_safe']:.1f}% BMS-safe episodes (<i>N</i> = {ours['overall_all']['n']}).")
        others = [r for r in rows if r["key"] != OURS_KEY]
        if others:
            bb = max(others, key=lambda r: r["overall"][cssr])
            m = mc.get(bb["key"], {}).get(cssr)
            parts.append(f"Strongest baseline: {bb['html_name']} at {bb['overall'][cssr]:.2f}%"
                         + (f" (exact paired McNemar <i>p</i> = {fmt_p_html(m['p'])})." if m else "."))
        if anchor:
            parts.append(f"Anchor (<i>d</i> = 0): {anchor['overall_all'][cssr]:.2f}%.")
    return Table("1", title, text, f"tab:exp1_sim_zone_{'relaxed' if mode == 'rel' else 'strict'}", "Method",
                 groups, out_rows, " ".join(parts))


# ---------------------------------------------------------------------------
# TABLE 2 (ablations)
# ---------------------------------------------------------------------------

def ablation_name(run: dict[str, Any], ours: dict[str, Any]) -> tuple[str, str]:
    k, m, mo = run["key"], run["meta"], ours["meta"]
    if k == OURS_KEY:
        n = f"Ours full ({step_name(m['actor_ckpt'])})"
        return n, n
    if k == "M_ours_vertical":
        n = f"Vertical-only jump (oblique gain {m.get('oblique_gain', 0) or 0:.2f})"
        return n, n
    if k == "M_ours_no_downaim":
        return ("No aero timing & pitch calibration (0 ms, 0 rad)", r"No aero timing \& pitch calibration ($0\,$ms, $0\,$rad)")
    if k == "M_step31v_unadapted":
        return ("Legacy low-drag actor zero-shot (Step 31V)", "Legacy low-drag actor zero-shot (Step 31V)")
    if k == "M_ours_single_gain":
        r = m.get("near_gain_radius_m") or 0.0
        return (f"Single-regime gain (near radius {r:.3f} m)", f"Single-regime gain (near radius ${r:.3f}$\\,m)")
    if k == "M_ours_v1_stack":
        n = f"v1 stack ({ckpt_short(m.get('loco_ckpt'))} + {ckpt_short(m.get('bridge_ckpt'))})".replace("_", " ")
        return n, n
    if k == "M_step29d_unadapted":
        n = f"Unadapted actor ({step_name(m.get('actor_ckpt'))})"
        return n, n
    return k, k.replace("_", r"\_")


def build_table2(ours: dict[str, Any], abl: list[dict[str, Any]], zb, facts, mc_abl: dict[str, Any]) -> Table:
    arr_u, arr_d = '<span class="arr">&uarr;</span>', '<span class="arr">&darr;</span>'
    groups = [
        Group("Per-Zone CSSR<sub>rel</sub> (%)", r"Per-Zone $\mathrm{CSSR}_{\mathrm{rel}}$ (\%)", "blue",
              [Col(f"A{arr_u}", r"A$\uparrow$"), Col(f"B{arr_u}", r"B$\uparrow$"), Col(f"C1{arr_u}", r"C1$\uparrow$"), Col(f"C2{arr_u}", r"C2$\uparrow$")]),
        Group(f"Overall A+B+C1 (N={facts['n_abc1']})", rf"Overall A+B+C1 ($N{{=}}{facts['n_abc1']}$)", "amber",
              [Col(f"CSSR{arr_u}", r"CSSR$\uparrow$"), Col("95% CI", r"95\% CI", None), Col("&Delta; (pp)", r"$\Delta$ (pp)", None)]),
        Group("Safety (A+B+C1) &amp; Paired Test", r"Safety (A+B+C1) \& Paired Test", "amber",
              [Col(f"Falls{arr_d}", r"Falls$\downarrow$", "min"), Col(f"Net hits{arr_d}", r"Net hits$\downarrow$", "min"),
               Col(f"BMS{arr_u}", r"BMS$\uparrow$"), Col("McNemar <i>p</i>", r"McNemar $p$", None)]),
    ]
    rows: list[Row] = []
    for run in [ours] + abl:
        nh, nt = ablation_name(run, ours)
        cells = []
        for zk in ZONE_KEYS:
            z = run["zones"].get(zk)
            v = z["CSSR_rel"] if z else None
            cells.append((f2(v), f2(v).replace("—", "---"), v))
        ov = run["overall"]
        cells.append((f2(ov["CSSR_rel"]), f2(ov["CSSR_rel"]), ov["CSSR_rel"]))
        cells.append((fmt_ci(ov["CSSR_rel_ci"]), fmt_ci(ov["CSSR_rel_ci"]), None))
        d = None if run["key"] == OURS_KEY else ov["CSSR_rel"] - ours["overall"]["CSSR_rel"]
        cells.append((fmt_signed(d, 2), fmt_signed_tex(d, 2), None))
        falls = sum((run["zones"][zk]["body_falls"] or 0) for zk in ABC1_KEYS if run["zones"].get(zk))
        nets = sum((run["zones"][zk]["shuttle_net_hits"] or 0) for zk in ABC1_KEYS if run["zones"].get(zk))
        cells.append((str(falls), str(falls), float(falls)))
        cells.append((str(nets), str(nets), float(nets)))
        bms = ov.get("bms_safe")
        cells.append((f"{bms:.1f}%", f"{bms:.1f}\\%", bms))
        m = mc_abl.get(run["key"], {}).get("CSSR_rel") if run["key"] != OURS_KEY else None
        cells.append((fmt_p_html(m["p"]) if m else "—", fmt_p_tex(m["p"]) if m else "---", None))
        rows.append(Row(nh, nt, cells, "ours" if run["key"] == OURS_KEY else "normal"))

    title = f"Component Ablations of Ours ({facts['actor']}) on Held-Out Real-Shuttle128 (L = 4.1 m, k = 0.244/m) (Relaxed Complete-5, exact {facts['khz']} kHz)."
    text = (f"&Delta;: overall CSSR change vs. Ours full; exact two-sided McNemar <i>p</i> on CSSR<sub>rel</sub>, "
            f"paired on identical trials (same serve, spawn and offset), <i>N</i> = {facts['n_abc1']}.")
    parts = []
    for run in abl:
        m = mc_abl.get(run["key"], {}).get("CSSR_rel")
        if m:
            parts.append(f"{ablation_name(run, ours)[0]}: {m['b_ours_only']} trials won only by Ours vs. {m['c_base_only']} only by the ablation")
    c2f = ours["zones"]["zone_c2_outer"]["body_falls"] if ours["zones"].get("zone_c2_outer") else None
    foot = ("Discordant pairs (Ours-only / ablation-only successes): " + "; ".join(parts) + "." if parts else "")
    if c2f is not None:
        foot += f" Ours full records {c2f} body falls in Zone C2 (excluded from the A+B+C1 safety columns)."
    missing = [k for k in ABLATION_KEYS if k not in {r['key'] for r in abl}]
    if missing:
        foot += " Pending runs (not yet available): " + ", ".join(missing).replace("_", "&#95;") + "."
    return Table("2", title, text, "tab:exp1_sim_ablation", "Variant", groups, rows, foot.strip())


# ---------------------------------------------------------------------------
# TABLE 3 (polar41 anisotropy)
# ---------------------------------------------------------------------------

DIR_NAMES = {0.0: "Right 0&deg;", 45.0: "45&deg;", 90.0: "Near-Net 90&deg;", 135.0: "135&deg;",
             180.0: "Left 180&deg;", 225.0: "225&deg;", 270.0: "Rear 270&deg;", 315.0: "315&deg;"}


def polar_nodes(eps: list[dict[str, Any]]) -> dict[tuple[float, float], dict[str, Any]]:
    by = defaultdict(list)
    for e in eps:
        by[(round(float(e["d_xy_m"]), 3), round(float(e["spawn_phi_deg"]), 1) % 360.0)].append(e)
    out = {}
    for k, v in by.items():
        blocked = any(e.get("net_blocked") for e in v)
        legal = [e for e in v if not e.get("net_blocked")]
        kk = sum(1 for e in legal if e["CSSR_rel"])
        out[k] = {"n": len(v), "n_legal": len(legal), "blocked": blocked and not legal,
                  "k": kk, "pct": round(100.0 * kk / len(legal), 2) if legal else None,
                  "zone_key": v[0]["zone_key"], "eps": legal}
    return out


def build_table3(polar: dict[str, Any] | None, facts) -> tuple[Table | None, dict[str, Any]]:
    if polar is None:
        return None, {}
    eps = polar["episodes"]
    nodes = polar_nodes(eps)
    radii = sorted({r for r, _ in nodes if r > 0})
    phis = sorted({p for r, p in nodes if r > 0})
    zbp = polar["summary"].get("zone_bounds_m")
    stats: dict[str, Any] = {"rings": []}
    arr_u = '<span class="arr">&uarr;</span>'
    dir_cols = [Col(DIR_NAMES.get(p, f"{p:.0f}&deg;"), rf"${p:.0f}^\circ$") for p in phis]
    groups = [
        Group("Matched-Serve CSSR<sub>rel</sub> (%) by Spawn Direction &phi;", r"Matched-Serve $\mathrm{CSSR}_{\mathrm{rel}}$ (\%) by Spawn Direction $\phi$", "blue", dir_cols),
        Group("Ring Summary", "Ring Summary", "amber",
              [Col(f"Mean{arr_u}", r"Mean$\uparrow$", None), Col("&Delta;<sub>L&ndash;R</sub>", r"$\Delta_{\mathrm{L-R}}$", None),
               Col("&Delta;<sub>Rear&minus;Near</sub>", r"$\Delta_{\mathrm{Rear-Near}}$", None), Col("Legal <i>N</i>", r"Legal $N$", None)]),
    ]
    rows: list[Row] = []
    zl = {"zone_a": "A", "zone_b": "B", "zone_c1": "C1", "zone_c2": "C2", "center": "—"}
    for ri, r in enumerate(radii):
        cells = []
        legal_eps = []
        for p in phis:
            nd = nodes.get((r, p))
            if nd is None:
                cells.append(("—", "---", None))
            elif nd["blocked"]:
                cells.append(("Net", r"\textit{Net}", None))
            else:
                legal_eps += nd["eps"]
                cells.append((f"{nd['pct']:.1f}", f"{nd['pct']:.1f}", nd["pct"]))
        # best-in-row bolding handled manually (row-wise max)
        vals = [c[2] for c in cells if c[2] is not None]
        if len(vals) > 1 and max(vals) > min(vals):
            mx = max(vals)
            cells = [(f"<b>{h}</b>", rf"\textbf{{{t}}}", None) if v is not None and abs(v - mx) < 1e-9 else (h, t, None) for h, t, v in cells]
        else:
            cells = [(h, t, None) for h, t, v in cells]
        n_leg = len(legal_eps)
        mean = 100.0 * sum(1 for e in legal_eps if e["CSSR_rel"]) / n_leg if n_leg else None
        # left-right mirror: right side cos(phi) > 0  <->  mirror 180 - phi
        diffs, pairs = [], []
        for p in phis:
            if math.cos(math.radians(p)) > 1e-9:
                q = (180.0 - p) % 360.0
                a, b = nodes.get((r, p)), nodes.get((r, q))
                if a and b and not a["blocked"] and not b["blocked"]:
                    diffs.append(a["pct"] - b["pct"])
                    pairs.append((p, q, a["pct"], b["pct"]))
        dlr = sum(diffs) / len(diffs) if diffs else None
        f_, b_ = nodes.get((r, 270.0)), nodes.get((r, 90.0))
        dfb = (f_["pct"] - b_["pct"]) if (f_ and b_ and not f_["blocked"] and not b_["blocked"]) else None
        fb_note = "Net" if (b_ and b_["blocked"]) else None
        zk = next((nodes[(r, p)]["zone_key"] for p in phis if (r, p) in nodes), "?")
        cells += [
            (f2(mean, 1), f2(mean, 1), None),
            (fmt_signed(dlr, 1), fmt_signed_tex(dlr, 1), None),
            (fb_note or fmt_signed(dfb, 1), r"\textit{Net}" if fb_note else fmt_signed_tex(dfb, 1), None),
            (str(n_leg), str(n_leg), None),
        ]
        rows.append(Row(f"<i>r</i> = {r:.2f} m (Zone {zl.get(zk, zk)})", rf"$r{{=}}{r:.2f}\,\mathrm{{m}}$ (Zone {zl.get(zk, zk)})", cells))
        stats["rings"].append({"r_m": r, "zone_key": zk, "by_phi": {str(p): (None if nodes.get((r, p)) is None or nodes[(r, p)]["blocked"] else nodes[(r, p)]["pct"]) for p in phis},
                               "blocked_phi": [p for p in phis if nodes.get((r, p)) and nodes[(r, p)]["blocked"]],
                               "mean_legal": mean, "n_legal": n_leg, "delta_lr_mean_pp": dlr, "lr_pairs": pairs,
                               "delta_rear270_minus_near90_pp": dfb})
    c = nodes.get((0.0, 0.0)) or next((v for (rr, _), v in nodes.items() if rr == 0.0), None)
    if c:
        cells = [("—", "---", None)] * len(phis) + [(f2(c["pct"], 1), f2(c["pct"], 1), None), ("—", "---", None), ("—", "---", None), (str(c["n_legal"]), str(c["n_legal"]), None)]
        rows.append(Row(f"Takeoff anchor (<i>r</i> = 0, <i>N</i> = {c['n_legal']})", rf"Takeoff anchor ($r{{=}}0$, $N{{=}}{c['n_legal']}$)", cells, "ref", sep_before=True))
        stats["center"] = {"pct": c["pct"], "n": c["n_legal"]}
    n_tot, n_blk = len(eps), sum(1 for e in eps if e.get("net_blocked"))
    n_srv = len({e["case_id"] for e in eps})
    stats.update({"n_total": n_tot, "n_blocked": n_blk, "n_legal": n_tot - n_blk, "n_nodes": len(nodes), "n_serves": n_srv,
                  "radii": radii, "phis": phis,
                  "bms_legal_pct": round(100.0 * sum(1 for e in eps if not e.get("net_blocked") and e.get("bms_safe")) / max(1, n_tot - n_blk), 2),
                  "falls_legal": sum(1 for e in eps if not e.get("net_blocked") and e.get("body_landing"))})
    # Blocked threshold (data-driven): smallest blocked spawn x vs. largest legal spawn x
    bx = [e["start_xy_m"][0] for e in eps if e.get("net_blocked")]
    lx = [e["start_xy_m"][0] for e in eps if not e.get("net_blocked")]
    title = (f"Polar Reachability &amp; Directional Anisotropy of Ours ({step_name(polar['summary'].get('actor_ckpt'))}, "
             f"{stats['n_nodes']} nodes &times; {n_srv} mirror-paired serves, <i>N</i> = {n_tot:,}, {facts['khz']} kHz).")
    text = ("&phi; = robot initial position relative to the takeoff anchor (90&deg;: near-net spawn, 270&deg;: rear-court spawn). "
            "<b>Bold</b>: best direction per ring; <i>Net</i>: spawn node blocked by the physical net.")
    foot = (f"&Delta;<sub>L&ndash;R</sub> = mean signed CSSR difference between left-right mirror nodes "
            f"(right-court side &minus; left-court side over legal pairs; 0&deg;/180&deg;, 45&deg;/135&deg;, 315&deg;/225&deg;); "
            f"&Delta;<sub>Rear&minus;Near</sub> = CSSR(270&deg;) &minus; CSSR(90&deg;), i.e. forward-approach front vs. backward-retreat back. "
            f"{n_blk} of {n_tot} trials ({n_blk // max(1, n_srv)} nodes) lie beyond the legal net-safe spawn bound"
            + (f" (blocked spawn <i>x</i> &ge; {min(bx):.3f} m, legal <i>x</i> &le; {max(lx):.3f} m; net plane at <i>x</i> = 1.50 m)" if bx and lx else "")
            + f" and count as 0% reachable. Legal trials: {stats['bms_legal_pct']:.1f}% BMS-safe, {stats['falls_legal']} body falls."
            + (f" Polar ring zones use bounds {', '.join(fmt_b(x) for x in zbp)} m." if zbp else ""))
    return Table("3", title, text, "tab:exp1_sim_polar_anisotropy", "Ring radius", groups, rows, foot), stats


# ---------------------------------------------------------------------------
# TABLE 4 (version progression)
# ---------------------------------------------------------------------------

def build_table4(versions: list[dict[str, Any]], facts) -> Table:
    arr_u = '<span class="arr">&uarr;</span>'
    groups = [
        Group("Configuration", "Configuration", "blue",
              [Col("Actor", "Actor", None), Col("Locomotion / Bridge", "Locomotion / Bridge", None), Col("Zone bounds (m)", "Zone bounds (m)", None)]),
        Group("CSSR<sub>rel</sub> (%) by Zone", r"$\mathrm{CSSR}_{\mathrm{rel}}$ (\%) by Zone", "blue",
              [Col(f"<i>d</i> = 0{arr_u}", r"$d{=}0\uparrow$"), Col(f"A{arr_u}", r"A$\uparrow$"), Col(f"B{arr_u}", r"B$\uparrow$"),
               Col(f"C1{arr_u}", r"C1$\uparrow$"), Col(f"C2{arr_u}", r"C2$\uparrow$")]),
        Group("Overall A+B+C1", "Overall A+B+C1", "amber",
              [Col(f"CSSR{arr_u}", r"CSSR$\uparrow$"), Col("95% CI", r"95\% CI", None), Col("<i>p</i> vs. final", r"$p$ vs.\ final", None)]),
    ]
    final = versions[-1]
    rows = []
    for v in versions:
        r = v["run"]
        m = r["meta"]
        zb = v["zb"]
        loco = ckpt_short(m.get("loco_ckpt"))
        brg = ckpt_short(m.get("bridge_ckpt"))
        lb = f"{loco} / {brg}".replace("_", " ")
        zbs = ", ".join(fmt_b(x) for x in zb if not math.isnan(x)) if zb else "?"
        cells = [(step_name(m.get("actor_ckpt")), step_name(m.get("actor_ckpt")), None), (lb, lb, None), (zbs, zbs, None)]
        d0 = v["anchor"]["overall_all"]["CSSR_rel"] if v["anchor"] else None
        cells.append((f2(d0), f2(d0).replace("—", "---"), d0))
        for zk in ZONE_KEYS:
            z = r["zones"].get(zk)
            val = z["CSSR_rel"] if z else None
            cells.append((f2(val), f2(val).replace("—", "---"), val))
        ov = r["overall"]
        cells.append((f2(ov["CSSR_rel"]), f2(ov["CSSR_rel"]), ov["CSSR_rel"]))
        cells.append((fmt_ci(ov["CSSR_rel_ci"]), fmt_ci(ov["CSSR_rel_ci"]), None))
        mcv = v.get("mc_vs_final")
        if v is final:
            cells.append(("—", "---", None))
        elif mcv and mcv["pair_mismatch"] == 0:
            cells.append((fmt_p_html(mcv["p"]), fmt_p_tex(mcv["p"]), None))
        else:
            cells.append(("n/a", "n/a", None))
        tag = v["tag"]
        name = tag
        rows.append(Row(name, name, cells, "ours" if v is final else "normal"))
    title = f"Aerodynamic Transfer: Low-Drag Reference vs. Real Feathered Shuttlecock (L = 4.1 m, k = 0.244/m, exact {facts['khz']} kHz)."
    text = "<i>p</i>: exact paired McNemar vs. final on A+B+C1 (only where the trial sets are identical)."
    notes = []
    for v in versions:
        if v.get("mc_vs_final") and v["mc_vs_final"]["pair_mismatch"] > 0:
            notes.append(f"{v['tag']} used different zone bounds ({', '.join(fmt_b(x) for x in v['zb'])} m), so its zones are not directly comparable and no paired test is reported")
        if v["anchor"] and v["anchor"]["meta"].get("actor_ckpt") != v["run"]["meta"].get("actor_ckpt"):
            notes.append(f"{v['tag']} <i>d</i> = 0 row was evaluated with a different actor checkpoint ({step_name(v['anchor']['meta'].get('actor_ckpt'))}, {Path(v['anchor']['meta'].get('actor_ckpt')).stem.replace('_', '&#95;')})")
    foot = ("; ".join(notes) + ".") if notes else ""
    return Table("4", title, text, "tab:exp1_sim_version_progression", "Version", groups, rows, foot)


# ---------------------------------------------------------------------------
# CSV exports
# ---------------------------------------------------------------------------

def export_main_csv(rows, anchor, mode: str, path: Path) -> None:
    tsr, srr, cssr = f"TSR_{mode}", f"SRR_{mode}", f"CSSR_{mode}"
    hdr = ["Method", "RunDir"]
    for zk in ABC1_KEYS:
        z = ZONE_SHORT[zk]
        hdr += [f"Zone{z}_AHR", f"Zone{z}_TSR", f"Zone{z}_SRR", f"Zone{z}_CSSR"]
    hdr += ["ZoneC2_CSSR", "Overall_ABC1_AHR", "Overall_ABC1_TSR", "Overall_ABC1_SRR", "Overall_ABC1_CSSR", "Overall_ABC1_CI95"]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for r in rows:
            row = [re.sub(r"<[^>]+>", "", r["html_name"]), r["key"]]
            for zk in ABC1_KEYS:
                z = r["zones"].get(zk) or {}
                row += [z.get("AHR"), z.get(tsr), z.get(srr), z.get(cssr)]
            row.append((r["zones"].get("zone_c2_outer") or {}).get(cssr))
            ov = r["overall"]
            row += [ov["AHR"], ov[tsr], ov[srr], ov[cssr], fmt_ci(ov[f"{cssr}_ci"])]
            w.writerow(row)
        if anchor:
            ov0 = anchor["overall_all"]
            w.writerow([f"Ours Anchor Reference (d=0, N={ov0['n']})", ANCHOR_KEY] + [""] * 13 +
                       [ov0["AHR"], ov0[tsr], ov0[srr], ov0[cssr], fmt_ci(ov0[f"{cssr}_ci"])])


def table_to_csv(tbl: Table, path: Path) -> None:
    def clean(s: str) -> str:
        s = re.sub(r"<[^>]+>", "", s)
        for a, b in (("&deg;", "deg"), ("&minus;", "-"), ("&plusmn;", "+-"), ("&times;", "x"), ("&Delta;", "Delta"),
                     ("&ndash;", "-"), ("&phi;", "phi"), ("&uarr;", ""), ("&darr;", ""), ("&amp;", "&"), ("&#95;", "_"), ("—", "")):
            s = s.replace(a, b)
        return s.strip()
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([clean(tbl.method_header)] + [clean(f"{g.html}: {c.html}") for g in tbl.groups for c in g.cols])
        for r in tbl.rows:
            w.writerow([clean(r.name_html)] + [clean(h) for h, _, _ in r.cells])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def strip_eps(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: strip_eps(v) for k, v in d.items() if k not in ("_eps", "eps", "episodes")}
    if isinstance(d, list):
        return [strip_eps(x) for x in d]
    return d


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    produced: list[Path] = []

    raw_ours = load_run(SIM_SRC, OURS_KEY)
    if raw_ours is None:
        raise SystemExit(f"{SIM_SRC}/{OURS_KEY} missing -- nothing to do")
    ours = process_zone_run(raw_ours)
    zb = zone_bounds_of(ours)
    facts = contract_facts(ours)
    raw_anchor = load_run(SIM_SRC, ANCHOR_KEY)
    anchor = process_zone_run(raw_anchor) if raw_anchor else None
    if anchor is None:
        warn("d=0 anchor run missing")

    # sanity: label in episodes vs bounds
    for zk in ZONE_KEYS:
        lab = next((e.get("zone_label") for e in ours["_eps"] if e["zone_key"] == zk), None)
        if lab and lab != zone_label(zk, zb):
            warn(f"zone label mismatch: episodes '{lab}' vs generated '{zone_label(zk, zb)}'")

    # Table 1 rows
    runs: dict[str, dict[str, Any]] = {OURS_KEY: ours}
    main_rows = []
    missing_main = []
    for key, hname, tname in MAIN_SPECS:
        if key not in runs:
            raw = load_run(SIM_SRC, key)
            if raw is None:
                missing_main.append(key)
                continue
            runs[key] = process_zone_run(raw)
        r = runs[key]
        if r["overall"] is None:
            warn(f"{key}: no A+B+C1 overall block; skipped")
            continue
        if key == OURS_KEY:
            hname = tname = f"Ours ({facts['actor']}, Simultaneous + Causal Handoff)"
        r["html_name"], r["tex_name"] = hname, tname
        main_rows.append(r)
    if missing_main:
        warn("Table 1 rows pending: " + ", ".join(missing_main))

    mc_main = {}
    for r in main_rows:
        if r["key"] == OURS_KEY:
            continue
        mc_main[r["key"]] = {mk: mcnemar(ours["_eps"], r["_eps"], mk) for mk in ("CSSR_rel", "CSSR_str", "LRS")}

    for mode, stem in (("rel", "table1_exp1_zone_relaxed"), ("str", "table1_exp1_zone_strict")):
        t1 = build_table1(mode, main_rows, anchor, zb, facts, mc_main)
        produced += emit_table(t1, stem)
        export_main_csv(main_rows, anchor, mode, OUT_DIR / f"exp1_zone_{'relaxed' if mode == 'rel' else 'strict'}.csv")
        produced.append(OUT_DIR / f"exp1_zone_{'relaxed' if mode == 'rel' else 'strict'}.csv")

    # Table 2 ablations
    abl = []
    for key in ABLATION_KEYS:
        if key not in runs:
            raw = load_run(SIM_SRC, key)
            if raw is None:
                continue
            runs[key] = process_zone_run(raw)
        if runs[key]["overall"] is not None:
            abl.append(runs[key])
    mc_abl = {r["key"]: {mk: mcnemar(ours["_eps"], r["_eps"], mk) for mk in ("CSSR_rel", "CSSR_str")} for r in abl}
    mc_abl_c2 = {r["key"]: mcnemar(ours["_eps"], r["_eps"], "CSSR_rel", zones=("zone_c2_outer",)) for r in abl}
    t2 = build_table2(ours, abl, zb, facts, mc_abl)
    produced += emit_table(t2, "table2_exp1_ablation")
    table_to_csv(t2, OUT_DIR / "exp1_ablation.csv")
    produced.append(OUT_DIR / "exp1_ablation.csv")

    # Table 3 polar
    raw_polar = load_run(SIM_SRC, POLAR_KEY)
    t3, polar_stats = build_table3(raw_polar, facts)
    if t3:
        produced += emit_table(t3, "table3_exp1_polar_anisotropy")
        table_to_csv(t3, OUT_DIR / "exp1_polar_anisotropy.csv")
        produced.append(OUT_DIR / "exp1_polar_anisotropy.csv")
    else:
        warn("polar41 run missing -- Table 3 skipped")

    # Table 4 versions
    versions = []
    for tag, src in VERSION_SRCS:
        raw = raw_ours if src == SIM_SRC else load_run(src, OURS_KEY)
        if raw is None:
            warn(f"version {tag}: {src}/{OURS_KEY} missing")
            continue
        try:
            r = ours if src == SIM_SRC else process_zone_run(raw)
            ra = anchor if src == SIM_SRC else (lambda x: process_zone_run(x) if x else None)(load_run(src, ANCHOR_KEY))
            versions.append({"tag": tag, "src": str(src), "run": r, "anchor": ra, "zb": zone_bounds_of(r)})
        except Exception as exc:
            warn(f"version {tag} not parseable ({exc}); skipped")
    for v in versions[:-1]:
        v["mc_vs_final"] = mcnemar(versions[-1]["run"]["_eps"], v["run"]["_eps"], "CSSR_rel")
    t4 = build_table4(versions, facts)
    produced += emit_table(t4, "table4_exp1_version_progression")
    table_to_csv(t4, OUT_DIR / "exp1_version_progression.csv")
    produced.append(OUT_DIR / "exp1_version_progression.csv")

    # JSON exports
    mc_json = {"source": str(SIM_SRC), "paired_on": "trial_global_idx (verified case_id + d_xy_m)", "scope": "A+B+C1",
               "main_vs_ours": mc_main, "ablation_vs_ours": mc_abl, "ablation_vs_ours_zone_c2": mc_abl_c2,
               "versions_vs_final": {v["tag"]: v.get("mc_vs_final") for v in versions[:-1]}}
    (OUT_DIR / "exp1_sim_mcnemar_summary.json").write_text(json.dumps(mc_json, indent=2) + "\n", encoding="utf-8")
    all_json = {
        "source": str(SIM_SRC), "zone_bounds_m": zb, "facts": facts,
        "table1_rows": strip_eps(main_rows), "anchor_d0": strip_eps(anchor), "missing_main": missing_main,
        "table2_ablation": strip_eps([ours] + abl), "missing_ablation": [k for k in ABLATION_KEYS if k not in {r['key'] for r in abl}],
        "table3_polar": polar_stats,
        "table4_versions": [{"tag": v["tag"], "src": v["src"], "zone_bounds_m": v["zb"], "run": strip_eps(v["run"]),
                             "anchor": strip_eps(v["anchor"]), "mc_vs_final": v.get("mc_vs_final")} for v in versions],
        "mcnemar": mc_json, "warnings": WARNINGS,
    }
    (OUT_DIR / "exp1_paper_all_tables.json").write_text(json.dumps(all_json, indent=2, default=str) + "\n", encoding="utf-8")
    produced += [OUT_DIR / "exp1_sim_mcnemar_summary.json", OUT_DIR / "exp1_paper_all_tables.json"]

    print("[DONE] generated:")
    for p in produced:
        print("   ", p)
    if WARNINGS:
        print(f"[{len(WARNINGS)} warnings]")
        for w_ in WARNINGS:
            print("   -", w_)


if __name__ == "__main__":
    main()
