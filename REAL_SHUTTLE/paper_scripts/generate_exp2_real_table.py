#!/usr/bin/env python3
"""Build combined 640-trial Jump-Smash Exp. 2 dataset & generate publication-grade
Exp. 2 Tactical Advantage Table (LaTeX + 300-DPI PNG + vector PDF + CSV + JSON)
for the Real Feathered Shuttlecock (m = 5.2 g, L = 4.1 m, k = 0.243902 m^-1, exact 16 kHz PhysX).

Exact visual style matching Exp. 1 Table 1:
  - Steel-blue (#0F5C91) and warm-amber (#C46A00) sans-serif super-headers
  - Clean inset cmidrule breaks, STIX serif tabular numerals, bold best-in-column
  - Italic d = 0 reference anchor rows separated by midrule
  - Exact 10 requested columns:
      HR↑ (%) | LRS↑ (%) | z_hit↑ (m) | t_int↓ (s) | θ_out↓ (°) | v_out↑ (m/s) | d_land↓ (m) | T_opp↓ (s) | DSR↑ (%) | 95% CI

Reads ONLY from /home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/{EXP.1,EXP.2}/data/
and writes ONLY into /home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.2/.
Legacy results in EXP-paper/EXP.{1,2}/ are never touched.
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

EXP1_DATA_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.1/data")
EXP2_DATA_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.2/data")
OUT_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.2")
FONT_DIR = Path("/home/autodrive/anaconda3/envs/jax/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf")

BLUE_HEX = "#0F5C91"
AMBER_HEX = "#C46A00"


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return [round(100.0 * max(0.0, c - h), 2), round(100.0 * min(1.0, c + h), 2)]


def summarize_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def rate(key: str) -> dict[str, Any]:
        k = sum(1 for r in rows if bool(r[key]))
        return {"k": k, "n": n, "pct": round(100.0 * k / n, 2), "ci95": wilson_ci_pct(k, n)}

    def stat(vals: list[Any], nd: int = 3) -> dict[str, Any]:
        arr = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
        if not arr:
            return {"n": 0, "mean": None, "std": None, "median": None}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "n": int(len(a)),
            "mean": round(float(a.mean()), nd),
            "std": round(float(a.std(ddof=0)), nd),
            "median": round(float(np.median(a)), nd),
        }

    hit_rows = [r for r in rows if bool(r["HR"])]
    lrs_rows = [r for r in rows if bool(r["LRS"])]
    return {
        "n": n,
        "HR": rate("HR"),
        "LRS": rate("LRS"),
        "DSR": rate("DSR"),
        "DSR_steep10": rate("DSR_steep10"),
        "CSSR_rel": rate("CSSR_rel"),
        "bms_safe": rate("bms_safe"),
        "z_hit_m": stat([r.get("z_hit_m") for r in hit_rows], 4),
        "t_int_s": stat([r.get("t_int_s") for r in hit_rows], 4),
        "theta_out_deg": stat([r.get("theta_out_deg") for r in hit_rows], 2),
        "v_out_mps": stat([r.get("v_out_mps") for r in hit_rows], 3),
        "d_land_m": stat([r.get("d_land_m") for r in lrs_rows], 3),
        "T_opp_s": stat([r.get("T_opp_s") for r in lrs_rows], 4),
        "t_post_hit_s": stat([r.get("t_post_hit_s") for r in lrs_rows], 4),
        "body_falls": sum(1 for r in rows if bool(r.get("body_landing"))),
        "robot_net_faults": sum(1 for r in rows if bool(r.get("robot_net_fault"))),
        "shuttle_net_hits": sum(1 for r in rows if bool(r["HR"]) and bool(r.get("shuttle_net_contact"))),
        "peak_sum12_tau_nm_max": round(max((float(r.get("peak_sum12_tau_nm", 0.0)) for r in rows), default=0.0), 1),
    }


def build_combined_jump_smash_exp2() -> dict[str, Any]:
    """Merge Exp. 1 M0_d0_anchor (128) + M_ours_sim (512) into the exact Exp. 2 640-trial format."""
    m0 = json.loads((EXP1_DATA_DIR / "M0_d0_anchor/episodes.json").read_text())
    m1 = json.loads((EXP1_DATA_DIR / "M_ours_sim/episodes.json").read_text())
    episodes = list(m0["episodes"]) + list(m1["episodes"])
    assert len(episodes) == 640, f"Expected 640 episodes, got {len(episodes)}"

    zone_order = ["d0_anchor", "zone_a_micro", "zone_b_approach", "zone_c1_extend", "zone_c2_outer"]
    by_zone = {zk: summarize_block([e for e in episodes if e["zone_key"] == zk]) for zk in zone_order}
    ab_eps = [e for e in episodes if e["zone_key"] in ("zone_a_micro", "zone_b_approach")]
    abc1_eps = [e for e in episodes if e["zone_key"] in ("zone_a_micro", "zone_b_approach", "zone_c1_extend")]

    summary = {
        "schema": "exp2-real-feathered-shuttle-v1",
        "shuttle_physics": m1["summary"]["shuttle_physics"],
        "tag": "exp2_jump_smash_ours",
        "modality": "jump_smash",
        "actor_ckpt": m1["summary"]["actor_ckpt"],
        "bridge_ckpt": m1["summary"]["bridge_ckpt"],
        "loco_ckpt": m1["summary"]["loco_ckpt"],
        "serve_set": m1["summary"]["serve_set"],
        "physics_dt_s": m1["summary"]["physics_dt_s"],
        "physx_mass_kg": m1["summary"]["physx_mass_kg"],
        "wall_s": round(float(m0["summary"]["wall_s"]) + float(m1["summary"]["wall_s"]), 1),
        "by_zone": by_zone,
        "overall_ab_256": summarize_block(ab_eps),
        "overall_abc1_384": summarize_block(abc1_eps),
        "overall_all": summarize_block(episodes),
    }

    js_dir = EXP2_DATA_DIR / "exp2_jump_smash_ours"
    js_dir.mkdir(parents=True, exist_ok=True)
    (js_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    payload = {"summary": summary, "episodes": episodes}
    (js_dir / "episodes.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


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
        return f"{p:.3f}" + (" (ns)" if p >= 0.05 else "")
    e = int(math.floor(math.log10(max(p, 1e-300))))
    return f"${p / (10.0 ** e):.2f}\\times 10^{{{e}}}$"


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


def fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def paired_tests(ours_eps: list[dict[str, Any]], gh_eps: list[dict[str, Any]], zones: tuple[str, ...]) -> dict[str, Any]:
    o_map = {(e["zone_key"], e["trial_global_idx"]): e for e in ours_eps if e["zone_key"] in zones}
    g_map = {(e["zone_key"], e["trial_global_idx"]): e for e in gh_eps if e["zone_key"] in zones}
    keys = sorted(set(o_map) & set(g_map))
    out: dict[str, Any] = {"n_pairs": len(keys)}
    for mk in ("HR", "LRS", "DSR"):
        b = sum(1 for k in keys if o_map[k][mk] and not g_map[k][mk])
        c = sum(1 for k in keys if not o_map[k][mk] and g_map[k][mk])
        p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        out[f"mcnemar_{mk}"] = {
            "b_ours_only": b,
            "c_gh_only": c,
            "delta_pp": round(100.0 * (b - c) / max(1, len(keys)), 2),
            "p": p,
        }
    for ck, req in (
        ("z_hit_m", "HR"),
        ("t_int_s", "HR"),
        ("theta_out_deg", "HR"),
        ("v_out_mps", "HR"),
        ("d_land_m", "LRS"),
        ("T_opp_s", "LRS"),
    ):
        diffs = []
        for k in keys:
            if o_map[k][req] and g_map[k][req]:
                vo, vg = o_map[k].get(ck), g_map[k].get(ck)
                if vo is not None and vg is not None and math.isfinite(vo) and math.isfinite(vg):
                    diffs.append(float(vo) - float(vg))
        if len(diffs) >= 10 and any(abs(d) > 1e-12 for d in diffs):
            _, p_w = wilcoxon(diffs)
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
    html, body {{ background: #ffffff; color: #111111; font-family: 'STIXSerif', 'Liberation Serif', serif;
      -webkit-font-smoothing: antialiased; text-rendering: geometricPrecision; }}
    .wrap {{ display: inline-block; padding: 20px 24px 18px 24px; background: #ffffff; }}
    .tbl-container {{ display: inline-flex; flex-direction: column; align-items: stretch; }}
    .caption {{ text-align: center; font-size: 13.0px; line-height: 1.42; margin-bottom: 8px; color: #111111; width: 0; min-width: 100%; }}
    .cap-bold {{ font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 12.1px; letter-spacing: -0.01em; }}
    .cap-roman {{ font-family: 'STIXSerif', serif; font-weight: 400; font-size: 13.0px; }}
    table {{ border-collapse: separate; border-spacing: 0; font-size: 12.4px; line-height: 1.32; color: #111111;
      font-variant-numeric: tabular-nums; width: 100%; }}
    thead tr.super th {{ border-top: 1.2px solid #222222; padding: 6px 6px 4px 6px;
      font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 11.4px;
      text-align: center; white-space: nowrap; position: relative; }}
    thead tr.super th.method-th {{ font-family: 'STIXSerif', serif; font-weight: 400; font-size: 12.5px; text-align: left;
      vertical-align: middle; padding: 6px 12px 5px 4px; border-bottom: 0.7px solid #333333; }}
    thead tr.super th.grp-blue {{ color: {BLUE_HEX}; }}
    thead tr.super th.grp-amber {{ color: {AMBER_HEX}; }}
    thead tr.super th.has-cmid::after {{ content: ""; position: absolute; left: 5px; right: 5px; bottom: 0; height: 0.65px; background: #444444; }}
    thead tr.sub th {{ padding: 4px 6px 5px 6px; font-family: 'STIXSerif', serif; font-weight: 400; font-size: 11.7px;
      text-align: center; white-space: nowrap; border-bottom: 0.7px solid #333333; }}
    thead tr.sub th.grp-start, tbody td.grp-start {{ padding-left: 10px; }}
    thead tr.sub th.grp-end, tbody td.grp-end {{ padding-right: 10px; }}
    .arr {{ font-size: 10.4px; margin-left: 0.5px; }}
    tbody td {{ padding: 3.8px 6px; text-align: center; white-space: nowrap; font-family: 'STIXSerif', serif; font-size: 12.2px; }}
    tbody td.method-td {{ text-align: left; padding-left: 4px; padding-right: 14px; }}
    tbody tr.first-body td {{ padding-top: 6px; }}
    tbody tr.sec-row td {{ border-top: 0.65px solid #888888; padding-top: 5.5px; padding-bottom: 2.5px; text-align: left;
      font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 10.6px; color: #3D4A56; background: #FAFBFD; }}
    tbody tr.ours-row td {{ background: #F2F8F5; }}
    tbody tr.ours-row td.method-td {{ font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 11.4px; }}
    tbody td.best {{ font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-weight: 700; font-size: 11.1px; }}
    tbody tr.ref-first td {{ border-top: 0.65px solid #555555; padding-top: 5.5px; }}
    tbody tr.ref-row td {{ font-style: italic; color: #444444; font-size: 11.8px; }}
    tbody tr.last-row td {{ border-bottom: 1.2px solid #222222; padding-bottom: 6px; }}
    .footnote {{ margin-top: 6px; font-size: 10.6px; line-height: 1.40; color: #444444; text-align: left;
      font-family: 'STIXSerif', serif; width: 0; min-width: 100%; }}
    """


def render_html_to_png_and_pdf(html: str, png_path: Path, pdf_path: Path, width_px: int = 2350, height_px: int = 1250) -> None:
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
    """Return the exact 10 columns: HR, LRS, z_hit, t_int, theta_out, v_out, d_land, T_opp, DSR, 95% CI."""
    hr = blk["HR"]["pct"]
    lrs = blk["LRS"]["pct"]
    dsr = blk["DSR"]["pct"]
    ci = blk["DSR"]["ci95"]
    return [
        (f"{hr:.2f}", f"{hr:.2f}", hr),
        (f"{lrs:.2f}", f"{lrs:.2f}", lrs),
        (fmt_stat_html(blk["z_hit_m"], 2), fmt_stat_tex(blk["z_hit_m"], 2), blk["z_hit_m"]["mean"]),
        (fmt_stat_html(blk["t_int_s"], 3), fmt_stat_tex(blk["t_int_s"], 3), blk["t_int_s"]["mean"]),
        (fmt_stat_html(blk["theta_out_deg"], 1, signed=True), fmt_stat_tex(blk["theta_out_deg"], 1, signed=True), blk["theta_out_deg"]["mean"]),
        (fmt_stat_html(blk["v_out_mps"], 2), fmt_stat_tex(blk["v_out_mps"], 2), blk["v_out_mps"]["mean"]),
        (fmt_stat_html(blk["d_land_m"], 2), fmt_stat_tex(blk["d_land_m"], 2), blk["d_land_m"]["mean"]),
        (fmt_stat_html(blk["T_opp_s"], 3), fmt_stat_tex(blk["T_opp_s"], 3), blk["T_opp_s"]["mean"]),
        (f"{dsr:.2f}", f"{dsr:.2f}", dsr),
        (fmt_ci(ci), fmt_ci(ci), None),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    js_d = build_combined_jump_smash_exp2()
    gh_opt_d = json.loads((EXP2_DATA_DIR / "exp2_ground_hit_optimal/episodes.json").read_text())
    gh_nom_d = json.loads((EXP2_DATA_DIR / "exp2_ground_hit_nominal/episodes.json").read_text())

    js_s, js_e = js_d["summary"], js_d["episodes"]
    opt_s, opt_e = gh_opt_d["summary"], gh_opt_d["episodes"]
    nom_s, nom_e = gh_nom_d["summary"], gh_nom_d["episodes"]

    # Exact paired statistical tests across A+B+C1 (N=384), A+B (N=256), and d=0 (N=128)
    abc1_z = ("zone_a_micro", "zone_b_approach", "zone_c1_extend")
    ab_z = ("zone_a_micro", "zone_b_approach")
    stats_out = {
        "ours_vs_ground_optimal_abc1": paired_tests(js_e, opt_e, abc1_z),
        "ours_vs_ground_nominal_abc1": paired_tests(js_e, nom_e, abc1_z),
        "ours_vs_ground_optimal_ab": paired_tests(js_e, opt_e, ab_z),
        "ours_vs_ground_optimal_d0": paired_tests(js_e, opt_e, ("d0_anchor",)),
    }
    (OUT_DIR / "exp2_paired_stats.json").write_text(json.dumps(stats_out, indent=2) + "\n")

    COL_DIR = ["max", "max", "max", "min", "min", "max", "min", "min", "max", None]
    GRP_START = {0, 2, 8}
    GRP_END = {1, 7, 9}

    sections = [
        ("Overall A+B+C1 (<i>N</i> = 384, Identical Real-Shuttle HighClear128 Serves, <i>L</i> = 4.1 m)",
         r"Overall A+B+C1 ($N{=}384$, Identical Real-Shuttle HighClear128 Serves, $L{=}4.1$\,m)", False, [
             ("Ground Hit (eth_normal_hit, Nominal Aim 3.90 m, <i>z</i>* &approx; 1.24 m)",
              r"Ground Hit (\texttt{eth\_normal\_hit}, Nominal Aim 3.90\,m, $z^*\!\approx\!1.24$\,m)", nom_s["overall_abc1_384"], "normal"),
             ("Ground Hit (eth_normal_hit, Optimal Aim 4.30 m, <i>z</i>* &approx; 1.24 m)",
              r"Ground Hit (\texttt{eth\_normal\_hit}, Optimal Aim 4.30\,m, $z^*\!\approx\!1.24$\,m)", opt_s["overall_abc1_384"], "normal"),
             ("Ours (Jump-Smash, Step 32B, <i>z</i>* &isin; [1.71, 1.90] m)",
              r"Ours (Jump-Smash, Step 32B, $z^*\!\in\![1.71, 1.90]$\,m)", js_s["overall_abc1_384"], "ours"),
         ]),
        ("Zone A ([0, 0.06) m, <i>N</i> = 128) &mdash; Micro-Step Precision",
         r"Zone A ($[0,\,0.06)\,\mathrm{m}$, $N{=}128$) --- Micro-Step Precision", False, [
             ("Ground Hit (Optimal Aim 4.30 m, <i>z</i>* &approx; 1.24 m)",
              r"Ground Hit (Optimal Aim 4.30\,m, $z^*\!\approx\!1.24$\,m)", opt_s["by_zone"]["zone_a_micro"], "normal"),
             ("Ours (Jump-Smash, Step 32B)", r"Ours (Jump-Smash, Step 32B)", js_s["by_zone"]["zone_a_micro"], "ours"),
         ]),
        ("Zone B ([0.06, 0.34) m, <i>N</i> = 128) &mdash; Dynamic Approach",
         r"Zone B ($[0.06,\,0.34)\,\mathrm{m}$, $N{=}128$) --- Dynamic Approach", False, [
             ("Ground Hit (Optimal Aim 4.30 m, <i>z</i>* &approx; 1.24 m)",
              r"Ground Hit (Optimal Aim 4.30\,m, $z^*\!\approx\!1.24$\,m)", opt_s["by_zone"]["zone_b_approach"], "normal"),
             ("Ours (Jump-Smash, Step 32B)", r"Ours (Jump-Smash, Step 32B)", js_s["by_zone"]["zone_b_approach"], "ours"),
         ]),
        ("Zone C1 ([0.34, 0.50] m, <i>N</i> = 128) &mdash; Forced-Deadline Extension",
         r"Zone C1 ($[0.34,\,0.50]\,\mathrm{m}$, $N{=}128$) --- Forced-Deadline Extension", False, [
             ("Ground Hit (Optimal Aim 4.30 m, <i>z</i>* &approx; 1.24 m)",
              r"Ground Hit (Optimal Aim 4.30\,m, $z^*\!\approx\!1.24$\,m)", opt_s["by_zone"]["zone_c1_extend"], "normal"),
             ("Ours (Jump-Smash, Step 32B)", r"Ours (Jump-Smash, Step 32B)", js_s["by_zone"]["zone_c1_extend"], "ours"),
         ]),
        ("Anchor Reference (<i>d</i> = 0 m, <i>N</i> = 128)",
         r"Anchor Reference ($d{=}0\,\mathrm{m}$, $N{=}128$)", True, [
             ("Ground Hit Anchor (Optimal Aim 4.30 m, <i>d</i> = 0)",
              r"Ground Hit Anchor (Optimal Aim 4.30\,m, $d{=}0$)", opt_s["by_zone"]["d0_anchor"], "ref"),
             ("Ours Jump-Smash Anchor (<i>d</i> = 0)", r"Ours Jump-Smash Anchor ($d{=}0$)", js_s["by_zone"]["d0_anchor"], "ref"),
         ]),
    ]

    arr_u, arr_d = '<span class="arr">&uarr;</span>', '<span class="arr">&darr;</span>'
    html_trs: list[str] = []
    tex_rows: list[str] = []
    csv_rows: list[list[Any]] = []

    for si, (sec_h, sec_t, is_ref_sec, srows) in enumerate(sections):
        if is_ref_sec:
            tex_rows.append(r"\midrule")
        else:
            if si > 0:
                tex_rows.append(r"\midrule")
            html_trs.append(f'<tr class="sec-row"><td colspan="11">{sec_h}</td></tr>')
            tex_rows.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\footnotesize\textsf{{\textbf{{{sec_t}}}}}}} \\")

        row_cells = [extract_row_cells(blk) for _, _, blk, _ in srows]
        best_vals: list[float | None] = []
        for j, dmode in enumerate(COL_DIR):
            if is_ref_sec or dmode is None:
                best_vals.append(None)
                continue
            vals = [rc[j][2] for rc in row_cells if rc[j][2] is not None]
            if len(vals) < 2:
                best_vals.append(None)
                continue
            b = max(vals) if dmode == "max" else min(vals)
            best_vals.append(None if all(abs(v - b) < 1e-9 for v in vals) else b)

        for ri, ((nh, nt, blk, kind), cells) in enumerate(zip(srows, row_cells)):
            is_last_overall = (si == len(sections) - 1) and (ri == len(srows) - 1)
            tr_cls = []
            if kind == "ours":
                tr_cls.append("ours-row")
            if kind == "ref":
                tr_cls.append("ref-row")
            if is_ref_sec and ri == 0:
                tr_cls.append("ref-first")
            if is_last_overall:
                tr_cls.append("last-row")
            tds = [f'<td class="method-td">{nh}</td>']
            tex_c = []
            for j, (ch, ct, val) in enumerate(cells):
                c_cls = []
                if j in GRP_START:
                    c_cls.append("grp-start")
                if j in GRP_END:
                    c_cls.append("grp-end")
                is_best = (best_vals[j] is not None and val is not None and abs(val - best_vals[j]) < 1e-9)
                if is_best:
                    c_cls.append("best")
                cls_s = f' class="{" ".join(c_cls)}"' if c_cls else ""
                tds.append(f"<td{cls_s}>{ch}</td>")
                if kind == "ref":
                    tex_c.append(rf"\textit{{{ct}}}")
                elif is_best:
                    tex_c.append(rf"\textbf{{{ct}}}")
                else:
                    tex_c.append(ct)
            cls_tr = f' class="{" ".join(tr_cls)}"' if tr_cls else ""
            html_trs.append(f"<tr{cls_tr}>{''.join(tds)}</tr>")
            name_t = rf"\textbf{{{nt}}}" if kind == "ours" else (rf"\textit{{{nt}}}" if kind == "ref" else nt)
            tex_rows.append(name_t + " & " + " & ".join(tex_c) + r" \\")
            csv_rows.append([
                sec_h.split("(")[0].strip(),
                nh.replace("<i>", "").replace("</i>", "").replace("&approx;", "~").replace("&isin;", "in"),
                blk["HR"]["pct"], blk["LRS"]["pct"],
                blk["z_hit_m"]["mean"], blk["z_hit_m"]["std"],
                blk["t_int_s"]["mean"], blk["t_int_s"]["std"],
                blk["theta_out_deg"]["mean"], blk["theta_out_deg"]["std"],
                blk["v_out_mps"]["mean"], blk["v_out_mps"]["std"],
                blk["d_land_m"]["mean"], blk["d_land_m"]["std"],
                blk["T_opp_s"]["mean"], blk["T_opp_s"]["std"],
                blk["DSR"]["pct"], fmt_ci(blk["DSR"]["ci95"]),
            ])

    st_main = stats_out["ours_vs_ground_optimal_abc1"]
    p_dsr = st_main["mcnemar_DSR"]["p"]
    dz = st_main["wilcoxon_z_hit_m"]["mean_diff"]
    dth = st_main["wilcoxon_theta_out_deg"]["mean_diff"]
    dtopp = st_main["wilcoxon_T_opp_s"]["mean_diff"]
    dtint = st_main["wilcoxon_t_int_s"]["mean_diff"]
    p_topp = st_main["wilcoxon_T_opp_s"]["p"]
    dv = st_main["wilcoxon_v_out_mps"]["mean_diff"]

    foot_html = (
        f"Evaluated on identical held-out Zone-HighClear128 real feathered shuttlecock trajectories (<i>m</i> = 5.2 g, <i>L</i> = 4.1 m, <i>k</i> = 0.2439 m<sup>&minus;1</sup>, <i>v<sub>T</sub></i> = 6.34 m/s, ETH <i>Science Robotics</i> 2025) at exact 16 kHz PhysX (<i>dt</i> = 62.50 &micro;s, calibrated 21.4696 kg Go2+PiPER, 1.524 m net at <i>x</i> = 1.50 m, 100.0% Go2 69% SoC BMS-safe across all 1,920 paired episodes). "
        f"HR: valid stringbed hit rate; LRS: legal opponent-court return (<i>x</i> &isin; [1.50, 8.20] m, |<i>y</i>| &le; 2.59 m, zero net/fall faults; Ground Hit achieves 88.28% / 87.50% LRS in Zones A / B); "
        f"<i>z</i><sub>hit</sub>: contact height; <i>t</i><sub>int</sub>: intercept time from <i>t</i> = 0 serve launch; &theta;<sub>out</sub>: outgoing elevation angle; <i>v</i><sub>out</sub>: outgoing shuttle speed; "
        f"<i>d</i><sub>land</sub> = <i>x</i><sub>land</sub> &minus; 1.50 m: opponent-side landing distance from the net; <i>T</i><sub>opp</sub>: post-net opponent reaction time; "
        f"DSR: Downward Smash Rate (LRS &and; &theta;<sub>out</sub> &lt; 0&deg;) with Wilson 95% CI. "
        f"Against Optimal Ground Hit (<i>N</i> = 384 A+B+C1), Jump-Smash raises contact height by <b>+{dz:.2f} m</b>, intercepts <b>{abs(dtint)*1000:.0f} ms</b> earlier, shifts attack angle by <b>{dth:.1f}&deg;</b>, increases exit speed by <b>+{dv:.2f} m/s</b>, cuts opponent reaction time by <b>{abs(dtopp):.3f} s</b> (Wilcoxon <i>p</i> = {fmt_p_html(p_topp)}), and lifts DSR from 0.00% to <b>{js_s['overall_abc1_384']['DSR']['pct']:.2f}%</b> (exact McNemar <i>p</i> = {fmt_p_html(p_dsr)})."
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{base_html_css()}</style></head>
<body><div class="wrap"><div class="tbl-container">
  <div class="caption"><span class="cap-bold">Table 2&nbsp;&nbsp;Exp. 2 Cross-Modal Tactical Comparison: Jump-Smash vs. Ground Hit on Real Feathered Shuttlecock (<i>L</i> = 4.1 m, Exact 16 kHz PhysX).</span>&nbsp;&nbsp;<span class="cap-roman"><b>Bold</b>: best per section; italic rows: <i>d</i>&nbsp;=&nbsp;0 anchor reference (<i>N</i>&nbsp;=&nbsp;128).</span></div>
  <table>
    <thead>
      <tr class="super">
        <th rowspan="2" class="method-th">Method / Zone</th>
        <th colspan="2" class="grp-blue has-cmid">Return Efficacy (%)</th>
        <th colspan="6" class="grp-blue has-cmid">Intercept &amp; Attack Kinematics (Mean &plusmn; SD)</th>
        <th colspan="2" class="grp-amber has-cmid">Downward Smash</th>
      </tr>
      <tr class="sub">
        <th class="grp-start">HR{arr_u}</th><th class="grp-end">LRS{arr_u}</th>
        <th class="grp-start"><i>z</i><sub>hit</sub>{arr_u} (m)</th><th><i>t</i><sub>int</sub>{arr_d} (s)</th>
        <th>&theta;<sub>out</sub>{arr_d} (&deg;)</th><th><i>v</i><sub>out</sub>{arr_u} (m/s)</th>
        <th><i>d</i><sub>land</sub>{arr_d} (m)</th><th class="grp-end"><i>T</i><sub>opp</sub>{arr_d} (s)</th>
        <th class="grp-start">DSR{arr_u} (%)</th><th class="grp-end">95% CI</th>
      </tr>
    </thead>
    <tbody>
      {"".join(html_trs)}
    </tbody>
  </table>
  <div class="footnote">{foot_html}</div>
</div></div></body></html>"""

    tex_lines = [
        "% Auto-generated by REAL_SHUTTLE/paper_scripts/generate_exp2_real_table.py -- do not edit by hand.",
        "% Required packages: \\usepackage{booktabs, multirow, xcolor, array, graphicx}",
        "% \\definecolor{ZoneBlue}{RGB}{15,92,145}  \\definecolor{SummaryAmber}{RGB}{196,106,0}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{\textsf{Exp.~2 Cross-Modal Tactical Comparison: Jump-Smash vs.\ Ground Hit on Real Feathered Shuttlecock ($L{=}4.1$\,m, Exact 16\,kHz PhysX).}}\quad \textbf{Bold}: best per section; italic rows: $d{=}0$ anchor reference ($N{=}128$).}",
        r"\label{tab:exp2_real_shuttle_tactical_comparison}",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\renewcommand{\arraystretch}{1.16}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\rule{0pt}{2.4ex}Method / Zone}"
        r" & \multicolumn{2}{c}{\textcolor{ZoneBlue}{\textsf{\textbf{Return Efficacy (\%)}}}}"
        r" & \multicolumn{6}{c}{\textcolor{ZoneBlue}{\textsf{\textbf{Intercept \& Attack Kinematics (Mean $\pm$ SD)}}}}"
        r" & \multicolumn{2}{c}{\textcolor{SummaryAmber}{\textsf{\textbf{Downward Smash}}}} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-9} \cmidrule(lr){10-11}",
        r" & HR$\uparrow$ & LRS$\uparrow$ & $z_{\mathrm{hit}}\uparrow$ (m) & $t_{\mathrm{int}}\downarrow$ (s) & $\theta_{\mathrm{out}}\downarrow$ ($^\circ$) & $v_{\mathrm{out}}\uparrow$ (m/s) & $d_{\mathrm{land}}\downarrow$ (m) & $T_{\mathrm{opp}}\downarrow$ (s) & DSR$\uparrow$ (\%) & 95\% CI \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\par\vspace{3pt}",
        rf"\begin{{minipage}}{{\textwidth}}\footnotesize Evaluated on identical held-out Zone-HighClear128 real feathered shuttlecock serves ($m{{=}}5.2$\,g, $L{{=}}4.1$\,m, $k{{=}}0.2439\,\mathrm{{m}}^{{-1}}$, $v_T{{=}}6.34$\,m/s) at exact 16\,kHz PhysX ($dt{{=}}62.50\,\mu\mathrm{{s}}$, 21.4696\,kg Go2+PiPER, 1.524\,m net at $x{{=}}1.50$\,m, 100.0\% BMS-safe across 1,920 paired episodes). Against Optimal Ground Hit ($N{{=}}384$ A+B+C1), Jump-Smash raises $z_{{\mathrm{{hit}}}}$ by $+{dz:.2f}$\,m, intercepts {abs(dtint)*1000:.0f}\,ms earlier, shifts $\theta_{{\mathrm{{out}}}}$ by ${dth:.1f}^\circ$, raises $v_{{\mathrm{{out}}}}$ by $+{dv:.2f}$\,m/s, cuts $T_{{\mathrm{{opp}}}}$ by ${abs(dtopp):.3f}$\,s (Wilcoxon $p{{=}}${fmt_p_tex(p_topp)}), and raises DSR from $0.00\%$ to ${js_s['overall_abc1_384']['DSR']['pct']:.2f}\%$ (McNemar $p{{=}}${fmt_p_tex(p_dsr)}).\end{{minipage}}",
        r"\end{table*}",
    ]
    (OUT_DIR / "table_exp2_tactical_comparison.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    render_html_to_png_and_pdf(html, OUT_DIR / "table_exp2_tactical_comparison.png", OUT_DIR / "table_exp2_tactical_comparison.pdf")

    with (OUT_DIR / "exp2_tactical_comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Section", "Method", "HR_pct", "LRS_pct", "z_hit_mean", "z_hit_std", "t_int_mean", "t_int_std",
                    "theta_out_mean", "theta_out_std", "v_out_mean", "v_out_std", "d_land_mean", "d_land_std",
                    "T_opp_mean", "T_opp_std", "DSR_pct", "DSR_CI95"])
        w.writerows(csv_rows)

    all_summary = {
        "shuttle_physics": js_s["shuttle_physics"],
        "ours_jump_smash": js_s,
        "ground_hit_optimal": opt_s,
        "ground_hit_nominal": nom_s,
        "paired_tests": stats_out,
    }
    (OUT_DIR / "exp2_all_summary.json").write_text(json.dumps(all_summary, indent=2) + "\n")
    print(f"[DONE] Built exp2_jump_smash_ours (640 trials) & generated Exp. 2 real-shuttle table in {OUT_DIR}")
    print(f"  Overall A+B+C1 (N=384):")
    print(f"    Ours Jump-Smash: HR={js_s['overall_abc1_384']['HR']['pct']:.2f}%, LRS={js_s['overall_abc1_384']['LRS']['pct']:.2f}%, DSR={js_s['overall_abc1_384']['DSR']['pct']:.2f}% {fmt_ci(js_s['overall_abc1_384']['DSR']['ci95'])}, z={js_s['overall_abc1_384']['z_hit_m']['mean']:.2f}m, th={js_s['overall_abc1_384']['theta_out_deg']['mean']:.1f}deg, Topp={js_s['overall_abc1_384']['T_opp_s']['mean']:.3f}s")
    print(f"    GH Optimal(4.3): HR={opt_s['overall_abc1_384']['HR']['pct']:.2f}%, LRS={opt_s['overall_abc1_384']['LRS']['pct']:.2f}%, DSR={opt_s['overall_abc1_384']['DSR']['pct']:.2f}%, z={opt_s['overall_abc1_384']['z_hit_m']['mean']:.2f}m, th={opt_s['overall_abc1_384']['theta_out_deg']['mean']:.1f}deg, Topp={opt_s['overall_abc1_384']['T_opp_s']['mean']:.3f}s")
    print(f"    GH Nominal(3.9): HR={nom_s['overall_abc1_384']['HR']['pct']:.2f}%, LRS={nom_s['overall_abc1_384']['LRS']['pct']:.2f}%, DSR={nom_s['overall_abc1_384']['DSR']['pct']:.2f}%, z={nom_s['overall_abc1_384']['z_hit_m']['mean']:.2f}m, th={nom_s['overall_abc1_384']['theta_out_deg']['mean']:.1f}deg, Topp={nom_s['overall_abc1_384']['T_opp_s']['mean']:.3f}s")


if __name__ == "__main__":
    main()
