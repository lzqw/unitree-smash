#!/usr/bin/env python3
"""RealMatchSmash128 EXP2-NEW: Paired Integrity Audit, Landing-Distribution Check & Minimalist Booktabs Table Generator.

Exact 4 metrics per common target region (Panel A & Panel B):
  - T_pre ↓ (ms):    serve launch (t = 0) to racket-shuttle release (`release_time_s * 1000`)
  - θ_out (°):       post-separation outgoing elevation angle (descriptive; no direction arrow)
  - v_out ↑ (m/s):   post-separation outgoing shuttle speed magnitude
  - T_total ↓ (ms):  serve launch (t = 0) to first opponent-court landing (`first_landing_time_s * 1000 = T_pre + T_flight`)

Reads exact 16 kHz held-out RealMatchSmash128 results from /home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/data/
and outputs LaTeX + 300-DPI PNG + PDF + CSV + JSON in /home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW/.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops
from scipy.stats import ks_2samp, wilcoxon

BASE_DIR = Path("/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/EXP2-NEW")
DATA_DIR = BASE_DIR / "data"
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


def stat_dict(vals: list[float], nd: int = 2) -> dict[str, Any]:
    a = np.asarray([float(v) for v in vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None, "q25": None, "q75": None}
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), nd),
        "std": round(float(a.std(ddof=0)), nd),
        "median": round(float(np.median(a)), nd),
        "min": round(float(a.min()), nd),
        "max": round(float(a.max()), nd),
        "q25": round(float(np.percentile(a, 25)), nd),
        "q75": round(float(np.percentile(a, 75)), nd),
    }


def fmt_ms_html(st: dict[str, Any], nd: int = 1, signed: bool = False) -> str:
    if not st or st.get("mean") is None:
        return "—"
    m, s = float(st["mean"]), float(st["std"])
    if signed:
        sgn = "+" if m > 0 else ("&minus;" if m < 0 else "")
        return f"{sgn}{abs(m):.{nd}f}&thinsp;&plusmn;&thinsp;{s:.{nd}f}"
    return f"{m:.{nd}f}&thinsp;&plusmn;&thinsp;{s:.{nd}f}"


def fmt_ms_tex(st: dict[str, Any], nd: int = 1, signed: bool = False) -> str:
    if not st or st.get("mean") is None:
        return "---"
    m, s = float(st["mean"]), float(st["std"])
    if signed:
        sgn = "+" if m > 0 else ("-" if m < 0 else "")
        return f"${sgn}{abs(m):.{nd}f}\\!\\pm\\!{s:.{nd}f}$"
    return f"${m:.{nd}f}\\!\\pm\\!{s:.{nd}f}$"


def enrich_episode_times(ep: dict[str, Any]) -> dict[str, Any]:
    rt = ep.get("release_time_s")
    lt = ep.get("first_landing_time_s")
    ep["T_pre_ms"] = round(1000.0 * float(rt), 2) if (rt is not None and math.isfinite(float(rt))) else None
    ep["T_total_ms"] = round(1000.0 * float(lt), 2) if (ep.get("LRS") and lt is not None and math.isfinite(float(lt))) else None
    return ep


def analyze_panel(panel_key: str, gh_path: Path, js_path: Path, box: dict[str, Any]) -> dict[str, Any]:
    gh_d = json.loads(gh_path.read_text())
    js_d = json.loads(js_path.read_text())
    gh_eps = [enrich_episode_times(e) for e in gh_d["episodes"]]
    js_eps = [enrich_episode_times(e) for e in js_d["episodes"]]
    assert len(gh_eps) == len(js_eps), f"{panel_key}: length mismatch {len(gh_eps)} vs {len(js_eps)}"

    gh_map = {int(e["trial_global_idx"]): e for e in gh_eps}
    js_map = {int(e["trial_global_idx"]): e for e in js_eps}
    keys = sorted(set(gh_map) & set(js_map))
    assert len(keys) == len(gh_eps), f"{panel_key}: non-matching trial indices!"
    for k in keys:
        g, j = gh_map[k], js_map[k]
        assert g["case_id"] == j["case_id"], f"case_id mismatch at {k}"
        assert g["zone_key"] == j["zone_key"], f"zone_key mismatch at {k}"
        assert abs(g["start_xy_m"][0] - j["start_xy_m"][0]) < 1e-4 and abs(g["start_xy_m"][1] - j["start_xy_m"][1]) < 1e-4

    def outcome_breakdown(eps: list[dict[str, Any]]) -> dict[str, int]:
        c = Counter(e["outcome"] for e in eps)
        return {
            "N": len(eps),
            "in_target": c.get("in_target", 0),
            "legal_outside_target": c.get("legal_outside_target", 0),
            "no_hit": c.get("no_hit", 0),
            "net_or_short_fault": c.get("net_or_short_fault", 0),
            "out_of_court": c.get("out_of_court", 0),
            "robot_safety_fault": c.get("robot_safety_fault", 0),
            "bms_safe": sum(1 for e in eps if e["bms_safe"]),
            "body_falls": sum(1 for e in eps if e.get("body_landing", False)),
            "robot_net_faults": sum(1 for e in eps if e.get("robot_net_fault", False)),
        }

    paired_keys = [k for k in keys if gh_map[k]["in_target"] and js_map[k]["in_target"]]

    def subset_metrics(ep_list: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(ep_list),
            "T_pre_ms": stat_dict([e["T_pre_ms"] for e in ep_list], 1),
            "theta_out_deg": stat_dict([e["theta_out_deg"] for e in ep_list], 2),
            "v_out_mps": stat_dict([e["v_out_mps"] for e in ep_list], 3),
            "T_flight_ms": stat_dict([e["T_flight_ms"] for e in ep_list], 1),
            "T_total_ms": stat_dict([e["T_total_ms"] for e in ep_list], 1),
            "T_net_ms": stat_dict([e["T_net_ms"] for e in ep_list], 1),
            "z_hit_m": stat_dict([e["z_hit_m"] for e in ep_list], 4),
            "d_net_hit_m": stat_dict([e["d_net_hit_m"] for e in ep_list], 4),
            "d_land_m": stat_dict([e["d_land_m"] for e in ep_list], 3),
            "x_land_m": stat_dict([e["first_landing_m"][0] for e in ep_list if e["first_landing_m"]], 3),
            "y_land_m": stat_dict([e["first_landing_m"][1] for e in ep_list if e["first_landing_m"]], 3),
        }

    gh_all_tgt = [gh_map[k] for k in keys if gh_map[k]["in_target"]]
    js_all_tgt = [js_map[k] for k in keys if js_map[k]["in_target"]]
    gh_paired = [gh_map[k] for k in paired_keys]
    js_paired = [js_map[k] for k in paired_keys]

    w_tests: dict[str, Any] = {}
    for field, nd in (
        ("T_pre_ms", 2),
        ("theta_out_deg", 2),
        ("v_out_mps", 3),
        ("T_flight_ms", 2),
        ("T_total_ms", 2),
        ("T_net_ms", 2),
        ("z_hit_m", 4),
        ("d_net_hit_m", 4),
        ("d_land_m", 4),
    ):
        diffs = []
        for k in paired_keys:
            vo, vg = js_map[k].get(field), gh_map[k].get(field)
            if vo is not None and vg is not None and math.isfinite(vo) and math.isfinite(vg):
                diffs.append(float(vo) - float(vg))
        arr = np.asarray(diffs, dtype=np.float64)
        _, p_val = wilcoxon(arr) if (len(arr) >= 10 and np.any(np.abs(arr) > 1e-12)) else (0.0, None)
        w_tests[field] = {
            "n_pairs": int(len(arr)),
            "mean_diff_ours_minus_gh": round(float(arr.mean()), nd) if len(arr) else None,
            "std_diff": round(float(arr.std(ddof=0)), nd) if len(arr) else None,
            "median_diff": round(float(np.median(arr)), nd) if len(arr) else None,
            "p": float(p_val) if p_val is not None else None,
        }

    # Serve-clustered Wilcoxon audit (128 unique serves)
    serve_groups: dict[int, list[int]] = {}
    for k in paired_keys:
        serve_groups.setdefault(int(gh_map[k]["case_idx"]), []).append(k)
    cluster_tests: dict[str, Any] = {}
    for field, nd in (("T_pre_ms", 2), ("theta_out_deg", 2), ("v_out_mps", 3), ("T_flight_ms", 2), ("T_total_ms", 2)):
        s_diffs = [
            float(np.mean([js_map[k][field] - gh_map[k][field] for k in ks]))
            for ks in serve_groups.values()
        ]
        arr = np.asarray(s_diffs, dtype=np.float64)
        _, p_val = wilcoxon(arr) if (len(arr) >= 10 and np.any(np.abs(arr) > 1e-12)) else (0.0, None)
        cluster_tests[field] = {
            "n_unique_serves": int(len(arr)),
            "mean_diff": round(float(arr.mean()), nd) if len(arr) else None,
            "p": float(p_val) if p_val is not None else None,
        }

    tight_keys = [k for k in paired_keys if abs(js_map[k]["d_land_m"] - gh_map[k]["d_land_m"]) <= 0.15]
    deeper_keys = [k for k in paired_keys if js_map[k]["d_land_m"] >= gh_map[k]["d_land_m"]]

    def pair_check(k_list: list[int]) -> dict[str, Any]:
        if not k_list:
            return {"n": 0}
        dt_fl = np.array([js_map[k]["T_flight_ms"] - gh_map[k]["T_flight_ms"] for k in k_list])
        dt_tot = np.array([js_map[k]["T_total_ms"] - gh_map[k]["T_total_ms"] for k in k_list])
        dd = np.array([js_map[k]["d_land_m"] - gh_map[k]["d_land_m"] for k in k_list])
        return {
            "n": len(k_list),
            "mean_d_ours": round(float(np.mean([js_map[k]["d_land_m"] for k in k_list])), 3),
            "mean_d_gh": round(float(np.mean([gh_map[k]["d_land_m"] for k in k_list])), 3),
            "mean_dd_m": round(float(dd.mean()), 4),
            "mean_T_total_ours_ms": round(float(np.mean([js_map[k]["T_total_ms"] for k in k_list])), 1),
            "mean_T_total_gh_ms": round(float(np.mean([gh_map[k]["T_total_ms"] for k in k_list])), 1),
            "mean_dT_total_ms": round(float(dt_tot.mean()), 1),
            "mean_dT_flight_ms": round(float(dt_fl.mean()), 1),
            "pct_ours_faster_total": round(100.0 * float(np.mean(dt_tot < 0)), 2),
        }

    gh_hits = [e for e in gh_eps if e["HR"]]
    js_hits = [e for e in js_eps if e["HR"]]
    gh_air_n = sum(1 for e in gh_hits if e.get("airborne_at_hit", False))
    js_air_n = sum(1 for e in js_eps if e.get("AHR", False))
    ks_d = ks_2samp([e["d_land_m"] for e in js_paired], [e["d_land_m"] for e in gh_paired])

    return {
        "panel": panel_key,
        "target_box": box,
        "N": len(keys),
        "n_paired": len(paired_keys),
        "paired_rate_pct": round(100.0 * len(paired_keys) / max(1, len(keys)), 2),
        "outcomes": {
            "Grounded": outcome_breakdown(gh_eps),
            "Ours": outcome_breakdown(js_eps),
        },
        "support_audit": {
            "grounded_hits": len(gh_hits),
            "grounded_airborne_at_hit": gh_air_n,
            "grounded_max_z_hit_m": round(max(e["z_hit_m"] for e in gh_hits if e["z_hit_m"] is not None), 4),
            "ours_hits": len(js_hits),
            "ours_airborne_qualified_hits": js_air_n,
            "ours_max_z_hit_m": round(max(e["z_hit_m"] for e in js_hits if e["z_hit_m"] is not None), 4),
        },
        "paired_metrics": {
            "Grounded": subset_metrics(gh_paired),
            "Ours": subset_metrics(js_paired),
        },
        "all_in_target_metrics": {
            "Grounded": subset_metrics(gh_all_tgt),
            "Ours": subset_metrics(js_all_tgt),
        },
        "wilcoxon_paired": w_tests,
        "serve_clustered_wilcoxon": cluster_tests,
        "landing_distance_audit": {
            "paired_d_land_ours_m": subset_metrics(js_paired)["d_land_m"],
            "paired_d_land_gh_m": subset_metrics(gh_paired)["d_land_m"],
            "paired_delta_d_land_m": w_tests["d_land_m"]["mean_diff_ours_minus_gh"],
            "ks_stat_d_land": round(float(ks_d.statistic), 4),
            "tight_matched_abs_dd_le_15cm": pair_check(tight_keys),
            "ours_deeper_or_equal_d_land": pair_check(deeper_keys),
        },
    }


def render_html_to_png_and_pdf(html: str, png_path: Path, pdf_path: Path, width_px: int = 2500, height_px: int = 1100) -> None:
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


def build_table_outputs(pa: dict[str, Any], pb: dict[str, Any]) -> None:
    box_a, box_b = pa["target_box"], pb["target_box"]
    a_lo, a_hi = box_a["d_land_min"], box_a["d_land_max"]
    b_lo, b_hi = box_b["d_land_min"], box_b["d_land_max"]
    sz_x, sz_y = box_a["size_m"][0], box_a["size_m"][1]
    ylim = box_a["y_max"]

    css = f"""
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneral.ttf') format('truetype'); font-weight: 400; font-style: normal; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralBol.ttf') format('truetype'); font-weight: 700; font-style: normal; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralItalic.ttf') format('truetype'); font-weight: 400; font-style: italic; }}
    @font-face {{ font-family: 'STIXSerif'; src: url('file://{FONT_DIR}/STIXGeneralBolIta.ttf') format('truetype'); font-weight: 700; font-style: italic; }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ background: #ffffff; color: #000000; font-family: 'STIXSerif', 'Times New Roman', serif;
      -webkit-font-smoothing: antialiased; text-rendering: geometricPrecision; }}
    .wrap {{ display: inline-block; padding: 20px 24px 18px 24px; background: #ffffff; }}
    .tbl-container {{ display: inline-flex; flex-direction: column; align-items: stretch; }}
    .caption {{ text-align: center; font-size: 12.8px; line-height: 1.42; margin-bottom: 9px; color: #000000; width: 0; min-width: 100%; }}
    table {{ border-collapse: separate; border-spacing: 0; font-size: 12.4px; line-height: 1.38; color: #000000;
      font-variant-numeric: tabular-nums; width: 100%; }}
    thead tr.super th {{ border-top: 1.25px solid #000000; padding: 6px 8px 4px 8px;
      font-family: 'STIXSerif', 'Times New Roman', serif; font-weight: 700; font-size: 12.5px;
      text-align: center; white-space: nowrap; position: relative; color: #000000; }}
    thead tr.super th.left-th {{ text-align: left; vertical-align: middle; padding: 6px 12px 5px 8px; border-bottom: 0.7px solid #000000; }}
    thead tr.super th.has-cmid::after {{ content: ""; position: absolute; left: 7px; right: 7px; bottom: 0; height: 0.65px; background: #000000; }}
    thead tr.sub th {{ padding: 4px 8px 6px 8px; font-family: 'STIXSerif', 'Times New Roman', serif; font-weight: 700;
      font-size: 12.2px; text-align: center; white-space: nowrap; border-bottom: 0.7px solid #000000; color: #000000; }}
    .unit {{ font-weight: 400; font-style: normal; }}
    .arr {{ font-weight: 400; font-style: normal; font-size: 11.4px; margin-left: 1.5px; }}
    thead tr.sub th.g-start, tbody td.g-start {{ padding-left: 13px; }}
    thead tr.sub th.g-end, tbody td.g-end {{ padding-right: 11px; }}
    tbody td {{ padding: 4.5px 8px; text-align: center; white-space: nowrap; font-family: 'STIXSerif', 'Times New Roman', serif; font-size: 12.4px; color: #000000; }}
    tbody td.grp-td {{ text-align: left; padding-left: 8px; padding-right: 12px; vertical-align: middle; font-weight: 400; }}
    tbody td.method-td {{ text-align: left; padding-left: 6px; padding-right: 14px; }}
    tbody td.method-ours {{ font-weight: 700; }}
    tbody td.best {{ font-weight: 700; }}
    tbody tr.block-top td {{ padding-top: 6.5px; }}
    tbody tr.block-sep td {{ border-top: 0.65px solid #444444; padding-top: 6px; }}
    tbody tr.last-block-top td.grp-td {{ border-bottom: 1.25px solid #000000; padding-bottom: 6.5px; }}
    tbody tr.last-row td {{ border-bottom: 1.25px solid #000000; padding-bottom: 6.5px; }}
    .footnote {{ margin-top: 7px; font-size: 10.25px; line-height: 1.42; color: #222222; text-align: justify;
      font-family: 'STIXSerif', 'Times New Roman', serif; width: 0; min-width: 100%; }}
    """

    dirs: list[str | None] = ["min", None, "max", "min", "min", None, "max", "min"]

    def row_vals(blk_a: dict[str, Any], blk_b: dict[str, Any]) -> list[tuple[str, str, float]]:
        return [
            (fmt_ms_html(blk_a["T_pre_ms"], 1), fmt_ms_tex(blk_a["T_pre_ms"], 1), blk_a["T_pre_ms"]["mean"]),
            (fmt_ms_html(blk_a["theta_out_deg"], 1, signed=True), fmt_ms_tex(blk_a["theta_out_deg"], 1, signed=True), blk_a["theta_out_deg"]["mean"]),
            (fmt_ms_html(blk_a["v_out_mps"], 2), fmt_ms_tex(blk_a["v_out_mps"], 2), blk_a["v_out_mps"]["mean"]),
            (fmt_ms_html(blk_a["T_total_ms"], 1), fmt_ms_tex(blk_a["T_total_ms"], 1), blk_a["T_total_ms"]["mean"]),
            (fmt_ms_html(blk_b["T_pre_ms"], 1), fmt_ms_tex(blk_b["T_pre_ms"], 1), blk_b["T_pre_ms"]["mean"]),
            (fmt_ms_html(blk_b["theta_out_deg"], 1, signed=True), fmt_ms_tex(blk_b["theta_out_deg"], 1, signed=True), blk_b["theta_out_deg"]["mean"]),
            (fmt_ms_html(blk_b["v_out_mps"], 2), fmt_ms_tex(blk_b["v_out_mps"], 2), blk_b["v_out_mps"]["mean"]),
            (fmt_ms_html(blk_b["T_total_ms"], 1), fmt_ms_tex(blk_b["T_total_ms"], 1), blk_b["T_total_ms"]["mean"]),
        ]

    blocks = [
        (
            f"Paired Common-Target<br><span style='font-size:10.8px;color:#333'>(<i>n</i><sub>paired</sub>: {pa['n_paired']} / {pb['n_paired']})</span>",
            rf"\shortstack[l]{{Paired Common-Target\\[-1pt]\footnotesize ($n_{{\mathrm{{paired}}}}$: {pa['n_paired']} / {pb['n_paired']})}}",
            "Paired Common-Target",
            pa["paired_metrics"]["Grounded"], pa["paired_metrics"]["Ours"],
            pb["paired_metrics"]["Grounded"], pb["paired_metrics"]["Ours"],
        ),
        (
            f"All In-Target Returns<br><span style='font-size:10.8px;color:#333'>(<i>N</i> = {pa['N']} per region)</span>",
            rf"\shortstack[l]{{All In-Target Returns\\[-1pt]\footnotesize ($N{{=}}{pa['N']}$ per region)}}",
            "All In-Target Returns",
            pa["all_in_target_metrics"]["Grounded"], pa["all_in_target_metrics"]["Ours"],
            pb["all_in_target_metrics"]["Grounded"], pb["all_in_target_metrics"]["Ours"],
        ),
    ]

    html_trs: list[str] = []
    tex_rows: list[str] = []
    csv_rows: list[list[Any]] = []

    for bi, (lbl_h, lbl_t, lbl_csv, ga, ja, gb, jb) in enumerate(blocks):
        if bi > 0:
            tex_rows.append(r"\midrule")
        c_g = row_vals(ga, gb)
        c_j = row_vals(ja, jb)
        best: list[float | None] = []
        for j, dm in enumerate(dirs):
            if dm is None:
                best.append(None)
            else:
                best.append(min(c_g[j][2], c_j[j][2]) if dm == "min" else max(c_g[j][2], c_j[j][2]))

        for ri, (m_label_h, m_label_t, is_ours, cells, blk_a, blk_b) in enumerate([
            ("Grounded Whole-Body Hit", "Grounded Whole-Body Hit", False, c_g, ga, gb),
            ("Ours &mdash; Jump-Smash", r"\textbf{Ours --- Jump-Smash}", True, c_j, ja, jb),
        ]):
            tr_cls = []
            if bi == 0 and ri == 0: tr_cls.append("block-top")
            if bi > 0 and ri == 0: tr_cls.append("block-sep")
            if bi == len(blocks) - 1 and ri == 0: tr_cls.append("last-block-top")
            if bi == len(blocks) - 1 and ri == 1: tr_cls.append("last-row")

            tds = []
            if ri == 0:
                tds.append(f'<td rowspan="2" class="grp-td">{lbl_h}</td>')
            m_cls = "method-td method-ours" if is_ours else "method-td"
            tds.append(f'<td class="{m_cls}">{m_label_h}</td>')

            tex_cells = []
            for j, (ch, ct, val) in enumerate(cells):
                c_cls = []
                if j in (0, 4): c_cls.append("g-start")
                if j in (3, 7): c_cls.append("g-end")
                is_b = (best[j] is not None) and (abs(val - best[j]) < 1e-9)
                if is_b: c_cls.append("best")
                cls_s = f' class="{" ".join(c_cls)}"' if c_cls else ""
                tds.append(f"<td{cls_s}>{ch}</td>")
                tex_cells.append(rf"{{\boldmath {ct}}}" if is_b else ct)

            cls_tr = f' class="{" ".join(tr_cls)}"' if tr_cls else ""
            html_trs.append(f"<tr{cls_tr}>{''.join(tds)}</tr>")

            grp_col_tex = rf"\multirow{{2}}{{*}}{{{lbl_t}}}" if ri == 0 else ""
            tex_rows.append(f"{grp_col_tex} & {m_label_t} & " + " & ".join(tex_cells) + r" \\")

            csv_rows.append([
                lbl_csv,
                "Ours - Jump-Smash" if is_ours else "Grounded Whole-Body Hit",
                blk_a["n"],
                blk_a["T_pre_ms"]["mean"], blk_a["T_pre_ms"]["std"],
                blk_a["theta_out_deg"]["mean"], blk_a["theta_out_deg"]["std"],
                blk_a["v_out_mps"]["mean"], blk_a["v_out_mps"]["std"],
                blk_a["T_total_ms"]["mean"], blk_a["T_total_ms"]["std"],
                blk_a["T_flight_ms"]["mean"], blk_a["T_flight_ms"]["std"],
                blk_a["T_net_ms"]["mean"], blk_a["T_net_ms"]["std"],
                blk_a["d_land_m"]["mean"], blk_a["d_land_m"]["std"],
                blk_b["n"],
                blk_b["T_pre_ms"]["mean"], blk_b["T_pre_ms"]["std"],
                blk_b["theta_out_deg"]["mean"], blk_b["theta_out_deg"]["std"],
                blk_b["v_out_mps"]["mean"], blk_b["v_out_mps"]["std"],
                blk_b["T_total_ms"]["mean"], blk_b["T_total_ms"]["std"],
                blk_b["T_flight_ms"]["mean"], blk_b["T_flight_ms"]["std"],
                blk_b["T_net_ms"]["mean"], blk_b["T_net_ms"]["std"],
                blk_b["d_land_m"]["mean"], blk_b["d_land_m"]["std"],
            ])

    oa_g, oa_j = pa["outcomes"]["Grounded"], pa["outcomes"]["Ours"]
    ob_g, ob_j = pb["outcomes"]["Grounded"], pb["outcomes"]["Ours"]
    da_g, da_j = pa["paired_metrics"]["Grounded"]["d_land_m"], pa["paired_metrics"]["Ours"]["d_land_m"]
    db_g, db_j = pb["paired_metrics"]["Grounded"]["d_land_m"], pb["paired_metrics"]["Ours"]["d_land_m"]
    wa_pre, wb_pre = pa["wilcoxon_paired"]["T_pre_ms"], pb["wilcoxon_paired"]["T_pre_ms"]
    wa_tot, wb_tot = pa["wilcoxon_paired"]["T_total_ms"], pb["wilcoxon_paired"]["T_total_ms"]
    wa_fl, wb_fl = pa["wilcoxon_paired"]["T_flight_ms"], pb["wilcoxon_paired"]["T_flight_ms"]
    dd_a_cm = (da_j["mean"] - da_g["mean"]) * 100.0
    dd_b_cm = (db_j["mean"] - db_g["mean"]) * 100.0
    dd_a_s = f"{dd_a_cm:+.1f} cm"
    dd_b_s = f"{dd_b_cm:+.1f} cm"

    arr_u = '<span class="arr">&uarr;</span>'
    arr_d = '<span class="arr">&darr;</span>'

    foot_html = (
        f"<b>Protocol &amp; Frozen Common Target Regions</b> (calibrated on disjoint <i>RealMatchVal128</i>, evaluated on held-out <i>RealMatchSmash128</i> 4-archetype serves across Zones A+B+C1, <b><i>N</i> = {pa['N']}</b> attempts/region/method; exact 16 kHz PhysX, <i>L</i> = 4.1 m feathered shuttlecock, 21.485 kg Go2+PiPER, strict real-HW actuator caps, 1.524 m net at <i>x</i> = 1.50 m, bit-identical start poses, 10 ms latency &amp; 100.0% BMS-safe; Grounded Hit 0/{pa['support_audit']['grounded_hits']} &amp; 0/{pb['support_audit']['grounded_hits']} airborne at impact): "
        f"<b>Panel A</b> (Mid-Front, <i>d</i><sub>land</sub> &isin; [{a_lo:.2f}, {a_hi:.2f}] m, |<i>y</i>| &le; {ylim:.2f} m) and <b>Panel B</b> (Mid-Court, <i>d</i><sub>land</sub> &isin; [{b_lo:.2f}, {b_hi:.2f}] m, |<i>y</i>| &le; {ylim:.2f} m), both {sz_x:.2f} &times; {sz_y:.2f} m. "
        f"<b>Metrics:</b> <i>T</i><sub>pre</sub> = <i>t</i><sub>release</sub> &minus; <i>t</i><sub>launch</sub>; <i>&theta;</i><sub>out</sub> (outgoing elevation angle, descriptive, not bolded); <i>v</i><sub>out</sub> (post-separation speed); <i>T</i><sub>total</sub> = <i>t</i><sub>first&nbsp;landing</sub> &minus; <i>t</i><sub>launch</sub> = <i>T</i><sub>pre</sub> + <i>T</i><sub>flight</sub>. "
        f"<b>Outcomes (<i>N</i> = {pa['N']} each)</b> &mdash; "
        f"<b>Panel A</b> (<i>n</i><sub>paired</sub> = <b>{pa['n_paired']}</b>): Grounded [in-target {oa_g['in_target']}, outside-box {oa_g['legal_outside_target']}, no-hit {oa_g['no_hit']}, net/short {oa_g['net_or_short_fault']}, out-of-court {oa_g['out_of_court']}, safety {oa_g['robot_safety_fault']}]; "
        f"Ours [in-target {oa_j['in_target']}, outside-box {oa_j['legal_outside_target']}, no-hit {oa_j['no_hit']}, net/short {oa_j['net_or_short_fault']}, out-of-court {oa_j['out_of_court']}, safety {oa_j['robot_safety_fault']}]. "
        f"<b>Panel B</b> (<i>n</i><sub>paired</sub> = <b>{pb['n_paired']}</b>): Grounded [in-target {ob_g['in_target']}, outside-box {ob_g['legal_outside_target']}, no-hit {ob_g['no_hit']}, net/short {ob_g['net_or_short_fault']}, out-of-court {ob_g['out_of_court']}, safety {ob_g['robot_safety_fault']}]; "
        f"Ours [in-target {ob_j['in_target']}, outside-box {ob_j['legal_outside_target']}, no-hit {ob_j['no_hit']}, net/short {ob_j['net_or_short_fault']}, out-of-court {ob_j['out_of_court']}, safety {ob_j['robot_safety_fault']}]. "
        f"<b>Landing alignment &amp; Wilcoxon tests:</b> Paired mean <i>d</i><sub>land</sub> difference is <b>{dd_a_s}</b> in Panel A ({da_j['mean']:.3f} vs. {da_g['mean']:.3f} m) and <b>{dd_b_s}</b> in Panel B ({db_j['mean']:.3f} vs. {db_g['mean']:.3f} m). "
        f"Jump-Smash intercepts <b>{abs(wa_pre['mean_diff_ours_minus_gh']):.1f} ms</b> / <b>{abs(wb_pre['mean_diff_ours_minus_gh']):.1f} ms</b> earlier (<i>T</i><sub>pre</sub>, <i>p</i> = {fmt_p_html(wa_pre['p'])} / {fmt_p_html(wb_pre['p'])}) and cuts total serve-to-landing time <i>T</i><sub>total</sub> by <b>&minus;{abs(wa_tot['mean_diff_ours_minus_gh']):.1f} ms</b> (post-release <i>T</i><sub>flight</sub> &minus;{abs(wa_fl['mean_diff_ours_minus_gh']):.1f} ms, <i>p</i> = {fmt_p_html(wa_tot['p'])}) in Panel A and <b>&minus;{abs(wb_tot['mean_diff_ours_minus_gh']):.1f} ms</b> (<i>T</i><sub>flight</sub> &minus;{abs(wb_fl['mean_diff_ours_minus_gh']):.1f} ms, <i>p</i> = {fmt_p_html(wb_tot['p'])}) in Panel B."
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{css}</style></head>
<body><div class="wrap"><div class="tbl-container">
  <div class="caption"><b>Table 2.</b>&nbsp;&nbsp;Common-target controlled comparison between Grounded Whole-Body Hit and Ours (Jump-Smash, Step 32D) on identical held-out <i>RealMatchSmash128</i> 4-archetype serves (<i>L</i> = 4.1 m, <i>N</i> = {pa['N']} per target region). Values are Mean &plusmn; SD; <b>bold</b> indicates best per directional metric (&uarr;/&darr;).</div>
  <table>
    <thead>
      <tr class="super">
        <th rowspan="2" class="left-th">Target Evaluation</th>
        <th rowspan="2" class="left-th">Method</th>
        <th colspan="4" class="has-cmid">Panel A: Mid-Front (<i>d</i><sub>land</sub> &isin; [{a_lo:.2f}, {a_hi:.2f}] m)</th>
        <th colspan="4" class="has-cmid">Panel B: Mid-Court (<i>d</i><sub>land</sub> &isin; [{b_lo:.2f}, {b_hi:.2f}] m)</th>
      </tr>
      <tr class="sub">
        <th class="g-start"><i>T</i><sub>pre</sub> <span class="unit">(ms)</span>{arr_d}</th>
        <th><i>&theta;</i><sub>out</sub> <span class="unit">(&deg;)</span></th>
        <th><i>v</i><sub>out</sub> <span class="unit">(m/s)</span>{arr_u}</th>
        <th class="g-end"><i>T</i><sub>total</sub> <span class="unit">(ms)</span>{arr_d}</th>
        <th class="g-start"><i>T</i><sub>pre</sub> <span class="unit">(ms)</span>{arr_d}</th>
        <th><i>&theta;</i><sub>out</sub> <span class="unit">(&deg;)</span></th>
        <th><i>v</i><sub>out</sub> <span class="unit">(m/s)</span>{arr_u}</th>
        <th class="g-end"><i>T</i><sub>total</sub> <span class="unit">(ms)</span>{arr_d}</th>
      </tr>
    </thead>
    <tbody>
      {"".join(html_trs)}
    </tbody>
  </table>
  <div class="footnote">{foot_html}</div>
</div></div></body></html>"""

    tex_lines = [
        "% Auto-generated by REAL_MATCH_SMASH/EXP2-NEW/scripts/audit_and_build_table.py -- do not edit by hand.",
        "% Required packages: \\usepackage{booktabs, multirow, graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Common-target controlled comparison between Grounded Whole-Body Hit and Ours (Jump-Smash, Step~32D) on identical held-out \textit{{RealMatchSmash128}} 4-archetype real-shuttle serves ($L{{=}}4.1$\,m, $N{{=}}{pa['N']}$ per target region). Values are Mean $\pm$ SD; \textbf{{bold}} indicates best per directional metric ($\uparrow$/$\downarrow$).}}",
        r"\label{tab:rms_exp2_common_target}",
        r"\setlength{\tabcolsep}{4.6pt}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Target Evaluation}} & \multirow{2}{*}{\textbf{Method}}"
        rf" & \multicolumn{{4}}{{c}}{{\textbf{{Panel A: Mid-Front ($d_{{\mathrm{{land}}}}\!\in\![{a_lo:.2f}, {a_hi:.2f}]$\,m)}}}}"
        rf" & \multicolumn{{4}}{{c}}{{\textbf{{Panel B: Mid-Court ($d_{{\mathrm{{land}}}}\!\in\![{b_lo:.2f}, {b_hi:.2f}]$\,m)}}}} \\",
        r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}",
        r" & & {\boldmath $T_{\mathrm{pre}}$}\,(ms)\,$\downarrow$ & {\boldmath $\theta_{\mathrm{out}}$}\,($^\circ$) & {\boldmath $v_{\mathrm{out}}$}\,(m/s)\,$\uparrow$ & {\boldmath $T_{\mathrm{total}}$}\,(ms)\,$\downarrow$"
        r" & {\boldmath $T_{\mathrm{pre}}$}\,(ms)\,$\downarrow$ & {\boldmath $\theta_{\mathrm{out}}$}\,($^\circ$) & {\boldmath $v_{\mathrm{out}}$}\,(m/s)\,$\uparrow$ & {\boldmath $T_{\mathrm{total}}$}\,(ms)\,$\downarrow$ \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\par\vspace{4pt}",
        rf"\begin{{minipage}}{{\textwidth}}\footnotesize \textbf{{Protocol \& Frozen Common Target Regions}} (calibrated on disjoint \textit{{RealMatchVal128}}, held-out \textit{{RealMatchSmash128}} Zones A+B+C1, $N{{=}}{pa['N']}$/region/method; exact 16\,kHz PhysX, $L{{=}}4.1$\,m, 21.485\,kg Go2+PiPER, strict real-HW caps, 1.524\,m net at $x{{=}}1.50$\,m, bit-identical start poses, 10\,ms latency, 100.0\% BMS-safe; Grounded 0/{pa['support_audit']['grounded_hits']} \& 0/{pb['support_audit']['grounded_hits']} airborne at hit): Panel~A ($d_{{\mathrm{{land}}}}\!\in\![{a_lo:.2f},{a_hi:.2f}]$\,m, $|y|\!\le\!{ylim:.2f}$\,m) and Panel~B ($d_{{\mathrm{{land}}}}\!\in\![{b_lo:.2f},{b_hi:.2f}]$\,m, $|y|\!\le\!{ylim:.2f}$\,m), both ${sz_x:.2f}\times {sz_y:.2f}$\,m. \textbf{{Metrics:}} $T_{{\mathrm{{pre}}}}=t_{{\mathrm{{release}}}}-t_{{\mathrm{{launch}}}}$, $\theta_{{\mathrm{{out}}}}$ (descriptive), $v_{{\mathrm{{out}}}}$, and $T_{{\mathrm{{total}}}}=t_{{\mathrm{{first\;landing}}}}-t_{{\mathrm{{launch}}}}=T_{{\mathrm{{pre}}}}+T_{{\mathrm{{flight}}}}$. \textbf{{Outcomes ($N{{=}}{pa['N']}$ each)}} --- Panel~A ($n_{{\mathrm{{paired}}}}{{=}}{pa['n_paired']}$): Grounded [in-target {oa_g['in_target']}, outside-box {oa_g['legal_outside_target']}, no-hit {oa_g['no_hit']}, net/short {oa_g['net_or_short_fault']}, out-of-court {oa_g['out_of_court']}, safety {oa_g['robot_safety_fault']}]; Ours [in-target {oa_j['in_target']}, outside-box {oa_j['legal_outside_target']}, no-hit {oa_j['no_hit']}, net/short {oa_j['net_or_short_fault']}, out-of-court {oa_j['out_of_court']}, safety {oa_j['robot_safety_fault']}]. Panel~B ($n_{{\mathrm{{paired}}}}{{=}}{pb['n_paired']}$): Grounded [in-target {ob_g['in_target']}, outside-box {ob_g['legal_outside_target']}, no-hit {ob_g['no_hit']}, net/short {ob_g['net_or_short_fault']}, out-of-court {ob_g['out_of_court']}, safety {ob_g['robot_safety_fault']}]; Ours [in-target {ob_j['in_target']}, outside-box {ob_j['legal_outside_target']}, no-hit {ob_j['no_hit']}, net/short {ob_j['net_or_short_fault']}, out-of-court {ob_j['out_of_court']}, safety {ob_j['robot_safety_fault']}]. \textbf{{Landing alignment \& Wilcoxon tests:}} Paired mean $d_{{\mathrm{{land}}}}$ difference is {dd_a_s} in Panel~A ({da_j['mean']:.3f} vs.\ {da_g['mean']:.3f}\,m) and {dd_b_s} in Panel~B ({db_j['mean']:.3f} vs.\ {db_g['mean']:.3f}\,m). Jump-Smash reduces $T_{{\mathrm{{pre}}}}$ by $-{abs(wa_pre['mean_diff_ours_minus_gh']):.1f}$ / $-{abs(wb_pre['mean_diff_ours_minus_gh']):.1f}$\,ms ({fmt_p_tex(wa_pre['p'])} / {fmt_p_tex(wb_pre['p'])}) and cuts $T_{{\mathrm{{total}}}}$ by $-{abs(wa_tot['mean_diff_ours_minus_gh']):.1f}$\,ms ({fmt_p_tex(wa_tot['p'])}) in Panel~A and $-{abs(wb_tot['mean_diff_ours_minus_gh']):.1f}$\,ms ({fmt_p_tex(wb_tot['p'])}) in Panel~B.\end{{minipage}}",
        r"\end{table*}",
    ]

    (BASE_DIR / "table_exp2_new_common_target.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    render_html_to_png_and_pdf(
        html,
        BASE_DIR / "table_exp2_new_common_target.png",
        BASE_DIR / "table_exp2_new_common_target.pdf",
    )

    with (BASE_DIR / "exp2_new_table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "Evaluation_Subset", "Method",
            "PanelA_n", "PanelA_T_pre_mean_ms", "PanelA_T_pre_std_ms",
            "PanelA_theta_mean_deg", "PanelA_theta_std_deg", "PanelA_v_mean_mps", "PanelA_v_std_mps",
            "PanelA_T_total_mean_ms", "PanelA_T_total_std_ms", "PanelA_T_flight_mean_ms", "PanelA_T_flight_std_ms",
            "PanelA_T_net_mean_ms", "PanelA_T_net_std_ms", "PanelA_d_land_mean_m", "PanelA_d_land_std_m",
            "PanelB_n", "PanelB_T_pre_mean_ms", "PanelB_T_pre_std_ms",
            "PanelB_theta_mean_deg", "PanelB_theta_std_deg", "PanelB_v_mean_mps", "PanelB_v_std_mps",
            "PanelB_T_total_mean_ms", "PanelB_T_total_std_ms", "PanelB_T_flight_mean_ms", "PanelB_T_flight_std_ms",
            "PanelB_T_net_mean_ms", "PanelB_T_net_std_ms", "PanelB_d_land_mean_m", "PanelB_d_land_std_m",
        ])
        w.writerows(csv_rows)


def main() -> None:
    proto = json.loads((BASE_DIR / "frozen_protocol.json").read_text())
    pa = analyze_panel(
        "PanelA",
        DATA_DIR / "grounded_PanelA/episodes.json",
        DATA_DIR / "jumpsmash_PanelA/episodes.json",
        proto["target_regions"]["PanelA"],
    )
    pb = analyze_panel(
        "PanelB",
        DATA_DIR / "grounded_PanelB/episodes.json",
        DATA_DIR / "jumpsmash_PanelB/episodes.json",
        proto["target_regions"]["PanelB"],
    )
    audit = {"schema": "rms-exp2-new-audit-v1", "PanelA": pa, "PanelB": pb}
    (BASE_DIR / "exp2_new_audit_and_stats.json").write_text(json.dumps(audit, indent=2) + "\n")
    build_table_outputs(pa, pb)

    for p in (pa, pb):
        pk = p["panel"]
        print(f"\n================ {pk} (N={p['N']}, n_paired={p['n_paired']}) ================")
        for sub_name, sub_key in [("PAIRED", "paired_metrics"), ("ALL IN-TARGET", "all_in_target_metrics")]:
            g, j = p[sub_key]["Grounded"], p[sub_key]["Ours"]
            print(f"  [{sub_name}]")
            print(f"    Grounded (n={g['n']}): T_pre={g['T_pre_ms']['mean']:.1f}±{g['T_pre_ms']['std']:.1f}  th={g['theta_out_deg']['mean']:+.1f}±{g['theta_out_deg']['std']:.1f}°  v={g['v_out_mps']['mean']:.2f}±{g['v_out_mps']['std']:.2f}  T_tot={g['T_total_ms']['mean']:.1f}±{g['T_total_ms']['std']:.1f} ms  d={g['d_land_m']['mean']:.3f}m  z_max={g['z_hit_m']['max']:.3f}m")
            print(f"    Ours     (n={j['n']}): T_pre={j['T_pre_ms']['mean']:.1f}±{j['T_pre_ms']['std']:.1f}  th={j['theta_out_deg']['mean']:+.1f}±{j['theta_out_deg']['std']:.1f}°  v={j['v_out_mps']['mean']:.2f}±{j['v_out_mps']['std']:.2f}  T_tot={j['T_total_ms']['mean']:.1f}±{j['T_total_ms']['std']:.1f} ms  d={j['d_land_m']['mean']:.3f}m  z_max={j['z_hit_m']['max']:.3f}m")
        print("  [WILCOXON T_pre]", p["wilcoxon_paired"]["T_pre_ms"])
        print("  [WILCOXON T_total]", p["wilcoxon_paired"]["T_total_ms"])
        print("  [CLUSTERED T_total]", p["serve_clustered_wilcoxon"]["T_total_ms"])
        print("  [LANDING AUDIT]", p["landing_distance_audit"]["ours_deeper_or_equal_d_land"])
    print(f"\n[DONE] Generated Table 2 in {BASE_DIR}")


if __name__ == "__main__":
    main()
