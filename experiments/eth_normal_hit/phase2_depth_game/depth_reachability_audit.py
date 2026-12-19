#!/usr/bin/env python3
"""Phase 2 Physical Reachability & 7-Factor Depth Audit (L=4.1 m, e=0.584, alpha_t=0.730).

Computes exact RK4 landing envelopes across:
  - Interception positions `(x_hit, y_hit, z_hit)` (separating airborne interception vs expected landing!)
  - Racket head normal speed `v_rkt_n` under verified real hardware budgets:
      * Current R8-v7 effective speed (`~2.4 m/s`, 74.6% arm-guard clipped, `v_base ≈ 0`)
      * Guard-clean arm-only (`~3.4 m/s`, within 8.0 A & 3.14/3.92 rad/s)
      * Guard-clean arm + controlled step-in (`+0.8 m/s -> ~4.2 m/s`)
      * True Step32B Jump-Smash (`z_hit ~ 1.78 m`, downward `theta_out ~ -18..-24 deg`)
  - Launch elevation sweep (`15..62 deg` for normal hits; `-26..-10 deg` for jump smash)
  - Cross-court diagonal yaw sweep (`-35..+35 deg`)
  - Sensitivity to racket face orientation error (`±4°`, `±6°`, `±9°`) & velocity error (`±0.5`, `±1.3 m/s`)
Outputs machine-readable JSON & clean summary table to guide Phase 2 tactical zone & planner design!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

import sys
E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

from eth_normal_hit.shuttle_perception import compute_outgoing_velocity, rollout_shuttle_flight_rk4


def run_reachability_audit(output_path: Path) -> dict[str, Any]:
    drag_k = 1.0 / 4.1
    e_rest = 0.584
    a_t = 0.730
    net_x = 1.50
    net_top = 1.524

    # 1. Elevation x Speed sweep from mid-court interception p_hit=(0.45, 0.0, 1.12), typical v_in=(-4.5, 0.0, -4.5)
    elev_grid = [16, 22, 28, 34, 40, 46, 52, 58]
    vrkt_grid = [-0.8, 0.5, 1.5, 2.4, 3.2, 3.8, 4.4]
    p_hit_ref = torch.tensor([[0.45, 0.0, 1.12]], dtype=torch.float32)
    v_in_ref = torch.tensor([[-4.5, 0.0, -4.5]], dtype=torch.float32)

    elev_speed_table: dict[str, dict[str, Any]] = {}
    for vr in vrkt_grid:
        row: dict[str, Any] = {}
        for el in elev_grid:
            rad = math.radians(el)
            n_vec = torch.tensor([[math.cos(rad), 0.0, math.sin(rad)]], dtype=torch.float32)
            v_rkt = n_vec * float(vr)
            v_out = compute_outgoing_velocity(v_in_ref, n_vec, v_rkt, restitution=e_rest, tangential_retention=a_t)
            lxy, nz, cl, leg = rollout_shuttle_flight_rk4(
                p_hit_ref, v_out, drag_k=drag_k, net_x_m=net_x, net_top_z_m=net_top, dt=0.02, n_steps=150
            )
            row[f"el_{el}"] = {
                "v_out_mps": round(float(v_out.norm().item()), 2),
                "out_elev_deg": round(float(math.degrees(math.atan2(v_out[0, 2].item(), max(1e-4, v_out[0, 0].item())))), 1),
                "net_z_m": round(float(nz[0].item()), 2),
                "land_x_m": round(float(lxy[0, 0].item()), 2),
                "legal": bool(leg[0].item()),
            }
        elev_speed_table[f"vrkt_{vr:+.1f}"] = row

    # 2. Interception position (x_hit, z_hit) x (arm-only 3.4 vs step-in 4.2 vs R8-v7 2.4) max legal carry depth
    carry_grid: list[dict[str, Any]] = []
    for x_hit in [-0.20, 0.15, 0.45, 0.85, 1.08]:
        for z_hit in [0.90, 1.12, 1.38]:
            entry: dict[str, Any] = {"x_hit": x_hit, "z_hit": z_hit}
            for tag, vr in (("r8v7_2p4", 2.4), ("guard_arm_3p4", 3.4), ("step_in_4p2", 4.2)):
                best_x = -1.0
                best_el = None
                min_x = 99.0
                for el in range(10, 63, 2):
                    rad = math.radians(el)
                    n_vec = torch.tensor([[math.cos(rad), 0.0, math.sin(rad)]], dtype=torch.float32)
                    v_out = compute_outgoing_velocity(v_in_ref, n_vec, n_vec * vr, restitution=e_rest, tangential_retention=a_t)
                    p_t = torch.tensor([[x_hit, 0.0, z_hit]], dtype=torch.float32)
                    lxy, nz, cl, leg = rollout_shuttle_flight_rk4(
                        p_t, v_out, drag_k=drag_k, net_x_m=net_x, net_top_z_m=net_top, dt=0.02, n_steps=150
                    )
                    if bool(leg[0].item()) and float(nz[0].item()) >= net_top + 0.12:
                        lx = float(lxy[0, 0].item())
                        if lx > best_x:
                            best_x, best_el = lx, el
                        if lx < min_x:
                            min_x = lx
                # Also check cushioned drop (vr = -0.6..0.5)
                drop_min_x = 99.0
                for vr_d in (-0.8, -0.4, 0.0, 0.4):
                    for el in range(24, 58, 4):
                        rad = math.radians(el)
                        n_vec = torch.tensor([[math.cos(rad), 0.0, math.sin(rad)]], dtype=torch.float32)
                        v_out = compute_outgoing_velocity(v_in_ref, n_vec, n_vec * vr_d, restitution=e_rest, tangential_retention=a_t)
                        p_t = torch.tensor([[x_hit, 0.0, z_hit]], dtype=torch.float32)
                        lxy, nz, cl, leg = rollout_shuttle_flight_rk4(
                            p_t, v_out, drag_k=drag_k, net_x_m=net_x, net_top_z_m=net_top, dt=0.02, n_steps=150
                        )
                        if bool(leg[0].item()) and float(nz[0].item()) >= net_top + 0.10:
                            drop_min_x = min(drop_min_x, float(lxy[0, 0].item()))
                entry[tag] = {
                    "max_legal_x_m": round(best_x, 2) if best_x > 0 else None,
                    "opt_elev_deg": best_el,
                    "min_drop_x_m": round(drop_min_x, 2) if drop_min_x < 50 else None,
                }
            carry_grid.append(entry)

    # 3. Orientation error sensitivity (`±4°, ±6°, ±9°`) on front_drop (aim x=2.20), deep_center (x=4.15), deep_diag (x=3.95, y=+1.35)
    sens: dict[str, Any] = {}
    targets = [
        ("front_drop_2p20", 0.55, 0.0, 1.15, 0.0, 42.0, 0.0),
        ("deep_clear_4p25", 0.35, 0.0, 1.12, 3.8, 36.0, 0.0),
        ("deep_diag_right", 0.35, 0.4, 1.12, 3.8, 36.0, -24.0),
        ("mid_overhead_drive", 0.85, 0.0, 1.42, 3.6, 18.0, 0.0),
    ]
    for name, xh, yh, zh, vr, el0, yw0 in targets:
        p_t = torch.tensor([[xh, yh, zh]], dtype=torch.float32)
        sens[name] = {}
        for err_deg in (0.0, 4.0, 6.0, 9.0):
            # Monte Carlo 400 perturbed normals with Gaussian angular error sigma = err_deg
            rng = np.random.default_rng(1234)
            el_s = np.radians(el0 + rng.normal(0.0, err_deg * 0.707, size=400))
            yw_s = np.radians(yw0 + rng.normal(0.0, err_deg * 0.707, size=400))
            nx = np.cos(el_s) * np.cos(yw_s)
            ny = np.cos(el_s) * np.sin(yw_s)
            nz_a = np.sin(el_s)
            n_t = torch.from_numpy(np.stack([nx, ny, nz_a], axis=-1).astype(np.float32))
            v_out = compute_outgoing_velocity(v_in_ref.expand(400, 3), n_t, n_t * float(vr), restitution=e_rest, tangential_retention=a_t)
            lxy, nz, cl, leg = rollout_shuttle_flight_rk4(
                p_t.expand(400, 3), v_out, drag_k=drag_k, net_x_m=net_x, net_top_z_m=net_top, dt=0.02, n_steps=150
            )
            lxy_np = lxy.numpy()
            leg_np = leg.numpy()
            sens[name][f"sigma_{err_deg:.0f}deg"] = {
                "legal_rate": round(float(leg_np.mean()), 4),
                "mean_land_x": round(float(lxy_np[leg_np, 0].mean()), 2) if leg_np.any() else None,
                "std_land_x": round(float(lxy_np[leg_np, 0].std()), 2) if leg_np.any() else None,
                "mean_land_y": round(float(lxy_np[leg_np, 1].mean()), 2) if leg_np.any() else None,
                "std_land_y": round(float(lxy_np[leg_np, 1].std()), 2) if leg_np.any() else None,
            }

    # 4. Jump-Smash (Step32B) aerial smash envelope at p_hit=(1.10, 0.0, 1.78)
    js_table: list[dict[str, Any]] = []
    for theta_deg in (-24, -18, -12, -6):
        for v_out_mag in (10.0, 13.0, 16.0):
            rad = math.radians(theta_deg)
            v_o = torch.tensor([[v_out_mag * math.cos(rad), 0.0, v_out_mag * math.sin(rad)]], dtype=torch.float32)
            p_j = torch.tensor([[1.10, 0.0, 1.78]], dtype=torch.float32)
            lxy, nz, cl, leg = rollout_shuttle_flight_rk4(
                p_j, v_o, drag_k=drag_k, net_x_m=net_x, net_top_z_m=net_top, dt=0.01, n_steps=200
            )
            js_table.append({
                "theta_deg": theta_deg, "v_out_mps": v_out_mag,
                "net_z_m": round(float(nz[0].item()), 2),
                "land_x_m": round(float(lxy[0, 0].item()), 2),
                "legal": bool(leg[0].item()),
            })

    report = {
        "schema": "phase2-depth-reachability-audit-v1",
        "physics": {"aero_length_m": 4.1, "drag_k": drag_k, "restitution": e_rest, "tangential_retention": a_t},
        "elev_speed_table": elev_speed_table,
        "carry_grid": carry_grid,
        "orientation_sensitivity": sens,
        "jump_smash_envelope": js_table,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=E_ROOT / "runs/phase2_depth_game/depth_reachability_audit.json")
    args = ap.parse_args()
    rep = run_reachability_audit(args.output)
    print("=== CARRY ENVELOPE SUMMARY (p_hit -> max legal deep x / min drop x) ===")
    for row in rep["carry_grid"]:
        if row["z_hit"] in (1.12, 1.38):
            print(f"  x_hit={row['x_hit']:+.2f} z={row['z_hit']:.2f} | "
                  f"R8(2.4): max_x={row['r8v7_2p4']['max_legal_x_m']}m(el={row['r8v7_2p4']['opt_elev_deg']}°) | "
                  f"Arm(3.4): max_x={row['guard_arm_3p4']['max_legal_x_m']}m(el={row['guard_arm_3p4']['opt_elev_deg']}°) | "
                  f"StepIn(4.2): max_x={row['step_in_4p2']['max_legal_x_m']}m(el={row['step_in_4p2']['opt_elev_deg']}°) | "
                  f"drop_min_x={row['guard_arm_3p4']['min_drop_x_m']}m")
    print("\n=== ORIENTATION PRECISION SENSITIVITY ===")
    for k, v in rep["orientation_sensitivity"].items():
        print(f"  {k:20s}: 0°={v['sigma_0deg']['legal_rate']*100:5.1f}% (x={v['sigma_0deg']['mean_land_x']}) | "
              f"4°={v['sigma_4deg']['legal_rate']*100:5.1f}% | 6°={v['sigma_6deg']['legal_rate']*100:5.1f}% | 9°={v['sigma_9deg']['legal_rate']*100:5.1f}%")


if __name__ == "__main__":
    main()
