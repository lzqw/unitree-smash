#!/usr/bin/env python3
"""Step 26E: Cleanly merge orthogonal regime checkpoints into a single unified CausalHighZGatedDualActor checkpoint.

Supports combining:
  --nom-ckpt     : provides `actor` (base nominal / low-Z / wide-Y policy) and base metadata
  --highz-ckpt   : provides `actor_highz_specialist` (High-Z `dz > dz_gate_lo` specialist)
  --ext-hz-ckpt  : optional `actor_ext_highz_specialist` (`dz > dz_ext_lo`)
  --lf-ckpt      : optional `actor_lf_specialist` (`dy > dy_lf_lo` or `ev_t < fast_lf_hi`)
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nom-ckpt", type=Path, required=True)
    p.add_argument("--highz-ckpt", type=Path, required=True)
    p.add_argument("--ext-hz-ckpt", type=Path, default=None)
    p.add_argument("--lf-ckpt", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dz-gate-lo", type=float, default=None)
    p.add_argument("--dz-gate-span", type=float, default=None)
    p.add_argument("--dz-ext-lo", type=float, default=None)
    p.add_argument("--dz-ext-span", type=float, default=None)
    p.add_argument("--dy-lf-lo", type=float, default=None)
    p.add_argument("--dy-lf-span", type=float, default=None)
    p.add_argument("--fast-lf-hi", type=float, default=None)
    p.add_argument("--fast-lf-span", type=float, default=None)
    args = p.parse_args()

    ck_nom = torch.load(args.nom_ckpt, map_location="cpu", weights_only=False)
    ck_hz = torch.load(args.highz_ckpt, map_location="cpu", weights_only=False)

    out = copy.deepcopy(ck_nom)
    out["actor"] = copy.deepcopy(ck_nom["actor"])
    out["actor_highz_specialist"] = copy.deepcopy(
        ck_hz["actor_highz_specialist"] if "actor_highz_specialist" in ck_hz else ck_hz["actor"]
    )
    if args.ext_hz_ckpt is not None:
        ck_ext = torch.load(args.ext_hz_ckpt, map_location="cpu", weights_only=False)
        out["actor_ext_highz_specialist"] = copy.deepcopy(
            ck_ext["actor_ext_highz_specialist"]
            if "actor_ext_highz_specialist" in ck_ext
            else ck_ext.get("actor_highz_specialist", ck_ext["actor"])
        )
    else:
        out.pop("actor_ext_highz_specialist", None)

    if args.lf_ckpt is not None:
        ck_lf = torch.load(args.lf_ckpt, map_location="cpu", weights_only=False)
        out["actor_lf_specialist"] = copy.deepcopy(
            ck_lf["actor_lf_specialist"] if "actor_lf_specialist" in ck_lf else ck_lf["actor"]
        )
    else:
        out.pop("actor_lf_specialist", None)

    # Take High-Z physics schedule (calf_nm, push_kp, push_kd, dz_thr, dz_span, dz_gate_lo/span) from highz ckpt
    mc_hz = copy.deepcopy(
        ck_hz.get("metadata", {}).get("causal_highz_dual")
        or ck_hz.get("metadata", {}).get("t2_30nm_complete5")
        or ck_nom.get("metadata", {}).get("causal_highz_dual")
        or {}
    )
    for k_arg, k_mc in (
        ("dz_gate_lo", "dz_gate_lo"), ("dz_gate_span", "dz_gate_span"),
        ("dz_ext_lo", "dz_ext_lo"), ("dz_ext_span", "dz_ext_span"),
        ("dy_lf_lo", "dy_lf_lo"), ("dy_lf_span", "dy_lf_span"),
        ("fast_lf_hi", "fast_lf_hi"), ("fast_lf_span", "fast_lf_span"),
    ):
        v = getattr(args, k_arg)
        if v is not None:
            mc_hz[k_mc] = float(v)
    mc_hz["schema"] = "calibrated-2147kg-merged-multiregime-step26e-v1"
    mc_hz["merged_sources"] = {
        "nom_ckpt": str(args.nom_ckpt.resolve()),
        "highz_ckpt": str(args.highz_ckpt.resolve()),
        "ext_hz_ckpt": str(args.ext_hz_ckpt.resolve()) if args.ext_hz_ckpt else None,
        "lf_ckpt": str(args.lf_ckpt.resolve()) if args.lf_ckpt else None,
    }
    out["metadata"].pop("directed_oblique_jump", None)
    out["metadata"]["causal_highz_dual"] = mc_hz
    out["metadata"]["t2_30nm_complete5"] = mc_hz
    out["metadata"]["bridge_45nm_coadapt"] = mc_hz

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    keys = [k for k in ("actor", "actor_highz_specialist", "actor_ext_highz_specialist", "actor_lf_specialist") if k in out]
    print(f"[Step26E Merge OK] saved {args.output}")
    print(f"  regimes={keys} | usd={out['metadata'].get('robot_usd_path')} | mass={out['metadata'].get('robot_mass_kg')} kg")
    print(f"  calf={mc_hz.get('calf_nm')}Nm kp={mc_hz.get('push_kp')} kd={mc_hz.get('push_kd')} | dz_thr={mc_hz.get('dz_thr')} dz_gate_lo={mc_hz.get('dz_gate_lo')} span={mc_hz.get('dz_gate_span')}")


if __name__ == "__main__":
    main()
