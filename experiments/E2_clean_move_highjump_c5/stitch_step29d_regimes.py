#!/usr/bin/env python3
"""Zero-loss per-regime stitcher for Step 29D checkpoints (merges best nom, lf, hz, ext heads)."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rd = args.run_dir.resolve()
    base = torch.load(rd / "step29d_best_combined.pt", map_location="cpu", weights_only=False)
    stitched = copy.deepcopy(base)
    mapping = {
        "actor": rd / "step29d_best_nom.pt",
        "actor_lf_specialist": rd / "step29d_best_lf.pt",
        "actor_highz_specialist": rd / "step29d_best_hz.pt",
        "actor_ext_highz_specialist": rd / "step29d_best_ext.pt",
    }
    sources = {}
    for key, p in mapping.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        stitched[key] = copy.deepcopy(ck[key])
        sm = (ck.get("metadata", {}).get("causal_highz_dual") or {}).get("stage_meta") or {}
        sources[key] = sm.get("stage", p.name)
    stitched["metadata"]["causal_highz_dual"]["stitched_sources"] = sources
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stitched, args.out)
    print(f"[STITCHED] Saved {args.out} from {sources}")


if __name__ == "__main__":
    main()
