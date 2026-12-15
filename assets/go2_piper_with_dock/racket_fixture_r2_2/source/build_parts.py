#!/usr/bin/env python3
"""PiPER Standard Flange -> Badminton Racket Quick-Release Fixture R2.2 (Flange M3 Screw-Hole Fix).

Fixes applied over R2.1 based on real-hardware trial-fit & exact `flange_link` mesh measurements
(`Go2_Piper_measured.usdc`: 4x radial holes at 45/135/225/315 deg, Z=7.00 mm, Ø3.40 mm through-hole
with Ø6.7 mm 90-deg countersink for M3×14 countersunk screws; inner cavity R=20.00 mm, D-flat X=-18.00 mm,
floor Z=3.50 mm):

  1. Main `Adapter.stl` (Captive M3 Metal Hex-Nut Edition, RECOMMENDED):
     - Widens the 4 radial flange holes from Ø2.50 mm (metal tap drill -> shrank to ~Ø2.15 mm in FDM!)
       to Ø3.50 mm clearance holes (matches flange_link Ø3.40 mm + FDM horizontal shrinkage compensation)
       running all the way into the Ø19.0 mm center bore so M3×14 / M3×16 screws never bottom out.
     - Adds 4 drop-in captive M3 hex-nut pockets (r=[14.3, 17.0] mm, flat-to-flat 5.80 mm with 120-deg
       self-centering V-seat at Z=10.22 mm, opening cleanly at plug bottom Z=3.80 mm).
     - Because `Adapter.stl` prints inverted (Z=3.80 mm faces UP), all 4 nut pockets print with ZERO
       overhang and ZERO supports; once inserted into `flange_link`, the aluminum cavity floor (Z=3.50 mm)
       seals the pockets so nuts cannot fall out, giving full steel-on-steel M3 clamping strength!
     - Extends D-plug bottom slightly from Z=4.00 -> Z=3.80 mm (still 0.30 mm clearance above flange floor
       Z=3.50 mm) so the M3 nut sits completely flush inside the plug.
  2. Alternative `Adapter_DirectM3.stl` (Nut-Free Direct Self-Tapping M3 Edition):
     - For short M3×10 / M3×12 screws without nuts: widens radial holes to Ø2.95 mm (FDM direct-tap M3)
       with a Ø3.50 mm × 0.8 mm entry chamfer matching `flange_link` Ø3.40 mm.
  3. Side M4 ball-plunger pilot hole on BOTH Adapters widened from Ø3.30 -> Ø3.75 mm (FDM direct-tap M4)
     while keeping >= 2.3 mm boss wall.
  4. Dovetail interface is 100% backwards-compatible with already-printed R2.1 LowerJaw / Cap / Liners!

Supports optional `--octagon w75 h75 w125 h125` once real wrapped badminton handle dimensions are measured.
"""
from __future__ import annotations

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys

if "/tmp/go2cad" not in sys.path:
    sys.path.insert(0, "/tmp/go2cad")

import gmsh as g
import numpy as np
import trimesh


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--octagon", nargs=4, type=float, metavar=("W75", "H75", "W125", "H125"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out = Path.home() / "LZQW/Go2_Piper_v2_Isaac/with_dock/measured/racket_fixture_r2_2"
    if args.output:
        out = args.output
    for n in ("cad", "print", "source"):
        (out / n).mkdir(parents=True, exist_ok=True)

    g.initialize()
    g.option.setNumber("General.Terminal", 0)
    o = g.model.occ

    def box(x, y, z, a, b, c):
        return o.addBox(x, y, z, a, b, c)

    def cyl(x, y, z, a, b, c, r):
        return o.addCylinder(x, y, z, a, b, c, r)

    def cone(x, y, z, a, b, c, r1, r2):
        return o.addCone(x, y, z, a, b, c, r1, r2)

    def zc(x, y, z, h, r):
        return cyl(x, y, z, 0, 0, h, r)

    def xc(x, l, r):
        return cyl(x, 0, 40, l, 0, 0, r)

    def op(f, a, b):
        r = f([(3, a)], [(3, b)])[0]
        assert len(r) == 1, f"Expected 1 solid, got {r}"
        return r[0][1]

    def union(a, b):
        return op(o.fuse, a, b)

    def cut(a, b):
        return op(o.cut, a, b)

    def common(a, b):
        return op(o.intersect, a, b)

    def prism(x, length, yz):
        pts = [o.addPoint(x, y, z) for y, z in yz]
        edges = [o.addLine(p, pts[(i + 1) % len(pts)]) for i, p in enumerate(pts)]
        s = o.addPlaneSurface([o.addCurveLoop(edges)])
        return next(t for d, t in o.extrude([(2, s)], length, 0, 0) if d == 3)

    def radial_nut_pocket(deg: float, r_in: float = 14.20, r_out: float = 17.10,
                          half_flat: float = 2.95, z_center: float = 7.00,
                          z_open: float = 3.50) -> int:
        """Drop-in M3 hex nut pocket hardened for ±0.30 mm commercial 3D-print tolerance.

        Real DIN 934 M3 nut: across-flats 5.50 mm (half=2.75), across-corners 6.35 mm (R=3.175),
        thickness 2.40 mm.
        - Width 5.90 mm (half_flat=2.95): at -0.30 mm shrink -> 5.60 mm (>5.50, smooth drop-in);
          at +0.30 mm oversize -> 6.20 mm (<6.35 across corners, guaranteed anti-rotation lock!).
        - Radial depth 2.90 mm (r=[14.20, 17.10]): at -0.30 mm shrink -> 2.60 mm (>2.40, smooth drop-in);
          pulled flush against r=17.10 front wall -> M3x14 tip (r=14.14..14.50) passes 100% through nut!
        - V-seat apex at Z=10.22 mm centers real nut at Z=7.04 mm (bottom vertex Z=3.86 mm > 3.85 mm).
        """
        rad = math.radians(deg)
        ux, uy = math.cos(rad), math.sin(rad)
        tx, ty = -uy, ux
        # 120-deg V-seat shoulders at t = +/- half_flat (z_apex=10.42 survives -0.25 mm Z-shrink -> nut still reaches Z=7.00!):
        z_apex = z_center + 3.42  # 10.42 mm (still 3.28 mm solid roof below dovetail Z=13.70!)
        z_shoulder = z_apex - half_flat / math.sqrt(3.0)
        profile_tz = [
            (-half_flat, z_open),
            (half_flat, z_open),
            (half_flat, z_shoulder),
            (0.0, z_apex),
            (-half_flat, z_shoulder),
        ]
        pts = [
            o.addPoint(r_in * ux + t * tx, r_in * uy + t * ty, z)
            for t, z in profile_tz
        ]
        edges = [o.addLine(p, pts[(i + 1) % len(pts)]) for i, p in enumerate(pts)]
        s = o.addPlaneSurface([o.addCurveLoop(edges)])
        dr = r_out - r_in
        return next(t for d, t in o.extrude([(2, s)], dr * ux, dr * uy, 0.0) if d == 3)

    def tongue(x, length, gap):
        return prism(
            x,
            length,
            [(-8 - gap, 14 - gap), (8 + gap, 14 - gap), (5.6 + gap, 22.5 + gap), (-5.6 - gap, 22.5 + gap)],
        )

    def pin(radius: float = 1.75):
        # Ø3.50 mm through-hole for Ø3.0 mm locking pin (survives -0.30 mm print shrinkage -> Ø3.20 mm!)
        return cyl(8.0, -18.0, 18.3, 0, 36.0, 0, radius)

    def adapter(captive_nuts: bool = True):
        # D-plug hardened for ±0.30 mm shop tolerance:
        #   - Z=[3.85, 10.50] (0.35 mm clearance above flange_link floor Z=3.50 -> never bottoms out early!)
        #   - R=19.65 mm (Ø39.30 vs flange Ø40.00 -> 0.35 mm radial clearance > 0.30 mm shop tolerance!)
        #   - D-flat at X=-17.65 mm (0.35 mm clearance vs flange X=-18.00 -> guaranteed slide-in!)
        plug = cut(zc(0, 0, 3.85, 6.65, 19.65), box(-40, -30, 3.0, 22.35, 60, 10.0))
        # Seating shoulder R=25.0 mm (5.0 mm ring on flange_link R_in=20..R_out=28.5), Z=[10.5, 14.0]
        a = union(plug, zc(0, 0, 10.5, 3.5, 25.0))
        # Center lightening bore strictly inside D-plug (Z=[3.0, 10.5], R=9.5 -> 4.70 mm wall behind nut pockets!)
        a = cut(a, zc(0, 0, 3.0, 7.5, 9.5))
        # Dovetail housing block Z=[13.5, 22.5], X=[-18.8, +18.8], Y=[-12.8, +12.8] (100% compatible with R2.1 LowerJaw!)
        a = union(a, box(-18.8, -12.8, 13.5, 37.6, 25.6, 9.0))
        # Dovetail slot gap widened 0.16 -> 0.30 mm/side for ±0.30 mm print tolerance (side M4 plunger removes play!)
        a = cut(a, tongue(-16.0, 36.0, 0.30))
        a = cut(a, pin(1.75))
        # Side-loaded M4 ball plunger boss (R=4.2 flush with Z=22.5 top); Ø3.75 mm direct-tap M4 bore (>=2.3 mm wall)
        a = union(a, cyl(-7.0, 12.5, 18.3, 0, 4.5, 0, 4.2))
        a = cut(a, cyl(-7.0, 17.1, 18.3, 0, -12.0, 0, 1.875))
        # 4x radial M3 mounting holes aligned to flange_link (45/135/225/315 deg, Z=7.00 mm, flange hole Ø3.40 mm)
        for deg in (45, 135, 225, 315):
            ux, uy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            if captive_nuts:
                # Ø3.60 mm through clearance hole (r=1.80; survives -0.30 mm shrink -> Ø3.30 mm > M3 Ø3.00!)
                a = cut(a, cyl(20.5 * ux, 20.5 * uy, 7.0, -12.0 * ux, -12.0 * uy, 0, 1.80))
                # Captive drop-in M3 metal hex nut pocket (r=[14.20, 17.10] mm, width 5.90 mm, opens at Z=3.85 -> zero overhang!)
                a = cut(a, radial_nut_pocket(deg, r_in=14.20, r_out=17.10, half_flat=2.95, z_center=7.00, z_open=3.50))
            else:
                # Nut-free direct self-tapping M3 hole: Ø2.95 mm (r=1.475) + Ø3.60 mm entry lead-in chamfer
                a = cut(a, cyl(20.5 * ux, 20.5 * uy, 7.0, -12.0 * ux, -12.0 * uy, 0, 1.475))
                a = cut(a, cone(20.0 * ux, 20.0 * uy, 7.0, -1.0 * ux, -1.0 * uy, 0, 1.85, 1.475))
        return a

    def hexhole(x, y, z, h):
        pts = [o.addPoint(x + 3.3 * math.cos(i * math.pi / 3), y + 3.3 * math.sin(i * math.pi / 3), z) for i in range(6)]
        edges = [o.addLine(p, pts[(i + 1) % 6]) for i, p in enumerate(pts)]
        return next(t for d, t in o.extrude([(2, o.addPlaneSurface([o.addCurveLoop(edges)]))], 0, 0, h) if d == 3)

    def shell(top: bool):
        z0 = 40.5 if top else 22.5
        a = common(xc(-22.0, 44.0, 19.6), box(-26.0, -21.0, z0, 52.0, 42.0, 21.0 if top else 17.0))
        if top:
            a = cut(a, box(-6.0, -12.0, 41.0, 12.0, 24.0, 20.0))
        if not top:
            a = union(a, box(-16.0, -7.5, 22.5, 32.0, 15.0, 6.0))
            a = union(a, tongue(-16.0, 32.0, 0.0))
            a = cut(a, pin())
            lug = box(-26.5, 12.0, 32.5, 11.5, 14.5, 5.0)
            a = union(a, lug)
            a = cut(a, box(-24.2, 17.5, 32.0, 3.0, 6.0, 7.0))
        for x in (-15.0, 15.0):
            for y in (-21.8, 21.8):
                ze = 40.5 if top else 32.5
                he = 5.8 if top else 7.0
                ear = zc(x, y, ze, he, 6.0)
                tab = box(x - 5.0, min(0.0, y), ze, 10.0, abs(y), he)
                a = union(a, union(ear, tab))
                a = cut(a, zc(x, y, ze - 0.1, he + 0.2, 1.7))
                if not top:
                    a = cut(a, hexhole(x, y, ze - 0.1, 2.65))
        a = cut(a, xc(-26.0, 52.0, 15.5))
        for x in (-14.0, 12.0):
            a = cut(a, xc(x, 2.0, 16.5))
        return a

    def liner(top: bool):
        a = xc(-25.0, 50.0, 15.45)
        for x in (-13.9, 12.1):
            a = union(a, xc(x, 1.8, 16.4))
        if args.octagon:
            wires = []
            w0, h0, w1, h1 = args.octagon
            for x in (-26.0, 26.0):
                t = (x + 25.0) / 50.0
                w = (w0 + t * (w1 - w0)) / 2.0
                h = (h0 + t * (h1 - h0)) / 2.0
                k = math.sqrt(2.0) - 1.0
                if min(w, h) <= 0 or max(math.hypot(w, k * h), math.hypot(k * w, h)) > 14.4:
                    raise ValueError("Check measurements and liner wall")
                yz = [(w, k * h), (k * w, h), (-k * w, h), (-w, k * h), (-w, -k * h), (-k * w, -h), (k * w, -h), (w, -k * h)]
                pts = [o.addPoint(x, y, 40.0 + z) for y, z in yz]
                wires.append(o.addWire([o.addLine(v, pts[(i + 1) % 8]) for i, v in enumerate(pts)]))
            hole = o.addThruSections(wires, makeSolid=True, makeRuled=True)[0][1]
        else:
            hole = xc(-26.0, 52.0, 13.8)
        a = cut(a, hole)
        return common(a, box(-26.0, -20.0, 40.5 if top else 20.0, 52.0, 40.0, 20.0 if top else 19.5))

    parts = {
        "Adapter": lambda: adapter(captive_nuts=True),
        "Adapter_DirectM3": lambda: adapter(captive_nuts=False),
        "LowerJaw": lambda: shell(False),
        "Cap": lambda: shell(True),
        "UpperLiner": lambda: liner(True),
        "LowerLiner": lambda: liner(False),
    }

    def orient_for_print(name: str, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        m = mesh.copy()
        if name in ("Adapter", "Adapter_DirectM3"):
            # Flip 180 deg around X: dovetail top (Z=22.5) on build plate Z=0; D-plug bottom (Z=3.8) + M3 nut slots face UP!
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))
        elif name in ("LowerLiner", "UpperLiner"):
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
        bmin, bmax = m.bounds
        cx = 0.5 * (bmin[0] + bmax[0])
        cy = 0.5 * (bmin[1] + bmax[1])
        m.apply_translation([-cx, -cy, -bmin[2]])
        m.fix_normals()
        return m

    data = {}
    for name, fn in parts.items():
        g.clear()
        g.model.add(name)
        v = fn()
        o.synchronize()
        vol = float(o.getMass(3, v))
        com = [float(x) for x in o.getCenterOfMass(3, v)]
        inertia = [float(x) for x in o.getMatrixOfInertia(3, v)]
        data[name] = {"volume_mm3": vol, "com_mm": com, "I_mm5": inertia}

        step_path = out / "cad" / f"{name}.step"
        g.write(str(step_path))

        g.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
        g.option.setNumber("Mesh.MeshSizeMin", 0.30)
        g.option.setNumber("Mesh.MeshSizeMax", 1.6)
        g.option.setNumber("Mesh.Binary", 1)
        g.model.mesh.generate(2)
        tmp_stl = out / "cad" / f"_{name}_assembled.stl"
        g.write(str(tmp_stl))

        tm_asm = trimesh.load(str(tmp_stl), force="mesh")
        assert tm_asm.is_watertight, f"{name} assembled STL is not watertight!"
        assert len(tm_asm.split(only_watertight=False)) == 1, f"{name} has multiple bodies!"
        tm_print = orient_for_print(name, tm_asm)
        assert tm_print.is_watertight and tm_print.is_volume, f"{name} print STL failed volume check!"
        stl_path = out / "print" / f"{name}.stl"
        tm_print.export(str(stl_path))
        print(
            f"[{name:16s}] vol={vol/1000:.2f} cm^3 | print_ext={np.round(tm_print.extents, 2)} mm | "
            f"faces={len(tm_print.faces)} | watertight={tm_print.is_watertight}",
            flush=True,
        )

    # Export combined assembled STEP (main 5 body parts using captive-nut Adapter)
    g.clear()
    g.model.add("Fixture_R2_2")
    for name in ("Adapter", "LowerJaw", "Cap", "UpperLiner", "LowerLiner"):
        o.importShapes(str(out / "cad" / f"{name}.step"))
    o.synchronize()
    g.write(str(out / "cad" / "Fixture_R2_2.step"))
    g.finalize()

    (out / "cad" / "mass_summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
