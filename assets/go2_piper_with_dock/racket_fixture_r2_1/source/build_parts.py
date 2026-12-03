#!/usr/bin/env python3
"""PiPER Standard Flange -> Badminton Racket Quick-Release Fixture R2.1 (Bug-Fixed Print-Ready).

Fixes applied over R2:
  1. LowerJaw: Lanyard lug unioned BEFORE the 4-ear M3 hole & hex nut trap cuts (eliminates rear-left M3 blockage),
     and lanyard slot shifted cleanly to X=[-24.2,-21.2], Y=[17.5,23.5] (all surrounding walls >= 2.2 mm).
  2. Adapter: Center lightening bore limited to Z=[3.0, 10.5] mm, R=10.5 mm (eliminates the 0.34 mm paper dovetail
     floor and 0.20 mm undercut side cheeks -> continuous 3.34 mm solid deck beneath the entire dovetail).
  3. Adapter rear stop & lock pin: Slot rear stop aligned to X=-16.00 mm (flush with LowerJaw tongue) and
     transverse pin hole widened from Ø3.20 -> Ø3.30 mm for smooth Ø3 mm pin insertion while seated on stop.
  4. Adapter shoulder & plunger boss: Flange seating shoulder widened R=23.3 -> 25.0 mm (5.0 mm seat width on
     flange_link) and M4 side ball-plunger boss widened R=3.8 -> 4.2 mm (flush with Z=22.5 print bed, >=2.2 mm wall).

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

    out = Path.home() / "LZQW/Go2_Piper_v2_Isaac/with_dock/measured/racket_fixture_r2_1"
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

    def tongue(x, length, gap):
        return prism(
            x,
            length,
            [(-8 - gap, 14 - gap), (8 + gap, 14 - gap), (5.6 + gap, 22.5 + gap), (-5.6 - gap, 22.5 + gap)],
        )

    def pin():
        # Ø3.30 mm through-hole for Ø3.0 mm locking pin
        return cyl(8.0, -18.0, 18.3, 0, 36.0, 0, 1.65)

    def adapter():
        # D-plug Z=[4.0, 10.5], R=19.8 mm, flat at X=-17.8 mm
        plug = cut(zc(0, 0, 4.0, 6.5, 19.8), box(-40, -30, 3.0, 22.2, 60, 10.0))
        # Seating shoulder R=25.0 mm (5.0 mm ring on flange_link R_in=20..R_out=28.5), Z=[10.5, 14.0]
        a = union(plug, zc(0, 0, 10.5, 3.5, 25.0))
        # Lightening bore strictly inside D-plug (Z=[3.0, 10.5], R=10.5) -> 3.34 mm solid deck under dovetail!
        a = cut(a, zc(0, 0, 3.0, 7.5, 10.5))
        # Dovetail housing block Z=[13.5, 22.5], X=[-18.8, +18.8], Y=[-12.8, +12.8]
        a = union(a, box(-18.8, -12.8, 13.5, 37.6, 25.6, 9.0))
        # Dovetail slot rear stop flush at X=-16.00 mm (matches LowerJaw tongue X=-16.00 mm)
        a = cut(a, tongue(-16.0, 36.0, 0.16))
        a = cut(a, pin())
        # Side-loaded M4 ball plunger boss (R=4.2 flush with Z=22.5 top, wall=2.2 mm around M4 thread)
        a = union(a, cyl(-7.0, 12.5, 18.3, 0, 4.5, 0, 4.2))
        a = cut(a, cyl(-7.0, 17.1, 18.3, 0, -12.0, 0, 1.65))
        # 4x radial M3 tap pilot holes (Ø2.5 mm) at 45/135/225/315 deg, Z=7.0 mm (1.5 mm bottom lip after M3 tap)
        for deg in (45, 135, 225, 315):
            ux, uy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            a = cut(a, cyl(20.5 * ux, 20.5 * uy, 7.0, -10.5 * ux, -10.5 * uy, 0, 1.25))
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
            # FIX: Union lanyard lug BEFORE M3 ear holes & hex nut traps so rear-left M3 hole is 100% unobstructed!
            # Lanyard slot X=[-24.2, -21.2], Y=[17.5, 23.5] -> all surrounding walls >= 2.2 mm.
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
        # Main liner bore & dual retention-ring grooves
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
        "Adapter": adapter,
        "LowerJaw": lambda: shell(False),
        "Cap": lambda: shell(True),
        "UpperLiner": lambda: liner(True),
        "LowerLiner": lambda: liner(False),
    }

    # Print orientation transforms (applied AFTER saving assembled STEP, before saving print STL at Z=0):
    #   - Adapter: flip 180 deg around X so dovetail top (Z=22.5) sits on Z=0 and flange shoulder faces UP
    #   - LowerJaw: upright (dovetail bottom Z=14.0 on Z=0)
    #   - Cap: upright (flat split face & 4 ear bottoms Z=40.5 on Z=0)
    #   - LowerLiner / UpperLiner: stand vertically (rotate +90 deg around Y so 50 mm length is along Z)
    def orient_for_print(name: str, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        m = mesh.copy()
        if name == "Adapter":
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))
        elif name in ("LowerLiner", "UpperLiner"):
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
        # Center XY lightly only if needed? Keep clean part coordinates and put min Z exactly at 0.0!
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

        # High-quality surface mesh for 3D printing STL
        g.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
        g.option.setNumber("Mesh.MeshSizeMin", 0.35)
        g.option.setNumber("Mesh.MeshSizeMax", 1.8)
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
            f"[{name:10s}] vol={vol/1000:.2f} cm^3 | print_ext={np.round(tm_print.extents, 2)} mm | "
            f"faces={len(tm_print.faces)} | watertight={tm_print.is_watertight}",
            flush=True,
        )

    # Export combined assembled STEP (all 5 body parts)
    g.clear()
    g.model.add("Fixture_R2_1")
    for name in parts:
        o.importShapes(str(out / "cad" / f"{name}.step"))
    o.synchronize()
    g.write(str(out / "cad" / "Fixture_R2_1.step"))
    g.finalize()

    (out / "cad" / "mass_summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
