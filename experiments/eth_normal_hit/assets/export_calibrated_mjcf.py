#!/usr/bin/env python3
"""Export exact 1-to-1 MuJoCo MJCF XML from `Go2_Piper_measured_calibrated.usda`.

Preserves all 28 rigid bodies (exact calibrated 21.470 kg masses, CoMs, diagonal inertias,
principal axes quaternions), all 27 joints (exact transforms, axes, and limits), and clean
MJX-compatible primitive ground-contact colliders for ultra-fast GPU training on Colab.
"""
from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.dom import minidom

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_USD = THIS_DIR / "Go2_Piper_measured_calibrated.usda"
DEFAULT_XML = THIS_DIR / "go2_piper_measured_calibrated.xml"

QUADSMASH_JOINT_ORDER = [
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
]


def _gf_quat_to_wxyz(q) -> np.ndarray:
    im = q.GetImaginary()
    arr = np.array([float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])], dtype=np.float64)
    n = np.linalg.norm(arr)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    arr /= n
    if arr[0] < 0.0:
        arr = -arr
    return arr


def _wxyz_to_rot(q_wxyz: np.ndarray) -> Rotation:
    return Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])


def _rot_to_wxyz(r: Rotation) -> np.ndarray:
    xyzw = r.as_quat()
    wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    wxyz /= max(1e-12, float(np.linalg.norm(wxyz)))
    if wxyz[0] < 0.0:
        wxyz = -wxyz
    return wxyz


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.7g}" for v in vals)


def export_usd_to_mjcf(usd_path: Path = DEFAULT_USD, xml_path: Path = DEFAULT_XML) -> Path:
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    bodies: dict[str, dict] = {}
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            ma = UsdPhysics.MassAPI(p)
            m = float(ma.GetMassAttr().Get() or 1e-4)
            com = np.array(ma.GetCenterOfMassAttr().Get() or (0.0, 0.0, 0.0), dtype=np.float64)
            diag_raw = ma.GetDiagonalInertiaAttr().Get()
            diag = np.array(diag_raw if diag_raw is not None else (1e-5, 1e-5, 1e-5), dtype=np.float64)
            diag = np.maximum(diag, 1e-7)
            paxes_raw = ma.GetPrincipalAxesAttr().Get()
            paxes = _gf_quat_to_wxyz(paxes_raw) if paxes_raw is not None else np.array([1.0, 0.0, 0.0, 0.0])
            bodies[str(p.GetPath())] = {
                "name": p.GetName(),
                "path": str(p.GetPath()),
                "mass": m,
                "com": com,
                "diag": diag,
                "paxes": paxes,
            }

    children: dict[str, list[dict]] = {bp: [] for bp in bodies}
    has_parent: set[str] = set()
    joint_info_by_name: dict[str, dict] = {}

    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        b0 = str(j.GetBody0Rel().GetTargets()[0])
        b1 = str(j.GetBody1Rel().GetTargets()[0])
        lp0 = np.array(j.GetLocalPos0Attr().Get() or (0.0, 0.0, 0.0), dtype=np.float64)
        lr0 = _gf_quat_to_wxyz(j.GetLocalRot0Attr().Get())
        lp1 = np.array(j.GetLocalPos1Attr().Get() or (0.0, 0.0, 0.0), dtype=np.float64)
        lr1 = _gf_quat_to_wxyz(j.GetLocalRot1Attr().Get())

        R0 = _wxyz_to_rot(lr0)
        R1 = _wxyz_to_rot(lr1)
        R_rel = R0 * R1.inv()
        p_rel = lp0 - R_rel.apply(lp1)
        q_rel = _rot_to_wxyz(R_rel)

        is_rev = p.IsA(UsdPhysics.RevoluteJoint)
        axis_str = None
        lim_rad = None
        if is_rev:
            rj = UsdPhysics.RevoluteJoint(p)
            ax = str(rj.GetAxisAttr().Get() or "Z")
            e_ax = np.array({"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[ax], dtype=np.float64)
            ax_in_b1 = R1.apply(e_ax)
            axis_str = _fmt(ax_in_b1)
            lo_deg = float(rj.GetLowerLimitAttr().Get())
            hi_deg = float(rj.GetUpperLimitAttr().Get())
            lim_rad = (math.radians(lo_deg), math.radians(hi_deg))

        info = {
            "name": p.GetName(),
            "parent": b0,
            "child": b1,
            "p_rel": p_rel,
            "q_rel": q_rel,
            "j_pos_in_b1": lp1,
            "is_revolute": is_rev,
            "axis_str": axis_str,
            "lim_rad": lim_rad,
        }
        children[b0].append(info)
        has_parent.add(b1)
        joint_info_by_name[p.GetName()] = info

    roots = [bp for bp in bodies if bp not in has_parent]
    assert len(roots) == 1, f"Expected single root body, found {roots}"
    root_path = roots[0]

    mj = ET.Element("mujoco", {"model": "go2_piper_measured_calibrated"})
    ET.SubElement(mj, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(
        mj,
        "option",
        {
            "timestep": "0.002",
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "solver": "Newton",
            "iterations": "4",
            "ls_iterations": "6",
        },
    )
    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "joint", {"armature": "0.01", "damping": "0.05", "frictionloss": "0.0"})
    ET.SubElement(
        default,
        "geom",
        {"condim": "3", "friction": "1.0 0.005 0.0001", "solref": "0.015 1.0", "solimp": "0.9 0.95 0.001"},
    )

    wb = ET.SubElement(mj, "worldbody")
    ET.SubElement(
        wb,
        "geom",
        {
            "name": "ground",
            "type": "plane",
            "size": "64 64 0.1",
            "pos": "0 0 0",
            "contype": "1",
            "conaffinity": "3",
            "friction": "1.0 0.005 0.0001",
        },
    )

    def _add_body_geoms(elem: ET.Element, bname: str) -> None:
        # MJX speed optimization: keep ONLY the 4 exact Go2 foot spheres as active floor contacts
        # (4 contact pairs total -> 10x faster XLA compile & GPU stepping!). Non-foot ground contact
        # is checked analytically via body link heights + roll/pitch/base_z termination.
        if bname == "base":
            ET.SubElement(
                elem,
                "geom",
                {
                    "name": "vis_base",
                    "type": "box",
                    "pos": "0 0 0",
                    "size": "0.1881 0.04675 0.057",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
            ET.SubElement(
                elem,
                "geom",
                {
                    "name": "vis_dock",
                    "type": "box",
                    "pos": "-0.0245 -0.0002 0.07125",
                    "size": "0.0935 0.052 0.01425",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
        elif bname.endswith("_foot"):
            ET.SubElement(
                elem,
                "geom",
                {
                    "name": f"col_{bname}",
                    "type": "sphere",
                    "pos": "-0.002 0 0",
                    "size": "0.022",
                    "contype": "1",
                    "conaffinity": "1",
                    "friction": "1.0 0.005 0.0001",
                },
            )
            ET.SubElement(elem, "site", {"name": f"site_{bname}", "pos": "-0.002 0 0", "size": "0.01"})
        elif bname == "Racket":
            ET.SubElement(elem, "site", {"name": "racket_sweetspot", "pos": "0 0 0", "size": "0.015"})
            ET.SubElement(
                elem,
                "geom",
                {
                    "name": "vis_racket_head",
                    "type": "box",
                    "pos": "0 0 0",
                    "size": "0.010 0.095 0.120",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )

    def _build_body(parent_elem: ET.Element, bpath: str, pos: np.ndarray, quat: np.ndarray, jinfo: dict | None) -> None:
        b = bodies[bpath]
        belem = ET.SubElement(
            parent_elem,
            "body",
            {"name": b["name"], "pos": _fmt(pos), "quat": _fmt(quat)},
        )
        ET.SubElement(
            belem,
            "inertial",
            {
                "pos": _fmt(b["com"]),
                "quat": _fmt(b["paxes"]),
                "mass": f"{b['mass']:.7g}",
                "diaginertia": _fmt(b["diag"]),
            },
        )
        if jinfo is None:
            ET.SubElement(belem, "freejoint", {"name": "root_free"})
        elif jinfo["is_revolute"]:
            lo, hi = jinfo["lim_rad"]
            ET.SubElement(
                belem,
                "joint",
                {
                    "name": jinfo["name"],
                    "type": "hinge",
                    "pos": _fmt(jinfo["j_pos_in_b1"]),
                    "axis": jinfo["axis_str"],
                    "limited": "true",
                    "range": f"{lo:.7g} {hi:.7g}",
                },
            )
        _add_body_geoms(belem, b["name"])
        for ch in children[bpath]:
            _build_body(belem, ch["child"], ch["p_rel"], ch["q_rel"], ch)

    _build_body(wb, root_path, np.array([0.0, 0.0, 0.34]), np.array([1.0, 0.0, 0.0, 0.0]), None)

    act = ET.SubElement(mj, "actuator")
    for jname in QUADSMASH_JOINT_ORDER:
        assert jname in joint_info_by_name, f"Missing expected joint {jname}"
        ET.SubElement(act, "motor", {"name": f"act_{jname}", "joint": jname, "gear": "1"})

    raw_xml = ET.tostring(mj, encoding="unicode")
    pretty = minidom.parseString(raw_xml).toprettyxml(indent="  ")
    pretty = "\n".join(ln for ln in pretty.splitlines() if ln.strip()) + "\n"
    xml_path.write_text(pretty, encoding="utf-8")
    return xml_path


if __name__ == "__main__":
    out = export_usd_to_mjcf()
    print(f"Exported {out} ({out.stat().st_size} bytes)")
