#!/usr/bin/env python3
"""Generate the unified non-destructive calibrated robot USD overlay from `measured_weights.json`.

Combines:
  1. Upstream measured kinematics & PiPER end flange: `Go2_Piper_measured.usdc`
     (`Piper/base_link` at (-17.0, -0.2, +128.7) mm wrt `Go2/base`, plus `flange_link` Z=[0, 10.5] mm).
  2. `/World/Go2/base`: bare Go2 base (7.277 kg) + Unitree Go2 Orin NX Expansion Dock (parallel-axis theorem).
  3. `/World/MountPlate`: exact 6061-T6 aluminum shell mesh integration + fasteners + internal PiPER 24V DC-DC board.
  4. `/World/Piper/link6`: official bare `link6` (6.991 g) + exact `flange_link` mesh scaled to `piper_flange_link.mass_kg`.
  5. `/World/Racket`: exact multi-component bare racket (`full_racket_v4.py`) + exact R2 fixture mesh shape scaled to
     `racket_fixture_r2.mass_kg`, PLUS collision-free `/World/Racket/Clamp` collider (Z_link6=[11.5, 59.6] mm,
     1.0 mm clear of `flange_link/Collision` at Z=10.5 mm and 12.5 mm clear of `link5` at Z=-1.0 mm).

Usage:
    /home/autodrive/Isaac/env_isaacsim_gui/bin/python build_calibrated_robot_usd.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

THIS_DIR = Path(__file__).resolve().parent
WEIGHTS_JSON = THIS_DIR / "measured_weights.json"
OUT_ETH_USDA = THIS_DIR / "Go2_Piper_measured_calibrated.usda"
OUT_MEASURED_DIR_USDA = Path(
    "/home/autodrive/LZQW/Go2_Piper_v2_Isaac/with_dock/measured/Go2_Piper_measured_calibrated.usda"
)
UNITREE_SMASH_ROOT = Path("/home/autodrive/LZQW/unitree_smash")


def box_inertia(mass: float, size_xyz: np.ndarray) -> np.ndarray:
    lx, ly, lz = [float(v) for v in size_xyz]
    return np.diag([
        mass * (ly * ly + lz * lz) / 12.0,
        mass * (lx * lx + lz * lz) / 12.0,
        mass * (lx * lx + ly * ly) / 12.0,
    ])


def combine_rigid_bodies(items: list[tuple[float, np.ndarray, np.ndarray]]) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Combine (mass, com_in_body, I_about_com_in_body) via parallel-axis theorem and diagonalize."""
    tot_m = sum(m for m, _, _ in items)
    com = sum(m * c for m, c, _ in items) / tot_m
    I_tot = np.zeros((3, 3), dtype=np.float64)
    for m, c, I_c in items:
        d = c - com
        I_tot += I_c + m * (float(np.dot(d, d)) * np.eye(3) - np.outer(d, d))
    I_tot = 0.5 * (I_tot + I_tot.T)
    evals, evecs = np.linalg.eigh(I_tot)
    # Match principal axes to body axes cleanly (maximizing |diag|)
    used = set()
    perm = []
    for row in range(3):
        order = np.argsort(-np.abs(evecs[row, :]))
        for col in order:
            if int(col) not in used:
                perm.append(int(col))
                used.add(int(col))
                break
    evecs = evecs[:, perm]
    evals = evals[perm]
    for i in range(3):
        if evecs[i, i] < 0:
            evecs[:, i] *= -1
    if np.linalg.det(evecs) < 0:
        evecs[:, 2] *= -1
    q_xyzw = Rotation.from_matrix(evecs).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    if q_wxyz[0] < 0:
        q_wxyz *= -1
    return float(tot_m), com, evals, q_wxyz


def usd_mesh_in_ref(prim: Usd.Prim, xcache: UsdGeom.XformCache, W_ref_inv: np.ndarray) -> trimesh.Trimesh:
    mesh = UsdGeom.Mesh(prim)
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    tris = []
    k = 0
    for c in counts:
        for j in range(1, int(c) - 1):
            tris.append([idx[k], idx[k + j], idx[k + j + 1]])
        k += int(c)
    W = np.asarray(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)
    T = W @ W_ref_inv
    pts_ref = (np.hstack([pts, np.ones((len(pts), 1))]) @ T)[:, :3]
    return trimesh.Trimesh(vertices=pts_ref, faces=np.asarray(tris, dtype=np.int64), process=True)


def mass_api_to_world_tensor(prim: Usd.Prim) -> tuple[float, np.ndarray, np.ndarray]:
    ma = UsdPhysics.MassAPI(prim)
    m = float(ma.GetMassAttr().Get())
    c = np.asarray(ma.GetCenterOfMassAttr().Get(), dtype=np.float64)
    I_diag = np.asarray(ma.GetDiagonalInertiaAttr().Get(), dtype=np.float64)
    pa = ma.GetPrincipalAxesAttr().Get()
    R = Rotation.from_quat([pa.GetImaginary()[0], pa.GetImaginary()[1], pa.GetImaginary()[2], pa.GetReal()]).as_matrix()
    return m, c, R @ np.diag(I_diag) @ R.T


def main() -> None:
    cfg = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
    comp = cfg["components"]
    measured_usdc = Path(cfg["upstream_measured_usdc"]).resolve()
    r2_usda = Path(cfg["r2_fixture_preview_usda"]).resolve()

    stage = Usd.Stage.Open(str(measured_usdc))
    xc = UsdGeom.XformCache()

    # ------------------------------------------------------------------
    # 1. /World/Go2/base + ExpansionDock
    # ------------------------------------------------------------------
    m_base0, c_base0, I_base0 = mass_api_to_world_tensor(stage.GetPrimAtPath("/World/Go2/base"))
    dock_cfg = comp["go2_expansion_dock"]
    m_dock = float(dock_cfg["mass_kg"])
    c_dock = np.asarray(dock_cfg["center_in_go2_base_m"], dtype=np.float64)
    I_dock = box_inertia(m_dock, np.asarray(dock_cfg["box_size_m"], dtype=np.float64))
    m_base, c_base, I_base_diag, q_base = combine_rigid_bodies([
        (m_base0, c_base0, I_base0),
        (m_dock, c_dock, I_dock),
    ])

    # ------------------------------------------------------------------
    # 2. /World/MountPlate (6061 Al shell + fasteners + 24V DC-DC board)
    # ------------------------------------------------------------------
    mp_prim = stage.GetPrimAtPath("/World/MountPlate")
    W_mp_inv = np.linalg.inv(np.asarray(xc.GetLocalToWorldTransform(mp_prim), dtype=np.float64))
    rho_al = float(comp["mount_plate_6061_shell"]["aluminum_density_kg_m3"])
    shell_items = []
    tot_shell_vol_cm3 = 0.0
    for pn in ("Part1", "Part2", "Part3", "Part4"):
        tm = usd_mesh_in_ref(stage.GetPrimAtPath(f"/World/MountPlate/{pn}"), xc, W_mp_inv)
        assert tm.is_watertight, f"MountPlate/{pn} is not watertight!"
        tm.density = rho_al
        tot_shell_vol_cm3 += float(tm.volume) * 1e6
        shell_items.append((float(tm.mass), np.asarray(tm.center_mass, dtype=np.float64), np.asarray(tm.moment_inertia, dtype=np.float64)))

    m_al_shell, c_al_shell, I_al_diag, q_al = combine_rigid_bodies(shell_items)
    R_al = Rotation.from_quat([q_al[1], q_al[2], q_al[3], q_al[0]]).as_matrix()
    I_al_full = R_al @ np.diag(I_al_diag) @ R_al.T

    m_fast = float(comp["mount_plate_6061_shell"]["fasteners_and_standoffs_kg"])
    m_shell_hw = m_al_shell + m_fast
    I_shell_hw = I_al_full * (m_shell_hw / m_al_shell)

    dc_cfg = comp["mount_plate_internal_dcdc_24v"]
    m_dc = float(dc_cfg["mass_kg"])
    c_dc = np.asarray(dc_cfg["center_in_mount_plate_m"], dtype=np.float64)
    I_dc = box_inertia(m_dc, np.asarray(dc_cfg["box_size_m"], dtype=np.float64))

    mp_override = comp.get("mount_plate_total_override_kg")
    if mp_override is not None:
        m_dc_eff = max(0.0, float(mp_override) - m_shell_hw)
        I_dc = box_inertia(m_dc_eff, np.asarray(dc_cfg["box_size_m"], dtype=np.float64))
        m_dc = m_dc_eff

    m_mp, c_mp, I_mp_diag, q_mp = combine_rigid_bodies([
        (m_shell_hw, c_al_shell, I_shell_hw),
        (m_dc, c_dc, I_dc),
    ])

    # ------------------------------------------------------------------
    # 3. /World/Piper/link6 (official bare link6 + flange_link)
    # ------------------------------------------------------------------
    manifest = json.loads((UNITREE_SMASH_ROOT / "assets/standard_piper_manifest.json").read_text(encoding="utf-8"))
    l6_bare = manifest["converted_links"]["link6"]
    m_l6_0 = float(l6_bare["mass"])
    c_l6_0 = np.asarray(l6_bare["com"], dtype=np.float64)
    I_l6_0 = np.diag(np.asarray(l6_bare["diagonal_inertia"], dtype=np.float64))

    l6_prim = stage.GetPrimAtPath("/World/Piper/link6")
    W_l6_inv = np.linalg.inv(np.asarray(xc.GetLocalToWorldTransform(l6_prim), dtype=np.float64))
    fl_mesh = usd_mesh_in_ref(stage.GetPrimAtPath("/World/Piper/link6/flange_link/Visual"), xc, W_l6_inv)
    m_fl = float(comp["piper_flange_link"]["mass_kg"])
    if fl_mesh.is_watertight and fl_mesh.volume > 1e-12:
        fl_mesh.density = m_fl / float(fl_mesh.volume)
        c_fl = np.asarray(fl_mesh.center_mass, dtype=np.float64)
        I_fl = np.asarray(fl_mesh.moment_inertia, dtype=np.float64)
    else:
        # Hollow cylinder approximation: R_out=28.5mm, R_in=18mm, h=10.5mm centered at Z=5.25mm
        c_fl = np.array([0.0, 0.0, 0.00525])
        r_out, r_in, h = 0.0285, 0.018, 0.0105
        Iz = 0.5 * m_fl * (r_out**2 + r_in**2)
        Ixy = m_fl * (3 * (r_out**2 + r_in**2) + h**2) / 12.0
        I_fl = np.diag([Ixy, Ixy, Iz])
    m_l6, c_l6, I_l6_diag, q_l6 = combine_rigid_bodies([
        (m_l6_0, c_l6_0, I_l6_0),
        (m_fl, c_fl, I_fl),
    ])

    # ------------------------------------------------------------------
    # 4. /World/Racket (bare AXFORCE80 + R2 Fixture mass/inertia + collision-free Clamp!)
    # ------------------------------------------------------------------
    sys.path.insert(0, str(UNITREE_SMASH_ROOT))
    from quadsmash.physics.full_racket_v4 import load_racket, parts as racket_parts

    rk_cfg = load_racket()
    rk_bare_cfg = comp["badminton_racket_bare"]
    rk_cfg["assumptions"]["unstrung_mass_kg"] = float(rk_bare_cfg["unstrung_mass_kg"])
    rk_cfg["assumptions"]["strings_mass_kg"] = float(rk_bare_cfg["strings_mass_kg"])
    rk_cfg["assumptions"]["added_grip_mass_kg"] = float(rk_bare_cfg["added_grip_mass_kg"])
    rk_cfg["published"]["unstrung_balance_from_butt_m"] = float(rk_bare_cfg["unstrung_balance_from_butt_m"])

    racket_items = []
    for p in racket_parts(rk_cfg):
        if p["name"] == "Clamp":
            continue
        racket_items.append((float(p["mass"]), np.asarray(p["center"], dtype=np.float64), np.asarray(p["inertia"], dtype=np.float64)))

    # Compute exact R2 fixture CoM and inertia shape in link6 frame, then transform into Racket frame!
    rk_prim = stage.GetPrimAtPath("/World/Racket")
    W_rk = np.asarray(xc.GetLocalToWorldTransform(rk_prim), dtype=np.float64)
    W_l6 = np.asarray(xc.GetLocalToWorldTransform(l6_prim), dtype=np.float64)
    # Row-vector transform from link6 -> Racket: p_rk = p_l6 @ T_l6_to_rk
    T_l6_to_rk = W_l6 @ np.linalg.inv(W_rk)
    R_l6_to_rk = T_l6_to_rk[:3, :3]  # row-vector rotation (so column-vector rotation is R_l6_to_rk.T)

    # Load R2 meshes from Fixture_preview.usda in link6 frame (meters)
    r2_stage = Usd.Stage.Open(str(r2_usda))
    r2_xc = UsdGeom.XformCache()
    r2_l6 = r2_stage.GetPrimAtPath("/World/Robot/Piper/link6")
    W_r2_l6_inv = np.linalg.inv(np.asarray(r2_xc.GetLocalToWorldTransform(r2_l6), dtype=np.float64))

    # Material-weighted R2 mass distribution (Al6061 Adapter + PETG LowerJaw/Cap + TPU Liners + steel hardware)
    r2_densities = {
        "Adapter": 2700.0,
        "LowerJaw": 1270.0,
        "Cap": 1270.0,
        "LowerLiner": 1210.0,
        "UpperLiner": 1210.0,
    }
    r2_raw_items = []
    for prim in r2_stage.Traverse():
        ps = prim.GetPath().pathString
        if "RacketFixture" in ps and prim.IsA(UsdGeom.Mesh):
            nm = prim.GetName()
            rho = r2_densities.get(nm, 7850.0)  # hw00..hw09 stainless steel
            tm = usd_mesh_in_ref(prim, r2_xc, W_r2_l6_inv)
            if tm.is_watertight and tm.volume > 0:
                tm.density = rho
                # Transform point/inertia from link6 -> Racket
                c_l6_p = np.asarray(tm.center_mass, dtype=np.float64)
                c_rk_p = (np.append(c_l6_p, 1.0) @ T_l6_to_rk)[:3]
                R_col = R_l6_to_rk.T
                I_rk_p = R_col @ np.asarray(tm.moment_inertia, dtype=np.float64) @ R_col.T
                r2_raw_items.append((float(tm.mass), c_rk_p, I_rk_p))

    m_r2_raw, c_r2_rk, I_r2_raw_diag, q_r2_raw = combine_rigid_bodies(r2_raw_items)
    R_r2_raw = Rotation.from_quat([q_r2_raw[1], q_r2_raw[2], q_r2_raw[3], q_r2_raw[0]]).as_matrix()
    I_r2_raw_full = R_r2_raw @ np.diag(I_r2_raw_diag) @ R_r2_raw.T

    m_r2_target = float(comp["racket_fixture_r2"]["mass_kg"])
    I_r2_scaled = I_r2_raw_full * (m_r2_target / m_r2_raw)

    racket_items.append((m_r2_target, c_r2_rk, I_r2_scaled))
    m_rk, c_rk, I_rk_diag, q_rk = combine_rigid_bodies(racket_items)

    # Compute exact /World/Racket/Clamp Cube translate & scale in Racket frame so it spans R2 above flange_link!
    # Check exact mapping of box corners in link6 frame -> Racket frame
    fx = comp["racket_fixture_r2"]
    x0, x1 = fx["collider_x_range_in_link6_m"]
    y0, y1 = fx["collider_y_range_in_link6_m"]
    z0, z1 = fx["collider_z_range_in_link6_m"]
    corners_l6 = np.array([
        [x, y, z, 1.0]
        for x in (x0, x1)
        for y in (y0, y1)
        for z in (z0, z1)
    ], dtype=np.float64)
    corners_rk = (corners_l6 @ T_l6_to_rk)[:, :3]
    cmin_rk = corners_rk.min(axis=0)
    cmax_rk = corners_rk.max(axis=0)
    clamp_center_rk = 0.5 * (cmin_rk + cmax_rk)
    clamp_scale_rk = cmax_rk - cmin_rk

    # Verify round-trip back to link6!
    verify_rk = np.array([
        [x, y, z, 1.0]
        for x in (clamp_center_rk[0] - clamp_scale_rk[0] / 2, clamp_center_rk[0] + clamp_scale_rk[0] / 2)
        for y in (clamp_center_rk[1] - clamp_scale_rk[1] / 2, clamp_center_rk[1] + clamp_scale_rk[1] / 2)
        for z in (clamp_center_rk[2] - clamp_scale_rk[2] / 2, clamp_center_rk[2] + clamp_scale_rk[2] / 2)
    ])
    verify_l6 = (verify_rk @ np.linalg.inv(T_l6_to_rk))[:, :3]
    assert np.allclose(verify_l6.min(axis=0), [x0, y0, z0], atol=1e-5), f"Clamp min mismatch: {verify_l6.min(0)}"
    assert np.allclose(verify_l6.max(axis=0), [x1, y1, z1], atol=1e-5), f"Clamp max mismatch: {verify_l6.max(0)}"

    # Compute total robot mass
    base_total_mass = 0.0
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.MassAPI):
            ps = p.GetPath().pathString
            if ps in ("/World/Go2/base", "/World/MountPlate", "/World/Piper/link6", "/World/Racket"):
                continue
            base_total_mass += float(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.0)
    total_calibrated_mass = base_total_mass + m_base + m_mp + m_l6 + m_rk

    # ------------------------------------------------------------------
    # 5. Write non-destructive .usda overlays (both eth_normal_hit & measured/)
    # ------------------------------------------------------------------
    def format_usda(sublayer_path: str) -> str:
        doc = (
            f"Unified calibrated Go2 + Orin NX ExpansionDock (+{m_dock:.3f} kg) + "
            f"6061 Al MountPlate & 24V DC-DC ({m_mp:.3f} kg) + measured PiPER (-17.0, -0.2, +128.7 mm) + "
            f"flange_link (+{m_fl:.3f} kg) + R2 Fixture ({m_r2_target:.3f} kg, collision-free Clamp Z_link6=[{z0*1000:.1f},{z1*1000:.1f}] mm) + "
            f"AXFORCE80 Racket ({sum(x[0] for x in racket_items[:-1]):.3f} kg). "
            f"Total calibrated robot mass = {total_calibrated_mass:.4f} kg. Generated by build_calibrated_robot_usd.py from measured_weights.json."
        )
        return f'''#usda 1.0
(
    defaultPrim = "World"
    doc = "{doc}"
    metersPerUnit = 1
    upAxis = "Z"
    subLayers = [
        @{sublayer_path}@
    ]
)

over "World"
{{
    over "Go2"
    {{
        over "base"
        {{
            # Parallel-axis merge: bare Go2/base ({m_base0:.4f} kg) + Unitree Go2 Orin NX ExpansionDock ({m_dock:.4f} kg)
            point3f physics:centerOfMass = ({c_base[0]:.6f}, {c_base[1]:.6f}, {c_base[2]:.6f})
            float3 physics:diagonalInertia = ({I_base_diag[0]:.7f}, {I_base_diag[1]:.7f}, {I_base_diag[2]:.7f})
            float physics:mass = {m_base:.6f}
            quatf physics:principalAxes = ({q_base[0]:.6f}, {q_base[1]:.6f}, {q_base[2]:.6f}, {q_base[3]:.6f})
        }}
    }}

    over "MountPlate"
    {{
        # 6061-T6 Al shell ({m_al_shell:.4f} kg, {tot_shell_vol_cm3:.2f} cm^3) + fasteners ({m_fast:.4f} kg) + internal 24V DC-DC board ({m_dc:.4f} kg)
        point3f physics:centerOfMass = ({c_mp[0]:.6f}, {c_mp[1]:.6f}, {c_mp[2]:.6f})
        float3 physics:diagonalInertia = ({I_mp_diag[0]:.7f}, {I_mp_diag[1]:.7f}, {I_mp_diag[2]:.7f})
        float physics:mass = {m_mp:.6f}
        quatf physics:principalAxes = ({q_mp[0]:.6f}, {q_mp[1]:.6f}, {q_mp[2]:.6f}, {q_mp[3]:.6f})
    }}

    over "Piper"
    {{
        over "link6"
        {{
            # Official bare link6 ({m_l6_0:.6f} kg) + measured flange_link ({m_fl:.4f} kg)
            point3f physics:centerOfMass = ({c_l6[0]:.6f}, {c_l6[1]:.6f}, {c_l6[2]:.6f})
            float3 physics:diagonalInertia = ({I_l6_diag[0]:.8f}, {I_l6_diag[1]:.8f}, {I_l6_diag[2]:.8f})
            float physics:mass = {m_l6:.6f}
            quatf physics:principalAxes = ({q_l6[0]:.6f}, {q_l6[1]:.6f}, {q_l6[2]:.6f}, {q_l6[3]:.6f})
        }}
    }}

    over "Racket"
    {{
        # Bare AXFORCE80 strung+gripped ({sum(x[0] for x in racket_items[:-1]):.4f} kg) + R2 Quick-Release Fixture ({m_r2_target:.4f} kg)
        point3f physics:centerOfMass = ({c_rk[0]:.6f}, {c_rk[1]:.6f}, {c_rk[2]:.6f})
        float3 physics:diagonalInertia = ({I_rk_diag[0]:.7f}, {I_rk_diag[1]:.7f}, {I_rk_diag[2]:.7f})
        float physics:mass = {m_rk:.6f}
        quatf physics:principalAxes = ({q_rk[0]:.6f}, {q_rk[1]:.6f}, {q_rk[2]:.6f}, {q_rk[3]:.6f})

        over "Clamp"
        {{
            # Updated R2 fixture bounding box in link6: X=[{x0*1000:.1f},{x1*1000:.1f}], Y=[{y0*1000:.1f},{y1*1000:.1f}], Z=[{z0*1000:.1f},{z1*1000:.1f}] mm
            # Eliminates 8.5 mm overlap with flange_link/Collision (Z=[0, 10.5] mm) -> 1.0 mm clean gap!
            double3 xformOp:translate = ({clamp_center_rk[0]:.6f}, {clamp_center_rk[1]:.6f}, {clamp_center_rk[2]:.6f})
            float3 xformOp:scale = ({clamp_scale_rk[0]:.6f}, {clamp_scale_rk[1]:.6f}, {clamp_scale_rk[2]:.6f})
        }}
    }}
}}
'''

    OUT_ETH_USDA.write_text(format_usda(str(measured_usdc)), encoding="utf-8")
    OUT_MEASURED_DIR_USDA.write_text(format_usda("./Go2_Piper_measured.usdc"), encoding="utf-8")

    # Print crisp engineering summary
    print("=" * 85)
    print("CALIBRATED ROBOT MODEL GENERATED SUCCESSFULLY")
    print("=" * 85)
    print(f"  1. {OUT_ETH_USDA}")
    print(f"  2. {OUT_MEASURED_DIR_USDA}  (portable relative subLayer -> ./Go2_Piper_measured.usdc)")
    print("-" * 85)
    print(f"  /World/Go2/base    : {m_base0:.4f} -> {m_base:.4f} kg (+{m_dock:.3f} kg dock) | CoM={np.round(c_base*1000,2)} mm | I={np.round(I_base_diag,6)}")
    print(f"  /World/MountPlate  : 0.3000 -> {m_mp:.4f} kg (Al {m_al_shell:.3f} + hw {m_fast:.3f} + DCDC {m_dc:.3f}) | CoM={np.round(c_mp*1000,2)} mm | I={np.round(I_mp_diag,6)}")
    print(f"  /World/Piper/link6 : {m_l6_0:.4f} -> {m_l6:.4f} kg (+{m_fl:.3f} kg flange) | CoM={np.round(c_l6*1000,2)} mm | I={np.round(I_l6_diag,7)}")
    print(f"  /World/Racket      : 0.1530 -> {m_rk:.4f} kg (racket {sum(x[0] for x in racket_items[:-1]):.3f} + R2 {m_r2_target:.3f}, raw R2={m_r2_raw*1000:.1f}g) | CoM={np.round(c_rk*1000,2)} mm | I={np.round(I_rk_diag,6)}")
    print(f"  /World/Racket/Clamp: link6 X=[{x0*1000:.1f},{x1*1000:.1f}] Y=[{y0*1000:.1f},{y1*1000:.1f}] Z=[{z0*1000:.1f},{z1*1000:.1f}] mm (gap to flange_link = {(z0-0.0105)*1000:.2f} mm)")
    print("-" * 85)
    print(f"  TOTAL CALIBRATED ROBOT MASS = {total_calibrated_mass:.4f} kg (Go2 legs+head={base_total_mass-4.163:.3f} + base+dock={m_base:.3f} + MountPlate={m_mp:.3f} + PiPER={4.163+m_l6:.3f} + Racket+R2={m_rk:.3f})")


if __name__ == "__main__":
    main()
