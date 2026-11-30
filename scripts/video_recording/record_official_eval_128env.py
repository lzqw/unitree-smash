#!/usr/bin/env python3
"""Headed Isaac Sim 128-env official evaluation recorder with live 3D green checkmarks.

Runs the exact official INDEPENDENT512 (or FIXED128) evaluation contract
(relaxed-complete5-v1, --recovery-full-tail, 16 kHz PhysX, 100 Hz control)
in a single headed Isaac Sim window with all 128 Go2+PiPER robot dogs arranged
in a non-overlapping 8x16 badminton arena, popping a glowing 3D green checkmark
above each robot the instant it achieves relaxed success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SUPERMIMIC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
if str(SUPERMIMIC_ROOT) not in sys.path:
    sys.path.insert(0, str(SUPERMIMIC_ROOT))
if str(SUPERMIMIC_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(SUPERMIMIC_ROOT / "scripts"))


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def make_8x16_arena_positions(
    num_envs: int = 128,
    rows_x: int = 8,
    cols_y: int = 16,
    dx: float = 14.6,
    dy: float = 7.2,
) -> list[list[float]]:
    """Arrange 128 regulation badminton courts (13.4m x 6.1m) in a compact 8x16 arena."""
    if rows_x * cols_y != num_envs:
        raise ValueError(f"Grid {rows_x}x{cols_y} != num_envs {num_envs}")
    positions = []
    for idx in range(num_envs):
        r = idx // cols_y
        c = idx % cols_y
        # Center the arena around x=0, y=0 (note court local center is x=+1.5m)
        x = (r - 0.5 * (rows_x - 1)) * dx
        y = (c - 0.5 * (cols_y - 1)) * dy
        positions.append([float(x), float(y), 0.0])
    return positions


def build_checkmark_mesh_data(scale: float = 1.0, thickness: float = 0.16):
    """Build a crisp watertight 3D extruded checkmark mesh in local (x=right, y=up, z=normal)."""
    import numpy as np

    # Centerline points of a classic bold checkmark
    A = np.array([-0.62, 0.06], dtype=np.float64)
    B = np.array([-0.16, -0.44], dtype=np.float64)
    C = np.array([0.66, 0.50], dtype=np.float64)

    d1 = B - A
    d1 /= np.linalg.norm(d1)
    n1 = np.array([-d1[1], d1[0]])  # up-right normal for A->B

    d2 = C - B
    d2 /= np.linalg.norm(d2)
    n2 = np.array([-d2[1], d2[0]])  # up-left normal for B->C

    w = 0.145  # half stroke width

    def intersect(p1, v1, p2, v2):
        mat = np.column_stack([v1, -v2])
        t, _ = np.linalg.solve(mat, p2 - p1)
        return p1 + t * v1

    P0 = A + w * n1  # inner top-left
    P1 = A - w * n1  # outer top-left
    P3 = C - w * n2  # outer top-right
    P4 = C + w * n2  # inner top-right
    P2 = intersect(P1, d1, P3, -d2)  # outer elbow bottom
    P5 = intersect(P0, d1, P4, -d2)  # inner elbow top

    poly = np.array([P0, P1, P2, P3, P4, P5], dtype=np.float64) * scale
    hz = 0.5 * thickness * scale

    front = np.column_stack([poly, np.full(6, hz)])
    back = np.column_stack([poly, np.full(6, -hz)])
    verts = np.vstack([front, back]).astype(np.float32)

    # Front faces (CCW looking from +Z): split 6-gon along (P2, P5) into 2 convex quads
    # Quad 1: (0, 1, 2, 5), Quad 2: (5, 2, 3, 4)
    tris = [
        # Front (+Z)
        (0, 1, 2), (0, 2, 5),
        (5, 2, 3), (5, 3, 4),
        # Back (-Z, reversed winding)
        (6 + 0, 6 + 2, 6 + 1), (6 + 0, 6 + 5, 6 + 2),
        (6 + 5, 6 + 3, 6 + 2), (6 + 5, 6 + 4, 6 + 3),
    ]
    # 6 side quads connecting front i->j and back i->j
    for i in range(6):
        j = (i + 1) % 6
        tris.append((i, 6 + i, 6 + j))
        tris.append((i, 6 + j, j))

    counts = [3] * len(tris)
    indices = [idx for tri in tris for idx in tri]
    return verts, counts, indices


def build_disc_mesh_data(radius: float = 1.0, thickness: float = 0.08, segments: int = 28):
    """Build a watertight 3D circular badge disc in local (x, y, z=normal)."""
    import numpy as np

    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    xs = radius * np.cos(angles)
    ys = radius * np.sin(angles)
    hz = 0.5 * thickness

    # Vertices: 0=front center, 1..N=front ring, N+1=back center, N+2..2N+1=back ring
    verts = [[0.0, 0.0, hz]]
    for x, y in zip(xs, ys):
        verts.append([float(x), float(y), hz])
    verts.append([0.0, 0.0, -hz])
    for x, y in zip(xs, ys):
        verts.append([float(x), float(y), -hz])

    tris = []
    for i in range(segments):
        ni = (i + 1) % segments
        # Front cap
        tris.append((0, 1 + i, 1 + ni))
        # Back cap
        tris.append((segments + 1, segments + 2 + ni, segments + 2 + i))
        # Rim
        f0, f1 = 1 + i, 1 + ni
        b0, b1 = segments + 2 + i, segments + 2 + ni
        tris.append((f0, b0, b1))
        tris.append((f0, b1, f1))

    counts = [3] * len(tris)
    indices = [idx for tri in tris for idx in tri]
    return np.asarray(verts, dtype=np.float32), counts, indices


def build_ring_mesh_data(inner_r: float = 0.94, outer_r: float = 1.10, thickness: float = 0.10, segments: int = 32):
    """Build a crisp glowing 3D ring around the circular badge."""
    import numpy as np

    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    hz = 0.5 * thickness

    # 4 rings of vertices: front_in, front_out, back_in, back_out
    fi = np.column_stack([inner_r * ca, inner_r * sa, np.full(segments, hz)])
    fo = np.column_stack([outer_r * ca, outer_r * sa, np.full(segments, hz)])
    bi = np.column_stack([inner_r * ca, inner_r * sa, np.full(segments, -hz)])
    bo = np.column_stack([outer_r * ca, outer_r * sa, np.full(segments, -hz)])
    verts = np.vstack([fi, fo, bi, bo]).astype(np.float32)

    N = segments
    tris = []
    for i in range(N):
        ni = (i + 1) % N
        # Front face
        tris.append((i, N + i, N + ni))
        tris.append((i, N + ni, ni))
        # Back face
        tris.append((2 * N + i, 3 * N + ni, 3 * N + i))
        tris.append((2 * N + i, 2 * N + ni, 3 * N + ni))
        # Outer rim
        tris.append((N + i, 3 * N + i, 3 * N + ni))
        tris.append((N + i, 3 * N + ni, N + ni))
        # Inner rim
        tris.append((i, ni, 2 * N + ni))
        tris.append((i, 2 * N + ni, 2 * N + i))

    counts = [3] * len(tris)
    indices = [idx for tri in tris for idx in tri]
    return verts, counts, indices


def build_court_frame_mesh_data(x_min=-5.25, x_max=8.25, y_min=-3.10, y_max=3.10, border=0.45, z_h=0.04):
    """Build a crisp glowing green rectangular border frame on the court floor (non-colliding)."""
    import numpy as np

    # 4 flat strips along the perimeter of the court
    boxes = [
        # (cx, cy, sx, sy)
        (0.5 * (x_min + x_max), y_min - 0.5 * border, (x_max - x_min) + 2 * border, border),
        (0.5 * (x_min + x_max), y_max + 0.5 * border, (x_max - x_min) + 2 * border, border),
        (x_min - 0.5 * border, 0.5 * (y_min + y_max), border, y_max - y_min),
        (x_max + 0.5 * border, 0.5 * (y_min + y_max), border, y_max - y_min),
    ]
    all_verts = []
    all_tris = []
    v_off = 0
    for cx, cy, sx, sy in boxes:
        hx, hy = 0.5 * sx, 0.5 * sy
        v = [
            [cx - hx, cy - hy, 0.0],
            [cx + hx, cy - hy, 0.0],
            [cx + hx, cy + hy, 0.0],
            [cx - hx, cy + hy, 0.0],
            [cx - hx, cy - hy, z_h],
            [cx + hx, cy - hy, z_h],
            [cx + hx, cy + hy, z_h],
            [cx - hx, cy + hy, z_h],
        ]
        all_verts.extend(v)
        # Top (+Z) and 4 sides
        t = [
            (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4),
            (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6),
            (3, 0, 4), (3, 4, 7),
        ]
        for a, b, c in t:
            all_tris.append((v_off + a, v_off + b, v_off + c))
        v_off += 8

    counts = [3] * len(all_tris)
    indices = [idx for tri in all_tris for idx in tri]
    return np.asarray(all_verts, dtype=np.float32), counts, indices


def billboard_quats_xyzw(positions, eye):
    """Return USD Quath (x, y, z, w) orientations so local +Z faces camera eye and +Y is world-up aligned."""
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    N = pos.shape[0]
    quats = np.zeros((N, 4), dtype=np.float32)  # (x, y, z, w)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for i in range(N):
        z_axis = eye - pos[i]
        nz = np.linalg.norm(z_axis)
        if nz < 1e-6:
            z_axis = np.array([0.0, 0.0, 1.0])
        else:
            z_axis /= nz
        x_axis = np.cross(world_up, z_axis)
        nx = np.linalg.norm(x_axis)
        if nx < 1e-6:
            x_axis = np.array([0.0, 1.0, 0.0])
        else:
            x_axis /= nx
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)

        R = np.column_stack([x_axis, y_axis, z_axis])
        # Rotation matrix -> quaternion (w, x, y, z)
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (R[2, 1] - R[1, 2]) / s
            y = (R[0, 2] - R[2, 0]) / s
            z = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        quats[i] = (x, y, z, w)
    return quats


class SuccessCheckmarkOverlay3D:
    """GPU-instanced 3D green checkmarks, circular badges, and court borders inside Isaac Sim."""

    def __init__(self, stage, num_envs: int, env_origins_np):
        import numpy as np
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

        self.stage = stage
        self.num_envs = num_envs
        self.env_origins = np.asarray(env_origins_np, dtype=np.float32)

        UsdGeom.Xform.Define(stage, "/World/Visuals")

        def make_emissive_material(mat_path: str, diffuse, emissive, roughness: float = 0.25):
            mat = UsdShade.Material.Define(stage, mat_path)
            shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return mat

        def create_instancer(path: str, verts, counts, indices, material):
            inst = UsdGeom.PointInstancer.Define(stage, path)
            proto_path = f"{path}/Proto"
            mesh = UsdGeom.Mesh.Define(stage, proto_path)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
            mesh.CreateSubdivisionSchemeAttr("none")
            UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)
            inst.GetPrototypesRel().AddTarget(proto_path)
            # Initialize hidden below ground with zero scale
            init_pos = np.zeros((num_envs, 3), dtype=np.float32)
            init_pos[:, 2] = -50.0
            init_scales = np.zeros((num_envs, 3), dtype=np.float32)
            init_quats = np.zeros((num_envs, 4), dtype=np.float32)
            init_quats[:, 3] = 1.0  # identity xyzw
            inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(init_pos))
            inst.GetOrientationsAttr().Set(Vt.QuathArray.FromNumpy(init_quats))
            inst.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(init_scales))
            inst.GetProtoIndicesAttr().Set(Vt.IntArray([0] * num_envs))
            return inst

        mat_check = make_emissive_material(
            "/World/Visuals/MatCheckGreen",
            diffuse=(0.12, 1.00, 0.36),
            emissive=(0.18, 1.00, 0.42),
            roughness=0.15,
        )
        mat_badge = make_emissive_material(
            "/World/Visuals/MatBadgeDark",
            diffuse=(0.03, 0.14, 0.08),
            emissive=(0.01, 0.06, 0.03),
            roughness=0.40,
        )
        mat_ring = make_emissive_material(
            "/World/Visuals/MatRingGreen",
            diffuse=(0.10, 0.92, 0.35),
            emissive=(0.12, 0.85, 0.32),
            roughness=0.20,
        )
        mat_border = make_emissive_material(
            "/World/Visuals/MatCourtBorderGreen",
            diffuse=(0.08, 0.88, 0.32),
            emissive=(0.06, 0.55, 0.20),
            roughness=0.35,
        )

        # 3D checkmark hovering over each robot dog (scaled cleanly for 8x16 stadium view)
        v_chk, c_chk, i_chk = build_checkmark_mesh_data(scale=1.95, thickness=0.22)
        self.check_inst = create_instancer("/World/Visuals/Checkmarks", v_chk, c_chk, i_chk, mat_check)

        # Dark circular badge behind checkmark for ultra-high contrast
        v_bg, c_bg, i_bg = build_disc_mesh_data(radius=1.82, thickness=0.10, segments=28)
        self.badge_inst = create_instancer("/World/Visuals/CheckBadges", v_bg, c_bg, i_bg, mat_badge)

        # Bright glowing green outer ring around the dark badge
        v_rg, c_rg, i_rg = build_ring_mesh_data(inner_r=1.78, outer_r=2.04, thickness=0.14, segments=32)
        self.ring_inst = create_instancer("/World/Visuals/CheckRings", v_rg, c_rg, i_rg, mat_ring)

        # Glowing green court perimeter frame on the ground for each successful lane
        v_fr, c_fr, i_fr = build_court_frame_mesh_data(border=0.38, z_h=0.05)
        self.border_inst = create_instancer("/World/Visuals/CourtSuccessBorders", v_fr, c_fr, i_fr, mat_border)

        # Track pop-in animation start time per lane
        self.first_seen_time = np.full((num_envs,), -1.0, dtype=np.float32)

    def update(self, success_mask_np, sim_time_s: float, camera_eye, badge_height_m: float = 3.2):
        import numpy as np
        from pxr import Vt

        mask = np.asarray(success_mask_np, dtype=bool)
        newly = mask & (self.first_seen_time < 0.0)
        self.first_seen_time[newly] = float(sim_time_s)

        # Base hover position: centered over the robot's side of each court (local x=0.4, y=0.0)
        base_pos = self.env_origins.copy()
        base_pos[:, 0] += 0.4
        base_pos[:, 2] = badge_height_m

        # Billboard orientation facing camera eye
        quats = billboard_quats_xyzw(base_pos, camera_eye)

        # Direction toward camera for offsetting badge behind checkmark (no Z-fighting)
        eye = np.asarray(camera_eye, dtype=np.float32)
        to_cam = eye[None, :] - base_pos
        to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-6)

        # Pop-in spring scale animation over 0.22s
        scales = np.zeros((self.num_envs, 3), dtype=np.float32)
        border_scales = np.zeros((self.num_envs, 3), dtype=np.float32)
        for i in range(self.num_envs):
            if mask[i]:
                dt = max(0.0, float(sim_time_s) - float(self.first_seen_time[i]))
                if dt < 0.14:
                    s = 1.22 * (dt / 0.14)
                elif dt < 0.24:
                    u = (dt - 0.14) / 0.10
                    s = 1.22 - 0.22 * u
                else:
                    s = 1.0
                scales[i] = (s, s, s)
                bs = min(1.0, dt / 0.18) if dt < 0.18 else 1.0
                border_scales[i] = (1.0, 1.0, max(0.2, bs))

        hidden = ~mask
        chk_pos = base_pos + 0.16 * to_cam
        bg_pos = base_pos - 0.12 * to_cam
        rg_pos = base_pos - 0.02 * to_cam
        chk_pos[hidden, 2] = -50.0
        bg_pos[hidden, 2] = -50.0
        rg_pos[hidden, 2] = -50.0

        border_pos = self.env_origins.copy()
        border_pos[:, 2] = 0.01
        border_pos[hidden, 2] = -50.0
        id_quats = np.zeros((self.num_envs, 4), dtype=np.float32)
        id_quats[:, 3] = 1.0

        self.check_inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(chk_pos))
        self.check_inst.GetOrientationsAttr().Set(Vt.QuathArray.FromNumpy(quats))
        self.check_inst.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))

        self.badge_inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(bg_pos))
        self.badge_inst.GetOrientationsAttr().Set(Vt.QuathArray.FromNumpy(quats))
        self.badge_inst.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))

        self.ring_inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(rg_pos))
        self.ring_inst.GetOrientationsAttr().Set(Vt.QuathArray.FromNumpy(quats))
        self.ring_inst.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))

        self.border_inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(border_pos))
        self.border_inst.GetOrientationsAttr().Set(Vt.QuathArray.FromNumpy(id_quats))
        self.border_inst.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(border_scales))


def enhance_stadium_visuals(stage, env_origins_np) -> None:
    """Add studio arena lighting, dark-teal court floor material, and subtle target-zone markers."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    # 1. Clean arena lighting (dome + angled key light + soft fill)
    dome = UsdLux.DomeLight.Define(stage, "/World/Visuals/ArenaDomeLight")
    dome.CreateIntensityAttr(1050.0)
    dome.CreateColorAttr(Gf.Vec3f(0.92, 0.96, 1.0))

    sun = UsdLux.DistantLight.Define(stage, "/World/Visuals/ArenaSunLight")
    sun.CreateIntensityAttr(2400.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
    sun.CreateAngleAttr(1.5)
    sun_xform = UsdGeom.Xformable(sun.GetPrim())
    sun_xform.ClearXformOpOrder()
    sun_xform.AddRotateXYZOp().Set(Gf.Vec3f(48.0, -28.0, 22.0))

    # 2. Dark slate-emerald badminton arena floor on /World/Ground
    ground_prim = stage.GetPrimAtPath("/World/Ground")
    if ground_prim.IsValid():
        mat_path = "/World/Visuals/MatArenaFloor"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.08, 0.21, 0.17))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.78)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.02)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(ground_prim).Bind(mat)

    # 3. Subtle lighter badminton court surface inside each of the 128 courts (visual-only)
    mat_court_path = "/World/Visuals/MatCourtSurface"
    mat_court = UsdShade.Material.Define(stage, mat_court_path)
    sh_c = UsdShade.Shader.Define(stage, f"{mat_court_path}/Shader")
    sh_c.CreateIdAttr("UsdPreviewSurface")
    sh_c.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.11, 0.34, 0.26))
    sh_c.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.70)
    mat_court.CreateSurfaceOutput().ConnectToSource(sh_c.ConnectableAPI(), "surface")

    # Subtle cyan-amber target landing box (x in [2.0, 4.0], y in [-1.0, 1.0]) per court
    mat_tgt_path = "/World/Visuals/MatTargetZone"
    mat_tgt = UsdShade.Material.Define(stage, mat_tgt_path)
    sh_t = UsdShade.Shader.Define(stage, f"{mat_tgt_path}/Shader")
    sh_t.CreateIdAttr("UsdPreviewSurface")
    sh_t.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.44, 0.46))
    sh_t.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.02, 0.08, 0.10))
    sh_t.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.60)
    mat_tgt.CreateSurfaceOutput().ConnectToSource(sh_t.ConnectableAPI(), "surface")

    # Use PointInstancer for all 128 court surfaces and 128 target zones (zero USD bloat!)
    import numpy as np
    from pxr import Vt

    origins = np.asarray(env_origins_np, dtype=np.float32)
    num_envs = len(origins)
    id_quats = np.zeros((num_envs, 4), dtype=np.float32)
    id_quats[:, 3] = 1.0
    ones = np.ones((num_envs, 3), dtype=np.float32)

    def spawn_flat_rect_instancer(path, cx, cy, sx, sy, z, material):
        hx, hy = 0.5 * sx, 0.5 * sy
        verts = np.array([
            [cx - hx, cy - hy, 0.0],
            [cx + hx, cy - hy, 0.0],
            [cx + hx, cy + hy, 0.0],
            [cx - hx, cy + hy, 0.0],
        ], dtype=np.float32)
        inst = UsdGeom.PointInstancer.Define(stage, path)
        proto = UsdGeom.Mesh.Define(stage, f"{path}/Proto")
        proto.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
        proto.CreateFaceVertexCountsAttr(Vt.IntArray([3, 3]))
        proto.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 0, 2, 3]))
        proto.CreateSubdivisionSchemeAttr("none")
        UsdShade.MaterialBindingAPI(proto.GetPrim()).Bind(material)
        inst.GetPrototypesRel().AddTarget(f"{path}/Proto")
        pos = origins.copy()
        pos[:, 2] = z
        inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(pos))
        inst.GetOrientationsAttr().Set(Vt.QuathArray.FromNumpy(id_quats))
        inst.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(ones))
        inst.GetProtoIndicesAttr().Set(Vt.IntArray([0] * num_envs))

    spawn_flat_rect_instancer("/World/Visuals/CourtSurfaces", 1.5, 0.0, 13.4, 6.1, 0.002, mat_court)
    spawn_flat_rect_instancer("/World/Visuals/TargetZones", 3.0, 0.0, 2.0, 2.0, 0.005, mat_tgt)


def configure_camera_lens(stage, cam_path: str = "/OmniverseKit_Persp", focal_length: float = 24.0) -> None:
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(cam_path)
    if prim.IsValid():
        cam = UsdGeom.Camera(prim)
        cam.GetFocalLengthAttr().Set(float(focal_length))
        cam.GetHorizontalApertureAttr().Set(20.955)
        cam.GetClippingRangeAttr().Set((0.2, 2000.0))


def log_vram(tag: str) -> None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,power.draw",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        print(f"[VRAM:{tag}] {out}", flush=True)
    except Exception as exc:
        print(f"[VRAM:{tag}] failed: {exc}", flush=True)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/iter_02.pt"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/autodrive/LZQW/video/official_eval_128env_ppo_run03_iter02_20261129"),
    )
    parser.add_argument("--independent-panel-batch", type=int, default=0, choices=range(4))
    parser.add_argument("--g07-execution-root", type=Path, default=Path("/home/autodrive/LZQW/unitree_smash"))
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--physics-device", default="cuda:0")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=50, help="Video fps (50 = every 2 control ticks, 100 = every tick)")
    parser.add_argument("--camera-eye", type=float, nargs=3, default=[-108.0, -34.0, 92.0])
    parser.add_argument("--camera-target", type=float, nargs=3, default=[3.5, 0.0, 0.5])
    parser.add_argument("--focal-length", type=float, default=22.0)
    parser.add_argument("--smoke-test", action="store_true", help="Run 25 ticks & save preview PNGs with test checkmarks")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    log_vram("BEFORE_APP")

    app = AppLauncher(args, fast_shutdown=False).app
    stop_request = {"signal": None}

    def request_stop(signum, frame):
        stop_request["signal"] = signal.Signals(signum).name

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    env = None
    ffmpeg_proc = None
    try:
        import carb
        import imageio_ffmpeg
        import numpy as np
        import torch
        from PIL import Image
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaacsim.core.utils.stage import get_current_stage

        from quadsmash.rl.supermimic_independent_panel import panel_batch
        from quadsmash.rl.supermimic_native_metrics import summarize_native_episodes
        from quadsmash.rl.supermimic_policy_execution_v1 import POSTHIT, policy_forward, resolve_contract
        from quadsmash.rl.supermimic_task_contract import (
            make_task_cfg,
            require_resume_contract,
            resolve_task_contract,
            validate_sweep_contract,
            zero_panel_reset_noise,
        )
        from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
        from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
        from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
        from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1

        # Clean up Isaac Sim viewport helper gizmos/grid for cinematic headed view
        try:
            settings = carb.settings.get_settings()
            settings.set("/persistent/app/viewport/displayOptions", 0)
            settings.set("/app/viewport/grid/enabled", False)
        except Exception:
            pass

        log_vram("AFTER_APP")

        torch.manual_seed(args.seed)
        trained = torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=False,
            mmap=zipfile.is_zipfile(args.checkpoint),
        )
        if trained.get("algorithm") != "supermimic_v1":
            raise ValueError("Expected SuperMimic checkpoint")
        init_meta = trained["metadata"]["init_policy_checkpoint"]
        source_path = Path(init_meta["path"])
        execution_root = args.g07_execution_root or Path(init_meta["g07_execution_root"])
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != init_meta["sha256"]:
            raise ValueError("Initialization source changed")

        source = torch.load(source_path, map_location="cpu", weights_only=False)
        contract, protocol, _, receipt = resolve_task_contract(
            source, source_path, execution_root=execution_root, root=execution_root
        )
        scoring_protocol = dict(protocol, _root=str(execution_root))
        stored = trained.get("metadata", {}).get("task_contract", {})
        if "relaxed_scoring" in stored:
            contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
        if "approach_ball_scoring" in stored:
            from quadsmash.rl.supermimic_terminal_scoring import approach_ball_scoring_protocol

            contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
        require_resume_contract(trained, contract)
        contract.pop("approach_ball_scoring", None)
        contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
        scoring_protocol["approach_ball_scoring"] = None
        scoring_protocol["relaxed_scoring"] = contract["relaxed_scoring"]

        cases, panel_identity = panel_batch(
            args.independent_panel_batch, contract["protocol_sha256"], args.seed
        )
        lanes = len(cases)
        assert lanes == 128, f"Expected 128 cases, got {lanes}"

        cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=execution_root)
        validate_sweep_contract(cfg, contract, None)
        cfg.seed = args.seed
        cfg.sim.device = args.physics_device
        # Expand ground to cover the full 8x16 badminton stadium (117m x 117m)
        cfg.ground_size_m = (512.0, 512.0, 0.1)
        cfg.viewer.resolution = (args.width, args.height)
        cfg.viewer.eye = tuple(args.camera_eye)
        cfg.viewer.lookat = tuple(args.camera_target)
        # Render manually at exact capture cadence so each captured frame renders once after checkmark update
        cfg.sim.render_interval = 10_000_000

        arena_positions = make_8x16_arena_positions(lanes, rows_x=8, cols_y=16, dx=14.6, dy=7.2)
        arena_orientations = [[1.0, 0.0, 0.0, 0.0]] * lanes

        class VisualOfficialEvalEnv(SuperMimicEnvV1, FrozenPanelEnv):
            def _setup_scene(self):
                # Override GridCloner layout BEFORE cloning so all 128 courts arrange in an 8x16 stadium
                self.scene.cloner._positions = arena_positions
                self.scene.cloner._orientations = arena_orientations
                super()._setup_scene()

        noise = zero_panel_reset_noise(lanes, args.seed)
        print(
            f"[REC] Creating headed VisualOfficialEvalEnv: lanes={lanes} (8x16 arena), "
            f"batch={args.independent_panel_batch}, res={args.width}x{args.height}",
            flush=True,
        )
        env = VisualOfficialEvalEnv(
            cfg,
            cases=cases,
            reset_noise=noise,
            residual_policy_checkpoint=source,
            g07_execution_root=execution_root,
            contact_flight_recovery=contract["contact_flight_recovery"],
            relaxed_protocol=contract["relaxed_scoring"],
            approach_ball_protocol=None,
            relaxed_survival_diagnostic=True,
            render_mode="rgb_array",
        )
        wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
        obs, _ = wrapper.reset()

        stage = get_current_stage()
        origins_np = env.scene.env_origins.detach().cpu().numpy().copy()
        enhance_stadium_visuals(stage, origins_np)
        configure_camera_lens(stage, "/OmniverseKit_Persp", focal_length=args.focal_length)
        overlay3d = SuccessCheckmarkOverlay3D(stage, lanes, origins_np)

        def set_cam(eye, target):
            env.sim.set_camera_view(eye=list(eye), target=list(target))
            if getattr(env, "viewport_camera_controller", None) is not None:
                try:
                    env.viewport_camera_controller.update_view_location(eye=list(eye), lookat=list(target))
                except Exception:
                    pass

        set_cam(args.camera_eye, args.camera_target)

        # Warm up renderer & replicator annotator
        for _ in range(6):
            _ = env.render(recompute=False)
        log_vram("AFTER_ENV_AND_WARMUP")

        actor, init_meta_loaded = load_ppo_initialized_actor(source_path, env.device)
        actor.load_state_dict(trained["actor"], strict=True)
        actor.eval()
        policy_execution, execution_provenance = resolve_contract(trained)
        if policy_execution["recovery_gate"] != POSTHIT:
            raise ValueError("Expected causal contact-and-release gate")
        if policy_execution.get("arm_preparation_seconds") is not None:
            actor.configure_approach_gate(policy_execution["arm_preparation_seconds"])

        if args.smoke_test:
            smoke_dir = args.output / "smoke_preview"
            smoke_dir.mkdir(parents=True, exist_ok=True)
            # Step 20 ticks to confirm simulation stability
            t0 = time.perf_counter()
            with torch.inference_mode():
                for tick in range(20):
                    action = policy_forward(
                        actor, obs["policy"], env.rally, mode=policy_execution["recovery_gate"], sample=False
                    )[0].clamp(-1.0, 1.0)
                    obs, _, _, _ = wrapper.step(action)
            dt_20 = time.perf_counter() - t0
            print(f"[SMOKE] 20 control ticks took {dt_20:.2f}s (est 800 ticks ~ {dt_20 * 40 / 60:.1f} min)", flush=True)

            # Synthetic 100/128 checkmark preview across 3 candidate camera angles
            rng = np.random.default_rng(42)
            fake_success = np.zeros(lanes, dtype=bool)
            fake_success[rng.choice(lanes, size=98, replace=False)] = True

            cam_presets = [
                ("angle_A_oblique_wide", (-108.0, -34.0, 92.0), (3.5, 0.0, 0.5), 22.0),
                ("angle_B_stadium_back", (-118.0, 0.0, 94.0), (2.0, 0.0, 0.5), 23.0),
                ("angle_C_high_diag", (-88.0, -76.0, 98.0), (2.0, 0.0, 0.5), 21.0),
            ]
            for name, eye, target, fl in cam_presets:
                configure_camera_lens(stage, "/OmniverseKit_Persp", focal_length=fl)
                set_cam(eye, target)
                overlay3d.first_seen_time[:] = -1.0
                overlay3d.update(fake_success, sim_time_s=0.0, camera_eye=eye)
                overlay3d.update(fake_success, sim_time_s=1.0, camera_eye=eye)  # settled full scale
                for _ in range(3):
                    frame = env.render(recompute=False)
                out_png = smoke_dir / f"{name}.png"
                Image.fromarray(frame).save(out_png)
                print(f"[SMOKE] Saved {out_png} shape={frame.shape} mean={frame.mean():.1f}", flush=True)
            log_vram("SMOKE_END")
            return

        # Full official evaluation recording
        capture_stride = max(1, round(100 / args.fps))
        actual_fps = 100.0 / capture_stride
        raw_video_path = args.output / "raw_isaac_sim.mp4"
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        ffmpeg_cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{args.width}x{args.height}",
            "-pix_fmt", "rgb24",
            "-r", f"{actual_fps:g}",
            "-i", "-",
            "-an",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "13",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(raw_video_path),
        ]
        ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

        def write_frame(rgb_frame):
            if rgb_frame.shape[0] != args.height or rgb_frame.shape[1] != args.width:
                rgb_frame = np.asarray(
                    Image.fromarray(rgb_frame).resize((args.width, args.height), Image.BILINEAR)
                )
            ffmpeg_proc.stdin.write(np.ascontiguousarray(rgb_frame, dtype=np.uint8).tobytes())

        telemetry = []
        first = {}
        cursor = 0
        start_wall = time.perf_counter()
        render_wall = 0.0
        frames_written = 0

        # Capture tick 0 initial frame before stepping
        overlay3d.update(np.zeros(lanes, dtype=bool), sim_time_s=0.0, camera_eye=args.camera_eye)
        t_r = time.perf_counter()
        frame0 = env.render(recompute=False)
        render_wall += time.perf_counter() - t_r
        write_frame(frame0)
        frames_written += 1
        telemetry.append(
            dict(
                frame_idx=0,
                tick=0,
                sim_time_s=0.0,
                relaxed_success_count=0,
                contact_count=0,
                ball_ok_count=0,
                recovery_count=0,
                body_ground_count=0,
                success_ids=[],
            )
        )

        # Save initial keyframe
        kf_dir = args.output / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame0).save(kf_dir / "tick_000.png")

        latched_success = np.zeros(lanes, dtype=bool)
        with torch.inference_mode():
            for tick in range(800):
                if stop_request["signal"] is not None:
                    raise InterruptedError(f"Stopped by signal {stop_request['signal']}")
                before = obs["policy"]
                action = policy_forward(
                    actor, before, env.rally, mode=policy_execution["recovery_gate"], sample=False
                )[0].clamp(-1.0, 1.0)
                if not torch.isfinite(action).all():
                    raise FloatingPointError("Nonfinite evaluation action")

                obs, _, _, _ = wrapper.step(action)

                if not torch.isfinite(obs["policy"]).all():
                    raise FloatingPointError("Nonfinite evaluation observation")

                # Collect terminal pre-reset records (at tick 799 all 128 lanes timeout & reset)
                for record in env.rally_records[cursor:]:
                    lane = int(record["env_id"])
                    if lane not in first:
                        measured = score_terminal_episode(record, scoring_protocol)
                        if measured["episode_index"] != 0:
                            raise RuntimeError("Missing first episode")
                        measured["strict_run_s"] = record["contact_flight_recovery"]["recovery_s"]
                        measured["strict_physical_recovery"] = bool(
                            record["contact_flight_recovery"]["success"] and not record["jump"]["terminated"]
                        )
                        measured["robot_net_fault"] = bool(record["robot_net_fault"])
                        first[lane] = measured
                cursor = len(env.rally_records)

                # Live relaxed success latch strictly for episode 0 (matches official episode-0 scoring 100%)
                ep0_mask = (env.episode_index == 0).detach().cpu().numpy()
                live_succ = (env.relaxed_success_time >= 0.0).detach().cpu().numpy() & ep0_mask
                faulted_now = (env.rally.faulted() | env.body_ground_seen).detach().cpu().numpy() & ep0_mask
                latched_success |= live_succ
                latched_success &= ~faulted_now
                # Lock any lane whose episode 0 has already terminated to its exact official score
                for lane_id, measured in first.items():
                    latched_success[lane_id] = bool(measured["complete5"])

                if tick < 799:
                    contact_cnt = int(
                        (
                            (env.rally.legal_initial_contact & env.rally.string_hit & env.rally.airborne_string_hit)
                            & (env.episode_index == 0)
                        )
                        .sum()
                        .item()
                    ) + sum(1 for m in first.values() if m["qualified_airborne_string_contact"])
                    rec_cnt = int((env.rally_recovery_success & (env.episode_index == 0)).sum().item()) + sum(
                        1 for m in first.values() if m["recovery_success"]
                    )
                    ball_cnt = int(
                        (
                            env.rally.complete5(
                                torch.ones_like(env.rally_recovery_success), env.minimum_outgoing_speed
                            )
                            & env.rally.crossed_net
                            & (env.episode_index == 0)
                        )
                        .sum()
                        .item()
                    ) + sum(1 for m in first.values() if m["ball_side_complete_except_recovery"])
                    body_cnt = int((env.body_ground_seen & (env.episode_index == 0)).sum().item()) + sum(
                        1 for m in first.values() if m["body_ground_seen"]
                    )
                else:
                    # On tick 799 all remaining lanes timed out and reset; keep final pre-reset visual frame
                    # (already captured on tick 798) and avoid rendering the post-reset teleport snap!
                    contact_cnt = sum(1 for i in range(lanes) if first[i]["qualified_airborne_string_contact"])
                    rec_cnt = sum(1 for i in range(lanes) if first[i]["recovery_success"])
                    ball_cnt = sum(1 for i in range(lanes) if first[i]["ball_side_complete_except_recovery"])
                    body_cnt = sum(1 for i in range(lanes) if first[i]["body_ground_seen"])

                sim_t = (tick + 1) * 0.01
                # Capture on capture_stride ticks up through tick 798 (t=7.99s, right before t=8.00s reset!)
                should_capture = (tick < 799) and (((tick + 1) % capture_stride == 0) or (tick == 798))
                if should_capture:
                    overlay3d.update(latched_success, sim_time_s=sim_t, camera_eye=args.camera_eye)
                    t_r = time.perf_counter()
                    frame = env.render(recompute=False)
                    render_wall += time.perf_counter() - t_r
                    write_frame(frame)
                    frames_written += 1
                    succ_ids = np.flatnonzero(latched_success).tolist()
                    telemetry.append(
                        dict(
                            frame_idx=frames_written - 1,
                            tick=tick + 1,
                            sim_time_s=round(sim_t, 4),
                            relaxed_success_count=len(succ_ids),
                            contact_count=contact_cnt,
                            ball_ok_count=ball_cnt,
                            recovery_count=rec_cnt,
                            body_ground_count=body_cnt,
                            success_ids=succ_ids,
                        )
                    )
                    if (tick + 1) in (200, 280, 350, 450, 600, 799):
                        Image.fromarray(frame).save(kf_dir / f"tick_{tick + 1:03d}.png")

                if (tick + 1) % 50 == 0:
                    elapsed = time.perf_counter() - start_wall
                    eta = elapsed * (800 - (tick + 1)) / (tick + 1)
                    print(
                        f"[REC] tick={tick + 1}/800 t={sim_t:.2f}s | "
                        f"relaxed_ok={int(latched_success.sum())}/128 | "
                        f"elapsed={elapsed:.1f}s render={render_wall:.1f}s ETA={eta/60:.1f}m",
                        flush=True,
                    )
                    if (tick + 1) % 200 == 0:
                        log_vram(f"TICK_{tick + 1}")

        # Finalize ffmpeg stream
        ffmpeg_proc.stdin.close()
        ret = ffmpeg_proc.wait()
        ffmpeg_proc = None
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")

        if len(first) != lanes:
            raise RuntimeError(f"Only {len(first)}/{lanes} terminal episode records collected")

        rows = [dict(first[i], source_case_index=i, case_id=cases[i]["case_id"]) for i in range(lanes)]
        native_summary = summarize_native_episodes(rows)
        ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        strict_c5 = sum(1 for r in rows if (r.get("strict_observed") or {}).get("complete5"))
        relaxed_c5 = native_summary["complete5"]

        metrics = dict(
            checkpoint=str(args.checkpoint),
            checkpoint_sha256=ckpt_sha,
            panel="INDEPENDENT512",
            batch=args.independent_panel_batch,
            panel_identity=panel_identity,
            seed=args.seed,
            num_envs=lanes,
            arena_layout="8x16 (dx=14.6m, dy=7.2m)",
            resolution=[args.width, args.height],
            fps=actual_fps,
            frames_written=frames_written,
            raw_video=str(raw_video_path),
            elapsed_s=time.perf_counter() - start_wall,
            render_wall_s=render_wall,
            relaxed_complete5=relaxed_c5,
            relaxed_complete5_rate=relaxed_c5 / lanes,
            strict_complete5=strict_c5,
            strict_complete5_rate=strict_c5 / lanes,
            qualified_airborne_string_contact=native_summary["qualified_airborne_string_contact"],
            ball_side_complete_except_recovery=sum(r["ball_side_complete_except_recovery"] for r in rows),
            recovery_success=native_summary["conditional_recovery_count"],
            body_ground_seen=sum(r["body_ground_seen"] for r in rows),
            numerical_failures=sum(r["numerical_failures"] for r in rows),
            native_episode_metrics=native_summary,
        )
        write_json(args.output / "episodes_summary.json", rows)
        write_json(args.output / "metrics.json", metrics)
        write_json(args.output / "telemetry.json", telemetry)
        print(
            f"[REC] DONE! Relaxed complete5 = {relaxed_c5}/128 ({relaxed_c5/lanes:.1%}), "
            f"Strict complete5 = {strict_c5}/128 ({strict_c5/lanes:.1%}), "
            f"numerical_failures = {metrics['numerical_failures']}, "
            f"video = {raw_video_path}",
            flush=True,
        )
        log_vram("DONE")
    finally:
        if ffmpeg_proc is not None:
            try:
                ffmpeg_proc.stdin.close()
                ffmpeg_proc.wait(timeout=10)
            except Exception:
                ffmpeg_proc.kill()
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            app.close()
        except Exception:
            pass
        os._exit(0)


if __name__ == "__main__":
    main()
