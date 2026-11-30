#!/usr/bin/env python3
"""Stage 2: Real Headed Isaac Sim 6.0.1 RTX Renderer for 128 Parallel Go2+PiPER Robot Dogs.

Opens Isaac Sim 6.0.1 in headed GUI mode with ALL 128 full-detail Unitree Go2 + PiPER + Racket
robots arranged in an 8x16 badminton stadium (zero overlap), replays the exact 50 Hz official
evaluation trajectories (INDEPENDENT512 batch_0, ppo_run03_dyna_wm/iter_02.pt), and pops a
glowing 3D green checkmark (✓) + green court highlight on each robot the moment it achieves
relaxed success (relaxed-complete5-v1).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

FFMPEG_EXE = "/home/autodrive/Isaac/env_isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
ROBOT_USD = "/home/autodrive/LZQW/unitree_smash/assets/quadsmash_full_racket_v4_r3.usd"
COURT_JSON = "/home/autodrive/LZQW/unitree_smash/configs/court_net_v4.json"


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
        print(f"[STAGE2 VRAM:{tag}] {out}", flush=True)
    except Exception:
        pass


def make_8x16_arena_positions(rows_x: int = 8, cols_y: int = 16, dx: float = 14.6, dy: float = 7.2):
    import numpy as np

    pts = []
    for r in range(rows_x):
        for c in range(cols_y):
            x = (r - 0.5 * (rows_x - 1)) * dx
            y = (c - 0.5 * (cols_y - 1)) * dy
            pts.append([x, y, 0.0])
    return np.asarray(pts, dtype=np.float32)


def merge_boxes(boxes):
    """Merge a list of (cx, cy, cz, sx, sy, sz) axis-aligned boxes into one triangle mesh."""
    import numpy as np

    all_v = []
    all_t = []
    off = 0
    for cx, cy, cz, sx, sy, sz in boxes:
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        v = [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ]
        all_v.extend(v)
        tris = [
            (4, 5, 6), (4, 6, 7),  # +Z top
            (0, 2, 1), (0, 3, 2),  # -Z bottom
            (0, 1, 5), (0, 5, 4),  # -Y
            (1, 2, 6), (1, 6, 5),  # +X
            (2, 3, 7), (2, 7, 6),  # +Y
            (3, 0, 4), (3, 4, 7),  # -X
        ]
        for a, b, c in tris:
            all_t.append((off + a, off + b, off + c))
        off += 8
    counts = [3] * len(all_t)
    indices = [idx for tri in all_t for idx in tri]
    return np.asarray(all_v, dtype=np.float32), counts, indices


def build_checkmark_mesh_data(scale: float = 1.0, thickness: float = 0.22):
    import numpy as np

    A = np.array([-0.62, 0.06], dtype=np.float64)
    B = np.array([-0.16, -0.44], dtype=np.float64)
    C = np.array([0.66, 0.50], dtype=np.float64)

    d1 = B - A
    d1 /= np.linalg.norm(d1)
    n1 = np.array([-d1[1], d1[0]])

    d2 = C - B
    d2 /= np.linalg.norm(d2)
    n2 = np.array([-d2[1], d2[0]])

    w = 0.155

    def intersect(p1, v1, p2, v2):
        mat = np.column_stack([v1, -v2])
        t, _ = np.linalg.solve(mat, p2 - p1)
        return p1 + t * v1

    P0 = A + w * n1
    P1 = A - w * n1
    P3 = C - w * n2
    P4 = C + w * n2
    P2 = intersect(P1, d1, P3, -d2)
    P5 = intersect(P0, d1, P4, -d2)

    poly = np.array([P0, P1, P2, P3, P4, P5], dtype=np.float64) * scale
    hz = 0.5 * thickness * scale
    front = np.column_stack([poly, np.full(6, hz)])
    back = np.column_stack([poly, np.full(6, -hz)])
    verts = np.vstack([front, back]).astype(np.float32)

    tris = [
        (0, 1, 2), (0, 2, 5),
        (5, 2, 3), (5, 3, 4),
        (6 + 0, 6 + 2, 6 + 1), (6 + 0, 6 + 5, 6 + 2),
        (6 + 5, 6 + 3, 6 + 2), (6 + 5, 6 + 4, 6 + 3),
    ]
    for i in range(6):
        j = (i + 1) % 6
        tris.append((i, 6 + i, 6 + j))
        tris.append((i, 6 + j, j))

    return verts, [3] * len(tris), [idx for tri in tris for idx in tri]


def build_disc_mesh_data(radius: float = 1.0, thickness: float = 0.10, segments: int = 28):
    import numpy as np

    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    xs = radius * np.cos(angles)
    ys = radius * np.sin(angles)
    hz = 0.5 * thickness

    verts = [[0.0, 0.0, hz]] + [[float(x), float(y), hz] for x, y in zip(xs, ys)]
    verts += [[0.0, 0.0, -hz]] + [[float(x), float(y), -hz] for x, y in zip(xs, ys)]
    tris = []
    for i in range(segments):
        ni = (i + 1) % segments
        tris.append((0, 1 + i, 1 + ni))
        tris.append((segments + 1, segments + 2 + ni, segments + 2 + i))
        f0, f1 = 1 + i, 1 + ni
        b0, b1 = segments + 2 + i, segments + 2 + ni
        tris.append((f0, b0, b1))
        tris.append((f0, b1, f1))
    return np.asarray(verts, dtype=np.float32), [3] * len(tris), [idx for tri in tris for idx in tri]


def build_ring_mesh_data(inner_r: float = 0.94, outer_r: float = 1.10, thickness: float = 0.14, segments: int = 32):
    import numpy as np

    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    hz = 0.5 * thickness
    fi = np.column_stack([inner_r * ca, inner_r * sa, np.full(segments, hz)])
    fo = np.column_stack([outer_r * ca, outer_r * sa, np.full(segments, hz)])
    bi = np.column_stack([inner_r * ca, inner_r * sa, np.full(segments, -hz)])
    bo = np.column_stack([outer_r * ca, outer_r * sa, np.full(segments, -hz)])
    verts = np.vstack([fi, fo, bi, bo]).astype(np.float32)

    N = segments
    tris = []
    for i in range(N):
        ni = (i + 1) % N
        tris.extend([
            (i, N + i, N + ni), (i, N + ni, ni),
            (2 * N + i, 3 * N + ni, 3 * N + i), (2 * N + i, 2 * N + ni, 3 * N + ni),
            (N + i, 3 * N + i, 3 * N + ni), (N + i, 3 * N + ni, N + ni),
            (i, ni, 2 * N + ni), (i, 2 * N + ni, 2 * N + i),
        ])
    return verts, [3] * len(tris), [idx for tri in tris for idx in tri]


def build_sphere_mesh_data(radius: float = 0.16, lat_seg: int = 10, lon_seg: int = 16):
    import numpy as np

    verts = []
    for i in range(lat_seg + 1):
        theta = math.pi * i / lat_seg
        st, ct = math.sin(theta), math.cos(theta)
        for j in range(lon_seg):
            phi = 2.0 * math.pi * j / lon_seg
            verts.append([radius * st * math.cos(phi), radius * st * math.sin(phi), radius * ct])
    tris = []
    for i in range(lat_seg):
        for j in range(lon_seg):
            nj = (j + 1) % lon_seg
            a = i * lon_seg + j
            b = (i + 1) * lon_seg + j
            c = (i + 1) * lon_seg + nj
            d = i * lon_seg + nj
            if i != 0:
                tris.append((a, b, d))
            if i != lat_seg - 1:
                tris.append((b, c, d))
    return np.asarray(verts, dtype=np.float32), [3] * len(tris), [idx for tri in tris for idx in tri]


def billboard_quats_xyzw(positions, eye):
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    N = pos.shape[0]
    quats = np.zeros((N, 4), dtype=np.float32)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for i in range(N):
        z_axis = eye - pos[i]
        nz = np.linalg.norm(z_axis)
        z_axis = z_axis / nz if nz > 1e-6 else np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(world_up, z_axis)
        nx = np.linalg.norm(x_axis)
        x_axis = x_axis / nx if nx > 1e-6 else np.array([0.0, 1.0, 0.0])
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)

        R = np.column_stack([x_axis, y_axis, z_axis])
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
        quats[i] = (x, y, z, w)
    return quats


def make_material(stage, path: str, diffuse, emissive=(0.0, 0.0, 0.0), roughness: float = 0.4, metallic: float = 0.05):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def to_quath_array(quats_xyzw):
    from pxr import Gf, Vt

    return Vt.QuathArray([Gf.Quath(float(w), float(x), float(y), float(z)) for x, y, z, w in quats_xyzw])


def make_instancer(
    stage, path: str, verts, counts, indices, material, positions, quats=None, scales=None, no_shadows: bool = False
):
    import numpy as np
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    N = len(positions)
    inst = UsdGeom.PointInstancer.Define(stage, path)
    proto_path = f"{path}/Proto"
    mesh = UsdGeom.Mesh.Define(stage, proto_path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(verts, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr("none")
    if no_shadows:
        mesh.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)
    inst.GetPrototypesRel().AddTarget(proto_path)

    if quats is None:
        quats = np.zeros((N, 4), dtype=np.float32)
        quats[:, 3] = 1.0
    if scales is None:
        scales = np.ones((N, 3), dtype=np.float32)
    inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(positions, dtype=np.float32)))
    inst.GetOrientationsAttr().Set(to_quath_array(quats))
    inst.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(scales, dtype=np.float32)))
    inst.GetProtoIndicesAttr().Set(Vt.IntArray([0] * N))
    return inst


def build_128_arena_scene(stage, env_origins, court_cfg):
    """Build arena floor, lighting, 128 instanced badminton courts + nets, shuttles, and 128 real robots."""
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    num_envs = len(env_origins)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Arena")
    UsdGeom.Xform.Define(stage, "/World/Visuals")
    UsdGeom.Xform.Define(stage, "/World/Robots")

    # 1. Rich high-contrast studio / stadium lighting (balanced for RTX 6.0 tone mapper)
    dome = UsdLux.DomeLight.Define(stage, "/World/Arena/DomeLight")
    dome.CreateIntensityAttr(240.0)
    dome.CreateColorAttr(Gf.Vec3f(0.85, 0.92, 1.0))

    sun = UsdLux.DistantLight.Define(stage, "/World/Arena/KeyLight")
    sun.CreateIntensityAttr(950.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
    sun.CreateAngleAttr(1.0)
    sx = UsdGeom.Xformable(sun.GetPrim())
    sx.ClearXformOpOrder()
    sx.AddRotateXYZOp().Set(Gf.Vec3f(46.0, -26.0, 24.0))

    # 2. Deep slate stadium floor
    mat_floor = make_material(stage, "/World/Visuals/MatFloor", diffuse=(0.035, 0.055, 0.080), roughness=0.82)
    floor = UsdGeom.Cube.Define(stage, "/World/Arena/Floor")
    floor.CreateSizeAttr(1.0)
    fx = UsdGeom.Xformable(floor.GetPrim())
    fx.AddTranslateOp().Set(Gf.Vec3d(1.5, 0.0, -0.05))
    fx.AddScaleOp().Set(Gf.Vec3d(420.0, 420.0, 0.10))
    UsdShade.MaterialBindingAPI(floor.GetPrim()).Bind(mat_floor)

    # 3. 128 rich BWF tournament-green badminton court mats
    width = court_cfg["doubles_width_m"]
    length = court_cfg["court_length_m"]
    center = court_cfg["net_plane_x_m"]
    singles_w = court_cfg["singles_width_m"]

    mat_court = make_material(stage, "/World/Visuals/MatCourt", diffuse=(0.045, 0.24, 0.165), roughness=0.72)
    v_c, c_c, i_c = merge_boxes([(center, 0.0, 0.004, length + 0.35, width + 0.35, 0.008)])
    make_instancer(stage, "/World/Arena/CourtMats", v_c, c_c, i_c, mat_court, env_origins)

    # Subtle cyan-teal target landing zone [2.0..4.0, -1.0..1.0]
    mat_tgt = make_material(
        stage, "/World/Visuals/MatTarget", diffuse=(0.08, 0.34, 0.38), emissive=(0.01, 0.05, 0.07), roughness=0.60
    )
    v_t, c_t, i_t = merge_boxes([(3.0, 0.0, 0.009, 2.0, 2.0, 0.004)])
    make_instancer(stage, "/World/Arena/TargetZones", v_t, c_t, i_t, mat_tgt, env_origins)

    # 128 crisp white court lines (slightly wider 0.09m visually for anti-aliased clarity from stadium view)
    line = 0.09
    line_boxes = []
    for sign in (-1, 1):
        line_boxes.append((center + sign * (length / 2 - line / 2), 0.0, 0.012, line, width, 0.004))
        line_boxes.append((center + sign * 1.98, 0.0, 0.012, line, width, 0.004))
        line_boxes.append((center + sign * (length / 2 - 0.76), 0.0, 0.012, line, width, 0.004))
        line_boxes.append((center + sign * ((length / 2 + 1.98) / 2), 0.0, 0.012, length / 2 - 1.98, line, 0.004))
    for sign in (-1, 1):
        line_boxes.append((center, sign * (width / 2 - line / 2), 0.012, length, line, 0.004))
        line_boxes.append((center, sign * (singles_w / 2 - line / 2), 0.012, length, line, 0.004))
    mat_line = make_material(
        stage, "/World/Visuals/MatLine", diffuse=(0.95, 0.97, 0.98), emissive=(0.12, 0.13, 0.14), roughness=0.4
    )
    v_l, c_l, i_l = merge_boxes(line_boxes)
    make_instancer(stage, "/World/Arena/CourtLines", v_l, c_l, i_l, mat_line, env_origins)

    # 128 regulation nets (dark net band + bright white top tape + 2 posts)
    net_h = court_cfg["net_center_top_m"]
    net_depth = court_cfg["net_depth_m"]
    tape_h = court_cfg["net_top_tape_depth_m"]
    post_y = court_cfg["post_y_center_abs_m"]
    post_h = court_cfg["post_height_m"]

    mat_net = make_material(stage, "/World/Visuals/MatNet", diffuse=(0.10, 0.12, 0.14), roughness=0.6)
    v_n, c_n, i_n = merge_boxes([
        (center, 0.0, net_h - 0.5 * net_depth, 0.04, width, net_depth),
        (center, -post_y, 0.5 * post_h, 0.08, 0.08, post_h),
        (center, +post_y, 0.5 * post_h, 0.08, 0.08, post_h),
    ])
    make_instancer(stage, "/World/Arena/Nets", v_n, c_n, i_n, mat_net, env_origins)

    mat_tape = make_material(
        stage, "/World/Visuals/MatTape", diffuse=(0.98, 0.98, 0.98), emissive=(0.20, 0.20, 0.22), roughness=0.3
    )
    v_tp, c_tp, i_tp = merge_boxes([(center, 0.0, net_h - 0.5 * tape_h, 0.06, width, tape_h + 0.04)])
    make_instancer(stage, "/World/Arena/NetTapes", v_tp, c_tp, i_tp, mat_tape, env_origins)

    # 4. 128 glowing neon-yellow shuttles + 3-point fading motion trails (GPU instanced)
    mat_shuttle = make_material(
        stage, "/World/Visuals/MatShuttle", diffuse=(1.0, 0.96, 0.18), emissive=(1.0, 0.90, 0.12), roughness=0.15
    )
    mat_trail = make_material(
        stage, "/World/Visuals/MatShuttleTrail", diffuse=(1.0, 0.78, 0.12), emissive=(0.95, 0.65, 0.08), roughness=0.25
    )
    v_sh, c_sh, i_sh = build_sphere_mesh_data(radius=0.17, lat_seg=10, lon_seg=14)
    init_sh_pos = env_origins.copy()
    init_sh_pos[:, 0] += 6.0
    init_sh_pos[:, 2] = 0.18
    shuttle_inst = make_instancer(stage, "/World/Visuals/Shuttles", v_sh, c_sh, i_sh, mat_shuttle, init_sh_pos)

    v_tr, c_tr, i_tr = build_sphere_mesh_data(radius=0.11, lat_seg=8, lon_seg=10)
    trail_pos = np.zeros((num_envs * 3, 3), dtype=np.float32)
    trail_pos[:, 2] = -50.0
    trail_inst = make_instancer(
        stage, "/World/Visuals/ShuttleTrails", v_tr, c_tr, i_tr, mat_trail, trail_pos,
        scales=np.zeros((num_envs * 3, 3), dtype=np.float32)
    )

    # 5. 128 glowing 3D green checkmarks (✓) + dark emerald badges + vivid emerald rings + court success borders
    mat_check = make_material(
        stage, "/World/Visuals/MatCheckGreen", diffuse=(0.90, 1.0, 0.93), emissive=(0.45, 1.0, 0.58), roughness=0.10
    )
    mat_badge = make_material(
        stage, "/World/Visuals/MatBadgeDark", diffuse=(0.015, 0.14, 0.07), emissive=(0.005, 0.04, 0.02), roughness=0.45
    )
    mat_ring = make_material(
        stage, "/World/Visuals/MatRingGreen", diffuse=(0.06, 0.82, 0.34), emissive=(0.06, 0.50, 0.20), roughness=0.22
    )
    mat_border = make_material(
        stage, "/World/Visuals/MatCourtBorderGreen", diffuse=(0.05, 0.78, 0.28), emissive=(0.04, 0.44, 0.16), roughness=0.32
    )

    hidden_pos = np.zeros((num_envs, 3), dtype=np.float32)
    hidden_pos[:, 2] = -50.0
    zero_scales = np.zeros((num_envs, 3), dtype=np.float32)

    v_chk, c_chk, i_chk = build_checkmark_mesh_data(scale=1.35, thickness=0.18)
    check_inst = make_instancer(
        stage, "/World/Visuals/Checkmarks", v_chk, c_chk, i_chk, mat_check, hidden_pos, scales=zero_scales, no_shadows=True
    )

    v_bg, c_bg, i_bg = build_disc_mesh_data(radius=1.26, thickness=0.08, segments=28)
    badge_inst = make_instancer(
        stage, "/World/Visuals/CheckBadges", v_bg, c_bg, i_bg, mat_badge, hidden_pos, scales=zero_scales, no_shadows=True
    )

    v_rg, c_rg, i_rg = build_ring_mesh_data(inner_r=1.22, outer_r=1.42, thickness=0.12, segments=32)
    ring_inst = make_instancer(
        stage, "/World/Visuals/CheckRings", v_rg, c_rg, i_rg, mat_ring, hidden_pos, scales=zero_scales, no_shadows=True
    )

    border = 0.44
    x_min, x_max = center - length / 2, center + length / 2
    y_min, y_max = -width / 2, width / 2
    v_fr, c_fr, i_fr = merge_boxes([
        (center, y_min - 0.5 * border, 0.03, length + 2 * border, border, 0.06),
        (center, y_max + 0.5 * border, 0.03, length + 2 * border, border, 0.06),
        (x_min - 0.5 * border, 0.0, 0.03, border, width, 0.06),
        (x_max + 0.5 * border, 0.0, 0.03, border, width, 0.06),
    ])
    border_inst = make_instancer(
        stage, "/World/Visuals/CourtSuccessBorders", v_fr, c_fr, i_fr, mat_border, hidden_pos, scales=zero_scales, no_shadows=True
    )

    # 6. Spawn all 128 real Unitree Go2 + PiPER + Racket robots!
    # Map body name -> relative sub-path inside quadsmash_full_racket_v4_r3.usd
    body_rel_paths = {
        "base": "Go2/base",
        "FL_hip": "Go2/FL_hip", "FL_thigh": "Go2/FL_thigh", "FL_calf": "Go2/FL_calf", "FL_foot": "Go2/FL_foot",
        "FR_hip": "Go2/FR_hip", "FR_thigh": "Go2/FR_thigh", "FR_calf": "Go2/FR_calf", "FR_foot": "Go2/FR_foot",
        "Head_upper": "Go2/Head_upper", "Head_lower": "Go2/Head_lower",
        "RL_hip": "Go2/RL_hip", "RL_thigh": "Go2/RL_thigh", "RL_calf": "Go2/RL_calf", "RL_foot": "Go2/RL_foot",
        "RR_hip": "Go2/RR_hip", "RR_thigh": "Go2/RR_thigh", "RR_calf": "Go2/RR_calf", "RR_foot": "Go2/RR_foot",
        "base_link": "Piper/base_link",
        "link1": "Piper/link1", "link2": "Piper/link2", "link3": "Piper/link3",
        "link4": "Piper/link4", "link5": "Piper/link5", "link6": "Piper/link6",
        "MountPlate": "MountPlate",
        "Racket": "Racket",
    }

    t_spawn = time.perf_counter()
    robot_body_ops = []  # list of dicts: name -> (translate_attr, orient_attr, is_vec3f, is_quatf)
    for i in range(num_envs):
        env_path = f"/World/Robots/env_{i:03d}"
        env_xf = UsdGeom.Xform.Define(stage, env_path)
        ox, oy, oz = float(env_origins[i, 0]), float(env_origins[i, 1]), float(env_origins[i, 2])
        env_xf.AddTranslateOp().Set(Gf.Vec3d(ox, oy, oz))
        prim = env_xf.GetPrim()
        prim.GetReferences().AddReference(ROBOT_USD)

    # Cache translate/orient attrs for every body of every robot & disable PhysX so robots never fall!
    for i in range(num_envs):
        env_path = f"/World/Robots/env_{i:03d}"
        env_root = stage.GetPrimAtPath(env_path)
        # Deactivate joints and collision geometry on visual-only playback robots
        for sub in Usd.PrimRange(env_root):
            if sub.IsA(UsdPhysics.Joint):
                sub.SetActive(False)
            elif sub.GetName() in ("collisions", "Collider"):
                # Keep Racket/Collider visible if it holds racket string strips, just disable collision API
                if sub.GetName() == "collisions":
                    sub.SetActive(False)
                else:
                    for c in Usd.PrimRange(sub):
                        if c.HasAPI(UsdPhysics.CollisionAPI):
                            UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr(False)
            elif sub.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(sub).CreateCollisionEnabledAttr(False)
            if sub.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(sub).CreateRigidBodyEnabledAttr(False)

        ops_map = {}
        for bname, rel in body_rel_paths.items():
            bprim = stage.GetPrimAtPath(f"{env_path}/{rel}")
            if not bprim.IsValid():
                continue
            xf = UsdGeom.Xformable(bprim)
            t_op = None
            o_op = None
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    t_op = op
                elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                    o_op = op
            if t_op is None:
                t_op = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
                t_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))
            if o_op is None:
                o_op = xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
                o_op.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
            t_attr = t_op.GetAttr()
            o_attr = o_op.GetAttr()
            is_quatf = str(o_attr.GetTypeName()) == "quatf"
            is_vec3f = str(t_attr.GetTypeName()) == "float3"
            ops_map[bname] = (t_attr, o_attr, is_vec3f, is_quatf)
        robot_body_ops.append(ops_map)

    print(f"[STAGE2] Built 128-env stadium + 128 Go2+PiPER+Racket robots in {time.perf_counter() - t_spawn:.2f}s", flush=True)
    return dict(
        robot_body_ops=robot_body_ops,
        shuttle_inst=shuttle_inst,
        trail_inst=trail_inst,
        check_inst=check_inst,
        badge_inst=badge_inst,
        ring_inst=ring_inst,
        border_inst=border_inst,
    )


def set_camera_pose(stage, cam_path: str, eye, target, focal_length: float = 22.0):
    import numpy as np
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(cam_path)
    if not prim.IsValid():
        cam = UsdGeom.Camera.Define(stage, cam_path)
        prim = cam.GetPrim()
    else:
        cam = UsdGeom.Camera(prim)
    cam.GetFocalLengthAttr().Set(float(focal_length))
    cam.GetHorizontalApertureAttr().Set(20.955)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.2, 2500.0))

    eye_v = Gf.Vec3d(*[float(v) for v in eye])
    tgt_v = Gf.Vec3d(*[float(v) for v in target])
    up_v = Gf.Vec3d(0.0, 0.0, 1.0)
    look = Gf.Matrix4d().SetLookAt(eye_v, tgt_v, up_v).GetInverse()

    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(look)


def update_checkmarks(handles, env_origins, success_mask, first_seen_time, sim_time_s: float, camera_eye, badge_z: float = 2.55):
    import numpy as np
    from pxr import Vt

    N = len(env_origins)
    mask = np.asarray(success_mask, dtype=bool)
    newly = mask & (first_seen_time < 0.0)
    first_seen_time[newly] = float(sim_time_s)

    # Hover cleanly over the rear own-court behind each robot dog so dog + arm + net stay 100% unobstructed!
    base_pos = env_origins.copy()
    base_pos[:, 0] -= 2.3
    base_pos[:, 2] = badge_z

    quats = billboard_quats_xyzw(base_pos, camera_eye)
    eye = np.asarray(camera_eye, dtype=np.float32)
    to_cam = eye[None, :] - base_pos
    to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-6)

    scales = np.zeros((N, 3), dtype=np.float32)
    border_scales = np.zeros((N, 3), dtype=np.float32)
    for i in range(N):
        if mask[i]:
            dt = max(0.0, float(sim_time_s) - float(first_seen_time[i]))
            if dt < 0.14:
                s = 1.24 * (dt / 0.14)
            elif dt < 0.24:
                s = 1.24 - 0.24 * ((dt - 0.14) / 0.10)
            else:
                s = 1.0
            scales[i] = (s, s, s)
            border_scales[i] = (1.0, 1.0, 1.0)

    hidden = ~mask
    chk_pos = base_pos + 0.18 * to_cam
    bg_pos = base_pos - 0.14 * to_cam
    rg_pos = base_pos - 0.02 * to_cam
    chk_pos[hidden, 2] = -50.0
    bg_pos[hidden, 2] = -50.0
    rg_pos[hidden, 2] = -50.0

    border_pos = env_origins.copy()
    border_pos[:, 2] = 0.015
    border_pos[hidden, 2] = -50.0

    q_arr = to_quath_array(quats)
    handles["check_inst"].GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(chk_pos))
    handles["check_inst"].GetOrientationsAttr().Set(q_arr)
    handles["check_inst"].GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))

    handles["badge_inst"].GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(bg_pos))
    handles["badge_inst"].GetOrientationsAttr().Set(q_arr)
    handles["badge_inst"].GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))

    handles["ring_inst"].GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(rg_pos))
    handles["ring_inst"].GetOrientationsAttr().Set(q_arr)
    handles["ring_inst"].GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))

    handles["border_inst"].GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(border_pos))
    handles["border_inst"].GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(border_scales))


def update_robots_and_shuttles(handles, env_origins, body_names, body_pos_frame, body_quat_frame, shuttle_pos_hist):
    import numpy as np
    from pxr import Gf, Sdf, Vt

    N = len(env_origins)
    robot_body_ops = handles["robot_body_ops"]
    with Sdf.ChangeBlock():
        for i in range(N):
            ops_map = robot_body_ops[i]
            bp = body_pos_frame[i]
            bq = body_quat_frame[i]
            for b_idx, bname in enumerate(body_names):
                entry = ops_map.get(bname)
                if entry is None:
                    continue
                t_attr, o_attr, is_vec3f, is_quatf = entry
                px, py, pz = float(bp[b_idx, 0]), float(bp[b_idx, 1]), float(bp[b_idx, 2])
                qw, qx, qy, qz = float(bq[b_idx, 0]), float(bq[b_idx, 1]), float(bq[b_idx, 2]), float(bq[b_idx, 3])
                if is_vec3f:
                    t_attr.Set(Gf.Vec3f(px, py, pz))
                else:
                    t_attr.Set(Gf.Vec3d(px, py, pz))
                if is_quatf:
                    o_attr.Set(Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz)))
                else:
                    o_attr.Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))

        # Shuttles
        sh_now = env_origins + shuttle_pos_hist[0]
        handles["shuttle_inst"].GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(sh_now.astype(np.float32)))

        # 3-step fading motion trail for shuttles in motion
        trail_pos = np.zeros((N * 3, 3), dtype=np.float32)
        trail_scales = np.zeros((N * 3, 3), dtype=np.float32)
        trail_factors = [0.78, 0.56, 0.36]
        for k in range(3):
            if k + 1 < len(shuttle_pos_hist):
                p_prev = env_origins + shuttle_pos_hist[k + 1]
                speed = np.linalg.norm(shuttle_pos_hist[k] - shuttle_pos_hist[k + 1], axis=-1)
                moving = speed > 0.03
                sl = slice(k * N, (k + 1) * N)
                trail_pos[sl] = p_prev
                trail_pos[sl][~moving, 2] = -50.0
                trail_scales[sl][moving] = trail_factors[k]
            else:
                trail_pos[k * N : (k + 1) * N, 2] = -50.0
        handles["trail_inst"].GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(trail_pos))
        handles["trail_inst"].GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(trail_scales))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traj", type=Path, default=None, help="Path to rollout_128env.npz from Stage 1")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/autodrive/LZQW/video/official_eval_128env_ppo_run03_iter02_20261129"),
    )
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--hold-end-s", type=float, default=2.5)
    parser.add_argument("--camera-eye", type=float, nargs=3, default=[-134.0, 0.0, 102.0])
    parser.add_argument("--camera-target", type=float, nargs=3, default=[-2.5, 0.0, 0.0])
    parser.add_argument("--focal-length", type=float, default=21.0)
    parser.add_argument("--also-render-closeup", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    log_vram("BEFORE_APP")

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": False,
            "width": args.width,
            "height": args.height,
            "window_width": min(1920, args.width),
            "window_height": min(1080, args.height),
            "multi_gpu": False,
            "anti_aliasing": 3,
        }
    )

    ffmpeg_proc = None
    try:
        import carb
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image

        # Hide editor grid & gizmos in headed viewport for clean broadcast aesthetics
        settings = carb.settings.get_settings()
        settings.set("/persistent/app/viewport/displayOptions", 0)
        settings.set("/app/viewport/grid/enabled", False)
        settings.set("/rtx/post/dlss/execMode", 2)  # Quality DLSS
        settings.set("/rtx/post/histogram/enabled", False)
        settings.set("/rtx/post/tonemap/filmIso", 100.0)
        settings.set("/rtx/post/tonemap/cameraShutter", 100.0)
        settings.set("/rtx/post/tonemap/fNumber", 2.8)

        stage = omni.usd.get_context().get_stage()
        court_cfg = json.loads(Path(COURT_JSON).read_text())
        env_origins = make_8x16_arena_positions(rows_x=8, cols_y=16, dx=14.6, dy=7.2)
        handles = build_128_arena_scene(stage, env_origins, court_cfg)

        cam_path = "/World/EvalCamera"
        set_camera_pose(stage, cam_path, args.camera_eye, args.camera_target, args.focal_length)
        # Also bind the headed GUI viewport to our EvalCamera so the live window shows the exact shot!
        try:
            import omni.kit.viewport.utility as vp_util

            vp = vp_util.get_active_viewport()
            if vp is not None:
                vp.set_active_camera(cam_path)
        except Exception as exc:
            print(f"[STAGE2] Viewport camera attach note: {exc}", flush=True)

        rp = rep.create.render_product(cam_path, (args.width, args.height))
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb_annot.attach([rp])

        def grab_frame(extra_steps: int = 1):
            for _ in range(extra_steps):
                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)
            raw = rgb_annot.get_data()
            arr = np.asarray(raw)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                return np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
            raise RuntimeError(f"Unexpected RGB annotator shape: {arr.shape}")

        # Warm up RTX shaders & materials (timeline paused, zero physics stepping!)
        for _ in range(8):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        log_vram("AFTER_SCENE_AND_WARMUP")

        if args.smoke_test:
            smoke_dir = args.output / "smoke_preview_601"
            smoke_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(42)
            fake_mask = np.zeros(128, dtype=bool)
            fake_mask[rng.choice(128, size=100, replace=False)] = True

            presets = [
                ("v3_stadium_full128", (-134.0, 0.0, 102.0), (-2.5, 0.0, 0.0), 21.0),
                ("v3_closeup_hero", (-55.0, -7.0, 2.8), (-51.1, -3.6, 0.65), 28.0),
            ]
            for name, eye, tgt, fl in presets:
                set_camera_pose(stage, cam_path, eye, tgt, fl)
                first_seen = np.full(128, -1.0, dtype=np.float32)
                update_checkmarks(handles, env_origins, fake_mask, first_seen, sim_time_s=0.0, camera_eye=eye)
                update_checkmarks(handles, env_origins, fake_mask, first_seen, sim_time_s=1.0, camera_eye=eye)
                frame = grab_frame(extra_steps=3)
                out_png = smoke_dir / f"{name}.png"
                Image.fromarray(frame).save(out_png)
                print(f"[SMOKE 6.0.1] Saved {out_png} shape={frame.shape} mean={frame.mean():.1f}", flush=True)
            log_vram("SMOKE_END")
            return

        if args.traj is None or not args.traj.exists():
            raise FileNotFoundError(f"Missing Stage 1 trajectory file: {args.traj}")

        data = np.load(args.traj, allow_pickle=False)
        body_pos = data["body_pos_local"]        # [T, 128, B, 3]
        body_quat = data["body_quat_w"]          # [T, 128, B, 4]
        shuttle_pos = data["shuttle_pos_local"]  # [T, 128, 3]
        relaxed_mask = data["relaxed_success_mask"]  # [T, 128]
        sim_times = data["sim_times"]            # [T]
        body_names = [str(x) for x in data["body_names"].tolist()]
        T = len(sim_times)
        print(f"[STAGE2] Loaded trajectory: T={T} frames, bodies={len(body_names)}, final_ok={int(relaxed_mask[-1].sum())}/128", flush=True)

        raw_video_path = args.output / "raw_isaacsim_headed_128env.mp4"
        ffmpeg_cmd = [
            FFMPEG_EXE,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{args.width}x{args.height}",
            "-pix_fmt", "rgb24",
            "-r", str(args.fps),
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

        kf_dir = args.output / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        first_seen = np.full(128, -1.0, dtype=np.float32)

        t0 = time.perf_counter()
        last_frame = None
        for f_idx in range(T):
            sim_t = float(sim_times[f_idx])
            hist = [shuttle_pos[max(0, f_idx - k)] for k in range(4)]
            update_robots_and_shuttles(handles, env_origins, body_names, body_pos[f_idx], body_quat[f_idx], hist)
            update_checkmarks(handles, env_origins, relaxed_mask[f_idx], first_seen, sim_time_s=sim_t, camera_eye=args.camera_eye)
            frame = grab_frame(extra_steps=1)
            ffmpeg_proc.stdin.write(frame.tobytes())
            last_frame = frame

            if f_idx in (0, 100, 140, 180, 225, 300, T - 1):
                Image.fromarray(frame).save(kf_dir / f"frame_{f_idx:03d}_t{sim_t:.2f}s.png")
            if (f_idx + 1) % 50 == 0 or f_idx == T - 1:
                el = time.perf_counter() - t0
                fps_render = (f_idx + 1) / max(el, 1e-6)
                print(
                    f"[STAGE2] frame={f_idx + 1}/{T} t={sim_t:.2f}s ok={int(relaxed_mask[f_idx].sum())}/128 "
                    f"elapsed={el:.1f}s ({fps_render:.1f} fps)",
                    flush=True,
                )

        # Hold final frame smoothly so viewers can clearly admire the final 128-dog evaluation result
        hold_frames = int(round(args.hold_end_s * args.fps))
        for _ in range(hold_frames):
            ffmpeg_proc.stdin.write(last_frame.tobytes())

        ffmpeg_proc.stdin.close()
        ret = ffmpeg_proc.wait()
        ffmpeg_proc = None
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")
        print(f"[STAGE2] Raw headed Isaac Sim video saved: {raw_video_path} ({T + hold_frames} frames @ {args.fps} fps)", flush=True)

        if args.also_render_closeup:
            # Pick a clean foreground successful robot in row 0 or 1 near center (cols 5..10) so neighboring dogs are also visible!
            final_ok = relaxed_mask[-1]
            hero_lane = None
            for r_pref in (0, 1, 2):
                for c_pref in (7, 8, 6, 9, 5, 10):
                    cand = r_pref * 16 + c_pref
                    if final_ok[cand]:
                        hero_lane = cand
                        break
                if hero_lane is not None:
                    break
            if hero_lane is None:
                hero_lane = 7
            hx, hy, _ = env_origins[hero_lane]
            # Three-quarter side-rear view showing hero robot dog, PiPER arm, badminton racket, net, yellow shuttle, and neighbor dogs behind!
            cu_eye = [float(hx - 4.8), float(hy - 6.6), 3.6]
            cu_tgt = [float(hx + 2.2), float(hy + 0.8), 1.0]
            set_camera_pose(stage, cam_path, cu_eye, cu_tgt, focal_length=24.0)
            closeup_path = args.output / "raw_closeup_highlight.mp4"
            cu_fps = 30  # 50 Hz frames played at 30 fps -> smooth 0.6x slow-motion!
            cu_cmd = [
                FFMPEG_EXE, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{args.width}x{args.height}", "-pix_fmt", "rgb24", "-r", str(cu_fps),
                "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "14",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(closeup_path),
            ]
            cu_proc = subprocess.Popen(cu_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
            try:
                f_start = int(np.searchsorted(sim_times, 1.90))
                f_end = min(T, int(np.searchsorted(sim_times, 5.20)) + 1)
                first_seen_cu = np.full(128, -1.0, dtype=np.float32)
                # Pre-populate any checkmarks that happened before f_start
                for fi in range(f_start):
                    newly = relaxed_mask[fi] & (first_seen_cu < 0.0)
                    first_seen_cu[newly] = float(sim_times[fi])
                last_cu = None
                for f_idx in range(f_start, f_end):
                    sim_t = float(sim_times[f_idx])
                    hist = [shuttle_pos[max(0, f_idx - k)] for k in range(4)]
                    update_robots_and_shuttles(handles, env_origins, body_names, body_pos[f_idx], body_quat[f_idx], hist)
                    update_checkmarks(handles, env_origins, relaxed_mask[f_idx], first_seen_cu, sim_time_s=sim_t, camera_eye=cu_eye, badge_z=2.45)
                    frame = grab_frame(extra_steps=1)
                    cu_proc.stdin.write(frame.tobytes())
                    last_cu = frame
                for _ in range(30):
                    cu_proc.stdin.write(last_cu.tobytes())
                Image.fromarray(last_cu).save(kf_dir / f"closeup_hero_lane{hero_lane:03d}.png")
            finally:
                cu_proc.stdin.close()
                cu_proc.wait()
            print(f"[STAGE2] Close-up highlight saved: {closeup_path} (hero lane={hero_lane})", flush=True)

        log_vram("DONE")
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if ffmpeg_proc is not None:
            try:
                ffmpeg_proc.stdin.close()
                ffmpeg_proc.wait(timeout=10)
            except Exception:
                ffmpeg_proc.kill()
        app.close()


if __name__ == "__main__":
    main()
