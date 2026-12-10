#!/usr/bin/env python3
"""Headed Isaac Sim 6.0.1 GUI playback and RTX viewport MP4 video recorder.

MUST be executed with `/home/autodrive/Isaac/env_isaacsim_gui/bin/python` (Isaac Sim 6.0.1),
which supports full headed GUI + RTX viewport rendering on RTX 5080 Blackwell + 595 driver.

Workflow:
1. Reads `recording_manifest.json` + `base_scene.usd` + measured `trace_<profile>.npz`
   produced by `run_sim2real_suite.py` (exact PhysX rollout poses — no fake interpolation).
2. Builds clean animated USD stages (single robot env_0 + full regulation court/net +
   high-visibility shuttlecock + glowing flight trajectory curve + multi-angle camera rigs).
3. Launches Isaac Sim 6.0.1 in **HEADED mode (`headless=False`)** on the desktop display.
4. Plays back the full Jump -> Swing -> Land & Recover process live in the RTX viewport,
   captures crisp frames with bilingual phase & Sim-to-Real telemetry HUD, encodes H.264
   MP4 effect videos (individual + combined showcase with 0.35x slow-motion smash highlight),
   and saves keyframe PNG screenshots for direct visual inspection.
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np

DEFAULT_FFMPEG = "/home/autodrive/Isaac/env_isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
DEFAULT_FONT_ZH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
DEFAULT_FONT_FALLBACK = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def build_animated_usd(
    base_usd: Path,
    trace_npz: Path,
    out_usd: Path,
    *,
    fps: int = 30,
    ball_free: bool = False,
    small_walk: bool = False,
    approach_jump: bool = False,
    normal_hit: bool = False,
) -> dict[str, Any]:
    """Create a clean single-env animated USD scene for Isaac Sim 6.0.1 RTX rendering."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    try:
        from pxr import PhysxSchema
    except ImportError:
        PhysxSchema = None

    data = np.load(trace_npz, allow_pickle=True)
    times_s = data["times_s"]
    body_pos = data["body_pos_w"]  # (T, B, 3)
    body_quat = data["body_quat_w"]  # (T, B, 4) wxyz
    shuttle_pos = data["shuttle_pos_w"] if "shuttle_pos_w" in data else None
    shuttle_quat = data["shuttle_quat_w"] if "shuttle_quat_w" in data else None
    body_names = [str(x) for x in data["body_names"].tolist()]

    # Subsample 100 Hz telemetry to exact target FPS indices (nearest measured PhysX ticks).
    dt = float(times_s[1] - times_s[0]) if len(times_s) > 1 else 0.01
    duration_s = float(times_s[-1]) if len(times_s) else 8.0
    n_out = int(round(duration_s * fps)) + 1
    sample_indices = np.clip(np.round(np.linspace(0, len(times_s) - 1, n_out)).astype(int), 0, len(times_s) - 1)

    out_usd.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_usd, out_usd)

    stage = Usd.Stage.Open(str(out_usd))
    assert stage is not None, f"Failed to open {out_usd}"

    # Remove extra parallel env_1..env_N prims so only clean env_0 is rendered!
    envs_prim = stage.GetPrimAtPath("/World/envs")
    if envs_prim.IsValid():
        to_remove = [p.GetPath() for p in envs_prim.GetChildren() if p.GetName() != "env_0"]
        for path in to_remove:
            stage.RemovePrim(path)

    # Disable all physics APIs so USD timeline drives exact recorded PhysX motion cleanly.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        if PhysxSchema is not None and prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            PhysxSchema.PhysxArticulationAPI(prim).CreateArticulationEnabledAttr(False)
        elif prim.HasAttribute("physxArticulation:articulationEnabled"):
            prim.GetAttribute("physxArticulation:articulationEnabled").Set(False)
        elif prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.CreateAttribute("physxArticulation:articulationEnabled", Sdf.ValueTypeNames.Bool).Set(False)

    # Locate each rigid body prim inside /World/envs/env_0/Robot (including Go2/*, Piper/*, MountPlate, Racket).
    robot_root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    if robot_root.IsValid() and robot_root.IsInstance():
        robot_root.SetInstanceable(False)

    body_prim_map: dict[str, Any] = {}
    for prim in Usd.PrimRange(robot_root):
        name = prim.GetName()
        if name in body_names and name not in body_prim_map:
            body_prim_map[name] = prim

    missing_bodies = [n for n in body_names if n not in body_prim_map]
    if missing_bodies:
        raise RuntimeError(f"Missing robot body prims in {out_usd}: {missing_bodies}")

    # Write exact measured world poses as USD time samples at 0..n_out-1.
    for b_idx, b_name in enumerate(body_names):
        prim = body_prim_map[b_name]
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.SetResetXformStack(True)
        t_op = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "sim2real")
        q_op = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "sim2real")
        for f_idx, src_idx in enumerate(sample_indices):
            p = body_pos[src_idx, b_idx]
            q = body_quat[src_idx, b_idx]
            t_op.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])), f_idx)
            q_op.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))), f_idx)

    def make_material(mat_path: str, rgb: tuple[float, float, float], roughness: float = 0.5, metallic: float = 0.0, emissive: tuple[float, float, float] | None = None):
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        if emissive is not None:
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    mat_floor_outer = make_material("/World/Looks/ArenaFloor", (0.14, 0.17, 0.21), roughness=0.75)
    mat_court_green = make_material("/World/Looks/CourtGreen", (0.08, 0.36, 0.24), roughness=0.65)
    mat_target_zone = make_material("/World/Looks/TargetZone", (0.95, 0.65, 0.12), roughness=0.45, emissive=(0.15, 0.09, 0.01))
    mat_line_white = make_material("/World/Looks/CourtLineWhite", (0.96, 0.97, 0.98), roughness=0.4)
    mat_net_band = make_material("/World/Looks/NetBand", (0.15, 0.18, 0.22), roughness=0.7)
    mat_net_tape = make_material("/World/Looks/NetTape", (0.96, 0.96, 0.98), roughness=0.35)

    ground_prim = stage.GetPrimAtPath("/World/Ground")
    if ground_prim.IsValid():
        UsdShade.MaterialBindingAPI(ground_prim).Bind(mat_floor_outer)

    if normal_hit:
        # Regulation badminton court + suspended 1.524m net + 2.4m lab mat border + glowing shuttle & trail!
        mat_safety_line = make_material("/World/Looks/SafetyLine", (0.96, 0.84, 0.22), roughness=0.42, emissive=(0.12, 0.09, 0.01))
        mat_shuttle = make_material("/World/Looks/ShuttleGlow", (1.0, 0.94, 0.14), roughness=0.18, emissive=(0.55, 0.48, 0.02))
        mat_trail = make_material("/World/Looks/ShuttleTrail", (1.0, 0.60, 0.08), roughness=0.25, emissive=(0.75, 0.36, 0.02))
        mat_net_post = make_material("/World/Looks/NetPost", (0.20, 0.23, 0.28), roughness=0.4, metallic=0.6)

        # Full green court mat centered on net x=1.5m: x in [-5.2, +8.2], y in [-3.05, +3.05]
        court_mat = UsdGeom.Cube.Define(stage, "/World/CourtMat")
        court_mat.CreateSizeAttr(1.0)
        cm_x = UsdGeom.Xformable(court_mat)
        cm_x.AddTranslateOp().Set(Gf.Vec3d(1.5, 0.0, 0.0004))
        cm_x.AddScaleOp().Set(Gf.Vec3d(13.6, 6.4, 0.0008))
        UsdShade.MaterialBindingAPI(court_mat).Bind(mat_court_green)

        # Crisp white regulation court lines + yellow 2.4m x 2.4m lab mat around home (-0.50, 0.00)
        for bname, pos, scl, mat_b in [
            ("CourtEdgeBackOwn", (-5.2, 0.0, 0.0018), (0.045, 6.14, 0.0018), mat_line_white),
            ("CourtEdgeBackOpp", (8.2, 0.0, 0.0018), (0.045, 6.14, 0.0018), mat_line_white),
            ("CourtEdgeLeft", (1.5, 3.05, 0.0018), (13.44, 0.045, 0.0018), mat_line_white),
            ("CourtEdgeRight", (1.5, -3.05, 0.0018), (13.44, 0.045, 0.0018), mat_line_white),
            ("CourtServiceOwn", (-0.48, 0.0, 0.0018), (0.04, 6.10, 0.0018), mat_line_white),
            ("CourtServiceOpp", (3.48, 0.0, 0.0018), (0.04, 6.10, 0.0018), mat_line_white),
            ("CourtCenterLine", (1.5, 0.0, 0.0018), (13.40, 0.035, 0.0018), mat_line_white),
            ("LabMatFront", (0.70, 0.0, 0.0022), (0.035, 2.44, 0.0020), mat_safety_line),
            ("LabMatBack", (-1.70, 0.0, 0.0022), (0.035, 2.44, 0.0020), mat_safety_line),
            ("LabMatLeft", (-0.50, 1.20, 0.0022), (2.44, 0.035, 0.0020), mat_safety_line),
            ("LabMatRight", (-0.50, -1.20, 0.0022), (2.44, 0.035, 0.0020), mat_safety_line),
        ]:
            bar = UsdGeom.Cube.Define(stage, f"/World/{bname}")
            bar.CreateSizeAttr(1.0)
            bx = UsdGeom.Xformable(bar)
            bx.AddTranslateOp().Set(Gf.Vec3d(*pos))
            bx.AddScaleOp().Set(Gf.Vec3d(*scl))
            UsdShade.MaterialBindingAPI(bar).Bind(mat_b)

        # Regulation suspended net at x=1.50 m, top tape z=1.524 m, mesh height 0.76 m
        net_mesh = UsdGeom.Cube.Define(stage, "/World/RegNetMesh")
        net_mesh.CreateSizeAttr(1.0)
        nm_x = UsdGeom.Xformable(net_mesh)
        nm_x.AddTranslateOp().Set(Gf.Vec3d(1.50, 0.0, 1.144))
        nm_x.AddScaleOp().Set(Gf.Vec3d(0.012, 6.10, 0.72))
        UsdShade.MaterialBindingAPI(net_mesh).Bind(mat_net_band)

        net_tape = UsdGeom.Cube.Define(stage, "/World/RegNetTopTape")
        net_tape.CreateSizeAttr(1.0)
        nt_x = UsdGeom.Xformable(net_tape)
        nt_x.AddTranslateOp().Set(Gf.Vec3d(1.50, 0.0, 1.514))
        nt_x.AddScaleOp().Set(Gf.Vec3d(0.022, 6.12, 0.045))
        UsdShade.MaterialBindingAPI(net_tape).Bind(mat_net_tape)

        for pname_post, py in (("RegNetPostLeft", 3.07), ("RegNetPostRight", -3.07)):
            post = UsdGeom.Cylinder.Define(stage, f"/World/{pname_post}")
            post.CreateRadiusAttr(0.028)
            post.CreateHeightAttr(1.55)
            post.CreateAxisAttr("Z")
            px = UsdGeom.Xformable(post)
            px.AddTranslateOp().Set(Gf.Vec3d(1.50, py, 0.775))
            UsdShade.MaterialBindingAPI(post).Bind(mat_net_post)

        # Glowing virtual incoming + physical return shuttlecock sphere & trajectory trail
        if shuttle_pos is not None:
            shuttle_vis = UsdGeom.Sphere.Define(stage, "/World/VisualShuttle")
            shuttle_vis.CreateRadiusAttr(0.048)
            UsdShade.MaterialBindingAPI(shuttle_vis).Bind(mat_shuttle)
            sv_xform = UsdGeom.Xformable(shuttle_vis)
            sv_t = sv_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "vis")
            for f_idx, src_idx in enumerate(sample_indices):
                p = shuttle_pos[src_idx]
                sv_t.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])), f_idx)

            trail = UsdGeom.Points.Define(stage, "/World/ShuttleTrail")
            trail.CreateWidthsAttr()
            trail.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            UsdShade.MaterialBindingAPI(trail).Bind(mat_trail)
            for f_idx, src_idx in enumerate(sample_indices):
                if shuttle_pos[src_idx, 2] < 0.0:
                    pts = [Gf.Vec3f(0.0, 0.0, -5.0)]
                    widths = [0.001]
                else:
                    s0 = max(0, src_idx - 65)
                    seg = [
                        shuttle_pos[k]
                        for k in range(s0, src_idx + 1, 2)
                        if shuttle_pos[k, 2] >= 0.0
                    ]
                    if len(seg) == 0:
                        pts = [Gf.Vec3f(0.0, 0.0, -5.0)]
                        widths = [0.001]
                    else:
                        pts = [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in seg]
                        widths = [0.016 + 0.016 * (k / max(1, len(pts) - 1)) for k in range(len(pts))]
                trail.GetPointsAttr().Set(pts, f_idx)
                trail.GetWidthsAttr().Set(widths, f_idx)

        cam_specs = (
            ("BroadcastCamera", (-2.65, -4.55, 2.08), (0.65, 0.0, 0.95), 18.2),
            ("CloseProfileCamera", (-0.85, -3.15, 1.32), (-0.30, 0.0, 0.92), 20.5),
        )
    elif ball_free:
        # Clean ball-free real-robot laboratory test arena centered at (0, 0)
        for remove_path in ("/World/envs/env_0/Shuttle", "/World/envs/env_0/Court", "/World/envs/env_0/Net"):
            if stage.GetPrimAtPath(remove_path).IsValid():
                stage.RemovePrim(remove_path)

        mat_safety_line = make_material("/World/Looks/SafetyLine", (0.96, 0.84, 0.22), roughness=0.42, emissive=(0.12, 0.09, 0.01))
        mat_crosshair = make_material("/World/Looks/Crosshair", (0.86, 0.92, 0.96), roughness=0.45)

        # 2.8m x 2.8m high-friction rubberized test pad centered on Go2 start origin
        test_mat = UsdGeom.Cube.Define(stage, "/World/SafetyTestMat")
        test_mat.CreateSizeAttr(1.0)
        tm_x = UsdGeom.Xformable(test_mat)
        tm_x.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0004))
        tm_x.AddScaleOp().Set(Gf.Vec3d(2.8, 2.8, 0.0008))
        UsdShade.MaterialBindingAPI(test_mat).Bind(mat_court_green)

        # 2.0m x 2.0m safety zone perimeter + center alignment crosshair
        for bname, pos, scl, mat_b in [
            ("SafetyEdgeFront", (1.0, 0.0, 0.0018), (0.04, 2.04, 0.0018), mat_safety_line),
            ("SafetyEdgeBack", (-1.0, 0.0, 0.0018), (0.04, 2.04, 0.0018), mat_safety_line),
            ("SafetyEdgeLeft", (0.0, 1.0, 0.0018), (2.04, 0.04, 0.0018), mat_safety_line),
            ("SafetyEdgeRight", (0.0, -1.0, 0.0018), (2.04, 0.04, 0.0018), mat_safety_line),
            ("CenterCrossX", (0.0, 0.0, 0.0018), (0.45, 0.022, 0.0018), mat_crosshair),
            ("CenterCrossY", (0.0, 0.0, 0.0018), (0.022, 0.45, 0.0018), mat_crosshair),
        ]:
            bar = UsdGeom.Cube.Define(stage, f"/World/{bname}")
            bar.CreateSizeAttr(1.0)
            bx = UsdGeom.Xformable(bar)
            bx.AddTranslateOp().Set(Gf.Vec3d(*pos))
            bx.AddScaleOp().Set(Gf.Vec3d(*scl))
            UsdShade.MaterialBindingAPI(bar).Bind(mat_b)

        if small_walk:
            # Glowing ground waypoint markers + real-time robot footprint trail for small-area locomotion!
            mat_wpt = make_material("/World/Looks/WaypointRing", (0.14, 0.82, 0.98), roughness=0.35, emissive=(0.06, 0.32, 0.42))
            mat_goal = make_material("/World/Looks/GoalDisc", (1.00, 0.78, 0.14), roughness=0.32, emissive=(0.45, 0.32, 0.02))
            mat_path = make_material("/World/Looks/WalkTrail", (0.18, 0.96, 0.88), roughness=0.25, emissive=(0.12, 0.65, 0.58))

            wpts = data["waypoints_xy_yaw"] if "waypoints_xy_yaw" in data else None
            if wpts is not None and len(wpts) > 0:
                for wi, wp in enumerate(wpts):
                    is_final = wi == (len(wpts) - 1)
                    disc = UsdGeom.Cylinder.Define(stage, f"/World/WalkWaypoint_{wi:02d}")
                    disc.CreateRadiusAttr(0.11 if is_final else 0.085)
                    disc.CreateHeightAttr(0.004)
                    disc.CreateAxisAttr("Z")
                    dx = UsdGeom.Xformable(disc)
                    dx.AddTranslateOp().Set(Gf.Vec3d(float(wp[0]), float(wp[1]), 0.003))
                    UsdShade.MaterialBindingAPI(disc).Bind(mat_goal if is_final else mat_wpt)

            root_pos_arr = data["root_pos_w"] if "root_pos_w" in data else None
            if root_pos_arr is not None:
                trail = UsdGeom.Points.Define(stage, "/World/WalkPathTrail")
                trail.CreateWidthsAttr()
                trail.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
                UsdShade.MaterialBindingAPI(trail).Bind(mat_path)
                for f_idx, src_idx in enumerate(sample_indices):
                    seg_pts = root_pos_arr[0 : src_idx + 1 : 4]
                    if len(seg_pts) == 0:
                        pts = [Gf.Vec3f(0.0, 0.0, -5.0)]
                        widths = [0.001]
                    else:
                        pts = [Gf.Vec3f(float(p[0]), float(p[1]), 0.014) for p in seg_pts]
                        widths = [0.026 + 0.016 * (k / max(1, len(pts) - 1)) for k in range(len(pts))]
                    trail.GetPointsAttr().Set(pts, f_idx)
                    trail.GetWidthsAttr().Set(widths, f_idx)

            if approach_jump:
                cam_specs = (
                    ("BroadcastCamera", (-2.35, -4.15, 2.02), (0.36, 0.14, 0.90), 17.5),
                    ("CloseProfileCamera", (-1.15, -3.35, 1.28), (0.20, 0.05, 0.88), 18.0),
                )
            else:
                cam_specs = (
                    ("BroadcastCamera", (-1.92, -3.20, 2.05), (0.42, 0.16, 0.64), 17.8),
                    ("CloseProfileCamera", (-1.10, -2.65, 1.18), (0.20, 0.05, 0.70), 18.5),
                )
        else:
            racket_z_arr = data["racket_z_m"] if "racket_z_m" in data else None
            high_jump_frame = bool(racket_z_arr is not None and float(np.max(racket_z_arr)) > 1.55)
            if high_jump_frame:
                cam_specs = (
                    ("BroadcastCamera", (-2.15, -4.25, 1.54), (0.12, 0.0, 0.98), 17.2),
                    ("CloseProfileCamera", (0.15, -4.10, 1.24), (0.12, 0.0, 0.92), 17.5),
                )
            else:
                cam_specs = (
                    ("BroadcastCamera", (-1.85, -3.70, 1.38), (0.12, 0.0, 0.88), 18.5),
                    ("CloseProfileCamera", (0.15, -3.65, 1.15), (0.12, 0.0, 0.82), 18.5),
                )
    else:
        # Animate the shuttlecock + enlarge visual proxy slightly so a 2.5cm shuttle is clearly visible at 1080p!
        shuttle_prim = stage.GetPrimAtPath("/World/envs/env_0/Shuttle")
        if shuttle_prim.IsValid() and shuttle_pos is not None and shuttle_quat is not None:
            xform = UsdGeom.Xformable(shuttle_prim)
            xform.ClearXformOpOrder()
            xform.SetResetXformStack(True)
            t_op = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "sim2real")
            q_op = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "sim2real")
            for f_idx, src_idx in enumerate(sample_indices):
                p = shuttle_pos[src_idx]
                q = shuttle_quat[src_idx]
                t_op.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])), f_idx)
                q_op.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))), f_idx)

        if shuttle_pos is not None:
            # High-visibility bright neon-yellow badminton shuttle visual sphere following exact shuttle center.
            mat_shuttle = make_material("/World/Looks/ShuttleGlow", (1.0, 0.92, 0.12), roughness=0.2, emissive=(0.45, 0.38, 0.02))
            shuttle_vis = UsdGeom.Sphere.Define(stage, "/World/VisualShuttle")
            shuttle_vis.CreateRadiusAttr(0.042)
            UsdShade.MaterialBindingAPI(shuttle_vis).Bind(mat_shuttle)
            sv_xform = UsdGeom.Xformable(shuttle_vis)
            sv_t = sv_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "vis")
            for f_idx, src_idx in enumerate(sample_indices):
                p = shuttle_pos[src_idx]
                sv_t.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])), f_idx)

            # Trailing luminous trajectory points behind the shuttle (post-launch t >= 2.0s) so smash arc pops visually!
            mat_trail = make_material("/World/Looks/ShuttleTrail", (1.0, 0.65, 0.08), roughness=0.3, emissive=(0.7, 0.35, 0.02))
            trail = UsdGeom.Points.Define(stage, "/World/ShuttleTrail")
            trail.CreateWidthsAttr()
            trail.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            UsdShade.MaterialBindingAPI(trail).Bind(mat_trail)
            for f_idx, src_idx in enumerate(sample_indices):
                if times_s[src_idx] < 2.0:
                    pts = [Gf.Vec3f(0.0, 0.0, -5.0)]
                    widths = [0.001]
                else:
                    start_s = max(int(round(2.0 / dt)), src_idx - 70)
                    seg = shuttle_pos[start_s : src_idx + 1 : 2]
                    if len(seg) == 0:
                        pts = [Gf.Vec3f(0.0, 0.0, -5.0)]
                        widths = [0.001]
                    else:
                        pts = [Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in seg]
                        widths = [0.018 + 0.014 * (k / max(1, len(pts) - 1)) for k in range(len(pts))]
                trail.GetPointsAttr().Set(pts, f_idx)
                trail.GetWidthsAttr().Set(widths, f_idx)

        # Regulation court mat (13.4m x 6.1m centered at x=1.5, z=0.0005)
        court_mat = UsdGeom.Cube.Define(stage, "/World/CourtMat")
        court_mat.CreateSizeAttr(1.0)
        cm_x = UsdGeom.Xformable(court_mat)
        cm_x.AddTranslateOp().Set(Gf.Vec3d(1.5, 0.0, 0.0004))
        cm_x.AddScaleOp().Set(Gf.Vec3d(13.8, 6.6, 0.0008))
        UsdShade.MaterialBindingAPI(court_mat).Bind(mat_court_green)

        # Target landing box border & subtle fill in opponent half: x in [2.0, 4.0], y in [-1.0, 1.0]
        for bname, pos, scl in [
            ("TargetEdgeNear", (2.0, 0.0, 0.0025), (0.05, 2.05, 0.002)),
            ("TargetEdgeFar", (4.0, 0.0, 0.0025), (0.05, 2.05, 0.002)),
            ("TargetEdgeLeft", (3.0, -1.0, 0.0025), (2.05, 0.05, 0.002)),
            ("TargetEdgeRight", (3.0, 1.0, 0.0025), (2.05, 0.05, 0.002)),
        ]:
            bar = UsdGeom.Cube.Define(stage, f"/World/{bname}")
            bar.CreateSizeAttr(1.0)
            bx = UsdGeom.Xformable(bar)
            bx.AddTranslateOp().Set(Gf.Vec3d(*pos))
            bx.AddScaleOp().Set(Gf.Vec3d(*scl))
            UsdShade.MaterialBindingAPI(bar).Bind(mat_target_zone)

        # Bind clean white/dark materials to court lines & net tape so RTX lighting looks crisp.
        court_prim = stage.GetPrimAtPath("/World/envs/env_0/Court")
        if court_prim.IsValid():
            for p in Usd.PrimRange(court_prim):
                if p.IsA(UsdGeom.Gprim):
                    UsdShade.MaterialBindingAPI(p).Bind(mat_line_white)
        net_prim = stage.GetPrimAtPath("/World/envs/env_0/Net")
        if net_prim.IsValid():
            for p in Usd.PrimRange(net_prim):
                if p.IsA(UsdGeom.Gprim):
                    if "tape" in p.GetName().lower():
                        UsdShade.MaterialBindingAPI(p).Bind(mat_net_tape)
                    else:
                        UsdShade.MaterialBindingAPI(p).Bind(mat_net_band)

        cam_specs = (
            ("BroadcastCamera", (-2.45, -4.55, 2.20), (1.15, 0.0, 1.08), 21.0),
            ("CloseProfileCamera", (-0.15, -3.45, 1.25), (0.25, 0.0, 0.95), 24.0),
        )

    # Add realistic gymnasium / lab studio lighting (Dome + Key Sun).
    dome = UsdLux.DomeLight.Define(stage, "/World/ArenaDomeLight")
    dome.CreateIntensityAttr(550.0)
    dome.CreateColorAttr(Gf.Vec3f(0.92, 0.95, 1.0))

    sun = UsdLux.DistantLight.Define(stage, "/World/ArenaKeySun")
    sun.CreateIntensityAttr(2400.0)
    sun.CreateAngleAttr(1.5)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(42.0, -28.0, 22.0))

    # Define two camera rigs: BroadcastCamera (wide 3/4) and CloseProfileCamera (slow-mo follow).
    for cam_name, eye, target, focal in cam_specs:
        cam = UsdGeom.Camera.Define(stage, f"/World/{cam_name}")
        cam.CreateFocalLengthAttr(focal)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500.0))
        mat = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0)
        ).GetInverse()
        UsdGeom.Xformable(cam).AddTransformOp().Set(mat)

    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_out - 1)
    stage.GetRootLayer().Save()

    return {
        "usd_path": str(out_usd),
        "fps": fps,
        "frames": n_out,
        "sample_indices": sample_indices.tolist(),
    }


def _load_font(size: int):
    from PIL import ImageFont

    for candidate in (DEFAULT_FONT_ZH, DEFAULT_FONT_FALLBACK):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_hud(
    frame,
    *,
    title_top: str,
    subtitle: str,
    phase_zh: str,
    phase_en: str,
    metrics_line: str,
    badge_text: str,
    badge_color: tuple[int, int, int],
    camera_tag: str,
    fonts: tuple,
    footer_line: str = "Isaac Sim 6.0.1 Headed RTX | Measured PhysX Rollout (No Training / Pretrained Weights)",
):
    from PIL import ImageDraw

    font_lg, font_md, font_sm = fonts
    w, h = frame.size
    draw = ImageDraw.Draw(frame, "RGBA")

    # Top translucent banner
    draw.rectangle((16, 14, w - 16, 106), fill=(12, 18, 28, 210), outline=(70, 130, 190, 180), width=2)
    draw.text((32, 22), title_top, font=font_lg, fill=(255, 255, 255, 255))
    draw.text((32, 64), subtitle, font=font_sm, fill=(205, 224, 244, 255))

    # Top-right pass/mode badge
    bx0 = w - 312
    draw.rectangle((bx0, 22, w - 28, 96), fill=(*badge_color, 235), outline=(255, 255, 255, 190), width=2)
    draw.text((bx0 + 16, 30), badge_text, font=font_md, fill=(255, 255, 255, 255))
    draw.text((bx0 + 16, 66), camera_tag, font=font_sm, fill=(235, 245, 255, 255))

    # Phase pill color
    phase_colors = {
        "READY_STANCE": (58, 76, 102),
        "STAND_READY": (58, 76, 102),
        "WALK_FORWARD": (28, 138, 206),
        "STRAFE_LEFT": (152, 62, 188),
        "ARC_YAW_ALIGN": (212, 134, 18),
        "NET_RECENTER": (22, 148, 162),
        "DECEL_HALT": (28, 138, 206),
        "PLANT_CENTER": (196, 138, 24),
        "JUMP_ABORTED_STAND": (172, 112, 24),
        "CALM_STAND": (28, 158, 86),
        "APPROACH_PREP": (28, 138, 206),
        "NORMAL_STRIKE": (224, 68, 42),
        "FOLLOW_THROUGH": (182, 54, 168),
        "CROUCH_JUMP": (212, 134, 18),
        "RL_CROUCH_JUMP": (212, 134, 18),
        "AIRBORNE_SWING": (224, 68, 42),
        "RL_AIRBORNE_SWING": (224, 68, 42),
        "POST_SMASH_FLIGHT": (182, 54, 168),
        "LANDING_ABSORB": (28, 138, 206),
        "SAFE_LAND_CATCH": (28, 138, 206),
        "STABLE_RECOVERY": (28, 158, 86),
        "FAULT_BODY_GROUND": (190, 28, 28),
    }
    p_rgb = phase_colors.get(phase_en, (48, 82, 128))

    # Bottom translucent telemetry strip
    draw.rectangle((16, h - 102, w - 16, h - 14), fill=(12, 18, 28, 215), outline=(70, 130, 190, 160), width=2)
    draw.rectangle((28, h - 90, 445, h - 26), fill=(*p_rgb, 240))
    draw.text((44, h - 77), phase_zh, font=font_md, fill=(255, 255, 255, 255))
    draw.text((466, h - 82), metrics_line, font=font_sm, fill=(236, 244, 252, 255))
    draw.text(
        (466, h - 48),
        footer_line,
        font=font_sm,
        fill=(152, 184, 216, 255),
    )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Path to recording_manifest.json from run_sim2real_suite.py.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for output MP4 videos and keyframes.")
    parser.add_argument("--profiles", default="nominal,real_combined_sim2real", help="Comma-separated profiles to record.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--ffmpeg", default=DEFAULT_FFMPEG)
    parser.add_argument("--keep-open-s", type=float, default=2.0, help="Seconds to keep headed GUI alive on final view before clean exit.")
    parser.add_argument("--headless", action="store_true", help="Fallback only; default is HEADED mode (headless=False).")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    normal_hit = bool(manifest.get("normal_hit", False)) or (manifest.get("mode") == "normal_hit")
    approach_jump = bool(manifest.get("approach_jump", False)) or (manifest.get("mode") == "approach_jump")
    small_walk = bool(manifest.get("small_walk", False)) or approach_jump or (manifest.get("mode") == "small_area_walk")
    ball_free = (not normal_hit) and (bool(manifest.get("ball_free", False)) or small_walk or (manifest.get("mode") == "safe_motion_nofall"))
    base_usd = Path(manifest["base_scene_usd"])
    if not base_usd.is_file():
        raise FileNotFoundError(f"Missing base_scene.usd: {base_usd}")

    # Normalize manifest `clips` list into `traces` dict seamlessly (100% backwards compatible!)
    if "traces" not in manifest and "clips" in manifest:
        traces_map: dict[str, Any] = {}
        for clip in manifest["clips"]:
            k = str(clip["key"])
            st_short = "阶段8A 前进逼近" if "stage8a" in k else ("阶段8B 全向机动" if "stage8b" in k else str(clip.get("stage_name", k)))
            pr_short = str(clip.get("profile_label_zh", clip.get("profile_name", "")))
            traces_map[k] = {
                "trace_npz": clip["trace_npz"],
                "label_zh": f"{st_short} ({pr_short})",
                "case_id": str(clip["metrics"].get("trial_id", k)),
                "profile_name": k,
                "summary": dict(clip["metrics"]),
            }
        manifest["traces"] = traces_map
        manifest.setdefault("preset", {"name": "go2_flat_baryn20251217"})

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir = out_dir / "keyframes"
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    selected_profiles = [s.strip() for s in args.profiles.split(",") if s.strip()]
    for pname in selected_profiles:
        if pname not in manifest["traces"]:
            raise KeyError(f"Profile {pname!r} not found in manifest traces: {sorted(manifest['traces'])}")

    # Step 1: Launch Isaac Sim 6.0.1 in HEADED mode (`headless=False`) BEFORE importing `pxr`!
    # Importing standalone `pxr` prior to `SimulationApp` causes ABI symbol mismatch against Kit's pxr 25.11.
    print(f"[ISAAC_GUI] Launching Isaac Sim 6.0.1 HEADED GUI (headless={args.headless}, ball_free={ball_free}, small_walk={small_walk}, DISPLAY={os.environ.get('DISPLAY')})...", flush=True)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": bool(args.headless),
            "width": args.width,
            "height": args.height,
            "window_width": min(1440, args.width + 80),
            "window_height": min(900, args.height + 100),
            "multi_gpu": False,
        }
    )

    try:
        # Step 2: Build clean single-env animated USD files using Kit's native `pxr` + `PhysxSchema`.
        print(f"[ISAAC_GUI] Building animated USD stages for profiles={selected_profiles} (ball_free={ball_free}, small_walk={small_walk})...", flush=True)
        built_scenes: dict[str, dict[str, Any]] = {}
        for pname in selected_profiles:
            trace_info = manifest["traces"][pname]
            usd_out = out_dir / f"animated_{pname}.usd"
            built_scenes[pname] = build_animated_usd(
                base_usd,
                Path(trace_info["trace_npz"]),
                usd_out,
                fps=args.fps,
                ball_free=ball_free,
                small_walk=small_walk,
                approach_jump=approach_jump,
                normal_hit=normal_hit,
            )
            print(f"[ISAAC_GUI] Prepared {usd_out} ({built_scenes[pname]['frames']} frames @ {args.fps} fps)", flush=True)

        import carb
        import omni.timeline
        import omni.usd
        from omni.kit.viewport.utility import capture_viewport_to_buffer, get_active_viewport
        from PIL import Image
        from pxr import Gf, Sdf, UsdGeom

        settings = carb.settings.get_settings()
        settings.set("/app/viewport/grid/enabled", False)
        settings.set("/persistent/app/viewport/grid/visible", False)

        fonts = (_load_font(23), _load_font(21), _load_font(17))

        capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        capsule_pointer.restype = ctypes.c_void_p
        capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]

        captured_img = {"img": None}

        def on_buffer(buffer, buffer_size, width, height, byte_format):
            try:
                raw = memoryview(buffer).tobytes()
            except TypeError:
                raw = ctypes.string_at(capsule_pointer(buffer, None), buffer_size)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
            img_rgb = Image.fromarray(arr[:, :, :3].copy())
            if img_rgb.size != (args.width, args.height):
                img_rgb = img_rgb.resize((args.width, args.height), Image.Resampling.LANCZOS)
            captured_img["img"] = img_rgb

        def capture_frame(viewport, timeout_s: float = 180.0) -> Image.Image:
            captured_img["img"] = None
            cap = capture_viewport_to_buffer(viewport, on_buffer)
            task = asyncio.ensure_future(cap.wait_for_result())
            deadline = time.monotonic() + timeout_s
            while not task.done() or captured_img["img"] is None:
                app.update()
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Isaac Sim RTX viewport capture timed out after {timeout_s:.0f}s "
                        f"(task_done={task.done()}, img_ready={captured_img['img'] is not None})"
                    )
            task.result()
            return captured_img["img"]

        def open_encoder(video_path: Path):
            log_path = video_path.with_suffix(".ffmpeg.log")
            log_handle = log_path.open("w")
            proc = subprocess.Popen(
                [
                    args.ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{args.width}x{args.height}",
                    "-framerate",
                    str(args.fps),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-threads",
                    "4",
                    str(video_path),
                ],
                stdin=subprocess.PIPE,
                stdout=log_handle,
                stderr=log_handle,
            )
            return proc, log_handle, log_path

        def render_segment(
            stage,
            viewport,
            timeline,
            trace_data: dict[str, Any],
            trace_meta: dict[str, Any],
            sample_indices: list[int],
            *,
            frame_schedule: list[int],
            camera_path: str,
            follow_robot: bool,
            camera_tag: str,
            encoder_stdin,
            save_keyframes_prefix: str | None = None,
        ) -> int:
            viewport.camera_path = Sdf.Path(camera_path)
            cam_xform = UsdGeom.Xformable(stage.GetPrimAtPath(camera_path))
            cam_op = cam_xform.GetOrderedXformOps()[0]
            for _ in range(10):
                app.update()

            from sim2real_test.domain_gap import classify_episode_phases

            times_s = trace_data["times_s"]
            root_pos = trace_data["root_pos_w"]
            racket_spd = trace_data["racket_speed_mps"] if "racket_speed_mps" in trace_data else np.zeros(len(times_s), dtype=np.float32)
            racket_z = trace_data["racket_z_m"] if "racket_z_m" in trace_data else root_pos[:, 2]
            foot_contact = trace_data["foot_contact"]
            tilt_deg = trace_data["tilt_deg"]
            joint_torque = trace_data["joint_torque"] if "joint_torque" in trace_data else None
            max_leg_tau_arr = trace_data["max_leg_tau_nm"] if "max_leg_tau_nm" in trace_data else None
            max_arm_tau_arr = trace_data["max_arm_tau_nm"] if "max_arm_tau_nm" in trace_data else None
            root_yaw_arr = trace_data["root_yaw_deg"] if "root_yaw_deg" in trace_data else np.zeros(len(times_s), dtype=np.float32)
            root_speed_arr = trace_data["root_speed_mps"] if "root_speed_mps" in trace_data else np.zeros(len(times_s), dtype=np.float32)
            rec_gate = trace_data["recovery_gate"] if "recovery_gate" in trace_data else np.ones(len(times_s), dtype=np.bool_)
            if "phase_labels_zh" in trace_data and "phase_labels_en" in trace_data:
                labels_zh = [str(x) for x in trace_data["phase_labels_zh"].tolist()]
                labels_en = [str(x) for x in trace_data["phase_labels_en"].tolist()]
            elif "phase_zh" in trace_data and "phase_en" in trace_data:
                labels_zh = [str(x) for x in trace_data["phase_zh"].tolist()]
                labels_en = [str(x) for x in trace_data["phase_en"].tolist()]
            else:
                phase_recalc = classify_episode_phases(
                    times_s,
                    root_pos[:, 2],
                    foot_contact.sum(axis=-1),
                    racket_spd,
                    trace_data["had_contact"],
                    rec_gate,
                    trace_data["body_ground_seen"],
                )
                labels_zh = phase_recalc["frame_labels_zh"]
                labels_en = phase_recalc["frame_labels_en"]

            summ = trace_meta["summary"]
            if normal_hit:
                zero_fall = bool(summ.get("zero_fall", False))
                hw_clean = bool(summ.get("hardware_envelope_clean", True))
                bms_ok = bool(summ.get("bms_69soc_safe", True))
                tot_s = int(summ.get("total_shots", 0))
                leg_s = int(summ.get("legal_return_count", 0))
                if zero_fall and hw_clean and bms_ok and (tot_s == 0 or leg_s == tot_s):
                    badge_text = "LEGAL HIT PASS" if tot_s > 0 else "STANDBY PASS"
                    badge_color = (26, 148, 78)
                elif zero_fall and hw_clean:
                    badge_text = f"SAFE {leg_s}/{tot_s} LEG"
                    badge_color = (26, 120, 185)
                else:
                    badge_text = "STRESS TEST"
                    badge_color = (186, 110, 22)
            elif small_walk:
                zero_fall = bool(summ.get("zero_fall", False))
                no_body = bool(summ.get("no_body_contact", False))
                hw_clean = bool(summ.get("hw_clean", True))
                in_box = bool(summ.get("in_safety_box", True))
                if zero_fall and no_body and hw_clean and in_box:
                    badge_text = "ZERO-FALL PASS"
                    badge_color = (26, 148, 78)
                elif zero_fall:
                    badge_text = "WALK OK"
                    badge_color = (26, 120, 185)
                else:
                    badge_text = "STRESS TEST"
                    badge_color = (186, 110, 22)
            elif ball_free:
                zero_fall = bool(summ.get("zero_fall", False))
                no_body = bool(summ.get("no_body_contact", False))
                hw_clean = bool(summ.get("hardware_envelope_clean", True))
                if zero_fall and no_body and hw_clean:
                    badge_text = "ZERO-FALL PASS"
                    badge_color = (26, 148, 78)
                elif zero_fall:
                    badge_text = "UPRIGHT OK"
                    badge_color = (26, 120, 185)
                else:
                    badge_text = "STRESS TEST"
                    badge_color = (186, 110, 22)
            else:
                badge_ok = bool(summ["complete5"])
                badge_text = "COMPLETE5 PASS" if badge_ok else ("RECOVERY OK" if summ["relaxed_recovery"] else "STRESS TEST")
                badge_color = (26, 148, 78) if badge_ok else ((26, 120, 185) if summ["relaxed_recovery"] else (186, 110, 22))
            preset_name = manifest["preset"]["name"]

            def _finite_pos(val: Any, fallback: float) -> float:
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    return fallback
                return fval if (math.isfinite(fval) and fval > 0.0) else fallback

            # Identify key moments for PNG snapshot verification
            key_targets: dict[str, int] = {}
            if save_keyframes_prefix:
                n_sched = len(frame_schedule)
                if normal_hit:
                    ht_list = summ.get("hit_times_s") or []
                    dur_total = float(times_s[-1])
                    t_h0 = float(ht_list[0]) if len(ht_list) > 0 else 2.0
                    t_h_last = float(ht_list[-1]) if len(ht_list) > 1 else min(dur_total - 0.5, t_h0 + 0.55)
                    kf_specs = (
                        ("01_ready_stance", 0.50),
                        ("02_approach_prep", max(0.80, t_h0 - 0.45)),
                        ("03_strike_impact", t_h0),
                        ("04_post_return", min(dur_total - 0.35, t_h_last + 0.35)),
                        ("05_recovery", max(0.0, dur_total - 0.15)),
                    )
                elif approach_jump:
                    t_j0 = _finite_pos(summ.get("t_jump_start_s"), 4.60)
                    apex_idx = int(np.argmax(root_pos[:, 2]))
                    t_apex = float(times_s[apex_idx])
                    kf_specs = (
                        ("01_walk_approach", max(1.50, 0.55 * t_j0)),
                        ("02_plant_ready", max(1.80, t_j0 - 0.15)),
                        ("03_airborne_smash", t_apex),
                        ("04_landing_catch", min(float(times_s[-1]) - 0.30, t_apex + 0.42)),
                        ("05_calm_recovery", float(times_s[-1]) - 0.20),
                    )
                elif small_walk:
                    dur_total = float(times_s[-1])
                    if dur_total > 8.5:
                        kf_specs = (
                            ("01_stand_ready", 0.55),
                            ("02_forward_walk", 2.00),
                            ("03_strafe_left", 4.30),
                            ("04_arc_yaw_align", 6.60),
                            ("05_calm_halt", min(dur_total - 0.15, 9.75)),
                        )
                    else:
                        kf_specs = (
                            ("01_stand_ready", 0.55),
                            ("02_walk_start", 1.75),
                            ("03_mid_approach", 2.85),
                            ("04_decel_stop", 4.20),
                            ("05_calm_halt", min(dur_total - 0.15, 6.10)),
                        )
                elif ball_free:
                    takeoff_t = _finite_pos(summ.get("takeoff_time_s"), 1.24)
                    hit_t = _finite_pos(summ.get("contact_time_s"), 1.38)
                    land_t = _finite_pos(summ.get("landing_time_s"), 1.50)
                    kf_specs = (
                        ("01_ready", 0.55),
                        ("02_jump_takeoff", takeoff_t + 0.04),
                        ("03_airborne_smash", hit_t),
                        ("04_landing_absorb", land_t + 0.12),
                        ("05_stable_recovery", min(float(times_s[-1]) - 0.30, 3.85)),
                    )
                else:
                    takeoff_t = _finite_pos(summ.get("takeoff_time_s"), 2.55)
                    hit_t = _finite_pos(summ.get("contact_time_s"), 2.70)
                    land_t = _finite_pos(summ.get("landing_time_s"), 3.02)
                    if takeoff_t > hit_t:
                        takeoff_t = max(2.20, hit_t - 0.14)
                    kf_specs = (
                        ("01_ready", 1.80),
                        ("02_jump_takeoff", takeoff_t + 0.05),
                        ("03_airborne_smash", hit_t),
                        ("04_landing_absorb", land_t + 0.08),
                        ("05_stable_recovery", min(7.4, land_t + 2.5)),
                    )
                for kname, target_t in kf_specs:
                    best_k = min(range(n_sched), key=lambda k: abs(float(times_s[sample_indices[frame_schedule[k]]]) - target_t))
                    key_targets[kname] = best_k

            written = 0
            last_f_idx = None
            last_img_bytes = None
            last_img_obj = None
            for out_idx, f_idx in enumerate(frame_schedule):
                src_idx = sample_indices[f_idx]
                if f_idx == last_f_idx and last_img_bytes is not None:
                    encoder_stdin.write(last_img_bytes)
                    written += 1
                    continue

                timeline.set_current_time(float(f_idx) / float(args.fps))

                if follow_robot:
                    rp = root_pos[src_idx]
                    if normal_hit:
                        eye = Gf.Vec3d(float(rp[0]) - 0.45, float(rp[1]) - 3.15, 1.35)
                        target = Gf.Vec3d(float(rp[0]) + 0.25, float(rp[1]), 0.94)
                    elif approach_jump:
                        eye = Gf.Vec3d(float(rp[0]) - 1.15, float(rp[1]) - 3.45, max(1.26, float(rp[2]) + 0.68))
                        target = Gf.Vec3d(float(rp[0]) + 0.12, float(rp[1]), max(0.88, float(rp[2]) + 0.44))
                    elif small_walk:
                        eye = Gf.Vec3d(float(rp[0]) - 1.10, float(rp[1]) - 2.65, 1.18)
                        target = Gf.Vec3d(float(rp[0]) + 0.10, float(rp[1]), 0.70)
                    elif ball_free:
                        if float(summ.get("racket_peak_z_m", 0.0)) > 1.55:
                            eye = Gf.Vec3d(float(rp[0]) + 0.15, float(rp[1]) - 4.10, max(1.22, float(rp[2]) + 0.65))
                            target = Gf.Vec3d(float(rp[0]) + 0.12, float(rp[1]), max(0.92, float(rp[2]) + 0.45))
                        else:
                            eye = Gf.Vec3d(float(rp[0]) + 0.15, float(rp[1]) - 3.65, max(1.12, float(rp[2]) + 0.65))
                            target = Gf.Vec3d(float(rp[0]) + 0.12, float(rp[1]), max(0.82, float(rp[2]) + 0.50))
                    else:
                        eye = Gf.Vec3d(float(rp[0]) - 0.15, float(rp[1]) - 3.45, max(1.22, float(rp[2]) + 0.72))
                        target = Gf.Vec3d(float(rp[0]) + 0.25, float(rp[1]), max(0.88, float(rp[2]) + 0.52))
                    cam_op.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse())

                # Settle RTX viewport at exact USD pose
                for _ in range(2):
                    app.update()

                img = capture_frame(viewport)
                if max_leg_tau_arr is not None and max_arm_tau_arr is not None:
                    leg_tau = float(max_leg_tau_arr[src_idx])
                    arm_tau = float(max_arm_tau_arr[src_idx])
                else:
                    leg_tau = float(np.abs(joint_torque[src_idx, :12]).max())
                    arm_tau = float(np.abs(joint_torque[src_idx, 12:]).max())
                feet_n = int(foot_contact[src_idx].sum())
                gate_str = "ON" if bool(rec_gate[src_idx]) else "OFF"
                if normal_hit:
                    metrics_line = (
                        f"t={times_s[src_idx]:4.2f}s | XY=({root_pos[src_idx, 0]:+.2f},{root_pos[src_idx, 1]:+.2f})m | "
                        f"拍Z={racket_z[src_idx]:.2f}m | 拍速={racket_spd[src_idx]:3.1f}m/s | "
                        f"倾角={tilt_deg[src_idx]:4.1f}° | 足={feet_n}/4 | 腿/臂={leg_tau:4.1f}/{arm_tau:4.1f}Nm"
                    )
                    lbl_short = str(trace_meta["label_zh"]).split("(")[0].strip()
                    title_top = f"测试工程7 普通击球 — {lbl_short}"
                    tot_s = int(summ.get("total_shots", 0))
                    if tot_s > 0:
                        shot_str = (
                            f"击中 {summ['hit_12cm_count']}/{tot_s} · 合法过网 {summ['legal_return_count']}/{tot_s} · "
                            f"落区 {summ['zone_hit_count']}/{tot_s} · 误差 {summ['mean_hit_err_cm']:.1f}cm"
                        )
                    else:
                        shot_str = "零漂移静站待机 + 腕部 0xAD 体检"
                    subtitle = (
                        f"21.485 kg 标定 · 零训练 | {shot_str} | "
                        f"PiPER {summ['piper_ratio_max']:.2f}x · BMS峰 {summ['peak_sum12_tau_nm']:.0f}Nm"
                    )
                    footer_line = str(
                        manifest.get(
                            "hud_footer",
                            "Isaac Sim 6.0.1 Headed RTX | 21.485kg Calibrated Go2+PiPER | champion_physx_v2 (Zero Training)",
                        )
                    )
                elif approach_jump:
                    metrics_line = (
                        f"t={times_s[src_idx]:4.2f}s | XY=({root_pos[src_idx, 0]:+.2f},{root_pos[src_idx, 1]:+.2f})m | "
                        f"Z={root_pos[src_idx, 2]:.2f}m | 拍Z={racket_z[src_idx]:.2f}m | "
                        f"倾角={tilt_deg[src_idx]:4.1f}° | 足={feet_n}/4 | 腿/臂={leg_tau:4.1f}/{arm_tau:4.1f}Nm"
                    )
                    title_top = f"QuadSmash 测试工程4 移动+高跳扣杀 — {trace_meta['label_zh']}"
                    subtitle = (
                        f"20.71 kg 满载 · 纯机载传感(零动捕) | "
                        f"落脚 ({summ['launch_x_m']:+.2f},{summ['launch_y_m']:+.2f})m · "
                        f"离地 {summ['min_foot_peak_z_m']*100:.1f}cm · 滞空 {summ['airtime_s']:.2f}s · "
                        f"拍心 {summ['racket_peak_z_m']:.2f}m · 终倾 {summ['end_tilt_deg']:.1f}°"
                    )
                    footer_line = (
                        "Isaac Sim 6.0.1 Headed RTX | Real-Calibrated CPG+IK Walk + BMS-Safe V33d RL Jump"
                    )
                elif small_walk:
                    metrics_line = (
                        f"t={times_s[src_idx]:4.2f}s | XY=({root_pos[src_idx, 0]:+.2f},{root_pos[src_idx, 1]:+.2f})m | "
                        f"偏航={root_yaw_arr[src_idx]:+5.1f}° | 速={root_speed_arr[src_idx]:.2f}m/s | "
                        f"倾角={tilt_deg[src_idx]:4.1f}° | 足={feet_n}/4 | 腿/臂={leg_tau:4.1f}/{arm_tau:4.1f}Nm"
                    )
                    title_top = f"QuadSmash 测试工程3 小范围移动 — {trace_meta['label_zh']}"
                    subtitle = (
                        f"20.71 kg 满载 · 零训练 · 纯机载传感(零动捕) | "
                        f"终点 ({summ['end_x_m']:+.2f},{summ['end_y_m']:+.2f})m · "
                        f"最大倾角 {summ['max_tilt_deg']:.1f}° · PiPER {summ['max_piper_torque_ratio']:.2f}x"
                    )
                    footer_line = (
                        "Isaac Sim 6.0.1 Headed RTX | Frozen Go2 Walk MLP + Onboard Leg Odometry (Zero Mocap)"
                    )
                elif ball_free:
                    metrics_line = (
                        f"t={times_s[src_idx]:4.2f}s | Z={root_pos[src_idx, 2]:.2f}m | 拍Z={racket_z[src_idx]:.2f}m | "
                        f"拍速={racket_spd[src_idx]:3.1f}m/s | 倾角={tilt_deg[src_idx]:4.1f}° | "
                        f"足={feet_n}/4 | 腿/臂={leg_tau:4.1f}/{arm_tau:4.1f}Nm"
                    )
                    title_prefix = str(manifest.get("hud_title_prefix", "QuadSmash Go2+PiPER 真机无球安全动作流"))
                    title_top = f"{title_prefix} — {trace_meta['label_zh']}"
                    foot_cl_str = (
                        f" · 离地 {float(summ['foot_clear_max_cm']):.1f}cm"
                        if "foot_clear_max_cm" in summ
                        else ""
                    )
                    subtitle = (
                        f"零训练 | {trace_meta['case_id']} | "
                        f"峰高 {summ['peak_z_m']:.2f}m{foot_cl_str} · 滞空 {summ['airborne_s']:.2f}s | "
                        f"拍心 {summ['racket_peak_z_m']:.2f}m | 终倾 {summ['end_tilt_deg']:.1f}°"
                    )
                    footer_line = str(
                        manifest.get(
                            "hud_footer",
                            "Isaac Sim 6.0.1 Headed RTX | Ball-Free Safe Motion Flow (Zero Training, Real Onboard Sensors Only)",
                        )
                    )
                else:
                    metrics_line = (
                        f"t={times_s[src_idx]:4.2f}s | Z={root_pos[src_idx, 2]:.2f}m | "
                        f"拍速={racket_spd[src_idx]:4.1f}m/s | 倾角={tilt_deg[src_idx]:4.1f}° | "
                        f"着地足={feet_n}/4 | 腿/臂力矩={leg_tau:4.1f}/{arm_tau:4.1f}Nm | Gate={gate_str}"
                    )
                    title_top = f"QuadSmash Go2+PiPER 真机 Sim-to-Real 测试 — {trace_meta['label_zh']}"
                    out_spd_val = summ.get("outgoing_speed_mps")
                    out_spd_str = (
                        f"{float(out_spd_val):.2f}m/s"
                        if isinstance(out_spd_val, (int, float)) and math.isfinite(float(out_spd_val)) and float(out_spd_val) > 0
                        else "未击中"
                    )
                    subtitle = (
                        f"预训练策略: {preset_name} | 案例: {trace_meta['case_id']} | "
                        f"起跳升高 {summ['total_com_rise_m']:.2f}m | 出球 {out_spd_str} | "
                        f"严格恢复 {summ['strict_recovery_s']:.2f}s"
                    )
                    footer_line = "Isaac Sim 6.0.1 Headed RTX | Measured PhysX Rollout (No Training / Pretrained Weights)"
                phase_zh_disp = labels_zh[src_idx].split("(")[0].strip() if normal_hit else labels_zh[src_idx]
                img = _draw_hud(
                    img,
                    title_top=title_top,
                    subtitle=subtitle,
                    phase_zh=phase_zh_disp,
                    phase_en=labels_en[src_idx],
                    metrics_line=metrics_line,
                    badge_text=badge_text,
                    badge_color=badge_color,
                    camera_tag=camera_tag,
                    fonts=fonts,
                    footer_line=footer_line,
                )
                raw_bytes = img.tobytes()
                encoder_stdin.write(raw_bytes)
                last_f_idx = f_idx
                last_img_bytes = raw_bytes
                last_img_obj = img
                written += 1

                if save_keyframes_prefix:
                    for kname, target_idx in key_targets.items():
                        if out_idx == target_idx:
                            kf_path = keyframes_dir / f"{save_keyframes_prefix}_{kname}.png"
                            last_img_obj.save(kf_path)
                            print(f"[ISAAC_GUI] Saved keyframe: {kf_path.name}", flush=True)

                if out_idx % 60 == 0:
                    print(f"[ISAAC_GUI] {trace_meta['profile_name']} [{camera_tag}] frame {out_idx}/{len(frame_schedule)}", flush=True)

            return written

        video_manifest: dict[str, Any] = {
            "schema": "quadsmash-isaac-sim6-headed-video-v1",
            "isaac_sim_mode": "headless" if args.headless else "headed_gui_rtx",
            "ball_free": ball_free,
            "display": os.environ.get("DISPLAY"),
            "resolution": [args.width, args.height],
            "fps": args.fps,
            "videos": [],
            "keyframes_dir": str(keyframes_dir),
        }

        showcase_path = out_dir / "quadsmash_sim2real_showcase.mp4"
        showcase_proc, showcase_log, showcase_log_path = open_encoder(showcase_path)
        showcase_frames_total = 0

        try:
            for p_idx, pname in enumerate(selected_profiles):
                scene_info = built_scenes[pname]
                trace_meta = manifest["traces"][pname]
                trace_data = dict(np.load(trace_meta["trace_npz"], allow_pickle=True))
                sample_indices = scene_info["sample_indices"]
                n_frames = scene_info["frames"]

                assert omni.usd.get_context().open_stage(scene_info["usd_path"])
                stage = omni.usd.get_context().get_stage()
                for _ in range(45):
                    app.update()

                viewport = get_active_viewport()
                assert viewport is not None
                viewport.resolution = (args.width, args.height)
                timeline = omni.timeline.get_timeline_interface()
                timeline.pause()

                times_s = trace_data["times_s"]
                if ball_free or normal_hit:
                    start_f = 0
                else:
                    # Trim inactive early standing (show t=1.2s..8.0s so jump->swing->recover is brisk and gripping!)
                    start_f = next((i for i, si in enumerate(sample_indices) if times_s[si] >= 1.2), 0)
                full_sched = list(range(start_f, n_frames))

                # 1. Individual full-cycle Broadcast clip (1x real time)
                indiv_path = out_dir / f"sim2real_{pname}_30fps.mp4"
                indiv_proc, indiv_log, indiv_log_path = open_encoder(indiv_path)
                try:
                    # Also mirror into showcase video!
                    class TeeStdin:
                        def __init__(self, *streams):
                            self.streams = streams

                        def write(self, data_bytes):
                            for st in self.streams:
                                st.write(data_bytes)

                    tee = TeeStdin(indiv_proc.stdin, showcase_proc.stdin)
                    written = render_segment(
                        stage,
                        viewport,
                        timeline,
                        trace_data,
                        trace_meta,
                        sample_indices,
                        frame_schedule=full_sched,
                        camera_path="/World/BroadcastCamera",
                        follow_robot=False,
                        camera_tag="1.0x 实验室全景视角" if ball_free else "1.0x 球场全景视角",
                        encoder_stdin=tee,
                        save_keyframes_prefix=pname,
                    )
                    showcase_frames_total += written
                finally:
                    indiv_proc.stdin.close()
                    code = indiv_proc.wait()
                    indiv_log.close()
                    if code != 0:
                        raise RuntimeError(f"ffmpeg failed for {indiv_path}: {indiv_log_path}")

                video_manifest["videos"].append(
                    {
                        "profile": pname,
                        "path": str(indiv_path),
                        "frames": written,
                        "duration_s": round(written / args.fps, 2),
                        "bytes": indiv_path.stat().st_size,
                        "camera": "BroadcastCamera",
                    }
                )

                # 2. For the primary (first) profile, add a Close-Up Follow-Cam highlight!
                if p_idx == 0:
                    if normal_hit:
                        ht_list = trace_meta["summary"].get("hit_times_s") or []
                        t_h0 = float(ht_list[0]) if len(ht_list) > 0 else 2.0
                        slo_t0 = max(0.0, t_h0 - 0.70)
                        slo_t1 = min(float(times_s[-1]), t_h0 + 0.60)
                        slo_start_f = next((i for i, si in enumerate(sample_indices) if times_s[si] >= slo_t0), start_f)
                        slo_end_f = next((i for i, si in enumerate(sample_indices) if times_s[si] >= slo_t1), n_frames - 1)
                        slo_sched = [f for f in range(slo_start_f, slo_end_f + 1) for _ in range(3)]
                        closeup_tag = "0.33x 挥拍击球近景特写"
                    elif approach_jump:
                        # 0.33x slow-motion close-up follow-cam highlighting Plant -> Jump -> Overhead Smash -> Landing!
                        t_j0 = float(trace_meta["summary"].get("t_jump_start_s") or 4.50)
                        slo_t0 = max(0.0, t_j0 - 0.40)
                        slo_t1 = min(float(times_s[-1]), t_j0 + 2.15)
                        slo_start_f = next((i for i, si in enumerate(sample_indices) if times_s[si] >= slo_t0), start_f)
                        slo_end_f = next((i for i, si in enumerate(sample_indices) if times_s[si] >= slo_t1), n_frames - 1)
                        slo_sched = [f for f in range(slo_start_f, slo_end_f + 1) for _ in range(3)]
                        closeup_tag = "0.33x 起跳扣杀近景特写"
                    elif small_walk:
                        # Crisp 1.0x Close-Up Follow-Cam of the full small-area locomotion maneuver
                        slo_sched = list(range(start_f, n_frames))
                        closeup_tag = "1.0x 近景跟拍视角"
                    else:
                        land_t_est = float(trace_meta["summary"].get("landing_time_s") or 1.65)
                        slo_t0, slo_t1 = (0.80, max(2.30, land_t_est + 0.65)) if ball_free else (2.25, 3.85)
                        slo_start_f = next((i for i, si in enumerate(sample_indices) if times_s[si] >= slo_t0), start_f)
                        slo_end_f = next((i for i, si in enumerate(sample_indices) if times_s[si] >= slo_t1), n_frames - 1)
                        # Repeat each measured 30fps frame 3x -> 0.33x slow motion highlighting jump/swing/landing
                        slo_sched = [f for f in range(slo_start_f, slo_end_f + 1) for _ in range(3)]
                        closeup_tag = "0.33x 慢动作近景特写"
                    slo_written = render_segment(
                        stage,
                        viewport,
                        timeline,
                        trace_data,
                        trace_meta,
                        sample_indices,
                        frame_schedule=slo_sched,
                        camera_path="/World/CloseProfileCamera",
                        follow_robot=True,
                        camera_tag=closeup_tag,
                        encoder_stdin=showcase_proc.stdin,
                        save_keyframes_prefix=f"{pname}_closeup",
                    )
                    showcase_frames_total += slo_written

            if args.keep_open_s > 0 and not args.headless:
                print(f"[ISAAC_GUI] Keeping headed Isaac Sim GUI live for {args.keep_open_s:.1f}s...", flush=True)
                t_end = time.monotonic() + args.keep_open_s
                while time.monotonic() < t_end and app.is_running():
                    app.update()
        finally:
            showcase_proc.stdin.close()
            code = showcase_proc.wait()
            showcase_log.close()
            if code != 0:
                raise RuntimeError(f"ffmpeg failed for {showcase_path}: {showcase_log_path}")

        video_manifest["showcase_video"] = {
            "path": str(showcase_path),
            "frames": showcase_frames_total,
            "duration_s": round(showcase_frames_total / args.fps, 2),
            "bytes": showcase_path.stat().st_size,
        }
        (out_dir / "video_manifest.json").write_text(json.dumps(video_manifest, indent=2, ensure_ascii=False) + "\n")
        print(f"[ISAAC_GUI] SUCCESS! Showcase video: {showcase_path} ({showcase_frames_total} frames, {showcase_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
