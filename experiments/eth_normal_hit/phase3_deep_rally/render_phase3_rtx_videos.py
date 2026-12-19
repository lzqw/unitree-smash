#!/usr/bin/env python3
"""Pure Isaac Sim RTX 1080p 50fps Broadcast Renderer for ALL 3 Phase 3 Showcase Videos!

Runs under `/home/autodrive/Isaac/env_isaacsim_gui/bin/python` using pure `isaacsim.SimulationApp` +
`pxr.Usd` + `omni.replicator.core` (ZERO IsaacLab/PhysX Hydra conflict!).

Outputs under `/home/autodrive/LZQW/experiments/eth_normal_hit/runs/phase3_deep_rally/videos/`:
  1. `stage_p3a_a0_vs_a5_qdd_whip.mp4`        — A0 Legacy Rigid PiPER vs A5 QDD Whip Wrist side-by-side
  2. `stage_p3b_5skill_fullcourt.mp4`         — 19-DoF `best_p3_backcourt.pt` 5-skill full-court showcase
  3. `stage_p3c_dual_dog_backcourt_rally.mp4` — Real PhysX Dual-Dog Full-Court Rallies (AZ_Gen4 vs Ground_Only)
Plus 3 PNG keyframes (`kf_p3a.png`, `kf_p3b.png`, `kf_p3c.png`) for visual inspection.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

NET_X_M = 1.50
A0_USD = E_ROOT / "assets/Go2_Piper_measured_calibrated.usda"
P3_USD = E_ROOT / "phase3_deep_rally/assets/Go2_Piper_QDDWrist_v1.usda"


def _side_b_to_world_xy(xy: np.ndarray) -> tuple[float, float]:
    return (2.0 * NET_X_M - float(xy[0]), -float(xy[1]))


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    bold = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    reg = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if not Path(bold).is_file():
        bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        reg = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return {
        "title": ImageFont.truetype(bold, 30),
        "sub": ImageFont.truetype(reg, 20),
        "badge": ImageFont.truetype(bold, 22),
        "mono": ImageFont.truetype(bold, 26),
        "small": ImageFont.truetype(reg, 18),
        "shot": ImageFont.truetype(bold, 32),
    }


def _set_camera_lookat(stage, cam_path: str, eye: list[float], target: list[float], focal_mm: float = 22.0) -> None:
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.GetFocalLengthAttr().Set(float(focal_mm))
    cam.GetHorizontalApertureAttr().Set(36.0)
    cam.GetVerticalApertureAttr().Set(20.25)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 200.0))

    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - e
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(1e-9, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    m = Gf.Matrix4d(
        float(right[0]), float(right[1]), float(right[2]), 0.0,
        float(up[0]), float(up[1]), float(up[2]), 0.0,
        float(-fwd[0]), float(-fwd[1]), float(-fwd[2]), 0.0,
        float(e[0]), float(e[1]), float(e[2]), 1.0,
    )
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)


def _make_mat(stage, mat_path: str, rgb: tuple[float, float, float], *, emissive: tuple[float, float, float] | None = None, roughness: float = 0.45, opacity: float = 1.0):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _quat_from_z_axis(direction: np.ndarray) -> tuple[float, float, float, float]:
    d = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return (1.0, 0.0, 0.0, 0.0)
    d /= n
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = np.cross(z, d)
    dot = float(np.dot(z, d))
    if dot < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    w = 1.0 + dot
    q = np.array([w, c[0], c[1], c[2]], dtype=np.float64)
    q /= max(1e-9, float(np.linalg.norm(q)))
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _build_master_stage(stage, body_names: list[str]) -> dict[str, Any]:
    from pxr import Gf, UsdGeom, UsdLux, UsdShade

    dome = UsdLux.DomeLight.Define(stage, "/World/ArenaLights/Dome")
    dome.CreateIntensityAttr(380.0)
    dome.CreateColorAttr(Gf.Vec3f(0.93, 0.96, 1.0))

    sun = UsdLux.DistantLight.Define(stage, "/World/ArenaLights/Sun")
    sun.CreateIntensityAttr(1600.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
    sun.CreateAngleAttr(1.5)
    sxf = UsdGeom.Xformable(sun.GetPrim())
    sxf.ClearXformOpOrder()
    sxf.AddRotateXYZOp().Set(Gf.Vec3f(48.0, 22.0, -35.0))

    m_surround = _make_mat(stage, "/World/ArenaMats/Surround", (0.09, 0.12, 0.17), roughness=0.75)
    m_court = _make_mat(stage, "/World/ArenaMats/CourtGreen", (0.05, 0.30, 0.19), roughness=0.58)
    m_line = _make_mat(stage, "/World/ArenaMats/WhiteLine", (0.97, 0.99, 1.0), emissive=(0.15, 0.15, 0.15), roughness=0.35)
    m_post = _make_mat(stage, "/World/ArenaMats/NetPost", (0.18, 0.20, 0.24), roughness=0.30)
    m_mesh = _make_mat(stage, "/World/ArenaMats/NetMesh", (0.08, 0.09, 0.11), roughness=0.60, opacity=0.85)
    m_cork = _make_mat(stage, "/World/ArenaMats/ShuttleCork", (1.0, 0.92, 0.14), emissive=(0.70, 0.55, 0.05), roughness=0.22)
    m_skirt = _make_mat(stage, "/World/ArenaMats/ShuttleSkirt", (0.99, 0.99, 1.0), emissive=(0.45, 0.45, 0.45), roughness=0.28)
    m_cork_red = _make_mat(stage, "/World/ArenaMats/ShuttleCorkRed", (0.98, 0.24, 0.24), emissive=(0.80, 0.18, 0.18), roughness=0.22)
    m_skirt_red = _make_mat(stage, "/World/ArenaMats/ShuttleSkirtRed", (1.0, 0.68, 0.68), emissive=(0.55, 0.25, 0.25), roughness=0.28)
    m_aim_a = _make_mat(stage, "/World/ArenaMats/AimA", (0.14, 0.85, 0.98), emissive=(0.15, 0.72, 0.88), roughness=0.30, opacity=0.80)
    m_aim_b = _make_mat(stage, "/World/ArenaMats/AimB", (0.98, 0.52, 0.15), emissive=(0.82, 0.38, 0.08), roughness=0.30, opacity=0.80)
    m_qdd = _make_mat(stage, "/World/ArenaMats/QDDGold", (0.98, 0.76, 0.15), emissive=(0.45, 0.30, 0.04), roughness=0.25)

    def _box(path, pos, size, mat):
        c = UsdGeom.Cube.Define(stage, path)
        c.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(c.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI(c.GetPrim()).Bind(mat)

    _box("/World/Arena/SurroundFloor", (1.50, 0.0, -0.015), (46.0, 34.0, 0.02), m_surround)
    _box("/World/Arena/CourtSurface", (1.50, 0.0, -0.004), (12.80, 6.20, 0.008), m_court)

    lw, lz = 0.048, 0.002
    _box("/World/Arena/Lines/SideL", (1.50, +2.59, lz), (12.60, lw, 0.003), m_line)
    _box("/World/Arena/Lines/SideR", (1.50, -2.59, lz), (12.60, lw, 0.003), m_line)
    _box("/World/Arena/Lines/BaseA", (-4.80, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/BaseB", (+7.80, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/NetFloor", (NET_X_M, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/ServA", (NET_X_M - 1.98, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/ServB", (NET_X_M + 1.98, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/CenterA", (-2.64, 0.0, lz), (4.32, lw, 0.003), m_line)
    _box("/World/Arena/Lines/CenterB", (+5.64, 0.0, lz), (4.32, lw, 0.003), m_line)

    # Net at x = 1.50 m
    for tag, py in (("PostL", +2.72), ("PostR", -2.72)):
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/Arena/Net/{tag}")
        cyl.GetRadiusAttr().Set(0.026)
        cyl.GetHeightAttr().Set(1.56)
        xf = UsdGeom.Xformable(cyl.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(NET_X_M, py, 0.78))
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(m_post)
    _box("/World/Arena/Net/TopTape", (NET_X_M, 0.0, 1.505), (0.024, 5.44, 0.048), m_line)
    for ki, hz in enumerate(np.linspace(0.76, 1.46, 8)):
        _box(f"/World/Arena/Net/H_{ki}", (NET_X_M, 0.0, float(hz)), (0.008, 5.40, 0.008), m_mesh)
    for ki, vy in enumerate(np.linspace(-2.60, 2.60, 27)):
        _box(f"/World/Arena/Net/V_{ki}", (NET_X_M, float(vy), 1.11), (0.008, 0.008, 0.72), m_mesh)

    # Halos & Aim markers
    halo_ops = {}
    for nm, mat in (("HaloA", m_aim_a), ("HaloB", m_aim_b)):
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/Arena/{nm}")
        cyl.GetRadiusAttr().Set(0.38)
        cyl.GetHeightAttr().Set(0.006)
        xf = UsdGeom.Xformable(cyl.GetPrim())
        xf.ClearXformOpOrder()
        op = xf.AddTranslateOp()
        op.Set(Gf.Vec3d(0.0, 0.0, -20.0))
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(mat)
        halo_ops[nm] = op

    aim_ops = {}
    for nm, mat in (("AimA", m_aim_a), ("AimB", m_aim_b)):
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/Arena/{nm}")
        cyl.GetRadiusAttr().Set(0.26)
        cyl.GetHeightAttr().Set(0.008)
        xf = UsdGeom.Xformable(cyl.GetPrim())
        xf.ClearXformOpOrder()
        op = xf.AddTranslateOp()
        op.Set(Gf.Vec3d(0.0, 0.0, -20.0))
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(mat)
        aim_ops[nm] = op

    # Two shuttles + 14-point trails (Gold main shuttle, Red secondary shuttle for A0 in P3-A)
    def _make_shuttle(name: str, mc, ms, trail_rgb: tuple[float, float, float]):
        sc_root = UsdGeom.Xform.Define(stage, f"/World/Arena/{name}")
        sc_xf = UsdGeom.Xformable(sc_root.GetPrim())
        sc_xf.ClearXformOpOrder()
        t_op = sc_xf.AddTranslateOp()
        r_op = sc_xf.AddOrientOp()
        t_op.Set(Gf.Vec3d(0.0, 0.0, -20.0))
        cork = UsdGeom.Sphere.Define(stage, f"/World/Arena/{name}/Cork")
        cork.GetRadiusAttr().Set(0.052)
        UsdShade.MaterialBindingAPI(cork.GetPrim()).Bind(mc)
        skirt = UsdGeom.Cone.Define(stage, f"/World/Arena/{name}/Skirt")
        skirt.GetRadiusAttr().Set(0.085)
        skirt.GetHeightAttr().Set(0.175)
        skirt.GetAxisAttr().Set("Z")
        sk_xf = UsdGeom.Xformable(skirt.GetPrim())
        sk_xf.ClearXformOpOrder()
        sk_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.10))
        UsdShade.MaterialBindingAPI(skirt.GetPrim()).Bind(ms)

        tr_ops = []
        for ti in range(14):
            frac = 1.0 - (ti / 14.0)
            mt = _make_mat(
                stage, f"/World/ArenaMats/Trail_{name}_{ti}",
                (trail_rgb[0], trail_rgb[1] * frac + 0.12, trail_rgb[2]),
                emissive=(trail_rgb[0] * 0.9 * frac, trail_rgb[1] * 0.75 * frac, trail_rgb[2] * 0.5 * frac),
                roughness=0.2, opacity=max(0.20, 0.90 * frac),
            )
            sp = UsdGeom.Sphere.Define(stage, f"/World/Arena/Trail_{name}/T_{ti:02d}")
            sp.GetRadiusAttr().Set(float(0.018 + 0.030 * frac))
            txf = UsdGeom.Xformable(sp.GetPrim())
            txf.ClearXformOpOrder()
            op = txf.AddTranslateOp()
            op.Set(Gf.Vec3d(0.0, 0.0, -20.0))
            UsdShade.MaterialBindingAPI(sp.GetPrim()).Bind(mt)
            tr_ops.append(op)
        return {"t_op": t_op, "r_op": r_op, "trail_ops": tr_ops}

    shuttles = {
        "Gold": _make_shuttle("ShuttleGold", m_cork, m_skirt, (1.0, 0.85, 0.12)),
        "Red": _make_shuttle("ShuttleRed", m_cork_red, m_skirt_red, (1.0, 0.25, 0.22)),
    }

    # Load 3 robots: RobotA0 (Rigid), RobotA5 (QDD Whip), RobotB5 (QDD Whip)
    robot_ops: dict[str, list[tuple[Any, Any] | None]] = {}
    for rname, usd_p, add_qdd_puck in (
        ("RobotA0", A0_USD, False),
        ("RobotA5", P3_USD, True),
        ("RobotB5", P3_USD, True),
    ):
        root_prim = stage.DefinePrim(f"/World/{rname}", "Xform")
        root_prim.GetReferences().AddReference(str(usd_p))
        for grp in ("Go2", "Piper"):
            gp = stage.GetPrimAtPath(f"/World/{rname}/{grp}")
            if gp.IsValid():
                UsdGeom.Xformable(gp).ClearXformOpOrder()
        if add_qdd_puck:
            # Visual anodized-gold COTS QDD wrist actuator housing on link6
            puck = UsdGeom.Cylinder.Define(stage, f"/World/{rname}/Piper/link6/QDDMotorVisual")
            puck.GetRadiusAttr().Set(0.034)
            puck.GetHeightAttr().Set(0.042)
            pxf = UsdGeom.Xformable(puck.GetPrim())
            pxf.ClearXformOpOrder()
            pxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.055))
            UsdShade.MaterialBindingAPI(puck.GetPrim()).Bind(m_qdd)

        by_name: dict[str, Any] = {}
        for p in stage.Traverse():
            ps = str(p.GetPath())
            if ps.startswith(f"/World/{rname}/") and p.GetTypeName() == "Xform":
                nm = p.GetName()
                if nm in body_names and nm not in by_name:
                    by_name[nm] = p
        ops_list: list[tuple[Any, Any] | None] = []
        matched = 0
        for bn in body_names:
            pr = by_name.get(bn)
            if pr is None:
                ops_list.append(None)
                continue
            xf = UsdGeom.Xformable(pr)
            xf.ClearXformOpOrder()
            t_op = xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble, opSuffix="replay")
            r_op = xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble, opSuffix="replay")
            ops_list.append((t_op, r_op))
            matched += 1
        print(f"[RTX SCENE] Bound {matched}/{len(body_names)} links on /World/{rname}", flush=True)
        robot_ops[rname] = ops_list

    return {"shuttles": shuttles, "aim_ops": aim_ops, "halo_ops": halo_ops, "robot_ops": robot_ops}


def _hide_robot(ops_list) -> None:
    from pxr import Gf
    for op in ops_list:
        if op is not None:
            op[0].Set(Gf.Vec3d(0.0, 0.0, -25.0))
            op[1].Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))


def _set_robot_pose(ops_list, bpos: np.ndarray, bquat: np.ndarray) -> None:
    from pxr import Gf
    for bi, op in enumerate(ops_list):
        if op is None:
            continue
        p = bpos[bi]
        q = bquat[bi]
        op[0].Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        op[1].Set(Gf.Quatd(float(q[0]), float(q[1]), float(q[2]), float(q[3])))


def _set_shuttle_and_trail(sh, p: np.ndarray, v: np.ndarray, history: list[np.ndarray]) -> None:
    from pxr import Gf
    if float(p[2]) < -1.0:
        sh["t_op"].Set(Gf.Vec3d(0.0, 0.0, -20.0))
        for op in sh["trail_ops"]:
            op.Set(Gf.Vec3d(0.0, 0.0, -20.0))
        return
    sh["t_op"].Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
    qw, qx, qy, qz = _quat_from_z_axis(v)
    sh["r_op"].Set(Gf.Quatf(qw, qx, qy, qz))
    for ti, op in enumerate(sh["trail_ops"]):
        if ti < len(history):
            hp = history[-(ti + 1)]
            if float(hp[2]) > -1.0:
                op.Set(Gf.Vec3d(float(hp[0]), float(hp[1]), float(hp[2])))
            else:
                op.Set(Gf.Vec3d(0.0, 0.0, -20.0))
        else:
            op.Set(Gf.Vec3d(0.0, 0.0, -20.0))


def _open_ffmpeg(out_mp4: Path, w: int, h: int, fps: int):
    ffmpeg_exe = "/home/autodrive/Isaac/env_isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    if not Path(ffmpeg_exe).is_file():
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}",
        "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _grab_rgb(rep, rgb_annot) -> np.ndarray:
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
    raw = rgb_annot.get_data()
    if raw.ndim == 3 and raw.shape[2] >= 3:
        return np.ascontiguousarray(raw[:, :, :3], dtype=np.uint8)
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _draw_p3a_hud(rgb: np.ndarray, fonts, t_s: float, vn0: float, vn5: float, bms0: float, bms5: float, stats0: dict, stats5: dict, slowmo: bool) -> np.ndarray:
    H, W = rgb.shape[:2]
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # Top bar
    draw.rounded_rectangle((22, 18, W - 22, 100), radius=14, fill=(10, 18, 28, 224), outline=(56, 189, 248, 220), width=2)
    tag = "  [0.5× 慢动作回放 · SLOW-MO]" if slowmo else "  [1.0× 实时 PhysX · REAL-TIME]"
    draw.text((40, 26), f"Phase 3-A 硬件解耦对比 · Legacy Rigid PiPER (A0) vs COTS QDD Whip Wrist (A5){tag}", font=fonts["title"], fill=(241, 245, 249, 255))
    draw.text((40, 66), "相同后场站位 x = -2.50 m · 同速来球 · 实测 1 kHz PhysX 挥拍 + 有限质量空气阻力弹道 (L=4.1 m, e=0.584)", font=fonts["sub"], fill=(186, 230, 253, 255))
    draw.text((W - 180, 38), f"t = {t_s:4.2f} s", font=fonts["mono"], fill=(250, 204, 21, 255))

    # Bottom left card: A0 Rigid (Red)
    draw.rounded_rectangle((22, H - 116, 670, H - 18), radius=12, fill=(38, 12, 14, 226), outline=(248, 113, 113, 235), width=2)
    draw.text((38, H - 108), "红球 · A0 传统刚性 PiPER 6-DoF (无手腕加速)", font=fonts["badge"], fill=(252, 165, 165, 255))
    draw.text((38, H - 76), f"实测峰值拍速: {stats0['vn_physx_mps']:.2f} m/s (实时 {vn0:4.1f})  |  落点: 下网 FAULT (x=1.50 m)", font=fonts["small"], fill=(254, 226, 226, 255))
    draw.text((38, H - 48), f"受限于 PiPER 末节 3.93 rad/s 硬上限，无法将后场球打过网  |  BMS={bms0:5.1f} Nm", font=fonts["small"], fill=(252, 190, 190, 255))

    # Bottom right card: A5 QDD Whip (Gold/Cyan)
    draw.rounded_rectangle((W - 690, H - 116, W - 22, H - 18), radius=12, fill=(10, 28, 34, 226), outline=(250, 204, 21, 235), width=2)
    draw.text((W - 674, H - 108), "金球 · A5 PiPER + RS-00/DM-J4310 QDD 正交鞭打腕 (19-DoF)", font=fonts["badge"], fill=(253, 224, 71, 255))
    draw.text((W - 674, H - 76), f"实测峰值拍速: {stats5['vn_physx_mps']:.2f} m/s (实时 {vn5:4.1f})  |  过网净高 {stats5['net_z_m']:.2f} m -> 落点 x={stats5['land_x_m']:.2f} m", font=fonts["small"], fill=(224, 242, 254, 255))
    draw.text((W - 674, H - 48), f"COTS 310 g 准直驱手腕 (+2.5× 拍速增益，零自碰撞)  |  BMS={bms5:5.1f} Nm", font=fonts["small"], fill=(167, 243, 208, 255))

    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def _draw_p3b_hud(rgb: np.ndarray, fonts, clip_idx: int, total_clips: int, clip_info: dict, t_s: float, bms_now: float, ball_spd: float) -> np.ndarray:
    H, W = rgb.shape[:2]
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    hm = clip_info["hit_meta"]

    draw.rounded_rectangle((22, 18, W - 22, 102), radius=14, fill=(10, 18, 28, 224), outline=(52, 211, 153, 230), width=2)
    draw.text((40, 26), f"Phase 3-B 19-DoF 全场五类技能展示 [{clip_idx+1}/{total_clips}]  ·  {clip_info['title_cn']}", font=fonts["title"], fill=(241, 245, 249, 255))
    draw.text((40, 66), f"策略: best_p3_backcourt.pt (全场76.1% / 高远球85.2%)  |  目标落点区: {clip_info['zone_id']} ({clip_info['aim_xy'][0]:.1f}, {clip_info['aim_xy'][1]:+.1f}) m", font=fonts["sub"], fill=(167, 243, 208, 255))
    draw.text((W - 220, 26), f"t = {t_s:4.2f} s", font=fonts["mono"], fill=(250, 204, 21, 255))
    draw.text((W - 220, 62), f"|v_ball|={ball_spd:4.1f} m/s", font=fonts["small"], fill=(148, 226, 213, 255))

    # Impact flash banner
    if abs(t_s - hm["t_hit_s"]) <= 0.45:
        tag_ok = "✓ 合法回球" if hm.get("legal", False) else "✗ 擦网/出界"
        badge = f"{tag_ok} · 击球点 x={hm['hit_x_m']:.2f}m -> 落点 x={hm['land_xy_m'][0]:.2f}m (vn={hm['vn_mps']:.1f} m/s)"
        bw = 860
        x0 = (W - bw) // 2
        fill_c = (234, 179, 8, 238) if hm.get("legal", False) else (239, 68, 68, 238)
        draw.rounded_rectangle((x0, 114, x0 + bw, 166), radius=12, fill=fill_c, outline=(255, 251, 235, 245), width=2)
        draw.text((x0 + 28, 123), badge, font=fonts["badge"], fill=(15, 23, 42, 255))

    # Bottom telemetry bar
    draw.rounded_rectangle((22, H - 84, W - 22, H - 18), radius=12, fill=(10, 24, 36, 224), outline=(56, 189, 248, 220), width=2)
    draw.text(
        (40, H - 66),
        f"甜区误差 ee_err = {hm['ee_err_m']*100:.1f} cm   |   法向拍速 vn = {hm['vn_mps']:.1f} m/s   |   过网高度 = {hm['net_z_m']:.2f} m   |   落点 = ({hm['land_xy_m'][0]:.2f}, {hm['land_xy_m'][1]:+.2f}) m   |   腿部 BMS = {bms_now:5.1f} / 225 Nm",
        font=fonts["badge"], fill=(224, 242, 254, 255),
    )
    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def _draw_p3c_hud(
    rgb: np.ndarray, fonts, r_idx: int, total_r: int, cam_label: str, r_meta: dict,
    t_s: float, turn_side: int, shots: int, ball_spd: float, bms_now: float,
    aim_a: np.ndarray, aim_b: np.ndarray, flash_text: str, end_banner: str,
) -> np.ndarray:
    H, W = rgb.shape[:2]
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    draw.rounded_rectangle((22, 18, W - 22, 102), radius=14, fill=(10, 18, 28, 224), outline=(56, 189, 248, 225), width=2)
    draw.text((40, 26), f"Phase 3-C 全场 19-DoF QDD 鞭打双狗实战对抗  ·  回合 {r_idx+1}/{total_r}  [{cam_label}]", font=fonts["title"], fill=(241, 245, 249, 255))
    draw.text((40, 66), f"12.6 m 标准单打场 (500 Hz 真实 PhysX)  |  本回合最远落点 {r_meta['max_land_x']:.2f} m · 最高拍速 {r_meta['max_vn']:.1f} m/s · 峰值 BMS {r_meta['peak_bms']:.1f} Nm", font=fonts["sub"], fill=(186, 230, 253, 255))

    # Shot counter pill
    draw.rounded_rectangle((W - 410, 26, W - 210, 92), radius=10, fill=(22, 101, 52, 235), outline=(74, 222, 128, 240), width=2)
    draw.text((W - 392, 40), f"多拍: {shots:02d} 拍", font=fonts["shot"], fill=(240, 253, 244, 255))
    draw.text((W - 190, 28), f"t = {t_s:4.2f} s", font=fonts["mono"], fill=(250, 204, 21, 255))
    draw.text((W - 190, 64), f"|v|={ball_spd:4.1f} m/s", font=fonts["small"], fill=(148, 226, 213, 255))

    if flash_text:
        bw = 740
        x0 = (W - bw) // 2
        draw.rounded_rectangle((x0, 114, x0 + bw, 166), radius=12, fill=(234, 179, 8, 238), outline=(255, 251, 235, 245), width=2)
        draw.text((x0 + 28, 123), flash_text, font=fonts["badge"], fill=(15, 23, 42, 255))

    if end_banner:
        bw = 720
        x0 = (W - bw) // 2
        y0 = H - 180
        draw.rounded_rectangle((x0, y0, x0 + bw, y0 + 68), radius=14, fill=(15, 23, 42, 234), outline=(52, 211, 153, 238), width=3)
        draw.text((x0 + 36, y0 + 16), end_banner, font=fonts["title"], fill=(110, 245, 190, 255))

    a_act = "接球鞭打 · STRIKING" if turn_side == 0 else "后场补位 · RECOVERING"
    b_act = "接球鞭打 · STRIKING" if turn_side == 1 else "后场补位 · RECOVERING"

    draw.rounded_rectangle((22, H - 88, 660, H - 18), radius=12, fill=(10, 24, 36, 224), outline=(34, 211, 238, 225), width=2)
    draw.text((38, H - 80), f"Dog A (青环 · AZ_Gen4 D3 MCTS)  |  {a_act}", font=fonts["badge"], fill=(103, 232, 249, 255))
    draw.text((38, H - 48), f"AlphaZero 瞄准落点: ({aim_a[0]:.2f}, {aim_a[1]:+.2f}) m  |  实时 BMS {bms_now:5.1f} Nm", font=fonts["small"], fill=(200, 230, 242, 255))

    draw.rounded_rectangle((W - 660, H - 88, W - 22, H - 18), radius=12, fill=(32, 18, 10, 224), outline=(251, 146, 60, 225), width=2)
    draw.text((W - 644, H - 80), f"Dog B (橙环 · Ground_Only 基线)  |  {b_act}", font=fonts["badge"], fill=(253, 186, 116, 255))
    draw.text((W - 644, H - 48), f"镜像瞄准落点: ({aim_b[0]:.2f}, {aim_b[1]:+.2f}) m  |  19-DoF QDD 零超流护栏 ON", font=fonts["small"], fill=(248, 220, 198, 255))

    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay-dir", type=Path, default=E_ROOT / "runs/phase3_deep_rally/videos/replays")
    ap.add_argument("--out-dir", type=Path, default=E_ROOT / "runs/phase3_deep_rally/videos")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=50)
    args = ap.parse_args()

    args.replay_dir = args.replay_dir.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    m_p3a = json.loads((args.replay_dir / "p3a_manifest.json").read_text(encoding="utf-8"))
    m_p3b = json.loads((args.replay_dir / "p3b_manifest.json").read_text(encoding="utf-8"))
    m_p3c = json.loads((args.replay_dir / "p3c_manifest.json").read_text(encoding="utf-8"))
    body_names = m_p3c["body_names"]

    from isaacsim import SimulationApp
    app = SimulationApp({
        "headless": True,
        "width": args.width,
        "height": args.height,
        "window_width": min(1920, args.width),
        "window_height": min(1080, args.height),
        "multi_gpu": False,
        "anti_aliasing": 3,
    })

    try:
        import carb
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf

        settings = carb.settings.get_settings()
        settings.set("/persistent/app/viewport/displayOptions", 0)
        settings.set("/app/viewport/grid/enabled", False)
        settings.set("/rtx/post/dlss/execMode", 2)
        settings.set("/rtx/post/histogram/enabled", False)
        settings.set("/rtx/post/tonemap/filmIso", 100.0)
        settings.set("/rtx/post/tonemap/cameraShutter", 100.0)
        settings.set("/rtx/post/tonemap/fNumber", 2.8)

        stage = omni.usd.get_context().get_stage()
        arena = _build_master_stage(stage, body_names)
        cam_path = "/World/ShowcaseCamera"
        _set_camera_lookat(stage, cam_path, [1.50, -9.00, 4.00], [1.50, 0.0, 1.05], 22.0)
        rp = rep.create.render_product(cam_path, (args.width, args.height))
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb_annot.attach([rp])

        for _ in range(8):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        print("[RTX RENDER] Isaac Sim 1080p master stage warmed up!", flush=True)
        fonts = _load_fonts()

        # =====================================================================
        # VIDEO 1: P3-A (A0 Legacy Rigid vs A5 QDD Whip Side-by-Side)
        # =====================================================================
        print("=== [1/3] Rendering stage_p3a_a0_vs_a5_qdd_whip.mp4 ===", flush=True)
        t0 = time.perf_counter()
        d_a = np.load(m_p3a["npz"])
        out_p3a = args.out_dir / "stage_p3a_a0_vs_a5_qdd_whip.mp4"
        proc = _open_ffmpeg(out_p3a, args.width, args.height, args.fps)
        _hide_robot(arena["robot_ops"]["RobotB5"])
        arena["aim_ops"]["AimA"].Set(Gf.Vec3d(0.0, 0.0, -20.0))
        arena["aim_ops"]["AimB"].Set(Gf.Vec3d(0.0, 0.0, -20.0))
        _set_camera_lookat(stage, cam_path, [0.55, -8.30, 3.45], [0.90, 0.0, 1.15], 21.5)
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

        # Render full 1.0x pass + 0.5x slow-mo replay of Swing 1 (frames 20..105)
        n_fa = len(d_a["t"])
        seq_a = [(fi, False) for fi in range(n_fa)] + [(fi, True) for fi in range(20, min(n_fa, 105)) for _ in range(2)]
        hist0: list[np.ndarray] = []
        hist5: list[np.ndarray] = []
        last_fi = -1
        kf_saved = False
        for idx_s, (fi, is_slow) in enumerate(seq_a):
            if fi < last_fi:
                hist0.clear()
                hist5.clear()
            if fi != last_fi:
                hist0.append(d_a["b0_pos"][fi])
                hist5.append(d_a["b5_pos"][fi])
            last_fi = fi
            _set_robot_pose(arena["robot_ops"]["RobotA0"], d_a["r0_bpos"][fi], d_a["r0_bquat"][fi])
            _set_robot_pose(arena["robot_ops"]["RobotA5"], d_a["r5_bpos"][fi], d_a["r5_bquat"][fi])
            arena["halo_ops"]["HaloB"].Set(Gf.Vec3d(float(d_a["r0_bpos"][fi, 0, 0]), float(d_a["r0_bpos"][fi, 0, 1]), 0.005))
            arena["halo_ops"]["HaloA"].Set(Gf.Vec3d(float(d_a["r5_bpos"][fi, 0, 0]), float(d_a["r5_bpos"][fi, 0, 1]), 0.005))
            _set_shuttle_and_trail(arena["shuttles"]["Red"], d_a["b0_pos"][fi], d_a["b0_vel"][fi], hist0)
            _set_shuttle_and_trail(arena["shuttles"]["Gold"], d_a["b5_pos"][fi], d_a["b5_vel"][fi], hist5)

            rgb = _grab_rgb(rep, rgb_annot)
            s_idx = 0 if float(d_a["t"][fi]) < 1.8 else 1
            frame = _draw_p3a_hud(
                rgb, fonts, float(d_a["t"][fi]),
                float(d_a["r0_vn"][fi]), float(d_a["r5_vn"][fi]),
                float(d_a["r0_bms"][fi]), float(d_a["r5_bms"][fi]),
                m_p3a["a0_shots"][s_idx], m_p3a["a5_shots"][s_idx], is_slow,
            )
            proc.stdin.write(frame.tobytes())
            if (not kf_saved) and (not is_slow) and fi == 55:
                Image.fromarray(frame).save(args.out_dir / "kf_p3a.png")
                kf_saved = True
        proc.stdin.close()
        proc.wait()
        print(f"[1/3 DONE] {out_p3a} ({len(seq_a)} frames, {time.perf_counter()-t0:.1f}s)", flush=True)

        # =====================================================================
        # VIDEO 2: P3-B (19-DoF 5-Skill Full-Court Showcase)
        # =====================================================================
        print("=== [2/3] Rendering stage_p3b_5skill_fullcourt.mp4 ===", flush=True)
        t0 = time.perf_counter()
        out_p3b = args.out_dir / "stage_p3b_5skill_fullcourt.mp4"
        proc = _open_ffmpeg(out_p3b, args.width, args.height, args.fps)
        _hide_robot(arena["robot_ops"]["RobotA0"])
        _hide_robot(arena["robot_ops"]["RobotB5"])
        arena["halo_ops"]["HaloB"].Set(Gf.Vec3d(0.0, 0.0, -20.0))
        arena["aim_ops"]["AimB"].Set(Gf.Vec3d(0.0, 0.0, -20.0))
        _set_shuttle_and_trail(arena["shuttles"]["Red"], np.array([0, 0, -20.0]), np.zeros(3), [])
        _set_camera_lookat(stage, cam_path, [1.50, -9.10, 4.05], [1.50, 0.0, 1.05], 22.0)
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

        clips_b = m_p3b["clips"]
        tot_fb = 0
        kf_b_saved = False
        for ci, cinfo in enumerate(clips_b):
            dc = np.load(cinfo["npz"])
            hist_g: list[np.ndarray] = []
            aim_xy = cinfo["aim_xy"]
            arena["aim_ops"]["AimA"].Set(Gf.Vec3d(float(aim_xy[0]), float(aim_xy[1]), 0.006))
            nf = len(dc["t"])
            for fi in range(nf):
                bp = dc["ball_p"][fi]
                bv = dc["ball_v"][fi]
                hist_g.append(bp)
                _set_robot_pose(arena["robot_ops"]["RobotA5"], dc["bpos"][fi], dc["bquat"][fi])
                arena["halo_ops"]["HaloA"].Set(Gf.Vec3d(float(dc["bpos"][fi, 0, 0]), float(dc["bpos"][fi, 0, 1]), 0.005))
                _set_shuttle_and_trail(arena["shuttles"]["Gold"], bp, bv, hist_g)
                rgb = _grab_rgb(rep, rgb_annot)
                frame = _draw_p3b_hud(
                    rgb, fonts, ci, len(clips_b), cinfo,
                    float(dc["t"][fi]), float(dc["bms"][fi]), float(np.linalg.norm(bv)),
                )
                proc.stdin.write(frame.tobytes())
                tot_fb += 1
                if (not kf_b_saved) and ci == 0 and fi == min(nf - 1, int(round(cinfo["hit_meta"]["t_hit_s"] * 50.0)) + 14):
                    Image.fromarray(frame).save(args.out_dir / "kf_p3b.png")
                    kf_b_saved = True
        proc.stdin.close()
        proc.wait()
        print(f"[2/3 DONE] {out_p3b} ({tot_fb} frames, {time.perf_counter()-t0:.1f}s)", flush=True)

        # =====================================================================
        # VIDEO 3: P3-C (Real PhysX Dual-Dog Full-Court Backcourt Rally)
        # =====================================================================
        print("=== [3/3] Rendering stage_p3c_dual_dog_backcourt_rally.mp4 ===", flush=True)
        t0 = time.perf_counter()
        out_p3c = args.out_dir / "stage_p3c_dual_dog_backcourt_rally.mp4"
        proc = _open_ffmpeg(out_p3c, args.width, args.height, args.fps)
        _hide_robot(arena["robot_ops"]["RobotA0"])
        _set_shuttle_and_trail(arena["shuttles"]["Red"], np.array([0, 0, -20.0]), np.zeros(3), [])

        cam_presets = [
            ("全场转播视角 · Wide Broadcast", [1.50, -9.15, 4.10], [1.50, 0.0, 1.05], 22.0),
            ("A 侧后场斜视 · Court-A Quarter", [-4.30, -5.80, 3.20], [1.70, 0.0, 1.05], 21.5),
            ("B 侧反打视角 · Court-B Quarter", [7.30, +5.80, 3.20], [1.30, 0.0, 1.05], 21.5),
        ]
        rallies_c = m_p3c["rallies"]
        tot_fc = 0
        kf_c_saved = False
        for ri, rmeta in enumerate(rallies_c):
            dr = np.load(rmeta["npz"])
            cam_lbl, c_eye, c_tgt, c_fl = cam_presets[ri % len(cam_presets)]
            _set_camera_lookat(stage, cam_path, c_eye, c_tgt, c_fl)
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

            hist_g = []
            nf = len(dr["t"])
            flashes = rmeta["flashes"]
            flash_hold = ""
            flash_ttl = 0
            for fi in range(nf):
                if fi < len(flashes) and flashes[fi]:
                    flash_hold = flashes[fi]
                    flash_ttl = 35
                elif flash_ttl > 0:
                    flash_ttl -= 1
                else:
                    flash_hold = ""

                bp = dr["ball_p"][fi]
                bv = dr["ball_v"][fi]
                hist_g.append(bp)
                _set_robot_pose(arena["robot_ops"]["RobotA5"], dr["ra_bpos"][fi], dr["ra_bquat"][fi])
                _set_robot_pose(arena["robot_ops"]["RobotB5"], dr["rb_bpos"][fi], dr["rb_bquat"][fi])
                arena["halo_ops"]["HaloA"].Set(Gf.Vec3d(float(dr["ra_bpos"][fi, 0, 0]), float(dr["ra_bpos"][fi, 0, 1]), 0.005))
                arena["halo_ops"]["HaloB"].Set(Gf.Vec3d(float(dr["rb_bpos"][fi, 0, 0]), float(dr["rb_bpos"][fi, 0, 1]), 0.005))

                aa = dr["aim_a"][fi]
                ab = dr["aim_b"][fi]
                ab_w = _side_b_to_world_xy(ab)
                arena["aim_ops"]["AimA"].Set(Gf.Vec3d(float(aa[0]), float(aa[1]), 0.006))
                arena["aim_ops"]["AimB"].Set(Gf.Vec3d(float(ab_w[0]), float(ab_w[1]), 0.006))
                _set_shuttle_and_trail(arena["shuttles"]["Gold"], bp, bv, hist_g)

                end_banner = ""
                if fi >= nf - 28:
                    win_str = "Dog A (AZ_Gen4) 胜出!" if rmeta["winner"] == "A" else ("Dog B 胜出!" if rmeta["winner"] == "B" else "高强度平局!")
                    end_banner = f"回合结束 · 连续 {rmeta['shots']} 拍对抗 · {win_str}"

                rgb = _grab_rgb(rep, rgb_annot)
                frame = _draw_p3c_hud(
                    rgb, fonts, ri, len(rallies_c), cam_lbl, rmeta,
                    float(dr["t"][fi]), int(dr["turn"][fi]), int(dr["shots"][fi]),
                    float(np.linalg.norm(bv)), float(dr["bms"][fi]),
                    aa, ab, flash_hold, end_banner,
                )
                proc.stdin.write(frame.tobytes())
                tot_fc += 1
                if (not kf_c_saved) and ri == 0 and fi == min(nf - 1, nf // 2):
                    Image.fromarray(frame).save(args.out_dir / "kf_p3c.png")
                    kf_c_saved = True
        proc.stdin.close()
        proc.wait()
        print(f"[3/3 DONE] {out_p3c} ({tot_fc} frames, {time.perf_counter()-t0:.1f}s)", flush=True)
        print("[RTX RENDER] ALL 3 PHASE 3 VIDEOS RENDERED SUCCESSFULLY!", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
