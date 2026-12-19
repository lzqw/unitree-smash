#!/usr/bin/env python3
"""Pure Isaac Sim RTX 1080p 50fps Broadcast Renderer for Dual-Dog L4 Live Rallies!

Runs under `/home/autodrive/Isaac/env_isaacsim_gui/bin/python` using pure `isaacsim.SimulationApp` +
`pxr.Usd` + `omni.replicator.core` (ZERO IsaacLab/PhysX Hydra conflicts!).
Loads TWO calibrated `21.470 kg` `Go2_Piper_measured_calibrated.usda` robots (`/World/RobotA` and
`/World/RobotB`), replays all 28 rigid-body link world poses per robot at 50 Hz with millimeter fidelity,
renders an emerald badminton court + white lines + 3D net + velocity-aligned shuttlecock + 14-sphere
glowing aerodynamic trail + MCTS target markers + crisp Chinese/English broadcast HUD to 1080p H.264 MP4!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

NET_X_M = 1.50
ROBOT_USD = Path("/home/autodrive/LZQW/experiments/eth_normal_hit/assets/Go2_Piper_measured_calibrated.usda")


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
        "shot": ImageFont.truetype(bold, 34),
    }


def _set_camera_lookat(stage, cam_path: str, eye: list[float], target: list[float], focal_mm: float = 24.0) -> None:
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


def _build_scene_and_robots(stage, body_names: list[str]) -> dict[str, Any]:
    """Create lighting, emerald badminton court, net, shuttlecock + 14-point trail, and TWO calibrated robots."""
    from pxr import Gf, UsdGeom, UsdLux, UsdShade

    # Studio lighting (rich contrast so white Go2+PiPER pops cleanly against deep emerald court)
    dome = UsdLux.DomeLight.Define(stage, "/World/ArenaLights/Dome")
    dome.CreateIntensityAttr(360.0)
    dome.CreateColorAttr(Gf.Vec3f(0.92, 0.96, 1.0))

    sun = UsdLux.DistantLight.Define(stage, "/World/ArenaLights/Sun")
    sun.CreateIntensityAttr(1550.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
    sun.CreateAngleAttr(1.5)
    sxf = UsdGeom.Xformable(sun.GetPrim())
    sxf.ClearXformOpOrder()
    sxf.AddRotateXYZOp().Set(Gf.Vec3f(48.0, 22.0, -35.0))

    m_surround = _make_mat(stage, "/World/ArenaMats/Surround", (0.09, 0.12, 0.17), roughness=0.75)
    m_court = _make_mat(stage, "/World/ArenaMats/CourtGreen", (0.05, 0.29, 0.19), roughness=0.60)
    m_line = _make_mat(stage, "/World/ArenaMats/WhiteLine", (0.97, 0.99, 1.0), emissive=(0.14, 0.14, 0.14), roughness=0.35)
    m_post = _make_mat(stage, "/World/ArenaMats/NetPost", (0.18, 0.20, 0.24), roughness=0.30)
    m_mesh = _make_mat(stage, "/World/ArenaMats/NetMesh", (0.08, 0.09, 0.11), roughness=0.60, opacity=0.85)
    m_cork = _make_mat(stage, "/World/ArenaMats/ShuttleCork", (1.0, 0.92, 0.16), emissive=(0.60, 0.48, 0.05), roughness=0.25)
    m_skirt = _make_mat(stage, "/World/ArenaMats/ShuttleSkirt", (0.99, 0.99, 1.0), emissive=(0.40, 0.40, 0.40), roughness=0.30)
    m_aim_a = _make_mat(stage, "/World/ArenaMats/AimA", (0.15, 0.85, 0.98), emissive=(0.15, 0.72, 0.88), roughness=0.30, opacity=0.78)
    m_aim_b = _make_mat(stage, "/World/ArenaMats/AimB", (0.98, 0.52, 0.15), emissive=(0.82, 0.38, 0.08), roughness=0.30, opacity=0.78)

    def _box(path, pos, size, mat):
        c = UsdGeom.Cube.Define(stage, path)
        c.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(c.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI(c.GetPrim()).Bind(mat)
        return c

    _box("/World/Arena/SurroundFloor", (1.50, 0.0, -0.015), (42.0, 32.0, 0.02), m_surround)
    _box("/World/Arena/CourtSurface", (1.50, 0.0, -0.004), (12.80, 6.20, 0.008), m_court)

    lw, lz = 0.045, 0.002
    _box("/World/Arena/Lines/SideL", (1.50, +2.59, lz), (12.60, lw, 0.003), m_line)
    _box("/World/Arena/Lines/SideR", (1.50, -2.59, lz), (12.60, lw, 0.003), m_line)
    _box("/World/Arena/Lines/BaseA", (-4.80, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/BaseB", (+7.80, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/NetFloor", (NET_X_M, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/ServA", (NET_X_M - 1.98, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/ServB", (NET_X_M + 1.98, 0.0, lz), (lw, 5.22, 0.003), m_line)
    _box("/World/Arena/Lines/CenterA", (-2.64, 0.0, lz), (4.32, lw, 0.003), m_line)
    _box("/World/Arena/Lines/CenterB", (+5.64, 0.0, lz), (4.32, lw, 0.003), m_line)

    # Team halo rings under each dog (cyan for Dog A, orange for Dog B) for instant visual ID!
    halo_ops = {}
    for nm, mat in (("HaloA", m_aim_a), ("HaloB", m_aim_b)):
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/Arena/{nm}")
        cyl.GetRadiusAttr().Set(0.36)
        cyl.GetHeightAttr().Set(0.006)
        hxf = UsdGeom.Xformable(cyl.GetPrim())
        hxf.ClearXformOpOrder()
        op = hxf.AddTranslateOp()
        op.Set(Gf.Vec3d(0.0, 0.0, -10.0))
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(mat)
        halo_ops[nm] = op

    # 3D Badminton Net at x = 1.50 m
    for tag, py in (("PostL", +2.72), ("PostR", -2.72)):
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/Arena/Net/{tag}")
        cyl.GetRadiusAttr().Set(0.026)
        cyl.GetHeightAttr().Set(1.56)
        xf = UsdGeom.Xformable(cyl.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(NET_X_M, py, 0.78))
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(m_post)
    _box("/World/Arena/Net/TopTape", (NET_X_M, 0.0, 1.505), (0.022, 5.44, 0.048), m_line)
    for ki, hz in enumerate(np.linspace(0.76, 1.46, 8)):
        _box(f"/World/Arena/Net/H_{ki}", (NET_X_M, 0.0, float(hz)), (0.008, 5.40, 0.008), m_mesh)
    for ki, vy in enumerate(np.linspace(-2.60, 2.60, 27)):
        _box(f"/World/Arena/Net/V_{ki}", (NET_X_M, float(vy), 1.11), (0.008, 0.008, 0.72), m_mesh)

    # High-visibility 3D Shuttlecock
    sc_root = UsdGeom.Xform.Define(stage, "/World/Arena/Shuttle")
    sc_xf = UsdGeom.Xformable(sc_root.GetPrim())
    sc_xf.ClearXformOpOrder()
    sc_t_op = sc_xf.AddTranslateOp()
    sc_r_op = sc_xf.AddOrientOp()
    cork = UsdGeom.Sphere.Define(stage, "/World/Arena/Shuttle/Cork")
    cork.GetRadiusAttr().Set(0.045)
    UsdShade.MaterialBindingAPI(cork.GetPrim()).Bind(m_cork)
    skirt = UsdGeom.Cone.Define(stage, "/World/Arena/Shuttle/Skirt")
    skirt.GetRadiusAttr().Set(0.075)
    skirt.GetHeightAttr().Set(0.155)
    skirt.GetAxisAttr().Set("Z")
    sk_xf = UsdGeom.Xformable(skirt.GetPrim())
    sk_xf.ClearXformOpOrder()
    sk_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.09))
    UsdShade.MaterialBindingAPI(skirt.GetPrim()).Bind(m_skirt)

    # 14-point fading golden trail
    trail_ops = []
    for ti in range(14):
        frac = 1.0 - (ti / 14.0)
        mt = _make_mat(
            stage, f"/World/ArenaMats/Trail_{ti}",
            (1.0, 0.85 * frac + 0.15, 0.12),
            emissive=(0.90 * frac, 0.68 * frac, 0.05),
            roughness=0.2, opacity=max(0.18, 0.88 * frac),
        )
        sp = UsdGeom.Sphere.Define(stage, f"/World/Arena/Trail/T_{ti:02d}")
        sp.GetRadiusAttr().Set(float(0.015 + 0.025 * frac))
        txf = UsdGeom.Xformable(sp.GetPrim())
        txf.ClearXformOpOrder()
        op = txf.AddTranslateOp()
        op.Set(Gf.Vec3d(0.0, 0.0, -10.0))
        UsdShade.MaterialBindingAPI(sp.GetPrim()).Bind(mt)
        trail_ops.append(op)

    # Glowing court MCTS aim markers
    aim_ops = {}
    for nm, mat in (("AimA", m_aim_a), ("AimB", m_aim_b)):
        dsk = UsdGeom.Cylinder.Define(stage, f"/World/Arena/{nm}")
        dsk.GetRadiusAttr().Set(0.22)
        dsk.GetHeightAttr().Set(0.008)
        axf = UsdGeom.Xformable(dsk.GetPrim())
        axf.ClearXformOpOrder()
        op = axf.AddTranslateOp()
        op.Set(Gf.Vec3d(0.0, 0.0, -10.0))
        UsdShade.MaterialBindingAPI(dsk.GetPrim()).Bind(mat)
        aim_ops[nm] = op

    # Load TWO calibrated Go2+PiPER+AXFORCE80 robots as pure USD references & bind direct world-pose ops per link!
    robot_ops: dict[str, list[tuple[Any, Any] | None]] = {}
    for rname in ("RobotA", "RobotB"):
        root_prim = stage.DefinePrim(f"/World/{rname}", "Xform")
        root_prim.GetReferences().AddReference(str(ROBOT_USD))
        # Ensure parent Go2 & Piper Xforms are identity so child link world poses apply cleanly!
        for grp in ("Go2", "Piper"):
            gp = stage.GetPrimAtPath(f"/World/{rname}/{grp}")
            if gp.IsValid():
                gxf = UsdGeom.Xformable(gp)
                gxf.ClearXformOpOrder()
        # Map each body_name -> prim path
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
        print(f"[RTX SCENE] Bound {matched}/{len(body_names)} rigid-body links on /World/{rname}", flush=True)
        robot_ops[rname] = ops_list

    return {"sc_t_op": sc_t_op, "sc_r_op": sc_r_op, "trail_ops": trail_ops, "aim_ops": aim_ops, "halo_ops": halo_ops, "robot_ops": robot_ops}


def _quat_from_z_axis(direction: np.ndarray) -> tuple[float, float, float, float]:
    d = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n < 1e-4:
        return (1.0, 0.0, 0.0, 0.0)
    d = d / n
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(z, d), -1.0, 1.0))
    if dot > 0.9999:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -0.9999:
        return (0.0, 1.0, 0.0, 0.0)
    axis = np.cross(z, d)
    axis /= max(1e-9, float(np.linalg.norm(axis)))
    half = 0.5 * math.acos(dot)
    s = math.sin(half)
    return (math.cos(half), float(axis[0] * s), float(axis[1] * s), float(axis[2] * s))


def _draw_broadcast_hud(
    rgb: np.ndarray,
    fonts: dict,
    *,
    rally_idx: int,
    n_rallies: int,
    cam_label: str,
    sim_t: float,
    dur_s: float,
    shots: int,
    turn_side: int,
    ball_speed: float,
    aim_a_xy: np.ndarray,
    aim_b_xy: np.ndarray,
    flash_text: str | None = None,
    end_banner: str | None = None,
) -> np.ndarray:
    H, W = rgb.shape[:2]
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # Top unified broadcast bar
    draw.rounded_rectangle((22, 16, W - 22, 98), radius=14, fill=(10, 18, 28, 222), outline=(56, 189, 248, 195), width=2)
    draw.rounded_rectangle((36, 28, 388, 74), radius=10, fill=(14, 165, 233, 235))
    draw.text((52, 35), "Unitree-Smash · Dual-Dog L4", font=fonts["badge"], fill=(8, 16, 26, 255))
    draw.text((406, 22), f"双狗同场羽毛球对抗实录 · 回合 {rally_idx}/{n_rallies} ({cam_label})", font=fonts["title"], fill=(246, 250, 255, 255))
    draw.text((406, 62), "Go2+PiPER 21.470 kg × 2  |  R8-v7 0ms 零超流底层 + Dyna-PhysX D2 MCTS (4.06 ms)  |  L=4.1 m 真羽毛球", font=fonts["small"], fill=(168, 198, 220, 255))

    # Top-right live clock & shot counter
    draw.rounded_rectangle((W - 332, 26, W - 36, 86), radius=10, fill=(18, 32, 48, 235), outline=(250, 204, 21, 205), width=2)
    draw.text((W - 314, 31), f"第 {shots:2d} 拍", font=fonts["shot"], fill=(250, 204, 21, 255))
    draw.text((W - 178, 30), f"t = {sim_t:4.2f}s", font=fonts["badge"], fill=(240, 248, 255, 255))
    draw.text((W - 178, 57), f"|v|={ball_speed:4.1f} m/s", font=fonts["small"], fill=(148, 226, 213, 255))

    if flash_text:
        tw = 410
        x0 = (W - tw) // 2
        draw.rounded_rectangle((x0, 112, x0 + tw, 164), radius=12, fill=(234, 179, 8, 238), outline=(255, 251, 235, 245), width=2)
        draw.text((x0 + 28, 121), flash_text, font=fonts["title"], fill=(15, 23, 42, 255))

    if end_banner:
        bw = 660
        x0 = (W - bw) // 2
        y0 = H - 175
        draw.rounded_rectangle((x0, y0, x0 + bw, y0 + 68), radius=14, fill=(15, 23, 42, 232), outline=(52, 211, 153, 235), width=3)
        draw.text((x0 + 36, y0 + 16), end_banner, font=fonts["title"], fill=(110, 245, 190, 255))

    a_act = "接球挥拍 · RECEIVING" if turn_side == 0 else "主动补位 · REPOSITION"
    b_act = "接球挥拍 · RECEIVING" if turn_side == 1 else "主动补位 · REPOSITION"

    draw.rounded_rectangle((22, H - 86, 610, H - 18), radius=12, fill=(10, 24, 36, 222), outline=(34, 211, 238, 220), width=2)
    draw.text((38, H - 78), f"Dog A (青环 · 左侧半场)  |  {a_act}", font=fonts["badge"], fill=(103, 232, 249, 255))
    draw.text((38, H - 46), f"D2 MCTS 瞄准: ({aim_a_xy[0]:.2f}, {aim_a_xy[1]:+.2f}) m  |  1 kHz 双流零超流护栏 ON", font=fonts["small"], fill=(200, 230, 242, 255))

    draw.rounded_rectangle((W - 610, H - 86, W - 22, H - 18), radius=12, fill=(32, 18, 10, 222), outline=(251, 146, 60, 220), width=2)
    draw.text((W - 594, H - 78), f"Dog B (橙环 · 右侧半场)  |  {b_act}", font=fonts["badge"], fill=(253, 186, 116, 255))
    draw.text((W - 594, H - 46), f"D2 MCTS 镜像瞄准: ({aim_b_xy[0]:.2f}, {aim_b_xy[1]:+.2f}) m  |  1 kHz 双流零超流护栏 ON", font=fonts["small"], fill=(248, 220, 198, 255))

    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path("/home/autodrive/LZQW/experiments/eth_normal_hit/runs/next_l41/videos/manifest.json"))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--output-mp4", type=Path, default=Path("/home/autodrive/LZQW/experiments/eth_normal_hit/runs/next_l41/videos/dual_dog_l4_rally_showcase.mp4"))
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rallies = manifest["chosen_rallies"]
    body_names = manifest["body_names"]
    args.output_mp4 = args.output_mp4.resolve()
    args.output_mp4.parent.mkdir(parents=True, exist_ok=True)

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
        arena = _build_scene_and_robots(stage, body_names)

        cam_presets = [
            ("斜侧全景转播 · Angled Broadcast", [0.25, -5.55, 2.85], [1.50, 0.0, 0.90], 23.5),
            ("近端斜后视角 · Court-A Quarter", [-2.20, -3.55, 2.38], [1.75, 0.0, 0.88], 23.0),
            ("远端反打视角 · Court-B Quarter", [5.20, +3.55, 2.38], [1.25, 0.0, 0.88], 23.0),
        ]
        cam_path = "/World/ShowcaseCamera"
        _set_camera_lookat(stage, cam_path, cam_presets[0][1], cam_presets[0][2], cam_presets[0][3])
        rp = rep.create.render_product(cam_path, (args.width, args.height))
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb_annot.attach([rp])

        for _ in range(8):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        print("[RTX RENDER] Pure Isaac Sim RTX 1080p pipeline warmed up!", flush=True)

        fonts = _load_fonts()
        ffmpeg_exe = "/home/autodrive/Isaac/env_isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
        if not Path(ffmpeg_exe).is_file():
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        ff_cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{args.width}x{args.height}",
            "-pix_fmt", "rgb24", "-r", str(args.fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(args.output_mp4),
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        t0 = time.perf_counter()
        total_frames = 0
        ops_a = arena["robot_ops"]["RobotA"]
        ops_b = arena["robot_ops"]["RobotB"]

        for r_i, r_meta in enumerate(rallies):
            data = np.load(r_meta["npz"])
            cam_label, cam_eye, cam_tgt, cam_fl = cam_presets[r_i % len(cam_presets)]
            _set_camera_lookat(stage, cam_path, cam_eye, cam_tgt, cam_fl)
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

            ts = data["t"]
            ra_bp = data["ra_bpos"]; ra_bq = data["ra_bquat"]
            rb_bp = data["rb_bpos"]; rb_bq = data["rb_bquat"]
            ra_root = data["ra_root"]; rb_root = data["rb_root"]
            ball_p = data["ball_p"]; ball_v = data["ball_v"]
            shots_arr = data["shots"]; turn_arr = data["turn"]
            aim_a = data["aim_a"]; aim_b = data["aim_b"]
            hit_events = r_meta["hit_events"]
            n_f = len(ts)
            dur_s = float(ts[-1]) if n_f else 0.0

            win_str = {"A": "Dog A 得分胜出!", "B": "Dog B 得分胜出!", "draw": "达成 12 拍满拍平局!"}.get(r_meta["winner"], "")
            end_banner_txt = f"回合结束 · 共 {r_meta['shots']} 拍精彩对拉 · {win_str}"

            trail_hist: list[np.ndarray] = []
            for fi in range(n_f):
                # Apply exact 28-body world poses on RobotA & RobotB!
                for bi, op_pair in enumerate(ops_a):
                    if op_pair is not None:
                        p = ra_bp[fi, bi]; q = ra_bq[fi, bi]
                        op_pair[0].Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                        op_pair[1].Set(Gf.Quatd(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
                for bi, op_pair in enumerate(ops_b):
                    if op_pair is not None:
                        p = rb_bp[fi, bi]; q = rb_bq[fi, bi]
                        op_pair[0].Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                        op_pair[1].Set(Gf.Quatd(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

                # Team floor halos
                arena["halo_ops"]["HaloA"].Set(Gf.Vec3d(float(ra_root[fi, 0]), float(ra_root[fi, 1]), 0.004))
                arena["halo_ops"]["HaloB"].Set(Gf.Vec3d(float(rb_root[fi, 0]), float(rb_root[fi, 1]), 0.004))

                # Shuttlecock + trail
                bp = ball_p[fi]; bv = ball_v[fi]
                arena["sc_t_op"].Set(Gf.Vec3d(float(bp[0]), float(bp[1]), float(bp[2])))
                qw, qx, qy, qz = _quat_from_z_axis(bv)
                arena["sc_r_op"].Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
                trail_hist.append(bp.copy())
                if len(trail_hist) > 14:
                    trail_hist.pop(0)
                for ti, op in enumerate(arena["trail_ops"]):
                    idx_h = len(trail_hist) - 1 - ti
                    if idx_h >= 0:
                        tp = trail_hist[idx_h]
                        op.Set(Gf.Vec3d(float(tp[0]), float(tp[1]), float(tp[2])))
                    else:
                        op.Set(Gf.Vec3d(0.0, 0.0, -10.0))

                # Live MCTS aim markers
                arena["aim_ops"]["AimA"].Set(Gf.Vec3d(float(aim_a[fi, 0]), float(aim_a[fi, 1]), 0.005))
                ab_wx, ab_wy = _side_b_to_world_xy(aim_b[fi])
                arena["aim_ops"]["AimB"].Set(Gf.Vec3d(ab_wx, ab_wy, 0.005))

                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)
                raw_rgb = np.ascontiguousarray(np.asarray(rgb_annot.get_data())[:, :, :3], dtype=np.uint8)

                sim_t = float(ts[fi])
                flash = None
                for he in hit_events:
                    if 0.0 <= (sim_t - float(he["t"])) <= 0.36:
                        flash = f"HIT #{he['shot']} · Dog {he['hitter']} ({he['speed']:.1f} m/s)"
                end_b = end_banner_txt if fi >= (n_f - 28) else None

                frame = _draw_broadcast_hud(
                    raw_rgb, fonts,
                    rally_idx=r_i + 1, n_rallies=len(rallies), cam_label=cam_label,
                    sim_t=sim_t, dur_s=dur_s, shots=int(shots_arr[fi]), turn_side=int(turn_arr[fi]),
                    ball_speed=float(np.linalg.norm(bv)), aim_a_xy=aim_a[fi], aim_b_xy=aim_b[fi],
                    flash_text=flash, end_banner=end_b,
                )
                if fi < 10:
                    frame = (frame.astype(np.float32) * (fi / 10.0)).astype(np.uint8)
                elif fi >= n_f - 10:
                    frame = (frame.astype(np.float32) * ((n_f - 1 - fi) / 10.0)).astype(np.uint8)

                proc.stdin.write(frame.tobytes())
                total_frames += 1

                if fi == min(n_f - 1, max(40, n_f // 3)):
                    Image.fromarray(frame).save(args.output_mp4.parent / f"keyframe_rally_{r_i+1:02d}.png")

            print(f"[RTX RENDER] Finished Rally {r_i+1}/{len(rallies)} ({n_f} frames, {r_meta['shots']} shots) wall={time.perf_counter()-t0:.1f}s", flush=True)

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
        sz_mb = args.output_mp4.stat().st_size / (1024 * 1024)
        print(f"[RTX RENDER DONE] {args.output_mp4} ({total_frames} frames @ {args.fps}fps = {total_frames/args.fps:.1f}s, {sz_mb:.2f} MB) wall={time.perf_counter()-t0:.1f}s", flush=True)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    finally:
        os._exit(0)


if __name__ == "__main__":
    main()
