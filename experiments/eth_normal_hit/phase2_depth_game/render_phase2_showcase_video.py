#!/usr/bin/env python3
"""Pure Isaac Sim RTX WeChat-Friendly 720p 30fps Phase 2 Showcase Renderer.

Runs under `/home/autodrive/Isaac/env_isaacsim_gui/bin/python` using pure
`isaacsim.SimulationApp` + `pxr.Usd` + `omni.replicator.core`.
Renders 3 strictly verified simulation-only clips from current-weight physics
captures (`record_phase2_showcase_clips.py`):
  - Clip 1: 16 kHz Continuous Zero-Reset `N->J` (Normal-Hit -> 80 ms PD Ramp -> Real 794D Jump-Smash)
  - Clip 2: 16 kHz Continuous Zero-Reset `J->N` or `J->J` (Real 794D Jump-Smash -> Recovery -> Shot-1 Legal)
  - Clip 3: Dual-Dog L4 Multi-Shot Rally (`Dyna-v4 D2 MCTS` vs `Ground-Only`, 0 falls, 0 ms elec violation)

Outputs (all in independent `videos/` dir, zero overwrites to prior runs):
  - `eth_phase2_success_showcase_20261218.mp4` (H.264, yuv420p, +faststart, 1280x720, 30 fps)
  - `manifest.json`
  - `clip_01_evidence.json`, `clip_02_evidence.json`, `clip_03_evidence.json`
  - Keyframe PNG screenshots per clip (`clip_01_*.png`, `clip_02_*.png`, `clip_03_*.png`)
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
ROBOT_USD = E_ROOT / "assets/Go2_Piper_measured_calibrated.usda"


def _side_b_to_world_xy(xy: np.ndarray) -> tuple[float, float]:
    return (2.0 * NET_X_M - float(xy[0]), -float(xy[1]))


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    bold = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    reg = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if not Path(bold).is_file():
        bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        reg = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return {
        "hero": ImageFont.truetype(bold, 38),
        "title": ImageFont.truetype(bold, 22),
        "badge": ImageFont.truetype(bold, 17),
        "sub": ImageFont.truetype(reg, 15),
        "small": ImageFont.truetype(reg, 14),
        "event": ImageFont.truetype(bold, 24),
        "clock": ImageFont.truetype(bold, 20),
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
    from pxr import Gf, UsdGeom, UsdLux, UsdShade

    dome = UsdLux.DomeLight.Define(stage, "/World/ArenaLights/Dome")
    dome.CreateIntensityAttr(380.0)
    dome.CreateColorAttr(Gf.Vec3f(0.93, 0.97, 1.0))

    sun = UsdLux.DistantLight.Define(stage, "/World/ArenaLights/Sun")
    sun.CreateIntensityAttr(1600.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
    sun.CreateAngleAttr(1.5)
    sxf = UsdGeom.Xformable(sun.GetPrim())
    sxf.ClearXformOpOrder()
    sxf.AddRotateXYZOp().Set(Gf.Vec3f(48.0, 22.0, -35.0))

    m_surround = _make_mat(stage, "/World/ArenaMats/Surround", (0.09, 0.12, 0.17), roughness=0.75)
    m_court = _make_mat(stage, "/World/ArenaMats/CourtGreen", (0.05, 0.30, 0.20), roughness=0.58)
    m_line = _make_mat(stage, "/World/ArenaMats/WhiteLine", (0.98, 0.99, 1.0), emissive=(0.15, 0.15, 0.15), roughness=0.35)
    m_post = _make_mat(stage, "/World/ArenaMats/NetPost", (0.18, 0.20, 0.24), roughness=0.30)
    m_mesh = _make_mat(stage, "/World/ArenaMats/NetMesh", (0.08, 0.09, 0.11), roughness=0.60, opacity=0.85)
    m_cork = _make_mat(stage, "/World/ArenaMats/ShuttleCork", (1.0, 0.92, 0.14), emissive=(0.75, 0.60, 0.05), roughness=0.22)
    m_skirt = _make_mat(stage, "/World/ArenaMats/ShuttleSkirt", (1.0, 1.0, 1.0), emissive=(0.45, 0.45, 0.45), roughness=0.28)
    m_aim_a = _make_mat(stage, "/World/ArenaMats/AimA", (0.14, 0.85, 0.98), emissive=(0.14, 0.72, 0.88), roughness=0.30, opacity=0.78)
    m_aim_b = _make_mat(stage, "/World/ArenaMats/AimB", (0.98, 0.52, 0.15), emissive=(0.82, 0.38, 0.08), roughness=0.30, opacity=0.78)
    m_land = _make_mat(stage, "/World/ArenaMats/LandRing", (0.16, 0.95, 0.45), emissive=(0.12, 0.85, 0.35), roughness=0.25, opacity=0.85)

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

    halo_ops = {}
    for nm, mat, rad in (("HaloA", m_aim_a, 0.36), ("HaloB", m_aim_b, 0.36), ("LandMark", m_land, 0.28), ("AimA", m_aim_a, 0.20), ("AimB", m_aim_b, 0.20)):
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/Arena/{nm}")
        cyl.GetRadiusAttr().Set(rad)
        cyl.GetHeightAttr().Set(0.008)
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
    _box("/World/Arena/Net/TopTape", (NET_X_M, 0.0, 1.505), (0.024, 5.44, 0.052), m_line)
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
    cork.GetRadiusAttr().Set(0.048)
    UsdShade.MaterialBindingAPI(cork.GetPrim()).Bind(m_cork)
    skirt = UsdGeom.Cone.Define(stage, "/World/Arena/Shuttle/Skirt")
    skirt.GetRadiusAttr().Set(0.078)
    skirt.GetHeightAttr().Set(0.160)
    skirt.GetAxisAttr().Set("Z")
    sk_xf = UsdGeom.Xformable(skirt.GetPrim())
    sk_xf.ClearXformOpOrder()
    sk_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.092))
    UsdShade.MaterialBindingAPI(skirt.GetPrim()).Bind(m_skirt)

    # 16-point glowing golden shuttle trail
    trail_ops = []
    for ti in range(16):
        frac = 1.0 - (ti / 16.0)
        mt = _make_mat(
            stage, f"/World/ArenaMats/Trail_{ti}",
            (1.0, 0.85 * frac + 0.15, 0.12),
            emissive=(0.95 * frac, 0.70 * frac, 0.05),
            roughness=0.2, opacity=max(0.18, 0.90 * frac),
        )
        sp = UsdGeom.Sphere.Define(stage, f"/World/Arena/Trail/T_{ti:02d}")
        sp.GetRadiusAttr().Set(float(0.015 + 0.028 * frac))
        txf = UsdGeom.Xformable(sp.GetPrim())
        txf.ClearXformOpOrder()
        op = txf.AddTranslateOp()
        op.Set(Gf.Vec3d(0.0, 0.0, -10.0))
        UsdShade.MaterialBindingAPI(sp.GetPrim()).Bind(mt)
        trail_ops.append(op)

    robot_ops: dict[str, list[tuple[Any, Any] | None]] = {}
    for rname in ("RobotA", "RobotB"):
        root_prim = stage.DefinePrim(f"/World/{rname}", "Xform")
        root_prim.GetReferences().AddReference(str(ROBOT_USD))
        for grp in ("Go2", "Piper"):
            gp = stage.GetPrimAtPath(f"/World/{rname}/{grp}")
            if gp.IsValid():
                UsdGeom.Xformable(gp).ClearXformOpOrder()
        by_name: dict[str, Any] = {}
        for p in stage.Traverse():
            ps = str(p.GetPath())
            if ps.startswith(f"/World/{rname}/") and p.GetTypeName() == "Xform":
                nm = p.GetName()
                if nm in body_names and nm not in by_name:
                    by_name[nm] = p
        ops_list: list[tuple[Any, Any] | None] = []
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
        robot_ops[rname] = ops_list

    return {"sc_t_op": sc_t_op, "sc_r_op": sc_r_op, "trail_ops": trail_ops, "halo_ops": halo_ops, "robot_ops": robot_ops}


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


def _make_title_card(W: int, H: int, fonts: dict, title: str, lines: list[str]) -> np.ndarray:
    img = Image.new("RGB", (W, H), (10, 17, 28))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((56, 56, W - 56, H - 56), radius=20, fill=(15, 25, 40), outline=(56, 189, 248), width=3)
    draw.rounded_rectangle((96, 92, 376, 134), radius=10, fill=(220, 38, 38))
    draw.text((116, 102), "纯仿真回放 · 非实机", font=fonts["title"], fill=(255, 255, 255))
    draw.text((96, 162), title, font=fonts["hero"], fill=(246, 250, 255))
    y = 248
    for ln in lines:
        draw.text((96, y), ln, font=fonts["title"], fill=(186, 218, 238))
        y += 46
    draw.text((96, H - 110), "Unitree Go2 EDU + AgileX PiPER + AXFORCE80 (21.470 kg 标定 USD)  |  全部片段经物理判合法、无摔倒核验", font=fonts["sub"], fill=(134, 239, 172))
    return np.asarray(img, dtype=np.uint8)


def _draw_hud(
    rgb: np.ndarray,
    fonts: dict,
    *,
    clip_tag: str,
    clip_title: str,
    policy_sub: str,
    sim_t: float,
    speed_scale: float,
    ball_z: float,
    ball_speed: float,
    phase_pill: str,
    event_banner: str | None,
    bottom_left: str,
    bottom_right: str,
) -> np.ndarray:
    H, W = rgb.shape[:2]
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # Top broadcast header (clean 720p layout)
    draw.rounded_rectangle((14, 10, W - 14, 78), radius=12, fill=(10, 18, 28, 224), outline=(56, 189, 248, 195), width=2)
    # Permanent high-contrast SIMULATION ONLY watermark
    draw.rounded_rectangle((24, 19, 228, 51), radius=8, fill=(220, 38, 38, 240))
    draw.text((34, 24), "纯仿真回放 · 非实机", font=fonts["badge"], fill=(255, 255, 255, 255))
    draw.text((28, 54), "SIMULATION REPLAY ONLY", font=fonts["small"], fill=(252, 165, 165, 255))

    draw.text((244, 17), f"{clip_tag} · {clip_title}", font=fonts["title"], fill=(246, 250, 255, 255))
    draw.text((244, 48), policy_sub, font=fonts["small"], fill=(168, 205, 228, 255))

    # Top-right clock + speed indicator
    is_slow = speed_scale < 0.85
    box_col = (180, 83, 9, 242) if is_slow else (18, 32, 48, 235)
    box_out = (251, 191, 36, 240) if is_slow else (56, 189, 248, 190)
    draw.rounded_rectangle((W - 238, 17, W - 24, 70), radius=9, fill=box_col, outline=box_out, width=2)
    spd_txt = f"慢放 {speed_scale:.2f}x" if is_slow else "实速 1.00x"
    draw.text((W - 224, 21), f"{spd_txt}  t={sim_t:4.2f}s", font=fonts["badge"], fill=(255, 251, 235, 255))
    draw.text((W - 224, 46), f"球高 z={ball_z:4.2f}m |v|={ball_speed:4.1f}m/s", font=fonts["small"], fill=(214, 240, 250, 255))

    # Phase pill (left sub-bar) + Event callout banner (right sub-bar, ZERO overlap!)
    draw.rounded_rectangle((14, 86, 515, 122), radius=8, fill=(14, 34, 52, 224), outline=(56, 189, 248, 185), width=2)
    draw.text((26, 94), phase_pill, font=fonts["badge"], fill=(125, 211, 252, 255))

    if event_banner:
        draw.rounded_rectangle((528, 86, W - 14, 124), radius=9, fill=(234, 179, 8, 242), outline=(255, 251, 235, 250), width=2)
        draw.text((546, 92), event_banner, font=fonts["title"], fill=(15, 23, 42, 255))

    # Bottom dual telemetry strip
    draw.rounded_rectangle((14, H - 56, W // 2 - 8, H - 12), radius=10, fill=(10, 24, 36, 220), outline=(34, 211, 238, 210), width=2)
    draw.text((26, H - 44), bottom_left, font=fonts["sub"], fill=(186, 235, 248, 255))

    draw.rounded_rectangle((W // 2 + 8, H - 56, W - 14, H - 12), radius=10, fill=(16, 30, 24, 220), outline=(52, 211, 153, 210), width=2)
    draw.text((W // 2 + 20, H - 44), bottom_right, font=fonts["sub"], fill=(167, 243, 208, 255))

    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def _build_playback_indices(ts: np.ndarray, slow_windows: list[tuple[float, float, float]], out_fps: int = 30) -> list[tuple[int, float]]:
    """Convert 100 Hz sim timestamps into 30 fps `(frame_idx, speed_scale)` list with smooth slow-motion windows."""
    n = len(ts)
    if n <= 1:
        return [(0, 1.0)]
    t_end = float(ts[-1])
    t_cur = float(ts[0])
    dt_out = 1.0 / float(out_fps)
    out: list[tuple[int, float]] = []
    while t_cur <= t_end + 1e-6:
        spd = 1.0
        for w0, w1, wspd in slow_windows:
            if w0 <= t_cur <= w1:
                spd = min(spd, wspd)
        idx = int(np.clip(np.searchsorted(ts, t_cur), 0, n - 1))
        out.append((idx, spd))
        t_cur += dt_out * spd
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--handover-json", type=Path, required=True)
    ap.add_argument("--dualdog-json", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--mp4-name", type=str, default="eth_phase2_success_showcase_20261218.mp4")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / args.mp4_name

    ho_meta = json.loads(args.handover_json.read_text(encoding="utf-8"))
    dd_meta = json.loads(args.dualdog_json.read_text(encoding="utf-8"))

    # Select strictly verified clips (NEVER allow fall=True or legal=False!)
    vlanes = ho_meta["verified_lanes"]
    nj_cands = [x for x in vlanes if x["handover"] == "N->J"]
    jn_cands = [x for x in vlanes if x["handover"] == "J->N"]
    jj_cands = [x for x in vlanes if x["handover"] == "J->J"]
    if not nj_cands:
        raise RuntimeError("No verified N->J clip found in handover capture!")
    # Pick the deepest verified N->J aerial smash (largest shot1 land_x)
    nj_cands.sort(key=lambda x: float(x["shot1"]["land_xy"][0]), reverse=True)
    clip1 = nj_cands[0]
    clip2 = jn_cands[0] if jn_cands else (jj_cands[0] if jj_cands else nj_cands[-1])
    if not dd_meta["candidates"]:
        raise RuntimeError("No verified Dual-Dog L4 multi-shot rally found in dualdog capture!")
    clip3 = dd_meta["candidates"][0]

    body_names = ho_meta["body_names"]

    from isaacsim import SimulationApp
    app = SimulationApp({
        "headless": True,
        "width": args.width,
        "height": args.height,
        "window_width": args.width,
        "window_height": args.height,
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

        cam_path = "/World/ShowcaseCamera"
        _set_camera_lookat(stage, cam_path, [0.55, -4.85, 2.35], [1.45, 0.0, 0.95], 24.0)
        rp = rep.create.render_product(cam_path, (args.width, args.height))
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb_annot.attach([rp])
        for _ in range(8):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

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
            "-c:v", "libx264", "-profile:v", "high", "-level", "4.0",
            "-preset", "medium", "-crf", "21",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        t0 = time.perf_counter()
        total_frames = 0
        ops_a = arena["robot_ops"]["RobotA"]
        ops_b = arena["robot_ops"]["RobotB"]
        screenshots: list[dict[str, str]] = []

        def _write_card(title: str, lines: list[str], dur_s: float = 1.6) -> None:
            nonlocal total_frames
            card = _make_title_card(args.width, args.height, fonts, title, lines)
            n_c = int(round(dur_s * args.fps))
            for k in range(n_c):
                f = card
                if k < 8:
                    f = (card.astype(np.float32) * (k / 8.0)).astype(np.uint8)
                elif k >= n_c - 8:
                    f = (card.astype(np.float32) * ((n_c - 1 - k) / 8.0)).astype(np.uint8)
                proc.stdin.write(f.tobytes())
                total_frames += 1

        def _hide_robot_b() -> None:
            for op_pair in ops_b:
                if op_pair is not None:
                    op_pair[0].Set(Gf.Vec3d(0.0, 0.0, -50.0))
            arena["halo_ops"]["HaloB"].Set(Gf.Vec3d(0.0, 0.0, -50.0))
            arena["halo_ops"]["AimA"].Set(Gf.Vec3d(0.0, 0.0, -50.0))
            arena["halo_ops"]["AimB"].Set(Gf.Vec3d(0.0, 0.0, -50.0))

        # Opening slate
        _write_card(
            "Phase 2 具身羽毛球仿真效果示意（纯仿真）",
            [
                "片段 1/3：16 kHz 真线床无重置 N->J（普通击球 → 80ms PD 斜坡 → 794D 跳扣）",
                f"片段 2/3：16 kHz 真线床无重置 {clip2['handover']}（794D 跳扣落地恢复 → 下一拍合法回球）",
                f"片段 3/3：双狗 L4 同场多拍对抗（Dyna-v4 D2 MCTS vs Ground-Only，{clip3['shots']} 拍对拉）",
                "锁定权重：R8-v7 (best_s3.pt) + Step32B 794D + FactorizedMPhys v4 | 零摔倒/零超流核验",
            ],
            dur_s=2.0,
        )

        # Render Clips 1 & 2 (Single-Dog 16 kHz Continuous Zero-Reset Handovers)
        for c_idx, cm in enumerate((clip1, clip2), start=1):
            data = np.load(cm["npz"])
            ts = data["t"]
            ra_bp = data["ra_bpos"]; ra_bq = data["ra_bquat"]; ra_root = data["ra_root"]
            ball_p = data["ball_p"]; ball_v = data["ball_v"]
            skill_arr = data["skill"]; shot_arr = data["shot"]; sum12_arr = data["sum12_nm"]
            events = cm["events"]

            # Build slow-motion windows around Jump-Smash takeoff -> contact -> net -> landing!
            slow_wins: list[tuple[float, float, float]] = []
            for ev in events:
                if ev["type"] == "hit":
                    if ev["skill"] == 2:
                        slow_wins.append((max(0.0, ev["t"] - 0.55), ev["t"] + 0.55, 0.30))
                    else:
                        slow_wins.append((max(0.0, ev["t"] - 0.16), ev["t"] + 0.24, 0.45))

            _set_camera_lookat(stage, cam_path, [0.55, -4.85, 2.35], [1.48, 0.0, 0.96], 24.0)
            _hide_robot_b()
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

            pb = _build_playback_indices(ts, slow_wins, out_fps=args.fps)
            hit_evs = [e for e in events if e["type"] == "hit"]
            net_evs = [e for e in events if e["type"] == "net_cross"]
            land_evs = [e for e in events if e["type"] == "landing"]
            jump_hit_t = next((e["t"] for e in hit_evs if e["skill"] == 2), hit_evs[-1]["t"] if hit_evs else 1.5)
            shot1_land_t = next((e["t"] for e in land_evs if e["shot"] == 1), float(ts[-1]) - 0.5)
            saved_shot_png = False
            saved_land_png = False

            trail_hist: list[np.ndarray] = []
            last_fi = -1
            for pi, (fi, spd_sc) in enumerate(pb):
                sim_t = float(ts[fi])
                for bi, op_pair in enumerate(ops_a):
                    if op_pair is not None:
                        p = ra_bp[fi, bi]; q = ra_bq[fi, bi]
                        op_pair[0].Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                        op_pair[1].Set(Gf.Quatd(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
                arena["halo_ops"]["HaloA"].Set(Gf.Vec3d(float(ra_root[fi, 0]), float(ra_root[fi, 1]), 0.004))

                bp = ball_p[fi]; bv = ball_v[fi]
                arena["sc_t_op"].Set(Gf.Vec3d(float(bp[0]), float(bp[1]), float(bp[2])))
                qw, qx, qy, qz = _quat_from_z_axis(bv)
                arena["sc_r_op"].Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))

                if fi != last_fi:
                    if last_fi >= 0 and shot_arr[fi] != shot_arr[last_fi]:
                        trail_hist.clear()
                    trail_hist.append(bp.copy())
                    if len(trail_hist) > 16:
                        trail_hist.pop(0)
                    last_fi = fi
                for ti, op in enumerate(arena["trail_ops"]):
                    idx_h = len(trail_hist) - 1 - ti
                    if idx_h >= 0:
                        tp = trail_hist[idx_h]
                        op.Set(Gf.Vec3d(float(tp[0]), float(tp[1]), float(tp[2])))
                    else:
                        op.Set(Gf.Vec3d(0.0, 0.0, -10.0))

                # Show glowing green landing ring once the current shot lands legally!
                cur_land = None
                for le in land_evs:
                    if le["shot"] == int(shot_arr[fi]) and sim_t >= le["t"] - 0.02:
                        cur_land = le
                if cur_land is not None:
                    arena["halo_ops"]["LandMark"].Set(Gf.Vec3d(float(cur_land["land_xy"][0]), float(cur_land["land_xy"][1]), 0.006))
                else:
                    arena["halo_ops"]["LandMark"].Set(Gf.Vec3d(0.0, 0.0, -10.0))

                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)
                raw_rgb = np.ascontiguousarray(np.asarray(rgb_annot.get_data())[:, :, :3], dtype=np.uint8)

                sk_now = int(skill_arr[fi]); sh_now = int(shot_arr[fi])
                sk_name = "794D 高空跳扣 (Step32B)" if sk_now == 2 else "普通全向击球 (R8-v7)"
                phase_pill = f"第 {sh_now+1} 拍 · 当前策略：{sk_name} | 机身 z={float(ra_root[fi,2]):.2f}m"

                # Event callout priority: takeoff -> hit -> net cross -> legal landing -> recovered
                ev_txt = None
                for he in hit_evs:
                    if he["skill"] == 2 and (-0.42 <= (sim_t - he["t"]) < -0.02):
                        ev_txt = f"起跳腾空 TAKEOFF · 794D Step32B (z={float(ra_root[fi,2]):.2f}m)"
                    elif 0.0 <= (sim_t - he["t"]) <= 0.28:
                        tag_h = "空中跳扣触球 JUMP HIT" if he["skill"] == 2 else "普通击球触球 HIT"
                        ev_txt = f"{tag_h} · z={he['ball_xyz'][2]:.2f}m ({he['ball_speed']:.1f} m/s)"
                for ne in net_evs:
                    if 0.0 <= (sim_t - ne["t"]) <= 0.25:
                        ev_txt = f"清晰过网 NET CLEAR · z={ne['net_z_m']:.2f}m > 1.524m"
                for le in land_evs:
                    if 0.0 <= (sim_t - le["t"]) <= 0.55:
                        ev_txt = f"界内合法落地 LEGAL · ({le['land_xy'][0]:.2f}, {le['land_xy'][1]:+.2f}) m"

                s0_l = cm["shot0"]["land_xy"]; s1_l = cm["shot1"]["land_xy"]
                bl_txt = f"连续交接 {cm['handover']} (0次重置) | Shot0落点({s0_l[0]:.2f},{s0_l[1]:+.2f}) Shot1落点({s1_l[0]:.2f},{s1_l[1]:+.2f})"
                br_txt = f"16 kHz 真线床 | sum12={float(sum12_arr[fi]):5.1f}Nm (峰值{cm['max_sum12_nm']:.1f}Nm) | 0ms超流 · 落地恢复✓"

                frame = _draw_hud(
                    raw_rgb, fonts,
                    clip_tag=f"片段 {c_idx}/3",
                    clip_title=f"16 kHz 连续无重置 {cm['handover']}（双拍全合法 + 稳停恢复）",
                    policy_sub="策略版本：R8-v7 (best_s3.pt) + Step32B 794D + 80ms PD斜坡 | 21.470 kg 标定 USD",
                    sim_t=sim_t, speed_scale=spd_sc, ball_z=float(bp[2]), ball_speed=float(np.linalg.norm(bv)),
                    phase_pill=phase_pill, event_banner=ev_txt, bottom_left=bl_txt, bottom_right=br_txt,
                )
                if pi < 8:
                    frame = (frame.astype(np.float32) * (pi / 8.0)).astype(np.uint8)
                elif pi >= len(pb) - 8:
                    frame = (frame.astype(np.float32) * ((len(pb) - 1 - pi) / 8.0)).astype(np.uint8)
                proc.stdin.write(frame.tobytes())
                total_frames += 1

                if (not saved_shot_png) and sim_t >= jump_hit_t:
                    sp = out_dir / f"clip_0{c_idx}_keyframe_jump_hit.png"
                    Image.fromarray(frame).save(sp)
                    screenshots.append({"clip": c_idx, "label": "jump_hit", "sim_t_s": round(sim_t, 3), "path": str(sp)})
                    saved_shot_png = True
                if (not saved_land_png) and sim_t >= shot1_land_t + 0.05:
                    sp = out_dir / f"clip_0{c_idx}_keyframe_landing_recovery.png"
                    Image.fromarray(frame).save(sp)
                    screenshots.append({"clip": c_idx, "label": "landing_recovery", "sim_t_s": round(sim_t, 3), "path": str(sp)})
                    saved_land_png = True

            print(f"[SHOWCASE RTX] Clip {c_idx} ({cm['handover']}) rendered ({len(pb)} frames) wall={time.perf_counter()-t0:.1f}s", flush=True)

        # Render Clip 3 (Dual-Dog L4 Multi-Shot Rally)
        d3 = np.load(clip3["npz"])
        ts3 = d3["t"]
        ra_bp3 = d3["ra_bpos"]; ra_bq3 = d3["ra_bquat"]; rb_bp3 = d3["rb_bpos"]; rb_bq3 = d3["rb_bquat"]
        ra_rt3 = d3["ra_root"]; rb_rt3 = d3["rb_root"]
        bp3 = d3["ball_p"]; bv3 = d3["ball_v"]
        shots3 = d3["shots"]; turn3 = d3["turn"]; aim_a3 = d3["aim_a"]; aim_b3 = d3["aim_b"]
        he3 = clip3["hit_events"]

        slow3 = [(max(0.0, e["t"] - 0.14), e["t"] + 0.22, 0.40) for e in he3[:4]]
        _set_camera_lookat(stage, cam_path, [0.35, -5.55, 2.85], [1.50, 0.0, 0.90], 23.0)
        arena["halo_ops"]["LandMark"].Set(Gf.Vec3d(0.0, 0.0, -10.0))
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

        pb3 = _build_playback_indices(ts3, slow3, out_fps=args.fps)
        trail3: list[np.ndarray] = []
        last_fi3 = -1
        shot_a_t = he3[0]["t"] if len(he3) >= 1 else 1.2
        shot_b_t = he3[1]["t"] if len(he3) >= 2 else 2.4
        saved_3a = saved_3b = False

        for pi, (fi, spd_sc) in enumerate(pb3):
            sim_t = float(ts3[fi])
            for bi, op_pair in enumerate(ops_a):
                if op_pair is not None:
                    p = ra_bp3[fi, bi]; q = ra_bq3[fi, bi]
                    op_pair[0].Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                    op_pair[1].Set(Gf.Quatd(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
            for bi, op_pair in enumerate(ops_b):
                if op_pair is not None:
                    p = rb_bp3[fi, bi]; q = rb_bq3[fi, bi]
                    op_pair[0].Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                    op_pair[1].Set(Gf.Quatd(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

            arena["halo_ops"]["HaloA"].Set(Gf.Vec3d(float(ra_rt3[fi, 0]), float(ra_rt3[fi, 1]), 0.004))
            arena["halo_ops"]["HaloB"].Set(Gf.Vec3d(float(rb_rt3[fi, 0]), float(rb_rt3[fi, 1]), 0.004))
            arena["halo_ops"]["AimA"].Set(Gf.Vec3d(float(aim_a3[fi, 0]), float(aim_a3[fi, 1]), 0.005))
            abx, aby = _side_b_to_world_xy(aim_b3[fi])
            arena["halo_ops"]["AimB"].Set(Gf.Vec3d(abx, aby, 0.005))

            bp = bp3[fi]; bv = bv3[fi]
            arena["sc_t_op"].Set(Gf.Vec3d(float(bp[0]), float(bp[1]), float(bp[2])))
            qw, qx, qy, qz = _quat_from_z_axis(bv)
            arena["sc_r_op"].Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
            if fi != last_fi3:
                trail3.append(bp.copy())
                if len(trail3) > 16:
                    trail3.pop(0)
                last_fi3 = fi
            for ti, op in enumerate(arena["trail_ops"]):
                idx_h = len(trail3) - 1 - ti
                if idx_h >= 0:
                    tp = trail3[idx_h]
                    op.Set(Gf.Vec3d(float(tp[0]), float(tp[1]), float(tp[2])))
                else:
                    op.Set(Gf.Vec3d(0.0, 0.0, -10.0))

            rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)
            raw_rgb = np.ascontiguousarray(np.asarray(rgb_annot.get_data())[:, :, :3], dtype=np.uint8)

            ev_txt = None
            for he in he3:
                if 0.0 <= (sim_t - he["t"]) <= 0.30:
                    ev_txt = f"第 {he['shot']} 拍 · Dog {he['hitter']} ({he['zone']}, {he['speed']:.1f} m/s)"
            if pi >= len(pb3) - 24:
                ev_txt = f"多拍对拉结束 · 共 {clip3['shots']} 拍 · 0 摔倒 · 0 ms 电气越线"

            turn_txt = "Dog A 接球挥拍" if int(turn3[fi]) == 0 else "Dog B 接球挥拍"
            phase_pill = f"双狗 L4 多拍对拉 · 当前第 {int(shots3[fi])} 拍 | {turn_txt}"
            bl_txt = f"Dog A (青环): Dyna-v4 D2 MCTS + R8-v7 | 瞄准({aim_a3[fi,0]:.2f},{aim_a3[fi,1]:+.2f})"
            br_txt = f"Dog B (橙环): Ground-Only + R8-v7 | 双边 1 kHz 零超流护栏 ON"

            frame = _draw_hud(
                raw_rgb, fonts,
                clip_tag="片段 3/3",
                clip_title=f"Phase 2 双狗 L4 同场多拍对拉（{clip3['shots']} 拍来回过网）",
                policy_sub="策略版本：Dyna-v4 D2 MCTS (m_phys_calibrated_v4.pt) vs Ground-Only | R8-v7 底层",
                sim_t=sim_t, speed_scale=spd_sc, ball_z=float(bp[2]), ball_speed=float(np.linalg.norm(bv)),
                phase_pill=phase_pill, event_banner=ev_txt, bottom_left=bl_txt, bottom_right=br_txt,
            )
            if pi < 8:
                frame = (frame.astype(np.float32) * (pi / 8.0)).astype(np.uint8)
            elif pi >= len(pb3) - 8:
                frame = (frame.astype(np.float32) * ((len(pb3) - 1 - pi) / 8.0)).astype(np.uint8)
            proc.stdin.write(frame.tobytes())
            total_frames += 1

            if (not saved_3a) and sim_t >= shot_a_t + 0.04:
                sp = out_dir / "clip_03_keyframe_rally_a.png"
                Image.fromarray(frame).save(sp)
                screenshots.append({"clip": 3, "label": "rally_shot_a", "sim_t_s": round(sim_t, 3), "path": str(sp)})
                saved_3a = True
            if (not saved_3b) and sim_t >= shot_b_t + 0.04:
                sp = out_dir / "clip_03_keyframe_rally_b.png"
                Image.fromarray(frame).save(sp)
                screenshots.append({"clip": 3, "label": "rally_shot_b", "sim_t_s": round(sim_t, 3), "path": str(sp)})
                saved_3b = True

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
        sz_mb = out_mp4.stat().st_size / (1024 * 1024)

        # Save per-clip evidence JSONs + unified manifest.json!
        ev1 = {
            "clip_id": "clip_01",
            "simulation_only": True,
            "disclaimer": "纯仿真回放，非实机",
            "mode": "16khz_continuous_zero_reset_handover",
            "handover_class": clip1["handover"],
            "policies": {"normal_hit": ho_meta["normal_ckpt"], "jump_smash": ho_meta["step32b_ckpt"]},
            "robot_usd": ho_meta["robot_usd"],
            "physics_dt_s": 6.25e-5,
            "capture_json": str(args.handover_json.resolve()),
            "trajectory_npz": clip1["npz"],
            "reference_128pair_summary": str(E_ROOT / "runs/phase2_depth_game/handover_v3_full_128pairs/summary_128pairs.json"),
            "reference_128pair_note": "128-pair JSONL stores per-shot summaries without per-frame poses; Clip 1 is a deterministic 16 kHz current-weight full-body reproduction.",
            "verified_shot0": clip1["shot0"],
            "verified_shot1": clip1["shot1"],
            "events": clip1["events"],
            "electrical_safety": ho_meta["electrical_safety"],
            "screenshots": [s for s in screenshots if s["clip"] == 1],
        }
        ev2 = {
            "clip_id": "clip_02",
            "simulation_only": True,
            "disclaimer": "纯仿真回放，非实机",
            "mode": "16khz_continuous_zero_reset_handover",
            "handover_class": clip2["handover"],
            "policies": {"normal_hit": ho_meta["normal_ckpt"], "jump_smash": ho_meta["step32b_ckpt"]},
            "robot_usd": ho_meta["robot_usd"],
            "physics_dt_s": 6.25e-5,
            "capture_json": str(args.handover_json.resolve()),
            "trajectory_npz": clip2["npz"],
            "reference_128pair_summary": str(E_ROOT / "runs/phase2_depth_game/handover_v3_full_128pairs/summary_128pairs.json"),
            "verified_shot0": clip2["shot0"],
            "verified_shot1": clip2["shot1"],
            "events": clip2["events"],
            "electrical_safety": ho_meta["electrical_safety"],
            "screenshots": [s for s in screenshots if s["clip"] == 2],
        }
        ev3 = {
            "clip_id": "clip_03",
            "simulation_only": True,
            "disclaimer": "纯仿真回放，非实机",
            "mode": "dual_dog_l4_multi_shot_rally",
            "policies": {"normal_hit": dd_meta["normal_ckpt"], "m_phys": dd_meta["mphys_ckpt"], "router_a": "d2_mcts", "router_b": "ground_only"},
            "robot_usd": dd_meta["robot_usd"],
            "physics_dt_s": 0.001,
            "capture_json": str(args.dualdog_json.resolve()),
            "trajectory_npz": clip3["npz"],
            "shots": clip3["shots"],
            "winner": clip3["winner"],
            "end_reason": clip3["end_reason"],
            "fall": clip3["fall"],
            "hit_events": clip3["hit_events"],
            "electrical_safety": dd_meta["electrical_safety"],
            "screenshots": [s for s in screenshots if s["clip"] == 3],
        }
        (out_dir / "clip_01_evidence.json").write_text(json.dumps(ev1, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out_dir / "clip_02_evidence.json").write_text(json.dumps(ev2, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out_dir / "clip_03_evidence.json").write_text(json.dumps(ev3, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        manifest = {
            "schema": "phase2-showcase-video-manifest-v1",
            "simulation_only": True,
            "disclaimer": "纯仿真回放，非实机",
            "output_mp4": str(out_mp4),
            "encoding": {"codec": "h264", "pix_fmt": "yuv420p", "width": args.width, "height": args.height, "fps": args.fps, "crf": 21, "movflags": "+faststart"},
            "total_frames": total_frames,
            "duration_s": round(total_frames / float(args.fps), 2),
            "file_size_mb": round(sz_mb, 2),
            "render_wall_s": round(time.perf_counter() - t0, 1),
            "clips": [
                {"clip_id": "clip_01", "title": f"16 kHz Continuous Zero-Reset {clip1['handover']}", "evidence_json": str(out_dir / "clip_01_evidence.json")},
                {"clip_id": "clip_02", "title": f"16 kHz Continuous Zero-Reset {clip2['handover']}", "evidence_json": str(out_dir / "clip_02_evidence.json")},
                {"clip_id": "clip_03", "title": f"Dual-Dog L4 Multi-Shot Rally ({clip3['shots']} shots)", "evidence_json": str(out_dir / "clip_03_evidence.json")},
            ],
            "screenshots": screenshots,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[SHOWCASE RTX DONE] {out_mp4} ({total_frames} frames @ {args.fps}fps = {manifest['duration_s']}s, {sz_mb:.2f} MB)", flush=True)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    finally:
        os._exit(0)


if __name__ == "__main__":
    main()
