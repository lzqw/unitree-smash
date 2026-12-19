#!/usr/bin/env python3
"""Pure Clean 1080p 50fps Isaac Sim RTX Renderer (ZERO Text / HUD / Watermark / Audio).

Renders `/home/autodrive/LZQW/experiments/eth_normal_hit/runs/phase2_depth_game/videos/eth_clean_highlights_1080p_v2.mp4`
via atomic rename from `.tmp.mp4` using ONLY genuine verified 100 Hz trajectories:
  1. Verified 16 kHz Legal Jump-Smash (takeoff -> aerial hit -> net clear -> legal landing -> landing recovery)
  2. Verified 16 kHz Ground Normal-Hit Return (approach -> contact -> net clear -> legal landing)
  3. Verified Dual-Dog L4 Decisive Multi-Shot Rally (exact `final_dyna_v4_d2_vs_ground_only_128` Batch 0,
     with full 1.20 s post-landing tail showing final crossing, landing, losing robot miss, and rally end).

Strictly NO text, subtitles, title cards, HUD, numbers, watermarks, logos, or audio.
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
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

NET_X_M = 1.50
ROBOT_USD = E_ROOT / "assets/Go2_Piper_measured_calibrated.usda"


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


def _build_clean_arena(stage, body_names: list[str]) -> dict[str, Any]:
    """Pure clean studio-lit badminton court + 3D net + feathered shuttle + subtle trail + TWO robots (NO floor disks/HUD!)."""
    from pxr import Gf, UsdGeom, UsdLux, UsdShade

    dome = UsdLux.DomeLight.Define(stage, "/World/ArenaLights/Dome")
    dome.CreateIntensityAttr(420.0)
    dome.CreateColorAttr(Gf.Vec3f(0.94, 0.97, 1.0))

    sun = UsdLux.DistantLight.Define(stage, "/World/ArenaLights/Sun")
    sun.CreateIntensityAttr(1650.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.93))
    sun.CreateAngleAttr(1.6)
    sxf = UsdGeom.Xformable(sun.GetPrim())
    sxf.ClearXformOpOrder()
    sxf.AddRotateXYZOp().Set(Gf.Vec3f(46.0, 24.0, -34.0))

    m_surround = _make_mat(stage, "/World/ArenaMats/Surround", (0.10, 0.13, 0.18), roughness=0.72)
    m_court = _make_mat(stage, "/World/ArenaMats/CourtGreen", (0.05, 0.31, 0.21), roughness=0.56)
    m_line = _make_mat(stage, "/World/ArenaMats/WhiteLine", (0.98, 0.99, 1.0), emissive=(0.14, 0.14, 0.14), roughness=0.35)
    m_post = _make_mat(stage, "/World/ArenaMats/NetPost", (0.18, 0.20, 0.24), roughness=0.28)
    m_mesh = _make_mat(stage, "/World/ArenaMats/NetMesh", (0.08, 0.09, 0.11), roughness=0.58, opacity=0.86)
    m_cork = _make_mat(stage, "/World/ArenaMats/ShuttleCork", (1.0, 0.92, 0.16), emissive=(0.70, 0.56, 0.05), roughness=0.22)
    m_skirt = _make_mat(stage, "/World/ArenaMats/ShuttleSkirt", (1.0, 1.0, 1.0), emissive=(0.42, 0.42, 0.42), roughness=0.28)

    def _box(path, pos, size, mat):
        c = UsdGeom.Cube.Define(stage, path)
        c.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(c.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI(c.GetPrim()).Bind(mat)
        return c

    _box("/World/Arena/SurroundFloor", (1.50, 0.0, -0.015), (44.0, 34.0, 0.02), m_surround)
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

    # 3D Shuttlecock
    sc_root = UsdGeom.Xform.Define(stage, "/World/Arena/Shuttle")
    sc_xf = UsdGeom.Xformable(sc_root.GetPrim())
    sc_xf.ClearXformOpOrder()
    sc_t_op = sc_xf.AddTranslateOp()
    sc_r_op = sc_xf.AddOrientOp()
    cork = UsdGeom.Sphere.Define(stage, "/World/Arena/Shuttle/Cork")
    cork.GetRadiusAttr().Set(0.044)
    UsdShade.MaterialBindingAPI(cork.GetPrim()).Bind(m_cork)
    skirt = UsdGeom.Cone.Define(stage, "/World/Arena/Shuttle/Skirt")
    skirt.GetRadiusAttr().Set(0.072)
    skirt.GetHeightAttr().Set(0.150)
    skirt.GetAxisAttr().Set("Z")
    sk_xf = UsdGeom.Xformable(skirt.GetPrim())
    sk_xf.ClearXformOpOrder()
    sk_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.088))
    UsdShade.MaterialBindingAPI(skirt.GetPrim()).Bind(m_skirt)

    # Subtle 14-point aerodynamic shuttlecock flight trail (fades smoothly to zero when stationary on floor)
    trail_ops = []
    for ti in range(14):
        frac = 1.0 - (ti / 14.0)
        mt = _make_mat(
            stage, f"/World/ArenaMats/Trail_{ti}",
            (1.0, 0.88 * frac + 0.12, 0.20),
            emissive=(0.82 * frac, 0.64 * frac, 0.08),
            roughness=0.22, opacity=max(0.12, 0.78 * frac),
        )
        sp = UsdGeom.Sphere.Define(stage, f"/World/Arena/Trail/T_{ti:02d}")
        sp.GetRadiusAttr().Set(float(0.011 + 0.020 * frac))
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

    return {"sc_t_op": sc_t_op, "sc_r_op": sc_r_op, "trail_ops": trail_ops, "robot_ops": robot_ops}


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


def _sample_indices_50fps(ts: np.ndarray, t_start: float, t_end: float, slow_windows: list[tuple[float, float, float]], fps: int = 50) -> list[int]:
    """Generate native 100 Hz indices for silky-smooth 50 fps playback (1.0x = step 2, 0.50x = step 1!)."""
    out: list[int] = []
    t_cur = float(t_start)
    dt_out = 1.0 / float(fps)
    n = len(ts)
    while t_cur <= t_end + 1e-6:
        spd = 1.0
        for w0, w1, ws in slow_windows:
            if w0 <= t_cur <= w1:
                spd = min(spd, ws)
        idx = int(np.clip(np.searchsorted(ts, t_cur), 0, n - 1))
        out.append(idx)
        t_cur += dt_out * spd
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--handover-json", type=Path, required=True)
    ap.add_argument("--dualdog-json", type=Path, required=True)
    ap.add_argument("--output-mp4", type=Path, required=True)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=50)
    args = ap.parse_args()

    out_mp4 = args.output_mp4.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    meta_dir = args.meta_dir.resolve()
    meta_dir.mkdir(parents=True, exist_ok=True)

    ho_meta = json.loads(args.handover_json.read_text(encoding="utf-8"))
    dd_meta = json.loads(args.dualdog_json.read_text(encoding="utf-8"))

    # Clip 1: Deepest verified 16 kHz Legal Jump-Smash (`N->J` lane 4 Shot 1: z=1.822m, land=(3.50, +0.58), recovered=True)
    vlanes = ho_meta["verified_lanes"]
    nj_cands = sorted([x for x in vlanes if x["handover"] == "N->J"], key=lambda x: float(x["shot1"]["land_xy"][0]), reverse=True)
    clip1_lane = nj_cands[0]

    # Clip 2: Deepest verified 16 kHz Ground Normal-Hit Return (`N->J` lane 7 Shot 0: land=(2.76, +0.36), fall=False)
    ground_cands = sorted([x for x in vlanes if x["shot0"]["skill"] == 1 and x["shot0"]["legal"]], key=lambda x: float(x["shot0"]["land_xy"][0]), reverse=True)
    clip2_lane = ground_cands[0]

    # Clip 3: Best decisive multi-shot rally from exact `final_dyna_v4_d2_vs_ground_only_128` Batch 0
    dec_rallies = dd_meta["decisive_rallies"]
    if not dec_rallies:
        raise RuntimeError("No decisive rallies found in dualdog capture!")
    # Prefer a direct untouched legal winner (e.g. rally_id=15 or longest clean decisive rally)
    clip3_rally = dec_rallies[0]
    for cand in dec_rallies:
        if cand["rally_id"] == 15:
            clip3_rally = cand
            break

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
        arena = _build_clean_arena(stage, body_names)

        cam_path = "/World/CleanCamera"
        _set_camera_lookat(stage, cam_path, [0.70, -4.95, 2.32], [1.55, 0.05, 0.96], 23.5)
        rp = rep.create.render_product(cam_path, (args.width, args.height))
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb_annot.attach([rp])
        for _ in range(8):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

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
            "-an",
            "-c:v", "libx264", "-profile:v", "high", "-level", "4.2",
            "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(tmp_mp4),
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        t0 = time.perf_counter()
        total_frames = 0
        ops_a = arena["robot_ops"]["RobotA"]
        ops_b = arena["robot_ops"]["RobotB"]
        screenshots: list[dict[str, Any]] = []
        fade_n = 16  # 0.32 s smooth natural visual transition (ZERO text!)

        def _hide_robot_b() -> None:
            for op_pair in ops_b:
                if op_pair is not None:
                    op_pair[0].Set(Gf.Vec3d(0.0, 0.0, -50.0))

        def _render_single_dog_clip(
            clip_num: int,
            cm: dict[str, Any],
            t_start: float,
            t_end: float,
            slow_wins: list[tuple[float, float, float]],
            cam_eye: list[float],
            cam_tgt: list[float],
            cam_fl: float,
            snap_specs: list[tuple[str, float]],
        ) -> int:
            nonlocal total_frames
            data = np.load(cm["npz"])
            ts = data["t"]
            ra_bp = data["ra_bpos"]; ra_bq = data["ra_bquat"]
            ball_p = data["ball_p"]; ball_v = data["ball_v"]

            _set_camera_lookat(stage, cam_path, cam_eye, cam_tgt, cam_fl)
            _hide_robot_b()
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

            idxs = _sample_indices_50fps(ts, t_start, t_end, slow_wins, fps=args.fps)
            trail: list[np.ndarray] = []
            last_fi = -1
            snapped = {lbl: False for lbl, _ in snap_specs}

            for pi, fi in enumerate(idxs):
                sim_t = float(ts[fi])
                for bi, op_pair in enumerate(ops_a):
                    if op_pair is not None:
                        p = ra_bp[fi, bi]; q = ra_bq[fi, bi]
                        op_pair[0].Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                        op_pair[1].Set(Gf.Quatd(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

                bp = ball_p[fi]; bv = ball_v[fi]
                arena["sc_t_op"].Set(Gf.Vec3d(float(bp[0]), float(bp[1]), float(bp[2])))
                qw, qx, qy, qz = _quat_from_z_axis(bv)
                arena["sc_r_op"].Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))

                if fi != last_fi:
                    if float(np.linalg.norm(bv)) > 0.35 and float(bp[2]) > 0.08:
                        trail.append(bp.copy())
                        if len(trail) > 14:
                            trail.pop(0)
                    elif trail:
                        trail.pop(0)
                    last_fi = fi
                for ti, op in enumerate(arena["trail_ops"]):
                    ih = len(trail) - 1 - ti
                    if ih >= 0:
                        tp = trail[ih]
                        op.Set(Gf.Vec3d(float(tp[0]), float(tp[1]), float(tp[2])))
                    else:
                        op.Set(Gf.Vec3d(0.0, 0.0, -10.0))

                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)
                rgb = np.ascontiguousarray(np.asarray(rgb_annot.get_data())[:, :, :3], dtype=np.uint8)

                for lbl, st_t in snap_specs:
                    if (not snapped[lbl]) and sim_t >= st_t:
                        sp = meta_dir / f"clip_0{clip_num}_{lbl}.png"
                        Image.fromarray(rgb).save(sp)
                        screenshots.append({"clip": clip_num, "label": lbl, "sim_t_s": round(sim_t, 3), "path": str(sp)})
                        snapped[lbl] = True

                # Smooth fade in / out between clips (ZERO text!)
                if pi < fade_n:
                    rgb = (rgb.astype(np.float32) * (pi / float(fade_n))).astype(np.uint8)
                elif pi >= len(idxs) - fade_n:
                    rgb = (rgb.astype(np.float32) * ((len(idxs) - 1 - pi) / float(fade_n))).astype(np.uint8)
                proc.stdin.write(rgb.tobytes())
                total_frames += 1
            return len(idxs)

        # ---- CLIP 1: Verified 16 kHz Legal Jump-Smash (Shot 1 of lane 4 N->J) ----
        evs1 = clip1_lane["events"]
        s1_spawn = next(e["t"] for e in evs1 if e["type"] == "spawn" and e["shot"] == 1)
        s1_hit = next(e["t"] for e in evs1 if e["type"] == "hit" and e["shot"] == 1)
        s1_land = next(e["t"] for e in evs1 if e["type"] == "landing" and e["shot"] == 1)
        s1_end = float(clip1_lane["duration_s"])
        f_c1 = _render_single_dog_clip(
            1, clip1_lane,
            t_start=s1_spawn, t_end=s1_end,
            slow_wins=[(s1_hit - 0.48, s1_land + 0.18, 0.50)],
            cam_eye=[0.70, -4.95, 2.32], cam_tgt=[1.55, 0.05, 0.96], cam_fl=23.5,
            snap_specs=[("takeoff_hit", s1_hit), ("net_landing", s1_land), ("recovered", s1_end - 0.10)],
        )
        print(f"[CLEAN 1080p] Clip 1 (16 kHz Jump-Smash) rendered: {f_c1} frames ({f_c1/args.fps:.2f}s) wall={time.perf_counter()-t0:.1f}s", flush=True)

        # ---- CLIP 2: Verified 16 kHz Ground Normal-Hit Return (Shot 0 of lane 7) ----
        evs2 = clip2_lane["events"]
        s0_hit = next(e["t"] for e in evs2 if e["type"] == "hit" and e["shot"] == 0)
        s0_land = next(e["t"] for e in evs2 if e["type"] == "landing" and e["shot"] == 0)
        s0_end = min(float(clip2_lane["duration_s"]), s0_land + 0.35)
        f_c2 = _render_single_dog_clip(
            2, clip2_lane,
            t_start=0.0, t_end=s0_end,
            slow_wins=[(s0_hit - 0.18, s0_hit + 0.38, 0.50)],
            cam_eye=[0.55, -4.65, 2.25], cam_tgt=[1.40, 0.05, 0.92], cam_fl=24.0,
            snap_specs=[("hit", s0_hit), ("landing", s0_land)],
        )
        print(f"[CLEAN 1080p] Clip 2 (16 kHz Ground Return) rendered: {f_c2} frames ({f_c2/args.fps:.2f}s) wall={time.perf_counter()-t0:.1f}s", flush=True)

        # ---- CLIP 3: Verified Dual-Dog L4 Decisive Multi-Shot Rally (with 1.2s post-landing tail!) ----
        d3 = np.load(clip3_rally["npz"])
        ts3 = d3["t"]
        ra_bp3 = d3["ra_bpos"]; ra_bq3 = d3["ra_bquat"]
        rb_bp3 = d3["rb_bpos"]; rb_bq3 = d3["rb_bquat"]
        bp3 = d3["ball_p"]; bv3 = d3["ball_v"]
        he3 = clip3_rally["hit_events"]
        end_t3 = float(clip3_rally["end_t_s"])
        last_hit_t3 = float(he3[-1]["t"]) if he3 else max(0.0, end_t3 - 0.6)

        _set_camera_lookat(stage, cam_path, [0.35, -5.65, 2.85], [1.50, 0.0, 0.90], 23.0)
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

        # Smooth 0.50x slow-mo on the decisive final shot -> net crossing -> floor landing!
        slow3 = [(max(0.0, last_hit_t3 - 0.15), end_t3 + 0.25, 0.50)]
        idxs3 = _sample_indices_50fps(ts3, 0.0, float(ts3[-1]), slow3, fps=args.fps)
        trail3: list[np.ndarray] = []
        last_fi3 = -1
        mid_t3 = float(he3[len(he3) // 2]["t"]) if he3 else 1.5
        snaps3 = [("rally_mid", mid_t3 + 0.04), ("decisive_landing", end_t3 + 0.02), ("rally_end", float(ts3[-1]) - 0.12)]
        snapped3 = {lbl: False for lbl, _ in snaps3}

        for pi, fi in enumerate(idxs3):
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

            bp = bp3[fi]; bv = bv3[fi]
            arena["sc_t_op"].Set(Gf.Vec3d(float(bp[0]), float(bp[1]), float(bp[2])))
            qw, qx, qy, qz = _quat_from_z_axis(bv)
            arena["sc_r_op"].Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))

            if fi != last_fi3:
                if float(np.linalg.norm(bv)) > 0.35 and float(bp[2]) > 0.075:
                    trail3.append(bp.copy())
                    if len(trail3) > 14:
                        trail3.pop(0)
                elif trail3:
                    trail3.pop(0)
                last_fi3 = fi
            for ti, op in enumerate(arena["trail_ops"]):
                ih = len(trail3) - 1 - ti
                if ih >= 0:
                    tp = trail3[ih]
                    op.Set(Gf.Vec3d(float(tp[0]), float(tp[1]), float(tp[2])))
                else:
                    op.Set(Gf.Vec3d(0.0, 0.0, -10.0))

            rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)
            rgb = np.ascontiguousarray(np.asarray(rgb_annot.get_data())[:, :, :3], dtype=np.uint8)

            for lbl, st_t in snaps3:
                if (not snapped3[lbl]) and sim_t >= st_t:
                    sp = meta_dir / f"clip_03_{lbl}.png"
                    Image.fromarray(rgb).save(sp)
                    screenshots.append({"clip": 3, "label": lbl, "sim_t_s": round(sim_t, 3), "path": str(sp)})
                    snapped3[lbl] = True

            if pi < fade_n:
                rgb = (rgb.astype(np.float32) * (pi / float(fade_n))).astype(np.uint8)
            elif pi >= len(idxs3) - fade_n:
                rgb = (rgb.astype(np.float32) * ((len(idxs3) - 1 - pi) / float(fade_n))).astype(np.uint8)
            proc.stdin.write(rgb.tobytes())
            total_frames += 1

        f_c3 = len(idxs3)
        print(f"[CLEAN 1080p] Clip 3 (Dual-Dog Decisive Rally #{clip3_rally['rally_id']}) rendered: {f_c3} frames ({f_c3/args.fps:.2f}s) wall={time.perf_counter()-t0:.1f}s", flush=True)

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
        if not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 100_000:
            raise RuntimeError(f"Invalid tmp_mp4: {tmp_mp4}")

        # Atomic move into final fixed path!
        os.replace(tmp_mp4, out_mp4)
        sha256_hex = hashlib.sha256(out_mp4.read_bytes()).hexdigest()
        sz_mb = out_mp4.stat().st_size / (1024 * 1024)

        ev1 = {
            "clip_id": "clip_01_jump_smash",
            "simulation_only": True,
            "pure_visuals_no_text_no_hud": True,
            "source_capture_json": str(args.handover_json.resolve()),
            "trajectory_npz": clip1_lane["npz"],
            "time_window_s": [round(s1_spawn, 3), round(s1_end, 3)],
            "rendered_frames_50fps": f_c1,
            "rendered_duration_s": round(f_c1 / float(args.fps), 2),
            "handover_class": clip1_lane["handover"],
            "verified_shot1": clip1_lane["shot1"],
            "events": [e for e in evs1 if e.get("shot") == 1],
            "electrical_safety": ho_meta["electrical_safety"],
            "reference_128pair_summary": str(E_ROOT / "runs/phase2_depth_game/handover_v3_full_128pairs/summary_128pairs.json"),
            "screenshots": [s for s in screenshots if s["clip"] == 1],
        }
        ev2 = {
            "clip_id": "clip_02_ground_normal_hit",
            "simulation_only": True,
            "pure_visuals_no_text_no_hud": True,
            "source_capture_json": str(args.handover_json.resolve()),
            "trajectory_npz": clip2_lane["npz"],
            "time_window_s": [0.0, round(s0_end, 3)],
            "rendered_frames_50fps": f_c2,
            "rendered_duration_s": round(f_c2 / float(args.fps), 2),
            "verified_shot0": clip2_lane["shot0"],
            "events": [e for e in evs2 if e.get("shot") == 0],
            "electrical_safety": ho_meta["electrical_safety"],
            "screenshots": [s for s in screenshots if s["clip"] == 2],
        }
        ev3 = {
            "clip_id": "clip_03_dual_dog_decisive_rally",
            "simulation_only": True,
            "pure_visuals_no_text_no_hud": True,
            "reference_match_dir": dd_meta["reference_match_dir"],
            "source_capture_json": str(args.dualdog_json.resolve()),
            "trajectory_npz": clip3_rally["npz"],
            "rally_id": clip3_rally["rally_id"],
            "swap_sides": clip3_rally["swap_sides"],
            "router_side_a": clip3_rally["router_side_a"],
            "router_side_b": clip3_rally["router_side_b"],
            "shots": clip3_rally["shots"],
            "winner_side": clip3_rally["winner_side"],
            "end_reason": clip3_rally["end_reason"],
            "fall": clip3_rally["fall"],
            "final_ball_xy": clip3_rally["final_ball_xy"],
            "tail_after_landing_s": clip3_rally["tail_after_landing_s"],
            "hit_events": clip3_rally["hit_events"],
            "rendered_frames_50fps": f_c3,
            "rendered_duration_s": round(f_c3 / float(args.fps), 2),
            "electrical_safety": dd_meta["electrical_safety"],
            "screenshots": [s for s in screenshots if s["clip"] == 3],
        }
        (meta_dir / "clip_01_evidence.json").write_text(json.dumps(ev1, indent=2) + "\n", encoding="utf-8")
        (meta_dir / "clip_02_evidence.json").write_text(json.dumps(ev2, indent=2) + "\n", encoding="utf-8")
        (meta_dir / "clip_03_evidence.json").write_text(json.dumps(ev3, indent=2) + "\n", encoding="utf-8")

        manifest = {
            "schema": "phase2-clean-highlights-1080p-v2-manifest",
            "simulation_only": True,
            "pure_visuals_zero_text_zero_hud_zero_audio": True,
            "output_mp4": str(out_mp4),
            "sha256": sha256_hex,
            "file_size_bytes": out_mp4.stat().st_size,
            "file_size_mb": round(sz_mb, 2),
            "encoding": {"codec": "h264", "profile": "High@L4.2", "pix_fmt": "yuv420p", "width": args.width, "height": args.height, "fps": args.fps, "crf": 17, "audio": False, "movflags": "+faststart"},
            "total_frames": total_frames,
            "duration_s": round(total_frames / float(args.fps), 2),
            "render_wall_s": round(time.perf_counter() - t0, 1),
            "clips": [
                {"order": 1, "clip_id": "clip_01_jump_smash", "frames": f_c1, "evidence_json": str(meta_dir / "clip_01_evidence.json")},
                {"order": 2, "clip_id": "clip_02_ground_normal_hit", "frames": f_c2, "evidence_json": str(meta_dir / "clip_02_evidence.json")},
                {"order": 3, "clip_id": "clip_03_dual_dog_decisive_rally", "frames": f_c3, "evidence_json": str(meta_dir / "clip_03_evidence.json")},
            ],
            "screenshots": screenshots,
        }
        (meta_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[CLEAN 1080p DONE] {out_mp4} ({total_frames} frames @ {args.fps}fps = {manifest['duration_s']}s, {sz_mb:.2f} MB, sha256={sha256_hex})", flush=True)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    finally:
        os._exit(0)


if __name__ == "__main__":
    main()
