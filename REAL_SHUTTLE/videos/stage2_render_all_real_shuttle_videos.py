#!/usr/bin/env python3
"""Stage 2: Unified Photorealistic Isaac Sim RTX 1080p 50fps Renderer for ALL Real Feathered Shuttlecock
(m = 5.2 g, L = 4.1 m, k = 0.243902 m^-1) Videos in `/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos/`:

1. `demo_jump_smash_all_modes_real_shuttle.mp4` + 8 individual clips (`clips_jump_smash/`)
   — Step 32B Jump-Smash across all 8 maneuvers (in-place, move left/right/forward/backward, direct oblique left/right/forward)
2. `demo_ground_hit_all_actions_real_shuttle.mp4` + 7 individual clips (`clips_ground_hit/`)
   — eth_normal_hit real-shuttle champion across 6 exact 16 kHz maneuvers + continuous multi-shot rally
3. `demo_exp2_jump_smash_vs_ground_hit_real_shuttle.mp4` + 3 split-screen clips (`clips_exp2_compare/`)
   — Synchronized 1920x1080 side-by-side comparison on IDENTICAL real feathered shuttlecock serves (t=0 lockstep!)
4. `00_complete_real_shuttle_showcase.mp4`
   — Complete master reel combining Jump-Smash + Exp. 2 Split-Screen + Ground-Hit.

All clips use the 3D Feathered Badminton Shuttlecock (16 vanes + cork + collar + woven thread rings + wake trail)
with 100% unmodified exact PhysX trajectories! Legacy EXP.1 / EXP.2 files are never modified.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VID_OUT = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos")
JS_MANIFEST = VID_OUT / "trajectories_jump_smash/manifest_jump_smash.json"
GH_MANIFEST = VID_OUT / "trajectories_ground_hit/manifest_ground_hit.json"
RALLY_MANIFEST = VID_OUT / "trajectories_ground_hit/manifest_rally.json"
COURT_JSON = "/home/autodrive/LZQW/unitree_smash/configs/court_net_v4.json"
LEGACY_RENDER_MOD = Path("/home/autodrive/LZQW/EXP-paper/EXP.1/demo_video_jump_smash_shuttlecock/stage2_render_shuttlecock_video.py")


def load_scene_helpers():
    """Import read-only 3D scene & shuttlecock mesh helpers without touching legacy files."""
    spec = importlib.util.spec_from_file_location("rtx_scene_helpers", str(LEGACY_RENDER_MOD))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def draw_split_hud(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    fonts: dict,
    pair_title: str,
    pair_sub: str,
    sim_t: float,
    dur_s: float,
    js_info: dict,
    gh_info: dict,
    js_phase: tuple[str, tuple[int, int, int]],
    gh_phase: tuple[str, tuple[int, int, int]],
    slowmo_label: str | None = None,
) -> np.ndarray:
    """Compose crisp 1920x1080 side-by-side split-screen comparison frame with synchronized tactical HUD."""
    H, W2 = left_rgb.shape[:2]
    W = W2 * 2
    canvas = np.concatenate([left_rgb, right_rgb], axis=1)
    base = Image.fromarray(canvas, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # Center crisp vertical divider
    draw.rectangle((W2 - 3, 108, W2 + 3, H - 72), fill=(240, 246, 252, 235))

    # Top unified header bar
    draw.rounded_rectangle((20, 12, W - 20, 98), radius=13, fill=(10, 18, 28, 224), outline=(52, 211, 153, 185), width=2)
    draw.rounded_rectangle((36, 24, 340, 64), radius=9, fill=(52, 211, 153, 235))
    draw.text((48, 30), "Exp.2 同球对比 · L=4.1m", font=fonts["hud_policy"], fill=(10, 18, 26, 255))
    draw.text((358, 20), pair_title, font=fonts["hud_title"], fill=(246, 250, 255, 255))
    draw.text((358, 60), pair_sub, font=fonts["hud_sub"], fill=(172, 198, 218, 255))

    rx = W - 315
    draw.text((rx, 24), f"t = {sim_t:4.2f}s / {dur_s:4.2f}s", font=fonts["hud_mono"], fill=(242, 248, 254, 255))
    if slowmo_label:
        draw.rounded_rectangle((rx - 190, 24, rx - 16, 60), radius=8, fill=(214, 132, 20, 240))
        draw.text((rx - 175, 29), slowmo_label, font=fonts["hud_badge"], fill=(255, 252, 235, 255))
    draw.text((rx, 60), "Synchronized t = 0 Launch", font=fonts["hud_sub"], fill=(142, 218, 190, 255))

    # Left panel badge (Ours Jump-Smash)
    draw.rounded_rectangle((28, 112, 540, 160), radius=10, fill=(12, 34, 28, 215), outline=(52, 211, 153, 220), width=2)
    draw.text((42, 120), "Ours: Jump-Smash (Step 32B) · 空中俯冲扣杀", font=fonts["hud_badge"], fill=(116, 242, 188, 255))
    l_txt, l_bg = js_phase
    draw.rounded_rectangle((555, 116, W2 - 18, 156), radius=8, fill=(l_bg[0], l_bg[1], l_bg[2], 230))
    draw.text((568, 123), l_txt, font=fonts["hud_badge"], fill=(255, 255, 255, 255))

    # Right panel badge (Ground Hit)
    draw.rounded_rectangle((W2 + 18, 112, W2 + 545, 160), radius=10, fill=(14, 26, 44, 215), outline=(96, 165, 250, 220), width=2)
    draw.text((W2 + 32, 120), "Baseline: Ground Hit (eth_normal_hit) · 地面挑球", font=fonts["hud_badge"], fill=(147, 197, 253, 255))
    r_txt, r_bg = gh_phase
    draw.rounded_rectangle((W2 + 560, 116, W - 28, 156), radius=8, fill=(r_bg[0], r_bg[1], r_bg[2], 230))
    draw.text((W2 + 572, 123), r_txt, font=fonts["hud_badge"], fill=(255, 255, 255, 255))

    # Bottom synchronized telemetry bar
    draw.rounded_rectangle((20, H - 68, W2 - 8, H - 14), radius=10, fill=(10, 26, 22, 222), outline=(52, 211, 153, 175), width=2)
    js_topp = f"{js_info['T_opp_s']:.3f}s" if js_info.get("T_opp_s") else "N/A"
    js_dl = f"{js_info['d_land_m']:.2f}m" if js_info.get("d_land_m") else "N/A"
    js_line = f"z_hit={js_info['z_hit_m']:.2f}m (>网) | θ={js_info['theta_out_deg']:+.1f}° | v={js_info['v_out_mps']:.1f}m/s | d={js_dl} | T_opp={js_topp} | DSR ✓"
    draw.text((34, H - 55), js_line, font=fonts["hud_badge"], fill=(176, 250, 212, 255))

    draw.rounded_rectangle((W2 + 8, H - 68, W - 20, H - 14), radius=10, fill=(12, 22, 36, 222), outline=(96, 165, 250, 175), width=2)
    gh_topp = f"{gh_info['T_opp_s']:.3f}s" if gh_info.get("T_opp_s") else "N/A"
    gh_dl = f"{gh_info['d_land_m']:.2f}m" if gh_info.get("d_land_m") else "N/A"
    gh_line = f"z_hit={gh_info['z_hit_m']:.2f}m (<网) | θ={gh_info['theta_out_deg']:+.1f}° | v={gh_info['v_out_mps']:.1f}m/s | d={gh_dl} | T_opp={gh_topp} | DSR=0%"
    draw.text((W2 + 22, H - 55), gh_line, font=fonts["hud_badge"], fill=(196, 224, 252, 255))

    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def build_js_playlist(manifest: dict) -> list[dict]:
    clips = manifest["clips"]
    CAM_SIDE = ([-2.85, -4.55, 2.40], [1.45, 0.0, 1.12], 23.5)
    CAM_REAR_L = ([-3.25, -2.35, 2.40], [1.35, 0.05, 1.12], 23.0)
    CAM_REAR_R = ([-3.25, +2.35, 2.40], [1.35, -0.05, 1.12], 23.0)
    SLOW_SIDE = ([-1.80, -3.65, 1.88], [1.05, 0.0, 1.32], 21.0)
    SLOW_REAR_L = ([-2.65, -1.25, 1.88], [1.10, 0.0, 1.32], 21.0)
    SLOW_REAR_R = ([-2.65, +1.25, 1.88], [1.10, 0.0, 1.32], 21.0)

    specs_def = [
        ("01_inplace_d0", "1/8  原地起跳扣杀 · 基准垂直跳扣",
         "In-Place Vertical Jump-Smash (d = 0.00 m) | Real Shuttle L=4.1 m | Step 32B + Bridge v5",
         "原地跳扣 · Vertical", (52, 211, 153), CAM_SIDE, SLOW_SIDE, True),
        ("02_move_left_jump", "2/8  向左移动后起跳扣杀 · 横移衔接近网跳扣",
         "Move Left (+Y) -> Jump-Smash | Real Shuttle L=4.1 m | Loco v4 Sprint + Step 32B",
         "移动+跳扣 · Move Left", (56, 189, 248), CAM_REAR_L, SLOW_REAR_L, True),
        ("03_move_right_jump", "3/8  向右移动后起跳扣杀 · 左侧横移衔接跳扣",
         "Move Right (-Y) -> Jump-Smash | Real Shuttle L=4.1 m | Loco v4 Sprint + Step 32B",
         "移动+跳扣 · Move Right", (56, 189, 248), CAM_REAR_R, SLOW_REAR_R, True),
        ("04_oblique_left_direct", "4/8  直接向左斜跳起扣 · 零跑动矢量斜向蹬伸",
         "Direct Oblique Left Jump-Smash (No Walk) | Real Shuttle L=4.1 m | Diagonal Leap (+Y)",
         "直接斜跳 · Oblique Left", (245, 158, 11), CAM_REAR_L, SLOW_REAR_L, True),
        ("05_oblique_right_direct", "5/8  直接向右斜跳起扣 · 零跑动矢量斜向蹬伸",
         "Direct Oblique Right Jump-Smash (No Walk) | Real Shuttle L=4.1 m | Diagonal Leap (-Y)",
         "直接斜跳 · Oblique Right", (245, 158, 11), CAM_REAR_R, SLOW_REAR_R, True),
        ("06_move_forward_jump", "6/8  后场前冲移动后起跳扣杀 · 纵向前冲跳扣",
         "Rear-Court Forward Approach (+X) -> Jump-Smash | Real Shuttle L=4.1 m | t=0 Sprint",
         "移动+跳扣 · Forward", (56, 189, 248), CAM_SIDE, SLOW_SIDE, False),
        ("07_oblique_forward_direct", "7/8  直接向前斜跳起扣 · 零跑动前向斜跃暴扣",
         "Direct Oblique Forward Jump-Smash (No Walk) | Real Shuttle L=4.1 m | Diagonal Leap (+X)",
         "直接斜跳 · Oblique Fwd", (245, 158, 11), CAM_SIDE, SLOW_SIDE, True),
        ("08_move_backward_retreat", "8/8  网前后撤移动后起跳扣杀 · 零触网后撤跳扣",
         "Near-Net Backward Retreat (-X) -> Jump-Smash | Real Shuttle L=4.1 m | Net-Safe Retreat",
         "移动+跳扣 · Retreat", (56, 189, 248), CAM_SIDE, SLOW_SIDE, False),
    ]
    out = []
    for key, title, sub, ptag, pacc, cam, slow_cam, do_slow in specs_def:
        if key not in clips:
            continue
        c = clips[key]
        dxy = c["delta_xy"]
        dist = math.hypot(dxy[0], dxy[1])
        lp = c.get("land_xy")
        lstr = f"({lp[0]:.2f}, {lp[1]:+.2f})m" if lp else "N/A"
        mode_tag = (
            f"零跑动斜跳 Δd={dist*100:.0f}cm (Δx={dxy[0]:+.2f}, Δy={dxy[1]:+.2f}m)"
            if c.get("direct_oblique")
            else f"起跑偏移 d={dist:.2f}m (Δx={dxy[0]:+.2f}, Δy={dxy[1]:+.2f}m)"
        )
        topp = f"T_opp={c['T_opp_s']:.2f}s" if c.get("T_opp_s") else ""
        status = "✓ 完美扣杀入界 · 0摔倒 · 0触网" if c.get("relaxed_success") else "空中扣杀演示 · 0摔倒"
        metrics = f"真实羽毛球 L=4.1m | {mode_tag} | z={c['z_hit_m']:.2f}m | θ={c['theta_out_deg']:+.1f}° | v={c['v_out_mps']:.1f}m/s | {topp} | 落点{lstr} | {status}"
        ct = float(c["contact_time_s"])
        out.append(dict(
            key=key, npz=c["npz"], title=title, sub=sub, policy_tag=ptag, policy_accent=pacc,
            metrics=metrics, start_xy=c["start_xy"], anchor_xy=c["anchor_xy"], land_xy=lp,
            cam_eye=cam[0], cam_tgt=cam[1], cam_fl=cam[2],
            slow_cam_eye=slow_cam[0], slow_cam_tgt=slow_cam[1], slow_cam_fl=slow_cam[2],
            slowmo_window=(max(0.04, ct - 0.50), ct + 0.50) if do_slow else None,
            contact_time_s=ct, modality="jump_smash",
        ))
    return out


def build_gh_playlist(gh_manifest: dict, rally_manifest: dict) -> list[dict]:
    clips = gh_manifest["clips"]
    CAM_SIDE = ([-2.85, -4.55, 2.30], [1.45, 0.0, 1.05], 23.0)
    CAM_REAR_L = ([-3.25, -2.35, 2.30], [1.35, 0.05, 1.05], 22.5)
    CAM_REAR_R = ([-3.25, +2.35, 2.30], [1.35, -0.05, 1.05], 22.5)
    SLOW_SIDE = ([-1.80, -3.55, 1.55], [1.05, 0.0, 1.10], 21.5)

    specs_def = [
        ("gh_01_anchor_d0", "1/7  原地地面接球 · 基准站位挥拍挑球",
         "Anchor Stance Ground Return (d = 0.00 m) | Real Shuttle L=4.1 m | eth_normal_hit",
         "地面击球 · Ground Hit", (96, 165, 250), CAM_SIDE, SLOW_SIDE, True),
        ("gh_02_move_left", "2/7  向左移动地面接球 · 侧向协同回球",
         "Move Left (+Y) -> Ground Return | Real Shuttle L=4.1 m | Whole-Body Tracking",
         "地面击球 · Move Left", (96, 165, 250), CAM_REAR_L, SLOW_SIDE, False),
        ("gh_03_move_right", "3/7  向右移动地面接球 · 左侧横向补位回球",
         "Move Right (-Y) -> Ground Return | Real Shuttle L=4.1 m | Whole-Body Tracking",
         "地面击球 · Move Right", (96, 165, 250), CAM_REAR_R, SLOW_SIDE, False),
        ("gh_04_move_forward", "4/7  后场前冲地面接球 · 纵向前移稳姿挑球",
         "Rear-Court Forward Sprint (+X) -> Ground Return | Real Shuttle L=4.1 m",
         "地面击球 · Forward", (96, 165, 250), CAM_SIDE, SLOW_SIDE, False),
        ("gh_05_move_backward", "5/7  网前后撤地面接球 · 零触网后撤回球",
         "Near-Net Backward Retreat (-X) -> Ground Return | Real Shuttle L=4.1 m",
         "地面击球 · Retreat", (96, 165, 250), CAM_SIDE, SLOW_SIDE, False),
        ("gh_06_diagonal_approach", "6/7  斜向补位地面接球 · 全向联合移动挥拍",
         "Diagonal Whole-Body Approach -> Ground Return | Real Shuttle L=4.1 m",
         "地面击球 · Diagonal", (96, 165, 250), CAM_REAR_L, SLOW_SIDE, False),
    ]
    out = []
    for key, title, sub, ptag, pacc, cam, slow_cam, do_slow in specs_def:
        if key not in clips:
            continue
        c = clips[key]
        dxy = c["delta_xy"]
        dist = math.hypot(dxy[0], dxy[1])
        lp = c.get("land_xy")
        lstr = f"({lp[0]:.2f}, {lp[1]:+.2f})m" if lp else "N/A"
        topp = f"T_opp={c['T_opp_s']:.2f}s" if c.get("T_opp_s") else ""
        status = "✓ 合法回球入界 · 0摔倒 · 0触网" if c.get("LRS") else "地面击球演示"
        metrics = f"真实羽毛球 L=4.1m | 起跑偏移 d={dist:.2f}m | z={c['z_hit_m']:.2f}m | θ={c['theta_out_deg']:+.1f}° | v={c['v_out_mps']:.1f}m/s | {topp} | 落点{lstr} | {status}"
        ct = float(c["contact_time_s"])
        out.append(dict(
            key=key, npz=c["npz"], title=title, sub=sub, policy_tag=ptag, policy_accent=pacc,
            metrics=metrics, start_xy=c["start_xy"], anchor_xy=c["anchor_xy"], land_xy=lp,
            cam_eye=cam[0], cam_tgt=cam[1], cam_fl=cam[2],
            slow_cam_eye=slow_cam[0], slow_cam_tgt=slow_cam[1], slow_cam_fl=slow_cam[2],
            slowmo_window=(max(0.04, ct - 0.45), ct + 0.55) if do_slow else None,
            contact_time_s=ct, modality="ground_hit",
        ))

    if "gh_07_multi_rally" in rally_manifest:
        rc = rally_manifest["gh_07_multi_rally"]
        n_leg = rc["legal_shots"]
        n_tot = rc["total_shots"]
        out.append(dict(
            key="gh_07_multi_rally", npz=rc["npz"],
            title=f"7/7  连续多拍回合对打 · 真实羽毛球 {n_leg} 拍连击",
            sub=f"Continuous Multi-Shot Rally ({n_leg}/{n_tot} Legal Returns, 0 Falls) | Real Shuttle L=4.1 m",
            policy_tag="连续回合 · Multi-Rally", policy_accent=(52, 211, 153),
            metrics=f"真实羽毛球 L=4.1m | 连续 {rc['duration_s']:.1f}s 无复位实战对打 | 合法回球 {n_leg}/{n_tot} 拍 | 0摔倒 · 全向步态+机械臂协同",
            start_xy=None, anchor_xy=None, land_xy=None,
            cam_eye=[-3.15, -4.75, 2.55], cam_tgt=[1.10, 0.0, 1.00], cam_fl=22.0,
            slow_cam_eye=None, slow_cam_tgt=None, slow_cam_fl=None,
            slowmo_window=None, contact_time_s=2.0, modality="multi_rally",
            rally_total_shots=n_leg,
        ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--shuttle-scale", type=float, default=1.15, help="Visual scale relative to BWF 92mm shuttlecock (default 1.15 = realistic true-to-life)")
    ap.add_argument("--headless", action="store_true", default=False)
    args = ap.parse_args()

    H = load_scene_helpers()
    _orig_build_sc = H.build_shuttlecock_meshes
    H.build_shuttlecock_meshes = lambda scale=args.shuttle_scale: _orig_build_sc(scale=float(args.shuttle_scale))
    _orig_build_sp = H.build_sphere_mesh_data
    _trail_mul = float(args.shuttle_scale) / 2.25
    H.build_sphere_mesh_data = lambda radius=0.03, lat_seg=10, lon_seg=14: _orig_build_sp(radius=float(radius) * _trail_mul, lat_seg=lat_seg, lon_seg=lon_seg)

    clips_js_dir = VID_OUT / "clips_jump_smash"
    clips_gh_dir = VID_OUT / "clips_ground_hit"
    clips_cmp_dir = VID_OUT / "clips_exp2_compare"
    kf_dir = VID_OUT / "keyframes"
    for d in (clips_js_dir, clips_gh_dir, clips_cmp_dir, kf_dir):
        d.mkdir(parents=True, exist_ok=True)

    js_man = json.loads(JS_MANIFEST.read_text())
    gh_man = json.loads(GH_MANIFEST.read_text())
    rally_man = json.loads(RALLY_MANIFEST.read_text()) if RALLY_MANIFEST.is_file() else {}

    js_playlist = build_js_playlist(js_man)
    gh_playlist = build_gh_playlist(gh_man, rally_man)
    print(f"[STAGE2-REAL] Rendering {len(js_playlist)} Jump-Smash + {len(gh_playlist)} Ground-Hit + 3 Exp.2 Split-Screen clips...", flush=True)

    from isaacsim import SimulationApp
    app = SimulationApp({
        "headless": bool(args.headless),
        "width": args.width, "height": args.height,
        "window_width": min(1920, args.width), "window_height": min(1080, args.height),
        "multi_gpu": False, "anti_aliasing": 3,
    })

    try:
        import carb
        import omni.replicator.core as rep
        import omni.usd

        settings = carb.settings.get_settings()
        settings.set("/persistent/app/viewport/displayOptions", 0)
        settings.set("/app/viewport/grid/enabled", False)
        settings.set("/rtx/post/dlss/execMode", 2)
        settings.set("/rtx/post/histogram/enabled", False)
        settings.set("/rtx/post/tonemap/filmIso", 100.0)
        settings.set("/rtx/post/tonemap/cameraShutter", 100.0)
        settings.set("/rtx/post/tonemap/fNumber", 2.8)

        stage = omni.usd.get_context().get_stage()
        court_cfg = json.loads(Path(COURT_JSON).read_text())
        handles = H.build_showcase_scene(stage, court_cfg)

        cam_path = "/World/ShowcaseCamera"
        H.set_camera_pose(stage, cam_path, [-2.75, -4.35, 2.35], [1.45, 0.0, 1.05], 24.5)
        try:
            import omni.kit.viewport.utility as vp_util
            vp = vp_util.get_active_viewport()
            if vp is not None:
                vp.set_active_camera(cam_path)
        except Exception:
            pass

        # Full 1920x1080 render product + half-width 960x1080 render product for native side-by-side split-screen!
        rp_full = rep.create.render_product(cam_path, (args.width, args.height))
        rgb_full = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb_full.attach([rp_full])

        rp_half = rep.create.render_product(cam_path, (args.width // 2, args.height))
        rgb_half = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb_half.attach([rp_half])

        def grab_full(extra_steps: int = 1) -> np.ndarray:
            for _ in range(extra_steps):
                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)
            return np.ascontiguousarray(np.asarray(rgb_full.get_data())[:, :, :3], dtype=np.uint8)

        def grab_half(extra_steps: int = 1) -> np.ndarray:
            for _ in range(extra_steps):
                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)
            return np.ascontiguousarray(np.asarray(rgb_half.get_data())[:, :, :3], dtype=np.uint8)

        for _ in range(8):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        print("[STAGE2-REAL] Isaac Sim RTX pipeline warmed up!", flush=True)

        fonts = H.init_fonts()

        def phase_label_js(pc: int, is_legal: bool) -> tuple[str, tuple[int, int, int]]:
            if is_legal:
                return "✓ 扣杀入界得分 & 稳落 SMASH OK", (22, 163, 74)
            if pc == 6:
                return "矢量斜向跃起 · OBLIQUE LEAP SMASH", (234, 88, 12)
            if pc == 4:
                return "空中命中 · 着陆缓冲恢复 RECOVERY", (16, 148, 112)
            if pc == 3:
                return "腾空跃起 · 空中暴扣 AIRBORNE SMASH", (218, 68, 56)
            if pc == 2:
                return "快蹲蓄力桥 · RUNNING-JUMP BRIDGE", (196, 132, 24)
            if pc == 1:
                return "静站蓄势 / 四足稳姿 READY STANCE", (56, 118, 178)
            return "同步高速跑位 · LOCO V4 SPRINT", (42, 92, 152)

        def phase_label_gh(pc: int, is_legal: bool) -> tuple[str, tuple[int, int, int]]:
            if is_legal:
                return "✓ 合法挑球过网 RETURN OK", (37, 99, 235)
            if pc == 12:
                return "击球随挥 · 稳姿复位 FOLLOW-THROUGH", (16, 148, 112)
            if pc == 11:
                return "低点仰角挥拍 · UPWARD LIFT", (217, 119, 6)
            return "因果追踪跑位 · GROUND TRACKING", (42, 92, 152)

        def render_single_clip(spec: dict, out_dir: Path) -> Path:
            out_mp4 = out_dir / f"{spec['key']}.mp4"
            data = np.load(spec["npz"], allow_pickle=False)
            bp = data["body_pos_local"]; bq = data["body_quat_w"]
            sp = data["shuttle_pos_local"]; sv = data["shuttle_vel_w"]
            st = data["sim_times"]
            bnames = [str(x) for x in data["body_names"].tolist()]
            mod = spec["modality"]
            phase_code = data["phase_code"] if "phase_code" in data else np.zeros(len(st), dtype=np.int32)
            contact_mask = data["contact_mask"] if "contact_mask" in data else np.zeros(len(st), dtype=bool)
            legal_mask = data["legal_mask"] if "legal_mask" in data else np.zeros(len(st), dtype=bool)
            shot_count = data["shot_count"] if "shot_count" in data else None
            T = len(st); dur = float(st[-1])

            H.set_camera_pose(stage, cam_path, spec["cam_eye"], spec["cam_tgt"], spec["cam_fl"])
            H.set_scene_markers(handles, start_xy=spec["start_xy"], anchor_xy=spec["anchor_xy"], land_xy=None)

            proc = H.open_ffmpeg(out_mp4, args.width, args.height, args.fps)
            t0 = time.perf_counter(); last_hud = None; kf_saved = False
            try:
                for fi in range(T):
                    sim_t = float(st[fi])
                    hist = [sp[max(0, fi - k)] for k in range(6)]
                    H.update_robot_and_shuttle(handles, bnames, bp[fi], bq[fi], hist, sv[fi])
                    if bool(legal_mask[fi]) and spec["land_xy"] is not None:
                        H.set_scene_markers(handles, start_xy=spec["start_xy"], anchor_xy=spec["anchor_xy"], land_xy=spec["land_xy"])
                    if mod == "multi_rally":
                        sc_now = int(shot_count[fi]) if shot_count is not None else 0
                        ph_txt = f"连续对打 · 已回球 {sc_now} / {spec['rally_total_shots']} 拍"
                        ph_bg = (22, 163, 74) if sc_now > 0 else (42, 92, 152)
                    elif mod == "ground_hit":
                        ph_txt, ph_bg = phase_label_gh(int(phase_code[fi]), bool(legal_mask[fi]))
                    else:
                        ph_txt, ph_bg = phase_label_js(int(phase_code[fi]), bool(legal_mask[fi]))

                    frame = grab_full(extra_steps=(2 if fi == 0 else 1))
                    hud_frame = H.draw_hud(
                        frame, fonts, spec["policy_tag"], spec["policy_accent"], spec["title"], spec["sub"],
                        sim_t, dur, ph_txt, ph_bg, spec["metrics"],
                    )
                    proc.stdin.write(hud_frame.tobytes())
                    last_hud = hud_frame
                    if (not kf_saved) and (bool(contact_mask[fi]) or (fi == T // 2)):
                        Image.fromarray(hud_frame).save(kf_dir / f"{spec['key']}_kf.png")
                        kf_saved = True

                for _ in range(int(round(0.45 * args.fps))):
                    proc.stdin.write(last_hud.tobytes())

                if spec["slowmo_window"] is not None:
                    t_s, t_e = spec["slowmo_window"]
                    i0 = max(0, int(np.searchsorted(st, t_s)))
                    i1 = min(T, int(np.searchsorted(st, t_e)))
                    H.set_camera_pose(stage, cam_path, spec["slow_cam_eye"], spec["slow_cam_tgt"], spec["slow_cam_fl"])
                    H.set_scene_markers(handles, start_xy=spec["start_xy"], anchor_xy=spec["anchor_xy"], land_xy=None)
                    c_fi = min(i1 - 1, max(i0, int(np.searchsorted(st, spec["contact_time_s"]))))
                    for fi in range(i0, i1):
                        sim_t = float(st[fi])
                        hist = [sp[max(0, fi - k)] for k in range(6)]
                        H.update_robot_and_shuttle(handles, bnames, bp[fi], bq[fi], hist, sv[fi])
                        ph_txt, ph_bg = phase_label_gh(int(phase_code[fi]), False) if mod == "ground_hit" else phase_label_js(int(phase_code[fi]), False)
                        frame = grab_full(extra_steps=(2 if fi == i0 else 1))
                        hud_frame = H.draw_hud(
                            frame, fonts, spec["policy_tag"], spec["policy_accent"], spec["title"], spec["sub"],
                            sim_t, dur, ph_txt, ph_bg, spec["metrics"], slowmo_label="0.4× 特写慢放",
                        )
                        reps = 3 if (fi % 2 == 0) else 2
                        raw_b = hud_frame.tobytes()
                        for _ in range(reps):
                            proc.stdin.write(raw_b)
                        if fi == c_fi:
                            Image.fromarray(hud_frame).save(kf_dir / f"{spec['key']}_slowmo_kf.png")
            finally:
                proc.stdin.close(); assert proc.wait() == 0
            print(f"  [RENDERED] {out_mp4.name:36s} ({T} frames, wall={time.perf_counter()-t0:.1f}s)", flush=True)
            return out_mp4

        def render_split_pair(pair_key: str, js_key: str, title: str, sub: str, cam_eye, cam_tgt, cam_fl: float) -> Path:
            out_mp4 = clips_cmp_dir / f"{pair_key}.mp4"
            jc = js_man["clips"][js_key]
            gc = gh_man["clips"][pair_key]
            jd = np.load(jc["npz"], allow_pickle=False)
            gd = np.load(gc["npz"], allow_pickle=False)

            j_bp, j_bq, j_sp, j_sv, j_st = jd["body_pos_local"], jd["body_quat_w"], jd["shuttle_pos_local"], jd["shuttle_vel_w"], jd["sim_times"]
            j_bn = [str(x) for x in jd["body_names"].tolist()]
            j_ph, j_lg = jd["phase_code"], jd["legal_mask"]

            g_bp, g_bq, g_sp, g_sv, g_st = gd["body_pos_local"], gd["body_quat_w"], gd["shuttle_pos_local"], gd["shuttle_vel_w"], gd["sim_times"]
            g_bn = [str(x) for x in gd["body_names"].tolist()]
            g_ph, g_lg = gd["phase_code"], gd["legal_mask"]

            T = max(len(j_st), len(g_st))
            dur = float(max(j_st[-1], g_st[-1]))
            t0 = time.perf_counter()

            # Render Left sequence (Jump-Smash) at 960x1080
            H.set_camera_pose(stage, cam_path, cam_eye, cam_tgt, cam_fl)
            H.set_scene_markers(handles, start_xy=jc["start_xy"], anchor_xy=jc["anchor_xy"], land_xy=None)
            left_frames = []
            left_phases = []
            for fi in range(T):
                idx = min(fi, len(j_st) - 1)
                hist = [j_sp[max(0, idx - k)] for k in range(6)]
                H.update_robot_and_shuttle(handles, j_bn, j_bp[idx], j_bq[idx], hist, j_sv[idx])
                if bool(j_lg[idx]) and jc.get("land_xy") is not None:
                    H.set_scene_markers(handles, start_xy=jc["start_xy"], anchor_xy=jc["anchor_xy"], land_xy=jc["land_xy"])
                left_frames.append(grab_half(extra_steps=(2 if fi == 0 else 1)))
                left_phases.append(phase_label_js(int(j_ph[idx]), bool(j_lg[idx])))

            # Render Right sequence (Ground Hit) at 960x1080 with IDENTICAL camera!
            H.set_camera_pose(stage, cam_path, cam_eye, cam_tgt, cam_fl)
            H.set_scene_markers(handles, start_xy=gc["start_xy"], anchor_xy=gc["anchor_xy"], land_xy=None)
            right_frames = []
            right_phases = []
            for fi in range(T):
                idx = min(fi, len(g_st) - 1)
                hist = [g_sp[max(0, idx - k)] for k in range(6)]
                H.update_robot_and_shuttle(handles, g_bn, g_bp[idx], g_bq[idx], hist, g_sv[idx])
                if bool(g_lg[idx]) and gc.get("land_xy") is not None:
                    H.set_scene_markers(handles, start_xy=gc["start_xy"], anchor_xy=gc["anchor_xy"], land_xy=gc["land_xy"])
                right_frames.append(grab_half(extra_steps=(2 if fi == 0 else 1)))
                right_phases.append(phase_label_gh(int(g_ph[idx]), bool(g_lg[idx])))

            proc = H.open_ffmpeg(out_mp4, args.width, args.height, args.fps)
            kf_fi = min(T - 1, int(round(float(jc["contact_time_s"]) / 0.02)))
            last_comp = None
            try:
                # 1. Real-time synchronized playback (50 fps)
                for fi in range(T):
                    sim_t = fi * 0.02
                    comp = draw_split_hud(
                        left_frames[fi], right_frames[fi], fonts, title, sub,
                        sim_t, dur, jc, gc, left_phases[fi], right_phases[fi],
                    )
                    proc.stdin.write(comp.tobytes())
                    last_comp = comp
                    if fi == kf_fi:
                        Image.fromarray(comp).save(kf_dir / f"{pair_key}_kf.png")
                for _ in range(int(round(0.45 * args.fps))):
                    proc.stdin.write(last_comp.tobytes())

                # 2. Synchronized 0.35x slow-motion impact window comparing upstream jump contact vs downstream ground contact!
                s0 = max(0, int(round((float(jc["contact_time_s"]) - 0.36) / 0.02)))
                s1 = min(T, int(round((float(gc["contact_time_s"]) + 0.56) / 0.02)))
                for fi in range(s0, s1):
                    sim_t = fi * 0.02
                    comp = draw_split_hud(
                        left_frames[fi], right_frames[fi], fonts, title, sub,
                        sim_t, dur, jc, gc, left_phases[fi], right_phases[fi],
                        slowmo_label="0.35× 同步慢放",
                    )
                    raw_b = comp.tobytes()
                    for _ in range(3):
                        proc.stdin.write(raw_b)
            finally:
                proc.stdin.close(); assert proc.wait() == 0
            print(f"  [SPLIT-RENDERED] {out_mp4.name:30s} ({T} sync frames, wall={time.perf_counter()-t0:.1f}s)", flush=True)
            return out_mp4

        # === 1. Render Jump-Smash All 8 Modes ===
        card_js = clips_js_dir / "_card_js_intro.mp4"
        H.write_card_mp4(
            card_js,
            H.make_title_card(
                args.width, args.height, fonts,
                "真实羽毛球 (L = 4.1 m) · 全向移动与斜跳扣杀",
                "四足机器人多形态空中扣杀演示 (Step 32B)",
                "m = 5.2 g, L = 4.1 m, k = 0.2439 m^-1 | 16 kHz PhysX | Overall CSSR = 89.32% (100% BMS)",
                [
                    "1. 原地起跳垂直扣杀 (d = 0.00 m) + 0.4× 特写慢放",
                    "2–3. 向左 / 向右高速横移衔接起跳扣杀 (Zone A 92.97% > Zone B 89.06% > Zone C1 85.94%)",
                    "4–5. 直接向左 / 向右斜跳起扣（零跑动因果矢量斜向蹬伸 + 0.4× 特写慢放）",
                    "6–7. 后场前冲移动跳扣 & 直接向前斜跳起扣（真实高阻来球下精准击球入界）",
                    "8. 网前后撤移动跳扣（零触网后撤稳姿起跳，100% BMS 安全 · 0 摔倒）",
                ],
                accent_rgb=(52, 211, 153),
            ),
            seconds=2.8, fps=args.fps,
        )
        js_mp4s = [card_js] + [render_single_clip(s, clips_js_dir) for s in js_playlist]
        out_js_master = VID_OUT / "demo_jump_smash_all_modes_real_shuttle.mp4"
        H.concat_mp4s(js_mp4s, out_js_master)
        print(f"[DONE 1/4] {out_js_master}", flush=True)

        # === 2. Render Ground-Hit All Actions + Multi-Rally ===
        card_gh = clips_gh_dir / "_card_gh_intro.mp4"
        H.write_card_mp4(
            card_gh,
            H.make_title_card(
                args.width, args.height, fonts,
                "真实羽毛球 (L = 4.1 m) · 地面协同击球与多拍对打",
                "四足机械臂地面接球与连续回合演示 (eth_normal_hit)",
                "m = 5.2 g, L = 4.1 m, k = 0.2439 m^-1 | Zone A/B LRS = 88.28% / 87.50% | 0 Falls · 100% BMS",
                [
                    "1. 原地基准站位地面接球 + 0.4× 挥拍特写慢放 (z_hit ≈ 1.24 m)",
                    "2–3. 向左 / 向右全向移动追踪地面回球（因果 RK4 真实羽毛球轨迹预测）",
                    "4–5. 后场前冲接球 & 网前后撤稳姿接球（零触网、零摔倒）",
                    "6. 斜向联合步态移动接球（全身腿臂协调跟踪）",
                    "7. 连续多拍实战回合对打（真实高阻羽毛球连续回球，无复位不摔倒）",
                ],
                accent_rgb=(96, 165, 250),
            ),
            seconds=2.8, fps=args.fps,
        )
        gh_mp4s = [card_gh] + [render_single_clip(s, clips_gh_dir) for s in gh_playlist]
        out_gh_master = VID_OUT / "demo_ground_hit_all_actions_real_shuttle.mp4"
        H.concat_mp4s(gh_mp4s, out_gh_master)
        print(f"[DONE 2/4] {out_gh_master}", flush=True)

        # === 3. Render Exp. 2 Synchronized Split-Screen Comparison ===
        card_cmp = clips_cmp_dir / "_card_cmp_intro.mp4"
        H.write_card_mp4(
            card_cmp,
            H.make_title_card(
                args.width, args.height, fonts,
                "Exp. 2 跨模态同球对比 · 真实羽毛球 (L = 4.1 m)",
                "空中起跳扣杀 vs. 地面击球 同步分屏对比",
                "完全相同来球与起跑站位 (t = 0 严格同步发球 · 16 kHz PhysX · 100% BMS 安全)",
                [
                    "左侧 Ours (Jump-Smash, Step 32B)：网前上游高点 z ≈ 1.82 m 腾空俯冲扣杀 (θ ≈ -22°, T_opp ≈ 0.42 s, DSR = 89.32%)",
                    "右侧 Ground Hit (eth_normal_hit)：下游舒适高度 z ≈ 1.24 m 稳定合法回球，但受网高几何铁律锁定 θ ≈ +42° (DSR = 0.00%)",
                    "对比 1：原地基准站位 (d = 0.00 m) 同球同步对照 + 0.35× 击球慢放",
                    "对比 2：向左移动拦截 (Move Left) 同球同步对照 + 0.35× 击球慢放",
                    "对比 3：后场前冲移动 (Move Forward) 同球同步对照 + 0.35× 击球慢放",
                ],
                accent_rgb=(245, 158, 11),
            ),
            seconds=3.0, fps=args.fps,
        )
        CMP_CAM_SIDE = ([-2.70, -4.55, 2.25], [1.65, 0.0, 1.15], 19.5)
        CMP_CAM_REAR_L = ([-3.05, -3.45, 2.30], [1.55, 0.0, 1.15], 19.5)
        CMP_CAM_REAR_R = ([-3.05, +3.45, 2.30], [1.55, 0.0, 1.15], 19.5)
        if gh_man["clips"].get("exp2_pair_02_move_left_nom", {}).get("LRS"):
            pair2_spec = ("exp2_pair_02_move_left_nom", "02_move_left_jump",
                          "2/3  向左移动拦截 (Move Left) 同球同步对比",
                          "Identical Lateral-Offset Real-Shuttle Serve: Jump-Smash vs. Ground Hit (t=0 Synchronized)",
                          CMP_CAM_REAR_L)
        elif gh_man["clips"].get("exp2_pair_02_move_right", {}).get("LRS"):
            pair2_spec = ("exp2_pair_02_move_right", "03_move_right_jump",
                          "2/3  向右移动拦截 (Move Right) 同球同步对比",
                          "Identical Lateral-Offset Real-Shuttle Serve: Jump-Smash vs. Ground Hit (t=0 Synchronized)",
                          CMP_CAM_REAR_R)
        else:
            pair2_spec = ("exp2_pair_02_retreat", "08_move_backward_retreat",
                          "2/3  网前后撤拦截 (Near-Net Retreat) 同球同步对比",
                          "Identical Near-Net Real-Shuttle Serve: Jump-Smash vs. Ground Hit (t=0 Synchronized)",
                          CMP_CAM_SIDE)
        cmp_specs = [
            ("exp2_pair_01_d0", "01_inplace_d0",
             "1/3  原地基准站位 (d = 0.00 m) 同球同步对比",
             "Identical Real-Shuttle HighClear (L=4.1 m): Upstream Airborne Smash vs. Downstream Ground Lift",
             CMP_CAM_SIDE),
            pair2_spec,
            ("exp2_pair_03_move_forward", "06_move_forward_jump",
             "3/3  后场前冲移动 (Move Forward) 同球同步对比",
             "Identical Rear-Court Approach Real-Shuttle Serve: Jump-Smash vs. Ground Hit (t=0 Synchronized)",
             CMP_CAM_SIDE),
        ]
        cmp_mp4s = [card_cmp]
        for pk, jk, ttl, sub, cam in cmp_specs:
            if pk in gh_man["clips"] and jk in js_man["clips"]:
                cmp_mp4s.append(render_split_pair(pk, jk, ttl, sub, cam[0], cam[1], cam[2]))
        out_cmp_master = VID_OUT / "demo_exp2_jump_smash_vs_ground_hit_real_shuttle.mp4"
        H.concat_mp4s(cmp_mp4s, out_cmp_master)
        print(f"[DONE 3/4] {out_cmp_master}", flush=True)

        # === 4. Complete Master Reel ===
        card_all = VID_OUT / "_card_complete_intro.mp4"
        H.write_card_mp4(
            card_all,
            H.make_title_card(
                args.width, args.height, fonts,
                "Unitree Go2 + PiPER · Real Feathered Shuttlecock (L = 4.1 m)",
                "全套真实羽毛球物理仿真视频合集 (Exp. 1 & Exp. 2)",
                "Exact 16 kHz PhysX | m = 5.2 g, L = 4.1 m, k = 0.2439 m^-1 | 11,680 Trials 100% BMS Safe",
                [
                    "Part I   — Exp. 1 全向移动与直接斜跳 8 种扣杀形态 (Step 32B, Overall CSSR = 89.32%)",
                    "Part II  — Exp. 2 空中扣杀 vs. 地面击球 同球同步分屏对比 (DSR 89.32% vs. 0.00%, T_opp 缩短 0.531 s)",
                    "Part III — 地面协同接球 6 种全向移动击球 + 连续多拍实战回合 (eth_normal_hit, Zone A/B LRS 88%)",
                ],
                accent_rgb=(52, 211, 153),
            ),
            seconds=2.8, fps=args.fps,
        )
        out_complete = VID_OUT / "00_complete_real_shuttle_showcase.mp4"
        H.concat_mp4s([card_all] + js_mp4s + cmp_mp4s + gh_mp4s, out_complete)
        card_all.unlink(missing_ok=True)
        print(f"[DONE 4/4] {out_complete}", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
