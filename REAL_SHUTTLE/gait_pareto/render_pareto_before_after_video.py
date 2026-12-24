#!/usr/bin/env python3
"""Render photorealistic Isaac Sim RTX 1080p 50fps Side-by-Side Before vs. After Comparison Video
for the "Breaking the High-Return <-> Natural-Gait Trade-Off" Pareto breakthrough.

Left Panel  : Frozen Baseline (Step 32B) — 89.32% CSSR, GNI = 52.24 (shuffling approach + frog-squat landing z=0.15m)
Right Panel : Ours (Official-Unitree Action Corrector V2 + Stage-4 Upright Recovery) — 90.36% CSSR, GNI = 74.43
              (natural diagonal trot + smooth smash + upright canine ready-stance recovery z=0.30m, tilt=2.4°)

Output: `/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/GAIT_PARETO/demo_pareto_before_vs_after_16khz.mp4` + keyframes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_ROOT = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/GAIT_PARETO")
TRAJ_MAN = OUT_ROOT / "video_trajectories/manifest_before_after.json"
COURT_JSON = "/home/autodrive/LZQW/unitree_smash/configs/court_net_v4.json"
LEGACY_RENDER_MOD = Path("/home/autodrive/LZQW/EXP-paper/EXP.1/demo_video_jump_smash_shuttlecock/stage2_render_shuttlecock_video.py")
EN_RENDER_MOD = Path("/home/autodrive/LZQW/REAL_SHUTTLE/videos/stage2_render_all_real_shuttle_videos_en.py")


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def phase_label(pc: int, is_ours: bool, is_legal: bool) -> tuple[str, tuple[int, int, int]]:
    if pc == 4:
        return "STAGE-4 UPRIGHT RECOVERY ✓", (16, 163, 98)
    if pc == 3:
        return ("LANDING CATCH (→ UPRIGHT)" if is_ours else "FROG-SQUAT FREEZE (z=0.15m)"), ((16, 148, 112) if is_ours else (185, 68, 56))
    if pc == 2:
        return ("✓ AIRBORNE SMASH IN-BOUNDS" if is_legal else "AIRBORNE JUMP-SMASH"), ((22, 163, 74) if is_legal else (218, 88, 42))
    if pc == 1:
        return "FAST CROUCH BRIDGE", (196, 132, 24)
    return ("UNITREE ACTION CORRECTOR TROT" if is_ours else "LOCO V4 SHUFFLE APPROACH"), ((14, 138, 116) if is_ours else (71, 85, 105))


def draw_before_after_hud(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    fonts: dict,
    title: str,
    sub: str,
    sim_t: float,
    dur_s: float,
    l_phase: tuple[str, tuple[int, int, int]],
    r_phase: tuple[str, tuple[int, int, int]],
    l_live: tuple[float, float, float, bool],  # z, hip, tilt, f4
    r_live: tuple[float, float, float, bool],
    slowmo_label: str | None = None,
) -> np.ndarray:
    H, W2 = left_rgb.shape[:2]
    W = W2 * 2
    canvas = np.concatenate([left_rgb, right_rgb], axis=1)
    base = Image.fromarray(canvas, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # Center divider
    draw.rectangle((W2 - 3, 108, W2 + 3, H - 72), fill=(240, 246, 252, 235))

    # Top header
    draw.rounded_rectangle((20, 12, W - 20, 98), radius=13, fill=(10, 18, 28, 226), outline=(16, 185, 129, 200), width=2)
    pill_txt = "Pareto V2 · 16 kHz"
    pb = draw.textbbox((0, 0), pill_txt, font=fonts["hud_policy"])
    pill_x2 = 36 + (pb[2] - pb[0]) + 30
    draw.rounded_rectangle((36, 24, pill_x2, 64), radius=9, fill=(16, 185, 129, 238))
    draw.text((51, 33), pill_txt, font=fonts["hud_policy"], fill=(10, 18, 26, 255))
    title_x = pill_x2 + 20
    draw.text((title_x, 21), title, font=fonts["hud_title"], fill=(246, 250, 255, 255))
    draw.text((title_x, 61), sub, font=fonts["hud_sub"], fill=(172, 198, 218, 255))

    rx = W - 336
    draw.text((rx, 22), f"t = {sim_t:4.2f}s / {dur_s:4.2f}s", font=fonts["hud_mono"], fill=(242, 248, 254, 255))
    if slowmo_label:
        sb = draw.textbbox((0, 0), slowmo_label, font=fonts["hud_badge"])
        sw = (sb[2] - sb[0]) + 22
        draw.rounded_rectangle((rx, 56, rx + sw, 88), radius=7, fill=(214, 132, 20, 242))
        draw.text((rx + 11, 63), slowmo_label, font=fonts["hud_badge"], fill=(255, 252, 235, 255))
    else:
        draw.text((rx, 61), "Identical Serve & t = 0 Launch", font=fonts["hud_sub"], fill=(142, 218, 190, 255))

    # Left panel header (BEFORE: Frozen Baseline)
    draw.rounded_rectangle((28, 112, 540, 158), radius=10, fill=(32, 38, 48, 224), outline=(148, 163, 184, 220), width=2)
    draw.text((42, 125), "BEFORE: Frozen Baseline (Step 32B · GNI 52.2)", font=fonts["split_badge"], fill=(226, 232, 240, 255))
    l_txt, l_bg = l_phase
    draw.rounded_rectangle((552, 115, W2 - 16, 155), radius=8, fill=(l_bg[0], l_bg[1], l_bg[2], 232))
    lb = draw.textbbox((0, 0), l_txt, font=fonts["split_badge"])
    lx = 552 + max(8, ((W2 - 16 - 552) - (lb[2] - lb[0])) // 2)
    draw.text((lx, 126), l_txt, font=fonts["split_badge"], fill=(255, 255, 255, 255))

    # Right panel header (AFTER: Ours)
    draw.rounded_rectangle((W2 + 16, 112, W2 + 558, 158), radius=10, fill=(10, 36, 28, 224), outline=(16, 185, 129, 230), width=2)
    draw.text((W2 + 30, 125), "AFTER: Ours (Unitree Corrector + S4 · GNI 74.4)", font=fonts["split_badge"], fill=(116, 242, 188, 255))
    r_txt, r_bg = r_phase
    draw.rounded_rectangle((W2 + 570, 115, W - 28, 155), radius=8, fill=(r_bg[0], r_bg[1], r_bg[2], 232))
    rb = draw.textbbox((0, 0), r_txt, font=fonts["split_badge"])
    rx_p = (W2 + 570) + max(8, ((W - 28 - (W2 + 570)) - (rb[2] - rb[0])) // 2)
    draw.text((rx_p, 126), r_txt, font=fonts["split_badge"], fill=(255, 255, 255, 255))

    # Live bottom biomechanical gauges!
    lz, lhip, ltilt, lf4 = l_live
    rz, rhip, rtilt, rf4 = r_live
    draw.rounded_rectangle((20, H - 66, W2 - 8, H - 14), radius=10, fill=(22, 26, 34, 228), outline=(148, 163, 184, 180), width=2)
    l_line = f"Live z={lz:.3f}m | Hip={lhip:4.1f}° | Tilt={ltilt:4.1f}° | 4-Foot={'YES' if lf4 else 'NO '} | FIXED128: 89.32% CSSR · GNI 52.2"
    draw.text((34, H - 50), l_line, font=fonts["split_metric"], fill=(226, 232, 240, 255))

    draw.rounded_rectangle((W2 + 8, H - 66, W - 20, H - 14), radius=10, fill=(10, 28, 22, 228), outline=(16, 185, 129, 200), width=2)
    r_line = f"Live z={rz:.3f}m | Hip={rhip:4.1f}° | Tilt={rtilt:4.1f}° | 4-Foot={'YES' if rf4 else 'NO '} | FIXED128: 90.36% CSSR · GNI 74.4"
    draw.text((W2 + 22, H - 50), r_line, font=fonts["split_metric"], fill=(176, 250, 212, 255))

    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--headless", action="store_true", default=False)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--shuttle-scale", type=float, default=1.15)
    args = ap.parse_args()

    H = load_mod(LEGACY_RENDER_MOD, "rtx_scene_helpers_pareto")
    EN = load_mod(EN_RENDER_MOD, "en_hud_helpers_pareto")
    _orig_build_sc = H.build_shuttlecock_meshes
    H.build_shuttlecock_meshes = lambda scale=args.shuttle_scale: _orig_build_sc(scale=float(args.shuttle_scale))
    _orig_build_sp = H.build_sphere_mesh_data
    _trail_mul = float(args.shuttle_scale) / 2.25
    H.build_sphere_mesh_data = lambda radius=0.03, lat_seg=10, lon_seg=14: _orig_build_sp(radius=float(radius) * _trail_mul, lat_seg=lat_seg, lon_seg=lon_seg)

    man = json.loads(TRAJ_MAN.read_text())
    clips_dir = OUT_ROOT / "video_clips"
    kf_dir = OUT_ROOT / "video_keyframes"
    clips_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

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
        H.set_camera_pose(stage, cam_path, [-2.55, -4.05, 2.05], [1.15, 0.0, 0.88], 22.0)
        try:
            import omni.kit.viewport.utility as vp_util
            vp = vp_util.get_active_viewport()
            if vp is not None:
                vp.set_active_camera(cam_path)
        except Exception:
            pass

        rp_half = rep.create.render_product(cam_path, (args.width // 2, args.height))
        rgb_half = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb_half.attach([rp_half])

        def grab_half(extra_steps: int = 1) -> np.ndarray:
            for _ in range(extra_steps):
                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)
            return np.ascontiguousarray(np.asarray(rgb_half.get_data())[:, :, :3], dtype=np.uint8)

        for _ in range(8):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)

        fonts = EN.init_en_fonts()

        card_intro = clips_dir / "_card_intro.mp4"
        H.write_card_mp4(
            card_intro,
            EN.make_title_card_en(
                args.width, args.height, fonts,
                "PARETO BREAKTHROUGH · REAL FEATHERED SHUTTLECOCK (L = 4.1 m)",
                "Breaking the High-Return ↔ Natural-Gait Trade-Off",
                "Dual-Policy Official-Unitree Action Corrector V2 + Closed-Loop Stage-4 Upright Recovery (16 kHz)",
                [
                    "Left  (BEFORE — Frozen Step 32B): 89.32% CSSR, GNI = 52.24 — shuffling approach & slumped frog-squat landing (z = 0.154 m)",
                    "Right (AFTER  — Ours Pareto V2):  90.36% CSSR (+1.04 pp!), GNI = 74.43 (+22.2 pts) — natural trot & upright landing (z = 0.295 m)",
                    "Approach Trot Fidelity: 38.6% → 54.7% | Stance Slip: -44.4% | Torque Rate: -19.4% | Jump Jerk: -45.5%",
                    "Post-Landing Recovery: Height 0.154 → 0.295 m | Tilt 11.5° → 2.4° | 4-Foot Lock 60.4% → 96.0% | Pose Error -71.0%",
                    "100.0% Go2 69% SoC BMS Safe across all 512 Held-Out FIXED128 Trials (Zero Leakage, Exact 16 kHz PhysX)",
                ],
                accent_rgb=(16, 185, 129),
            ),
            seconds=3.4, fps=args.fps,
        )

        # Closer side/rear-3/4 cameras that clearly showcase leg swing clearance + post-landing upright recovery!
        pair_defs = [
            ("pair_01_move_left",
             "1/3  Lateral Approach Left (+Y, d = 0.34 m) → Jump-Smash → Recovery",
             "Notice Cleaner Diagonal Trot (Left vs. Right) & Upright Ready-Stance Recovery after Touchdown",
             ([-2.75, -2.55, 1.85], [0.95, 0.05, 0.78], 21.5)),
            ("pair_02_move_forward",
             "2/3  Rear-Court Forward Approach (+X, d = 0.38 m) → Jump-Smash → Recovery",
             "Full-Speed Forward Approach + High-Altitude Smash + Crisp Rise from Touchdown to z = 0.30 m",
             ([-2.25, -3.75, 1.80], [0.95, 0.0, 0.80], 21.5)),
            ("pair_03_move_backward",
             "3/3  Near-Net Backward Retreat (-X, d = 0.28 m) → Jump-Smash → Recovery",
             "Net-Safe Retreat + Downward Smash + Level Upright Ready Stance (Tilt 11.5° → 2.4°)",
             ([-2.25, -3.75, 1.80], [1.00, 0.0, 0.80], 21.5)),
        ]

        out_clips = [card_intro]
        for pkey, title, sub, (cam_eye, cam_tgt, cam_fl) in pair_defs:
            p = man["pairs"][pkey]
            bd = np.load(p["base_npz"], allow_pickle=False)
            od = np.load(p["ours_npz"], allow_pickle=False)
            bn = [str(x) for x in bd["body_names"].tolist()]
            st = bd["sim_times"]
            T = len(st)
            dur = float(st[-1])

            H.set_camera_pose(stage, cam_path, cam_eye, cam_tgt, cam_fl)
            H.set_scene_markers(handles, start_xy=p["start_xy"], anchor_xy=p["anchor_xy"], land_xy=None)
            left_frames = []
            for fi in range(T):
                hist = [bd["shuttle_pos_local"][max(0, fi - k)] for k in range(6)]
                H.update_robot_and_shuttle(handles, bn, bd["body_pos_local"][fi], bd["body_quat_w"][fi], hist, bd["shuttle_vel_w"][fi])
                if bool(bd["legal_mask"][fi]) and p["base"].get("land_xy") is not None:
                    H.set_scene_markers(handles, start_xy=p["start_xy"], anchor_xy=p["anchor_xy"], land_xy=p["base"]["land_xy"])
                left_frames.append(grab_half(extra_steps=(2 if fi == 0 else 1)))

            H.set_camera_pose(stage, cam_path, cam_eye, cam_tgt, cam_fl)
            H.set_scene_markers(handles, start_xy=p["start_xy"], anchor_xy=p["anchor_xy"], land_xy=None)
            right_frames = []
            for fi in range(T):
                hist = [od["shuttle_pos_local"][max(0, fi - k)] for k in range(6)]
                H.update_robot_and_shuttle(handles, bn, od["body_pos_local"][fi], od["body_quat_w"][fi], hist, od["shuttle_vel_w"][fi])
                if bool(od["legal_mask"][fi]) and p["ours"].get("land_xy") is not None:
                    H.set_scene_markers(handles, start_xy=p["start_xy"], anchor_xy=p["anchor_xy"], land_xy=p["ours"]["land_xy"])
                right_frames.append(grab_half(extra_steps=(2 if fi == 0 else 1)))

            out_mp4 = clips_dir / f"{pkey}.mp4"
            proc = H.open_ffmpeg(out_mp4, args.width, args.height, args.fps)
            t0 = time.perf_counter()
            last_comp = None
            kf_approach = min(T - 1, int(round(0.45 / 0.02)))
            kf_landing = T - 5
            try:
                for fi in range(T):
                    sim_t = float(st[fi])
                    lp = phase_label(int(bd["phase_code"][fi]), False, bool(bd["legal_mask"][fi]))
                    rp = phase_label(int(od["phase_code"][fi]), True, bool(od["legal_mask"][fi]))
                    l_live = (float(bd["z_base"][fi]), float(bd["hip_deg"][fi]), float(bd["tilt_deg"][fi]), bool(bd["f4_mask"][fi]))
                    r_live = (float(od["z_base"][fi]), float(od["hip_deg"][fi]), float(od["tilt_deg"][fi]), bool(od["f4_mask"][fi]))
                    comp = draw_before_after_hud(left_frames[fi], right_frames[fi], fonts, title, sub, sim_t, dur, lp, rp, l_live, r_live)
                    proc.stdin.write(comp.tobytes())
                    last_comp = comp
                    if fi == kf_approach:
                        Image.fromarray(comp).save(kf_dir / f"{pkey}_approach_kf.png")
                    if fi == kf_landing:
                        Image.fromarray(comp).save(kf_dir / f"{pkey}_landing_kf.png")
                # Hold final frame 0.8s so viewer clearly sees frog-squat vs upright canine ready stance!
                for _ in range(int(round(0.80 * args.fps))):
                    proc.stdin.write(last_comp.tobytes())

                # Slow-mo replay of post-landing standup (last 1.15 s at 0.4x!) for pair 1 & pair 2
                if pkey in ("pair_01_move_left", "pair_02_move_forward"):
                    s0 = max(0, T - int(round(1.15 / 0.02)))
                    for fi in range(s0, T):
                        sim_t = float(st[fi])
                        lp = phase_label(int(bd["phase_code"][fi]), False, bool(bd["legal_mask"][fi]))
                        rp = phase_label(int(od["phase_code"][fi]), True, bool(od["legal_mask"][fi]))
                        l_live = (float(bd["z_base"][fi]), float(bd["hip_deg"][fi]), float(bd["tilt_deg"][fi]), bool(bd["f4_mask"][fi]))
                        r_live = (float(od["z_base"][fi]), float(od["hip_deg"][fi]), float(od["tilt_deg"][fi]), bool(od["f4_mask"][fi]))
                        comp = draw_before_after_hud(
                            left_frames[fi], right_frames[fi], fonts, title, sub, sim_t, dur, lp, rp, l_live, r_live,
                            slowmo_label="0.4× RECOVERY SLOW-MO",
                        )
                        if fi == T - 5 and pkey == "pair_01_move_left":
                            Image.fromarray(comp).save(kf_dir / f"{pkey}_slowmo_kf.png")
                        raw_b = comp.tobytes()
                        for _ in range(3 if fi % 2 == 0 else 2):
                            proc.stdin.write(raw_b)
            finally:
                proc.stdin.close(); assert proc.wait() == 0
            out_clips.append(out_mp4)
            print(f"  [RENDERED SPLIT] {out_mp4.name} ({T} frames, wall={time.perf_counter()-t0:.1f}s)", flush=True)

        master_mp4 = OUT_ROOT / "demo_pareto_before_vs_after_16khz.mp4"
        H.concat_mp4s(out_clips, master_mp4)
        print(f"[DONE VIDEO] {master_mp4}", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
