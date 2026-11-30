#!/usr/bin/env python3
"""Composite a crisp broadcast HUD overlay onto the headed Isaac Sim 6.0.1 128-env video."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG_EXE = "/home/autodrive/Isaac/env_isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
FONT_CJK_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_SANS_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def draw_checkmark_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int):
    # Bright green badge circle + crisp white checkmark vector
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(26, 206, 98, 255), outline=(145, 255, 185, 255), width=2)
    pts = [
        (cx - int(0.45 * r), cy + int(0.02 * r)),
        (cx - int(0.12 * r), cy + int(0.36 * r)),
        (cx + int(0.48 * r), cy - int(0.34 * r)),
    ]
    draw.line(pts, fill=(255, 255, 255, 255), width=max(3, r // 4), joint="curve")


def draw_hud_frame(
    frame_rgb: np.ndarray,
    sim_t: float,
    relaxed_mask: np.ndarray,
    contact_cnt: int,
    ball_cnt: int,
    rec_cnt: int,
    bg_cnt: int,
    bg_mask: np.ndarray,
    is_final_hold: bool,
    metrics: dict,
    fonts: dict,
) -> np.ndarray:
    H, W = frame_rgb.shape[:2]
    base = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    ok_cnt = int(relaxed_mask.sum())
    pct = 100.0 * ok_cnt / 128.0

    # --- 1. Top sleek dark-glass header bar ---
    draw.rounded_rectangle(
        (24, 14, W - 24, 96),
        radius=14,
        fill=(10, 18, 26, 218),
        outline=(52, 198, 132, 160),
        width=2,
    )

    # Title + subtitle (left)
    draw.text(
        (46, 23),
        "Isaac Sim 128-Env 官方评测  ·  INDEPENDENT512 Batch 0",
        font=fonts["title"],
        fill=(242, 248, 252, 255),
    )
    draw.text(
        (46, 59),
        "128 Parallel Unitree Go2 + PiPER  |  Policy: ppo_run03_dyna_wm / iter_02  |  16 kHz PhysX · Relaxed Complete5",
        font=fonts["sub"],
        fill=(160, 188, 204, 255),
    )

    # Center-right live checkmark counter & progress bar
    cx_box = 1085
    draw_checkmark_icon(draw, cx_box + 22, 54, 21)
    draw.text(
        (cx_box + 54, 20),
        f"宽松成功  {ok_cnt:3d} / 128  ({pct:4.1f}%)",
        font=fonts["counter"],
        fill=(88, 255, 152, 255) if ok_cnt > 0 else (210, 225, 235, 255),
    )
    # Progress bar
    bar_x0, bar_y0, bar_w, bar_h = cx_box + 54, 66, 360, 11
    draw.rounded_rectangle((bar_x0, bar_y0, bar_x0 + bar_w, bar_y0 + bar_h), radius=5, fill=(32, 46, 58, 230))
    fill_w = int(round(bar_w * (ok_cnt / 128.0)))
    if fill_w > 0:
        draw.rounded_rectangle(
            (bar_x0, bar_y0, bar_x0 + max(8, fill_w), bar_y0 + bar_h),
            radius=5,
            fill=(34, 226, 114, 255),
        )

    # Right timer & phase pill
    rx = W - 365
    draw.text(
        (rx, 22),
        f"t = {min(sim_t, 8.00):4.2f}s / 8.00s",
        font=fonts["mono"],
        fill=(242, 248, 252, 255),
    )
    if is_final_hold:
        phase_txt, phase_bg, phase_fg = "EVALUATION COMPLETE", (22, 168, 86, 235), (255, 255, 255, 255)
    elif sim_t < 2.00:
        phase_txt, phase_bg, phase_fg = "PHASE 1 · PREP & CROUCH", (42, 82, 128, 230), (225, 240, 255, 255)
    elif sim_t < 3.20:
        phase_txt, phase_bg, phase_fg = "PHASE 2 · SERVE & AIR SMASH", (196, 132, 24, 235), (255, 250, 230, 255)
    else:
        phase_txt, phase_bg, phase_fg = "PHASE 3 · LANDING & RECOVERY", (20, 146, 92, 235), (235, 255, 242, 255)

    draw.rounded_rectangle((rx, 57, W - 44, 85), radius=7, fill=phase_bg)
    draw.text((rx + 14, 62), phase_txt, font=fonts["badge"], fill=phase_fg)

    # --- 2. Upper-left live funnel card (in clean empty left slate triangle) ---
    draw.rounded_rectangle(
        (24, 112, 316, 272),
        radius=12,
        fill=(10, 18, 26, 208),
        outline=(65, 110, 130, 150),
        width=1,
    )
    draw.text((40, 122), "LIVE METRICS (128 ENVS)", font=fonts["card_hdr"], fill=(148, 188, 208, 255))
    rows = [
        ("Airborne Smash", f"{contact_cnt:3d} / 128", (220, 234, 244, 255)),
        ("Ball In Target", f"{ball_cnt:3d} / 128", (120, 224, 245, 255)),
        ("Stable Recovery", f"{rec_cnt:3d} / 128", (150, 242, 185, 255)),
        ("Relaxed Success", f"{ok_cnt:3d} / 128", (76, 255, 146, 255)),
        ("Body Ground", f"{bg_cnt:3d} / 128", (245, 138, 124, 255)),
    ]
    for idx, (lbl, val, col) in enumerate(rows):
        y = 148 + idx * 23
        draw.text((40, y), lbl, font=fonts["row"], fill=(190, 210, 222, 255))
        draw.text((206, y), val, font=fonts["row_mono"], fill=col)

    # --- 3. Upper-right 8x16 Live Arena Map (in clean empty right slate triangle) ---
    mx0, my0, mx1, my1 = W - 316, 112, W - 24, 272
    draw.rounded_rectangle(
        (mx0, my0, mx1, my1),
        radius=12,
        fill=(10, 18, 26, 208),
        outline=(65, 110, 130, 150),
        width=1,
    )
    draw.text((mx0 + 16, my0 + 10), "128-DOG LIVE GRID (8×16)", font=fonts["card_hdr"], fill=(148, 188, 208, 255))

    # Draw 8 rows (row 7 at top, row 0 at bottom to match camera perspective from -X looking +X!) x 16 cols (col 15 left..col 0 right? Let's match exact Y-axis!)
    # Looking from -X toward +X with +Z up: screen-left is +Y (col 15), screen-right is -Y (col 0)!
    cell_w, cell_h, gap = 14, 11, 2
    grid_x0 = mx0 + 18
    grid_y0 = my0 + 36
    for r in range(8):
        vis_r = 7 - r  # far row (+X) at top of map, near row (-X) at bottom
        for c in range(16):
            vis_c = c  # matches 3D camera left-to-right exact column order!
            env_idx = r * 16 + c
            x0 = grid_x0 + vis_c * (cell_w + gap)
            y0 = grid_y0 + vis_r * (cell_h + gap)
            if relaxed_mask[env_idx]:
                col = (34, 228, 114, 255)
            elif bg_mask[env_idx]:
                col = (192, 68, 62, 220)
            else:
                col = (44, 62, 76, 210)
            draw.rounded_rectangle((x0, y0, x0 + cell_w, y0 + cell_h), radius=2, fill=col)

    # Legend under mini grid
    ly = my1 - 21
    draw.rectangle((mx0 + 18, ly + 2, mx0 + 28, ly + 12), fill=(34, 228, 114, 255))
    draw.text((mx0 + 34, ly), "Success", font=fonts["tiny"], fill=(195, 225, 208, 255))
    draw.rectangle((mx0 + 108, ly + 2, mx0 + 118, ly + 12), fill=(192, 68, 62, 220))
    draw.text((mx0 + 124, ly), "Fall", font=fonts["tiny"], fill=(225, 185, 180, 255))
    draw.rectangle((mx0 + 170, ly + 2, mx0 + 180, ly + 12), fill=(44, 62, 76, 210))
    draw.text((mx0 + 186, ly), "Active/Other", font=fonts["tiny"], fill=(175, 195, 208, 255))

    # --- 4. Clean final summary banner in open slate gap above row 7 (ZERO court overlap!) ---
    if is_final_hold:
        strict_c5 = metrics.get("strict_complete5", 0)
        banner_w = 1080
        bx0 = (W - banner_w) // 2
        by0 = 114
        by1 = 172
        draw.rounded_rectangle(
            (bx0, by0, bx0 + banner_w, by1),
            radius=12,
            fill=(10, 24, 19, 232),
            outline=(56, 232, 130, 225),
            width=2,
        )
        draw_checkmark_icon(draw, bx0 + 34, (by0 + by1) // 2, 17)
        draw.text(
            (bx0 + 66, by0 + 15),
            f"Official Eval Complete  ·  Relaxed: {ok_cnt}/128 ({pct:.1f}%)  ·  Strict: {strict_c5}/128 ({100.0*strict_c5/128:.1f}%)  ·  Num Failures: {metrics.get('numerical_failures', 0)}",
            font=fonts["banner"],
            fill=(238, 255, 245, 255),
        )

    out = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-video", type=Path, required=True)
    parser.add_argument("--traj", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=50)
    args = parser.parse_args()

    data = np.load(args.traj, allow_pickle=False)
    relaxed_masks = data["relaxed_success_mask"]
    contact_masks = data["contact_mask"]
    ball_masks = data["ball_ok_mask"]
    rec_masks = data["recovery_mask"]
    bg_masks = data["body_ground_mask"]
    sim_times = data["sim_times"]
    T = len(sim_times)
    metrics = json.loads(args.metrics.read_text())

    fonts = {
        "title": load_font(FONT_CJK_BOLD, 24),
        "sub": load_font(FONT_SANS_BOLD, 14),
        "counter": load_font(FONT_CJK_BOLD, 28),
        "mono": load_font(FONT_MONO_BOLD, 23),
        "badge": load_font(FONT_SANS_BOLD, 14),
        "card_hdr": load_font(FONT_SANS_BOLD, 13),
        "row": load_font(FONT_SANS_BOLD, 15),
        "row_mono": load_font(FONT_MONO_BOLD, 15),
        "tiny": load_font(FONT_SANS_BOLD, 12),
        "banner": load_font(FONT_SANS_BOLD, 21),
    }

    # Decode raw frames via ffmpeg stdout pipe and re-encode with HUD via ffmpeg stdin pipe
    dec_cmd = [
        FFMPEG_EXE,
        "-i", str(args.raw_video),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    enc_cmd = [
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
        "-preset", "slow",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(args.output),
    ]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frame_bytes = args.width * args.height * 3
    idx = 0
    t0 = time.perf_counter()
    kf_dir = args.output.parent / "final_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((args.height, args.width, 3))
            ti = min(idx, T - 1)
            is_hold = idx >= T
            comp = draw_hud_frame(
                frame,
                sim_t=float(sim_times[ti]),
                relaxed_mask=relaxed_masks[ti],
                contact_cnt=int(contact_masks[ti].sum()),
                ball_cnt=int(ball_masks[ti].sum()),
                rec_cnt=int(rec_masks[ti].sum()),
                bg_cnt=int(bg_masks[ti].sum()),
                bg_mask=bg_masks[ti],
                is_final_hold=is_hold,
                metrics=metrics,
                fonts=fonts,
            )
            enc.stdin.write(comp.tobytes())
            if idx in (0, 120, 155, 220, T - 1, T + 30):
                Image.fromarray(comp).save(kf_dir / f"final_frame_{idx:03d}.png")
            idx += 1
            if idx % 100 == 0:
                print(f"[COMPOSE] processed {idx} frames in {time.perf_counter() - t0:.1f}s", flush=True)
    finally:
        dec.stdout.close()
        dec.wait()
        enc.stdin.close()
        ret = enc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg encoder failed: {ret}")
    print(f"[COMPOSE] Done! Wrote {idx} frames -> {args.output} ({args.output.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
