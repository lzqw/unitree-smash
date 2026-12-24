#!/usr/bin/env python3
"""Stage 2 (English Edition): Photorealistic Isaac Sim RTX 1080p 50fps Renderer for ALL Real Feathered
Shuttlecock (m = 5.2 g, L = 4.1 m, k = 0.243902 m^-1, BWF 1.15x realistic visual scale) Videos
in `/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos_en/`:

1. `demo_jump_smash_all_modes_real_shuttle_en.mp4` + 8 individual clips (`clips_jump_smash/`)
2. `demo_ground_hit_all_actions_real_shuttle_en.mp4` + 7 individual clips (`clips_ground_hit/`)
3. `demo_exp2_jump_smash_vs_ground_hit_real_shuttle_en.mp4` + 3 split-screen clips (`clips_exp2_compare/`)
4. `00_complete_real_shuttle_showcase_en.mp4` — Complete English Master Reel.

Reuses the exact verified 16 kHz PhysX trajectories from `REAL_SHUTTLE/videos/trajectories_*`
with 100% English publication-grade HUD, title cards, phase badges, and telemetry overlays.
Chinese edition (`videos/`) and legacy EXP.1/EXP.2 files are never modified.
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

SRC_TRAJ_ROOT = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos")
VID_OUT = Path("/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/videos_en")
JS_MANIFEST = SRC_TRAJ_ROOT / "trajectories_jump_smash/manifest_jump_smash.json"
GH_MANIFEST = SRC_TRAJ_ROOT / "trajectories_ground_hit/manifest_ground_hit.json"
RALLY_MANIFEST = SRC_TRAJ_ROOT / "trajectories_ground_hit/manifest_rally.json"
COURT_JSON = "/home/autodrive/LZQW/unitree_smash/configs/court_net_v4.json"
LEGACY_RENDER_MOD = Path("/home/autodrive/LZQW/EXP-paper/EXP.1/demo_video_jump_smash_shuttlecock/stage2_render_shuttlecock_video.py")

FONT_EN_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_EN_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_EN_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def load_scene_helpers():
    """Import read-only 3D scene & shuttlecock mesh helpers without touching legacy files."""
    spec = importlib.util.spec_from_file_location("rtx_scene_helpers_en", str(LEGACY_RENDER_MOD))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def init_en_fonts() -> dict:
    def lf(p: str, sz: int):
        return ImageFont.truetype(p, sz)

    return {
        "card_super": lf(FONT_EN_BOLD, 25),
        "card_title": lf(FONT_EN_BOLD, 46),
        "card_sub": lf(FONT_EN_REG, 24),
        "card_body": lf(FONT_EN_REG, 22),
        "card_foot": lf(FONT_EN_BOLD, 18),
        "hud_policy": lf(FONT_EN_BOLD, 19),
        "hud_title": lf(FONT_EN_BOLD, 25),
        "hud_sub": lf(FONT_EN_REG, 16),
        "hud_mono": lf(FONT_EN_MONO, 22),
        "hud_badge": lf(FONT_EN_BOLD, 16),
        "hud_metric": lf(FONT_EN_BOLD, 18),
        "split_badge": lf(FONT_EN_BOLD, 16),
        "split_metric": lf(FONT_EN_BOLD, 15),
    }


def make_title_card_en(
    W: int, H: int, fonts: dict, super_tag: str, title: str, subtitle: str, bullets: list[str], accent_rgb=(46, 204, 138)
) -> np.ndarray:
    img = Image.new("RGB", (W, H), (11, 18, 28))
    draw = ImageDraw.Draw(img)
    ar, ag, ab = accent_rgb
    draw.rectangle((0, 0, W, 8), fill=(ar, ag, ab))
    draw.rectangle((0, H - 8, W, H), fill=(ar, ag, ab))
    draw.rounded_rectangle((100, 105, W - 100, H - 105), radius=24, fill=(16, 26, 40), outline=(ar, ag, ab), width=3)

    tb = draw.textbbox((0, 0), super_tag, font=fonts["card_super"])
    pw = min(W - 320, (tb[2] - tb[0]) + 56)
    draw.rounded_rectangle((150, 155, 150 + pw, 208), radius=12, fill=(ar // 4, ag // 4, ab // 4), outline=(ar, ag, ab), width=2)
    draw.text((178, 166), super_tag, font=fonts["card_super"], fill=(min(255, ar + 75), min(255, ag + 75), min(255, ab + 75)))

    draw.text((150, 240), title, font=fonts["card_title"], fill=(244, 249, 255))
    draw.text((150, 316), subtitle, font=fonts["card_sub"], fill=(166, 194, 214))
    draw.line((150, 372, W - 150, 372), fill=(48, 72, 96), width=2)

    y = 408
    for b in bullets:
        draw.ellipse((156, y + 9, 170, y + 23), fill=(ar, ag, ab))
        draw.text((190, y), b, font=fonts["card_body"], fill=(224, 236, 246))
        y += 54

    draw.text(
        (150, H - 165),
        "Isaac Sim RTX  ·  Exact 16 kHz PhysX (21.485 kg Go2 + PiPER + AXFORCE80)  ·  Real Feathered Shuttlecock (L = 4.1 m)",
        font=fonts["card_foot"], fill=(120, 148, 172),
    )
    return np.asarray(img, dtype=np.uint8)


def draw_hud_en(
    frame_rgb: np.ndarray,
    fonts: dict,
    policy_tag: str,
    policy_accent: tuple[int, int, int],
    action_title: str,
    action_sub: str,
    sim_t: float,
    dur_s: float,
    phase_text: str,
    phase_bg: tuple[int, int, int],
    bottom_metrics: str,
    slowmo_label: str | None = None,
) -> np.ndarray:
    H, W = frame_rgb.shape[:2]
    base = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    ar, ag, ab = policy_accent

    # Top bar
    draw.rounded_rectangle((24, 16, W - 24, 108), radius=14, fill=(10, 18, 28, 218), outline=(ar, ag, ab, 180), width=2)
    draw.rounded_rectangle((42, 30, 345, 70), radius=9, fill=(ar, ag, ab, 235))
    pb = draw.textbbox((0, 0), policy_tag, font=fonts["hud_policy"])
    px = 42 + max(10, (303 - (pb[2] - pb[0])) // 2)
    draw.text((px, 39), policy_tag, font=fonts["hud_policy"], fill=(10, 18, 26, 255))

    draw.text((366, 25), action_title, font=fonts["hud_title"], fill=(246, 250, 255, 255))
    draw.text((366, 68), action_sub, font=fonts["hud_sub"], fill=(172, 198, 218, 255))

    rx = W - 398
    draw.text((rx, 24), f"t = {sim_t:4.2f}s / {dur_s:4.2f}s", font=fonts["hud_mono"], fill=(242, 248, 254, 255))
    if slowmo_label:
        sb = draw.textbbox((0, 0), slowmo_label, font=fonts["hud_badge"])
        sw = (sb[2] - sb[0]) + 28
        draw.rounded_rectangle((rx - sw - 18, 25, rx - 18, 59), radius=8, fill=(214, 132, 20, 238))
        draw.text((rx - sw - 4, 33), slowmo_label, font=fonts["hud_badge"], fill=(255, 252, 235, 255))

    pr, pg, pb_c = phase_bg
    draw.rounded_rectangle((rx, 62, W - 42, 95), radius=8, fill=(pr, pg, pb_c, 235))
    phb = draw.textbbox((0, 0), phase_text, font=fonts["hud_badge"])
    phx = rx + max(10, ((W - 42 - rx) - (phb[2] - phb[0])) // 2)
    draw.text((phx, 69), phase_text, font=fonts["hud_badge"], fill=(255, 255, 255, 255))

    # Bottom bar
    draw.rounded_rectangle((24, H - 64, W - 24, H - 16), radius=11, fill=(10, 18, 28, 208), outline=(66, 98, 126, 155), width=1)
    draw.text((44, H - 51), bottom_metrics, font=fonts["hud_metric"], fill=(228, 240, 250, 255))
    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def draw_split_hud_en(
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
    H, W2 = left_rgb.shape[:2]
    W = W2 * 2
    canvas = np.concatenate([left_rgb, right_rgb], axis=1)
    base = Image.fromarray(canvas, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # Center crisp divider
    draw.rectangle((W2 - 3, 108, W2 + 3, H - 72), fill=(240, 246, 252, 235))

    # Top unified header
    draw.rounded_rectangle((20, 12, W - 20, 98), radius=13, fill=(10, 18, 28, 224), outline=(52, 211, 153, 185), width=2)
    draw.rounded_rectangle((36, 24, 344, 64), radius=9, fill=(52, 211, 153, 235))
    draw.text((54, 33), "Exp. 2 Paired · L = 4.1 m", font=fonts["hud_policy"], fill=(10, 18, 26, 255))
    draw.text((364, 21), pair_title, font=fonts["hud_title"], fill=(246, 250, 255, 255))
    draw.text((364, 61), pair_sub, font=fonts["hud_sub"], fill=(172, 198, 218, 255))

    rx = W - 318
    draw.text((rx, 24), f"t = {sim_t:4.2f}s / {dur_s:4.2f}s", font=fonts["hud_mono"], fill=(242, 248, 254, 255))
    if slowmo_label:
        sb = draw.textbbox((0, 0), slowmo_label, font=fonts["hud_badge"])
        sw = (sb[2] - sb[0]) + 26
        draw.rounded_rectangle((rx - sw - 16, 24, rx - 16, 58), radius=8, fill=(214, 132, 20, 240))
        draw.text((rx - sw - 3, 32), slowmo_label, font=fonts["hud_badge"], fill=(255, 252, 235, 255))
    draw.text((rx, 61), "Synchronized t = 0 Launch", font=fonts["hud_sub"], fill=(142, 218, 190, 255))

    # Left panel badge (Ours Jump-Smash)
    draw.rounded_rectangle((28, 112, 558, 158), radius=10, fill=(12, 34, 28, 218), outline=(52, 211, 153, 220), width=2)
    draw.text((42, 125), "Ours: Jump-Smash (Step 32B) · Airborne Attack", font=fonts["split_badge"], fill=(116, 242, 188, 255))
    l_txt, l_bg = js_phase
    draw.rounded_rectangle((570, 115, W2 - 16, 155), radius=8, fill=(l_bg[0], l_bg[1], l_bg[2], 232))
    lb = draw.textbbox((0, 0), l_txt, font=fonts["split_badge"])
    lx = 570 + max(8, ((W2 - 16 - 570) - (lb[2] - lb[0])) // 2)
    draw.text((lx, 126), l_txt, font=fonts["split_badge"], fill=(255, 255, 255, 255))

    # Right panel badge (Ground Hit)
    draw.rounded_rectangle((W2 + 16, 112, W2 + 566, 158), radius=10, fill=(14, 26, 44, 218), outline=(96, 165, 250, 220), width=2)
    draw.text((W2 + 30, 125), "Baseline: Ground Hit (eth_normal_hit) · Ground Lift", font=fonts["split_badge"], fill=(147, 197, 253, 255))
    r_txt, r_bg = gh_phase
    draw.rounded_rectangle((W2 + 578, 115, W - 28, 155), radius=8, fill=(r_bg[0], r_bg[1], r_bg[2], 232))
    rb = draw.textbbox((0, 0), r_txt, font=fonts["split_badge"])
    rx_p = (W2 + 578) + max(8, ((W - 28 - (W2 + 578)) - (rb[2] - rb[0])) // 2)
    draw.text((rx_p, 126), r_txt, font=fonts["split_badge"], fill=(255, 255, 255, 255))

    # Bottom synchronized telemetry bars
    draw.rounded_rectangle((20, H - 66, W2 - 8, H - 14), radius=10, fill=(10, 26, 22, 224), outline=(52, 211, 153, 180), width=2)
    js_topp = f"{js_info['T_opp_s']:.3f}s" if js_info.get("T_opp_s") else "N/A"
    js_dl = f"{js_info['d_land_m']:.2f}m" if js_info.get("d_land_m") else "N/A"
    js_line = f"z_hit={js_info['z_hit_m']:.2f}m (>Net) | θ={js_info['theta_out_deg']:+.1f}° | v={js_info['v_out_mps']:.1f}m/s | d_land={js_dl} | T_opp={js_topp} | DSR ✓"
    draw.text((34, H - 50), js_line, font=fonts["split_metric"], fill=(176, 250, 212, 255))

    draw.rounded_rectangle((W2 + 8, H - 66, W - 20, H - 14), radius=10, fill=(12, 22, 36, 224), outline=(96, 165, 250, 180), width=2)
    gh_topp = f"{gh_info['T_opp_s']:.3f}s" if gh_info.get("T_opp_s") else "N/A"
    gh_dl = f"{gh_info['d_land_m']:.2f}m" if gh_info.get("d_land_m") else "N/A"
    gh_line = f"z_hit={gh_info['z_hit_m']:.2f}m (<Net) | θ={gh_info['theta_out_deg']:+.1f}° | v={gh_info['v_out_mps']:.1f}m/s | d_land={gh_dl} | T_opp={gh_topp} | DSR=0%"
    draw.text((W2 + 22, H - 50), gh_line, font=fonts["split_metric"], fill=(196, 224, 252, 255))

    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def build_js_playlist_en(manifest: dict) -> list[dict]:
    clips = manifest["clips"]
    CAM_SIDE = ([-2.85, -4.55, 2.40], [1.45, 0.0, 1.12], 23.5)
    CAM_REAR_L = ([-3.25, -2.35, 2.40], [1.35, 0.05, 1.12], 23.0)
    CAM_REAR_R = ([-3.25, +2.35, 2.40], [1.35, -0.05, 1.12], 23.0)
    SLOW_SIDE = ([-1.80, -3.65, 1.88], [1.05, 0.0, 1.32], 21.0)
    SLOW_REAR_L = ([-2.65, -1.25, 1.88], [1.10, 0.0, 1.32], 21.0)
    SLOW_REAR_R = ([-2.65, +1.25, 1.88], [1.10, 0.0, 1.32], 21.0)

    specs_def = [
        ("01_inplace_d0", "1/8  In-Place Vertical Jump-Smash (d = 0.00 m)",
         "Real Feathered Shuttlecock (L = 4.1 m, k = 0.244/m) | Step 32B + Running-Jump Bridge v5",
         "Vertical Jump-Smash", (52, 211, 153), CAM_SIDE, SLOW_SIDE, True),
        ("02_move_left_jump", "2/8  Move Left (+Y) → Airborne Jump-Smash",
         "Real Shuttle (L = 4.1 m) | Loco v4 Lateral Sprint + Bridge v5 + Step 32B Smash",
         "Move Left + Smash", (56, 189, 248), CAM_REAR_L, SLOW_REAR_L, True),
        ("03_move_right_jump", "3/8  Move Right (-Y) → Airborne Jump-Smash",
         "Real Shuttle (L = 4.1 m) | Loco v4 Lateral Sprint + Bridge v5 + Step 32B Smash",
         "Move Right + Smash", (56, 189, 248), CAM_REAR_R, SLOW_REAR_R, True),
        ("04_oblique_left_direct", "4/8  Direct Oblique Left Jump-Smash (Zero Walk)",
         "Real Shuttle (L = 4.1 m) | Causal Shortfall-Driven Diagonal Leap (+Y, No Locomotion)",
         "Direct Oblique Left", (245, 158, 11), CAM_REAR_L, SLOW_REAR_L, True),
        ("05_oblique_right_direct", "5/8  Direct Oblique Right Jump-Smash (Zero Walk)",
         "Real Shuttle (L = 4.1 m) | Causal Shortfall-Driven Diagonal Leap (-Y, No Locomotion)",
         "Direct Oblique Right", (245, 158, 11), CAM_REAR_R, SLOW_REAR_R, True),
        ("06_move_forward_jump", "6/8  Rear-Court Forward Sprint (+X) → Jump-Smash",
         "Real Shuttle (L = 4.1 m) | Simultaneous t = 0 Forward Approach & Airborne Takeoff",
         "Forward Sprint + Smash", (56, 189, 248), CAM_SIDE, SLOW_SIDE, False),
        ("07_oblique_forward_direct", "7/8  Direct Oblique Forward Jump-Smash (Zero Walk)",
         "Real Shuttle (L = 4.1 m) | Causal Shortfall-Driven Forward Diagonal Leap (+X)",
         "Direct Oblique Fwd", (245, 158, 11), CAM_SIDE, SLOW_SIDE, True),
        ("08_move_backward_retreat", "8/8  Near-Net Backward Retreat (-X) → Jump-Smash",
         "Real Shuttle (L = 4.1 m) | Net-Safe Backward Retreat & Airborne Downward Smash",
         "Backward Retreat", (56, 189, 248), CAM_SIDE, SLOW_SIDE, False),
    ]
    out = []
    for key, title, sub, ptag, pacc, cam, slow_cam, do_slow in specs_def:
        if key not in clips:
            continue
        c = clips[key]
        dxy = c["delta_xy"]
        dist = math.hypot(dxy[0], dxy[1])
        lp = c.get("land_xy")
        lstr = f"({lp[0]:.2f}, {lp[1]:+.2f}) m" if lp else "N/A"
        mode_tag = (
            f"Zero-Walk Oblique Δd={dist*100:.0f}cm (Δx={dxy[0]:+.2f}, Δy={dxy[1]:+.2f}m)"
            if c.get("direct_oblique")
            else f"Offset d={dist:.2f}m (Δx={dxy[0]:+.2f}, Δy={dxy[1]:+.2f}m)"
        )
        topp = f"T_opp={c['T_opp_s']:.2f}s" if c.get("T_opp_s") else ""
        status = "✓ Smash In-Bounds · 0 Falls · 0 Net" if c.get("relaxed_success") else "Airborne Smash Demo"
        metrics = f"Real Shuttle L=4.1m | {mode_tag} | z={c['z_hit_m']:.2f}m | θ={c['theta_out_deg']:+.1f}° | v={c['v_out_mps']:.1f}m/s | {topp} | Land {lstr} | {status}"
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


def build_gh_playlist_en(gh_manifest: dict, rally_manifest: dict) -> list[dict]:
    clips = gh_manifest["clips"]
    CAM_SIDE = ([-2.85, -4.55, 2.30], [1.45, 0.0, 1.05], 23.0)
    CAM_REAR_L = ([-3.25, -2.35, 2.30], [1.35, 0.05, 1.05], 22.5)
    CAM_REAR_R = ([-3.25, +2.35, 2.30], [1.35, -0.05, 1.05], 22.5)
    SLOW_SIDE = ([-1.80, -3.55, 1.55], [1.05, 0.0, 1.10], 21.5)

    specs_def = [
        ("gh_01_anchor_d0", "1/7  Anchor Stance Ground Return (d = 0.00 m)",
         "Real Feathered Shuttlecock (L = 4.1 m) | eth_normal_hit Whole-Body Ground Lift",
         "Ground Hit · Anchor", (96, 165, 250), CAM_SIDE, SLOW_SIDE, True),
        ("gh_02_move_left", "2/7  Move Left (+Y) → Ground Return",
         "Real Shuttle (L = 4.1 m) | Causal RK4 Tracking & Lateral Whole-Body Swing",
         "Ground Hit · Move Left", (96, 165, 250), CAM_REAR_L, SLOW_SIDE, False),
        ("gh_03_move_right", "3/7  Move Right (-Y) → Ground Return",
         "Real Shuttle (L = 4.1 m) | Causal RK4 Tracking & Lateral Whole-Body Swing",
         "Ground Hit · Move Right", (96, 165, 250), CAM_REAR_R, SLOW_SIDE, False),
        ("gh_04_move_forward", "4/7  Rear-Court Forward Sprint (+X) → Ground Return",
         "Real Shuttle (L = 4.1 m) | Longitudinal Approach & Stabilized Upward Lift",
         "Ground Hit · Forward", (96, 165, 250), CAM_SIDE, SLOW_SIDE, False),
        ("gh_05_move_backward", "5/7  Near-Net Backward Retreat (-X) → Ground Return",
         "Real Shuttle (L = 4.1 m) | Net-Safe Backward Positioning & Legal Return",
         "Ground Hit · Retreat", (96, 165, 250), CAM_SIDE, SLOW_SIDE, False),
        ("gh_06_diagonal_approach", "6/7  Diagonal Approach → Ground Return",
         "Real Shuttle (L = 4.1 m) | Omnidirectional Whole-Body Footwork & Arm Swing",
         "Ground Hit · Diagonal", (96, 165, 250), CAM_REAR_L, SLOW_SIDE, False),
    ]
    out = []
    for key, title, sub, ptag, pacc, cam, slow_cam, do_slow in specs_def:
        if key not in clips:
            continue
        c = clips[key]
        dxy = c["delta_xy"]
        dist = math.hypot(dxy[0], dxy[1])
        lp = c.get("land_xy")
        lstr = f"({lp[0]:.2f}, {lp[1]:+.2f}) m" if lp else "N/A"
        topp = f"T_opp={c['T_opp_s']:.2f}s" if c.get("T_opp_s") else ""
        status = "✓ Legal Return · 0 Falls · 0 Net" if c.get("LRS") else "Ground Return Demo"
        metrics = f"Real Shuttle L=4.1m | Offset d={dist:.2f}m | z={c['z_hit_m']:.2f}m | θ={c['theta_out_deg']:+.1f}° | v={c['v_out_mps']:.1f}m/s | {topp} | Land {lstr} | {status}"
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
            title=f"7/7  Continuous Multi-Shot Rally ({n_leg}/{n_tot} Consecutive Legal Returns)",
            sub=f"Real Feathered Shuttlecock (L = 4.1 m) | {rc['duration_s']:.1f} s Uninterrupted Rally, 0 Falls",
            policy_tag="Continuous Multi-Rally", policy_accent=(52, 211, 153),
            metrics=f"Real Shuttle L=4.1m | {rc['duration_s']:.1f}s Continuous Play (No Reset) | {n_leg}/{n_tot} Legal Returns | 0 Falls · Whole-Body Locomotion + Arm Tracking",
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
    ap.add_argument("--shuttle-scale", type=float, default=1.15)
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

    js_playlist = build_js_playlist_en(js_man)
    gh_playlist = build_gh_playlist_en(gh_man, rally_man)
    print(f"[STAGE2-EN] Rendering {len(js_playlist)} Jump-Smash + {len(gh_playlist)} Ground-Hit + 3 Exp.2 Split-Screen clips (scale={args.shuttle_scale})...", flush=True)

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
        print("[STAGE2-EN] Isaac Sim RTX pipeline warmed up!", flush=True)

        fonts = init_en_fonts()

        def phase_label_js_en(pc: int, is_legal: bool) -> tuple[str, tuple[int, int, int]]:
            if is_legal:
                return "✓ SMASH IN-BOUNDS & RECOVERED", (22, 163, 74)
            if pc == 6:
                return "OBLIQUE DIAGONAL LEAP", (234, 88, 12)
            if pc == 4:
                return "AIRBORNE HIT · LANDING RECOVERY", (16, 148, 112)
            if pc == 3:
                return "AIRBORNE JUMP-SMASH", (218, 68, 56)
            if pc == 2:
                return "FAST CROUCH BRIDGE", (196, 132, 24)
            if pc == 1:
                return "READY STANCE HOLD", (56, 118, 178)
            return "LOCO V4 SPRINT APPROACH", (42, 92, 152)

        def phase_label_gh_en(pc: int, is_legal: bool) -> tuple[str, tuple[int, int, int]]:
            if is_legal:
                return "✓ LEGAL RETURN IN-BOUNDS", (37, 99, 235)
            if pc == 12:
                return "FOLLOW-THROUGH & STABILIZE", (16, 148, 112)
            if pc == 11:
                return "UPWARD GROUND LIFT", (217, 119, 6)
            return "CAUSAL GROUND TRACKING", (42, 92, 152)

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
                        ph_txt = f"LIVE RALLY · {sc_now} / {spec['rally_total_shots']} LEGAL SHOTS"
                        ph_bg = (22, 163, 74) if sc_now > 0 else (42, 92, 152)
                    elif mod == "ground_hit":
                        ph_txt, ph_bg = phase_label_gh_en(int(phase_code[fi]), bool(legal_mask[fi]))
                    else:
                        ph_txt, ph_bg = phase_label_js_en(int(phase_code[fi]), bool(legal_mask[fi]))

                    frame = grab_full(extra_steps=(2 if fi == 0 else 1))
                    hud_frame = draw_hud_en(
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
                        ph_txt, ph_bg = phase_label_gh_en(int(phase_code[fi]), False) if mod == "ground_hit" else phase_label_js_en(int(phase_code[fi]), False)
                        frame = grab_full(extra_steps=(2 if fi == i0 else 1))
                        hud_frame = draw_hud_en(
                            frame, fonts, spec["policy_tag"], spec["policy_accent"], spec["title"], spec["sub"],
                            sim_t, dur, ph_txt, ph_bg, spec["metrics"], slowmo_label="0.4× SLOW-MO",
                        )
                        reps = 3 if (fi % 2 == 0) else 2
                        raw_b = hud_frame.tobytes()
                        for _ in range(reps):
                            proc.stdin.write(raw_b)
                        if fi == c_fi:
                            Image.fromarray(hud_frame).save(kf_dir / f"{spec['key']}_slowmo_kf.png")
            finally:
                proc.stdin.close(); assert proc.wait() == 0
            print(f"  [RENDERED-EN] {out_mp4.name:36s} ({T} frames, wall={time.perf_counter()-t0:.1f}s)", flush=True)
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

            H.set_camera_pose(stage, cam_path, cam_eye, cam_tgt, cam_fl)
            H.set_scene_markers(handles, start_xy=jc["start_xy"], anchor_xy=jc["anchor_xy"], land_xy=None)
            left_frames, left_phases = [], []
            for fi in range(T):
                idx = min(fi, len(j_st) - 1)
                hist = [j_sp[max(0, idx - k)] for k in range(6)]
                H.update_robot_and_shuttle(handles, j_bn, j_bp[idx], j_bq[idx], hist, j_sv[idx])
                if bool(j_lg[idx]) and jc.get("land_xy") is not None:
                    H.set_scene_markers(handles, start_xy=jc["start_xy"], anchor_xy=jc["anchor_xy"], land_xy=jc["land_xy"])
                left_frames.append(grab_half(extra_steps=(2 if fi == 0 else 1)))
                left_phases.append(phase_label_js_en(int(j_ph[idx]), bool(j_lg[idx])))

            H.set_camera_pose(stage, cam_path, cam_eye, cam_tgt, cam_fl)
            H.set_scene_markers(handles, start_xy=gc["start_xy"], anchor_xy=gc["anchor_xy"], land_xy=None)
            right_frames, right_phases = [], []
            for fi in range(T):
                idx = min(fi, len(g_st) - 1)
                hist = [g_sp[max(0, idx - k)] for k in range(6)]
                H.update_robot_and_shuttle(handles, g_bn, g_bp[idx], g_bq[idx], hist, g_sv[idx])
                if bool(g_lg[idx]) and gc.get("land_xy") is not None:
                    H.set_scene_markers(handles, start_xy=gc["start_xy"], anchor_xy=gc["anchor_xy"], land_xy=gc["land_xy"])
                right_frames.append(grab_half(extra_steps=(2 if fi == 0 else 1)))
                right_phases.append(phase_label_gh_en(int(g_ph[idx]), bool(g_lg[idx])))

            proc = H.open_ffmpeg(out_mp4, args.width, args.height, args.fps)
            kf_fi = min(T - 1, int(round(float(jc["contact_time_s"]) / 0.02)))
            last_comp = None
            try:
                for fi in range(T):
                    sim_t = fi * 0.02
                    comp = draw_split_hud_en(
                        left_frames[fi], right_frames[fi], fonts, title, sub,
                        sim_t, dur, jc, gc, left_phases[fi], right_phases[fi],
                    )
                    proc.stdin.write(comp.tobytes())
                    last_comp = comp
                    if fi == kf_fi:
                        Image.fromarray(comp).save(kf_dir / f"{pair_key}_kf.png")
                for _ in range(int(round(0.45 * args.fps))):
                    proc.stdin.write(last_comp.tobytes())

                s0 = max(0, int(round((float(jc["contact_time_s"]) - 0.36) / 0.02)))
                s1 = min(T, int(round((float(gc["contact_time_s"]) + 0.56) / 0.02)))
                for fi in range(s0, s1):
                    sim_t = fi * 0.02
                    comp = draw_split_hud_en(
                        left_frames[fi], right_frames[fi], fonts, title, sub,
                        sim_t, dur, jc, gc, left_phases[fi], right_phases[fi],
                        slowmo_label="0.35× SYNC SLOW-MO",
                    )
                    raw_b = comp.tobytes()
                    for _ in range(3):
                        proc.stdin.write(raw_b)
            finally:
                proc.stdin.close(); assert proc.wait() == 0
            print(f"  [SPLIT-EN]    {out_mp4.name:36s} ({T} sync frames, wall={time.perf_counter()-t0:.1f}s)", flush=True)
            return out_mp4

        # === 1. Jump-Smash All 8 Modes (English) ===
        card_js = clips_js_dir / "_card_js_intro.mp4"
        H.write_card_mp4(
            card_js,
            make_title_card_en(
                args.width, args.height, fonts,
                "REAL FEATHERED SHUTTLECOCK (L = 4.1 m) · EXP. 1",
                "Omnidirectional Move-to-Takeoff & Oblique Jump-Smash",
                "m = 5.2 g, L = 4.1 m, k = 0.2439 m⁻¹  |  Exact 16 kHz PhysX  |  Overall CSSR = 89.32% (100% BMS)",
                [
                    "1. In-Place Vertical Jump-Smash (d = 0.00 m) + 0.4× Contact Slow-Mo",
                    "2–3. Move Left / Move Right → Jump-Smash (Zone A 92.97% > Zone B 89.06% > Zone C1 85.94%)",
                    "4–5. Direct Oblique Left / Right Jump-Smash (Zero-Walk Causal Diagonal Leap + 0.4× Slow-Mo)",
                    "6–7. Rear-Court Forward Sprint → Smash & Direct Oblique Forward Leap",
                    "8. Near-Net Backward Retreat → Smash (Zero Net Faults, Zero Falls, 100% BMS Safe)",
                ],
                accent_rgb=(52, 211, 153),
            ),
            seconds=2.8, fps=args.fps,
        )
        js_mp4s = [card_js] + [render_single_clip(s, clips_js_dir) for s in js_playlist]
        out_js_master = VID_OUT / "demo_jump_smash_all_modes_real_shuttle_en.mp4"
        H.concat_mp4s(js_mp4s, out_js_master)
        print(f"[DONE-EN 1/4] {out_js_master}", flush=True)

        # === 2. Ground-Hit All Actions + Multi-Rally (English) ===
        card_gh = clips_gh_dir / "_card_gh_intro.mp4"
        H.write_card_mp4(
            card_gh,
            make_title_card_en(
                args.width, args.height, fonts,
                "REAL FEATHERED SHUTTLECOCK (L = 4.1 m) · GROUND HIT",
                "Whole-Body Ground Return & Continuous Multi-Shot Rally",
                "eth_normal_hit Real-Shuttle Champion  |  Zone A/B LRS = 88.28% / 87.50%  |  0 Falls · 100% BMS",
                [
                    "1. Anchor Stance Ground Return (d = 0.00 m, z_hit ≈ 1.24 m) + 0.4× Swing Slow-Mo",
                    "2–3. Lateral Left / Right Whole-Body Approach & Causal RK4 Ground Return",
                    "4–5. Rear-Court Forward Sprint & Near-Net Backward Retreat Ground Returns",
                    "6. Omnidirectional Diagonal Approach with Coordinated Leg-Arm Tracking",
                    "7. Uninterrupted 6-Shot Continuous Multi-Rally (6/6 Legal Returns, 0 Falls)",
                ],
                accent_rgb=(96, 165, 250),
            ),
            seconds=2.8, fps=args.fps,
        )
        gh_mp4s = [card_gh] + [render_single_clip(s, clips_gh_dir) for s in gh_playlist]
        out_gh_master = VID_OUT / "demo_ground_hit_all_actions_real_shuttle_en.mp4"
        H.concat_mp4s(gh_mp4s, out_gh_master)
        print(f"[DONE-EN 2/4] {out_gh_master}", flush=True)

        # === 3. Exp. 2 Synchronized Side-by-Side Split-Screen Comparison (English) ===
        card_cmp = clips_cmp_dir / "_card_cmp_intro.mp4"
        H.write_card_mp4(
            card_cmp,
            make_title_card_en(
                args.width, args.height, fonts,
                "REAL FEATHERED SHUTTLECOCK (L = 4.1 m) · EXP. 2",
                "Jump-Smash vs. Ground Hit: Synchronized Paired Comparison",
                "Identical Held-Out Serves & Start Poses (t = 0 Synchronized  |  Exact 16 kHz PhysX  |  100% BMS)",
                [
                    "Left — Ours (Jump-Smash, Step 32B): Intercepts above 1.524 m net (z ≈ 1.82 m, θ ≈ -22°, T_opp ≈ 0.42 s, DSR = 89.32%)",
                    "Right — Ground Hit (eth_normal_hit): High LRS downstream (z ≈ 1.24 m), geometrically locked to θ ≈ +42° (DSR = 0.00%)",
                    "Pair 1: In-Place Anchor (d = 0.00 m) — Synchronized Real-Time + 0.35× Slow-Mo Replay",
                    "Pair 2: Lateral Move Right (d = 0.38 m) — Synchronized Real-Time + 0.35× Slow-Mo Replay",
                    "Pair 3: Rear-Court Forward Sprint (d = 0.50 m) — Synchronized Real-Time + 0.35× Slow-Mo Replay",
                ],
                accent_rgb=(245, 158, 11),
            ),
            seconds=3.0, fps=args.fps,
        )
        CMP_CAM_SIDE = ([-2.70, -4.55, 2.25], [1.65, 0.0, 1.15], 19.5)
        CMP_CAM_REAR_R = ([-3.05, +3.45, 2.30], [1.55, 0.0, 1.15], 19.5)
        cmp_specs = [
            ("exp2_pair_01_d0", "01_inplace_d0",
             "1/3  In-Place Anchor (d = 0.00 m) — Synchronized Comparison",
             "Identical Real-Shuttle HighClear (L = 4.1 m): Upstream Airborne Smash vs. Downstream Ground Lift",
             CMP_CAM_SIDE),
            ("exp2_pair_02_move_right", "03_move_right_jump",
             "2/3  Lateral Move Right (d = 0.38 m) — Synchronized Comparison",
             "Identical Lateral-Offset Real-Shuttle Serve: Jump-Smash vs. Ground Hit (t = 0 Synchronized)",
             CMP_CAM_REAR_R),
            ("exp2_pair_03_move_forward", "06_move_forward_jump",
             "3/3  Rear-Court Forward Sprint (d = 0.50 m) — Synchronized Comparison",
             "Identical Rear-Court Approach Real-Shuttle Serve: Jump-Smash vs. Ground Hit (t = 0 Synchronized)",
             CMP_CAM_SIDE),
        ]
        cmp_mp4s = [card_cmp]
        for pk, jk, ttl, sub, cam in cmp_specs:
            if pk in gh_man["clips"] and jk in js_man["clips"]:
                cmp_mp4s.append(render_split_pair(pk, jk, ttl, sub, cam[0], cam[1], cam[2]))
        out_cmp_master = VID_OUT / "demo_exp2_jump_smash_vs_ground_hit_real_shuttle_en.mp4"
        H.concat_mp4s(cmp_mp4s, out_cmp_master)
        print(f"[DONE-EN 3/4] {out_cmp_master}", flush=True)

        # === 4. Complete English Master Reel ===
        card_all = VID_OUT / "_card_complete_intro.mp4"
        H.write_card_mp4(
            card_all,
            make_title_card_en(
                args.width, args.height, fonts,
                "UNITREE GO2 + PIPER · REAL FEATHERED SHUTTLECOCK (L = 4.1 m)",
                "Complete Real-Shuttle Video Showcase (Exp. 1 & Exp. 2)",
                "Exact 16 kHz PhysX  |  m = 5.2 g, L = 4.1 m, k = 0.2439 m⁻¹  |  11,680 Trials 100% BMS Safe",
                [
                    "Part I   — Exp. 1: All 8 Move-to-Takeoff & Direct Oblique Jump-Smash Modes (Step 32B, 89.32% CSSR)",
                    "Part II  — Exp. 2: Synchronized Split-Screen Jump-Smash vs. Ground Hit (89.32% vs. 0.00% DSR, -0.531 s T_opp)",
                    "Part III — Ground Hit: 6 Omnidirectional Ground Returns + Continuous 6-Shot Multi-Rally (eth_normal_hit)",
                ],
                accent_rgb=(52, 211, 153),
            ),
            seconds=2.8, fps=args.fps,
        )
        out_complete = VID_OUT / "00_complete_real_shuttle_showcase_en.mp4"
        H.concat_mp4s([card_all] + js_mp4s + cmp_mp4s + gh_mp4s, out_complete)
        card_all.unlink(missing_ok=True)
        print(f"[DONE-EN 4/4] {out_complete}", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
