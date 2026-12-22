#!/usr/bin/env python3
"""Generate two clean, publication-grade Chinese engineering diagrams:
  1. Single-camera badminton court recording layout (camera_layout_single_cam.png)
  2. Dual-camera stereo 3D badminton court recording layout (camera_layout_dual_cam.png)

Grounded directly in our verified BWF 12-point solvePnP calibration (0.90 px RMSE)
and pure-pixel 3D aerodynamic extraction (kappa = 0.219 m^-1).
"""

from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Wedge, Arc
import numpy as np


OUT_DIR = "/home/autodrive/LZQW/experiments/eth_normal_hit/runs/phase5_pro_human_dual/bwf_real_video_demo"


def setup_cjk_font() -> None:
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def draw_bwf_court_topdown(ax, x_offset: float = 0.0) -> None:
    """Draw a standard BWF badminton court centered at (x_offset, 0), length 13.40m (X), width 6.10m (Y)."""
    # Green surrounding mat
    mat = Rectangle((x_offset - 8.2, -4.2), 16.4, 8.4, facecolor="#D1FAE5", edgecolor="#6EE7B7", lw=1.2, zorder=1)
    ax.add_patch(mat)
    # Main court mat
    court = Rectangle((x_offset - 6.70, -3.05), 13.40, 6.10, facecolor="#15803D", edgecolor="white", lw=2.0, zorder=2)
    ax.add_patch(court)

    # Singles sidelines (y = ±2.59)
    ax.plot([x_offset - 6.70, x_offset + 6.70], [2.59, 2.59], color="white", lw=1.4, zorder=3)
    ax.plot([x_offset - 6.70, x_offset + 6.70], [-2.59, -2.59], color="white", lw=1.4, zorder=3)
    # Doubles long service lines (0.76m from baseline -> ±5.94)
    ax.plot([x_offset - 5.94, x_offset - 5.94], [-3.05, 3.05], color="white", lw=1.2, zorder=3)
    ax.plot([x_offset + 5.94, x_offset + 5.94], [-3.05, 3.05], color="white", lw=1.2, zorder=3)
    # Short service lines (±1.98)
    ax.plot([x_offset - 1.98, x_offset - 1.98], [-3.05, 3.05], color="white", lw=1.3, zorder=3)
    ax.plot([x_offset + 1.98, x_offset + 1.98], [-3.05, 3.05], color="white", lw=1.3, zorder=3)
    # Center service lines
    ax.plot([x_offset - 6.70, x_offset - 1.98], [0.0, 0.0], color="white", lw=1.2, zorder=3)
    ax.plot([x_offset + 1.98, x_offset + 6.70], [0.0, 0.0], color="white", lw=1.2, zorder=3)

    # Net line (red dashed + post dots)
    ax.plot([x_offset, x_offset], [-3.25, 3.25], color="#EF4444", lw=2.8, ls="-", zorder=5)
    ax.scatter([x_offset, x_offset], [-3.05, 3.05], color="#991B1B", s=45, zorder=6)

    # 4 Singles calibration corners (gold diamonds)
    corners = [(-6.70, 2.59), (-6.70, -2.59), (6.70, -2.59), (6.70, 2.59)]
    ax.scatter([x_offset + c[0] for c in corners], [c[1] for c in corners],
               marker="D", s=42, color="#FACC15", edgecolors="#713F12", lw=0.9, zorder=7)

    # Subtle player markers
    ax.scatter([x_offset - 3.6, x_offset + 3.6], [0.0, 0.0], s=110, color=["#38BDF8", "#C084FC"],
               edgecolors="white", lw=1.5, zorder=6)
    ax.text(x_offset - 3.6, -0.78, "球员 A\n(近端)", color="white", fontsize=8.5, ha="center", va="top", fontweight="bold", zorder=7)
    ax.text(x_offset + 3.6, -0.78, "球员 B\n(远端)", color="white", fontsize=8.5, ha="center", va="top", fontweight="bold", zorder=7)
    ax.text(x_offset + 0.55, 3.45, "球网 (X=0, 高1.55m)", color="#DC2626", fontsize=8.4, ha="left", va="bottom", fontweight="bold")


def draw_camera_icon(ax, x: float, y: float, angle_deg: float, color: str, label: str, label_offset=(0.0, 0.0), fov_deg: float = 60.0, fov_len: float = 16.0) -> None:
    """Draw a clean camera body + FOV cone."""
    rad = math.radians(angle_deg)
    half_fov = math.radians(fov_deg * 0.5)
    p1 = (x + fov_len * math.cos(rad - half_fov), y + fov_len * math.sin(rad - half_fov))
    p2 = (x + fov_len * math.cos(rad + half_fov), y + fov_len * math.sin(rad + half_fov))
    cone = Polygon([(x, y), p1, p2], closed=True, facecolor=color, alpha=0.13, edgecolor=color, lw=1.2, ls="--", zorder=4)
    ax.add_patch(cone)
    # Optical center axis
    ax.plot([x, x + fov_len * 0.92 * math.cos(rad)], [y, y + fov_len * 0.92 * math.sin(rad)],
            color=color, lw=1.2, ls=":", alpha=0.85, zorder=4)
    # Camera body box
    ax.scatter([x], [y], s=190, marker="s", color=color, edgecolors="white", lw=1.8, zorder=9)
    # Lens triangle pointer
    lx = x + 0.55 * math.cos(rad)
    ly = y + 0.55 * math.sin(rad)
    ax.scatter([lx], [ly], s=60, marker="o", color="#F8FAFC", edgecolors=color, lw=1.5, zorder=10)
    if label:
        ax.text(x + label_offset[0], y + label_offset[1], label, color=color, fontsize=9.2,
                fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, lw=1.1, alpha=0.95), zorder=11)


def draw_single_camera_diagram(out_png: str) -> None:
    fig = plt.figure(figsize=(16.5, 10.2), dpi=160, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.15, 1.0],
                          wspace=0.16, hspace=0.26, left=0.05, right=0.97, top=0.89, bottom=0.06)

    # ── Panel 1 (Top-Left): Top-down Plan View ─────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#F1F5F9")
    draw_bwf_court_topdown(ax1, x_offset=0.0)

    # Recommended self-recording single camera: X = -11.7m (5.0m behind near baseline -6.70m), Y = 0
    cam_x, cam_y = -11.7, 0.0
    draw_camera_icon(ax1, cam_x, cam_y, angle_deg=0.0, color="#1D4ED8",
                     label="主相机 Cam 1\n(中轴 Y=0.0m)", label_offset=(-0.3, -2.55),
                     fov_deg=56.0, fov_len=21.2)

    # Distance dimension arrow: near baseline (-6.70) to camera (-11.70)
    ax1.annotate("", xy=(-6.70, 3.85), xytext=(-11.70, 3.85),
                 arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.8))
    ax1.text(-9.20, 4.15, "后撤距离 D = 4.5 ~ 6.0 m\n(二层看台可放宽至 6 ~ 10 m)",
             color="#1D4ED8", fontsize=8.8, ha="center", va="bottom", fontweight="bold")

    # Court length & width dimension annotations
    ax1.annotate("", xy=(6.70, -4.55), xytext=(-6.70, -4.55),
                 arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.4))
    ax1.text(0.0, -4.78, "标准全场长 13.40 m（半场各 6.70 m）", color="#0F172A", fontsize=8.8, ha="center", va="top", fontweight="bold")

    ax1.annotate("", xy=(8.65, 3.05), xytext=(8.65, -3.05),
                 arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.4))
    ax1.text(9.0, 0.0, "双打宽\n6.10 m\n(单打\n5.18 m)", color="#0F172A", fontsize=8.2, ha="left", va="center", fontweight="bold")

    # Mark 12-point PnP legend badge cleanly below court dimension line (zero overlap!)
    ax1.text(-13.8, -6.28, "◆ 黄色菱形 + 双打四角 + 球网柱底/柱顶(1.55m) = 12 个 3D PnP 标定特征点（无需额外大标定板）",
             color="#713F12", fontsize=8.3, ha="left", va="bottom",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF9C3", edgecolor="#CA8A04", lw=0.9))

    ax1.set_xlim(-14.2, 11.2)
    ax1.set_ylim(-6.6, 5.6)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("球场纵向 X [m]（球网 X=0，近端底线 -6.70 m，远端底线 +6.70 m）", fontsize=9.2)
    ax1.set_ylabel("球场横向 Y [m]", fontsize=9.2)
    ax1.set_title("(1) 单机位俯视布置图（严格居于中轴线 Y=0，覆盖全场 + 边线外余量）", fontsize=11.0, fontweight="bold", pad=8)
    ax1.grid(True, ls=":", alpha=0.35)

    # ── Panel 2 (Bottom-Left): Side Elevation View ─────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor("#FFFFFF")

    # Floor & court segment
    ax2.axhline(0.0, color="#334155", lw=2.0)
    ax2.plot([-6.70, 6.70], [0.0, 0.0], color="#15803D", lw=5.0, solid_capstyle="butt", zorder=3)
    # Net
    ax2.plot([0.0, 0.0], [0.0, 1.55], color="#DC2626", lw=3.2, zorder=5)
    ax2.text(0.25, 1.65, "球网 1.55 m", color="#DC2626", fontsize=8.5, fontweight="bold")

    # Players (stick figures approx 1.8m)
    for px, lbl, col in [(-3.6, "球员 A", "#0284C7"), (3.6, "球员 B", "#7C3AED")]:
        ax2.plot([px, px], [0.0, 1.75], color=col, lw=3.0, zorder=4)
        ax2.scatter([px], [1.85], s=55, color=col, zorder=5)
        ax2.text(px, 2.15, lbl, color=col, fontsize=8.3, ha="center", fontweight="bold")

    # Sample high clear / lob trajectory (reaches Z = 5.2 m!) & smash trajectory
    xs_lob = np.linspace(-4.0, 5.8, 60)
    zs_lob = 0.8 + 4.5 * np.sin(np.pi * (xs_lob + 4.0) / 10.6)
    ax2.plot(xs_lob, zs_lob, color="#9333EA", lw=1.8, ls="-", label="高远球/挑球 (最高 ~5.0–5.5 m)")
    xs_sm = np.linspace(4.2, -3.8, 40)
    zs_sm = 2.6 - 1.9 * ((4.2 - xs_sm) / 8.0) ** 1.25
    ax2.plot(xs_sm, zs_sm, color="#EF4444", lw=1.8, ls="-", label="跳杀轨迹 (初速 45–70 m/s)")

    # Camera 1 mounted on tripod/light stand at X=-11.7m, Z=4.0m, pitch down 22 deg, VFOV=38 deg
    cx, cz = -11.7, 4.0
    ax2.plot([cx, cx], [0.0, cz], color="#475569", lw=2.8, ls="-", zorder=4)
    ax2.plot([cx - 0.55, cx, cx + 0.55], [0.0, 0.9, 0.0], color="#475569", lw=1.8, zorder=4)

    pitch = -16.5  # degrees (downward)
    vfov = 45.0    # vertical FOV (~24mm equiv 16:9) so top ray reaches +6 deg -> Z~5.9m above far baseline!
    ray_len = 20.5
    ang_top = math.radians(pitch + vfov * 0.5)
    ang_bot = math.radians(pitch - vfov * 0.5)
    ang_mid = math.radians(pitch)
    t_bot = min(ray_len, -cz / math.sin(ang_bot)) if math.sin(ang_bot) < -1e-6 else ray_len
    p_top = (cx + ray_len * math.cos(ang_top), cz + ray_len * math.sin(ang_top))
    p_bot = (cx + t_bot * math.cos(ang_bot), cz + t_bot * math.sin(ang_bot))
    p_mid = (cx + min(14.5, -cz / math.sin(ang_mid)) * math.cos(ang_mid),
             cz + min(14.5, -cz / math.sin(ang_mid)) * math.sin(ang_mid))

    cone_side = Polygon([(cx, cz), p_top, (p_top[0], 0.0), p_bot], closed=True,
                        facecolor="#1D4ED8", alpha=0.11, edgecolor="#1D4ED8", lw=1.2, ls="--", zorder=2)
    ax2.add_patch(cone_side)
    ax2.plot([cx, p_mid[0]], [cz, p_mid[1]], color="#1D4ED8", lw=1.3, ls=":", zorder=3)
    ax2.scatter([cx], [cz], s=170, marker="s", color="#1D4ED8", edgecolors="white", lw=1.8, zorder=8)

    # Height arrow & pitch annotation
    ax2.annotate("", xy=(-13.0, cz), xytext=(-13.0, 0.0),
                 arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.6))
    ax2.text(-13.3, cz * 0.5, "机位高度\nH = 3.5 ~ 4.5 m\n(重型灯架/看台)", color="#1D4ED8",
             fontsize=8.4, ha="right", va="center", fontweight="bold")
    ax2.text(cx + 0.5, cz + 0.85, "Cam 1 下俯角 θ = 16° ~ 22°\n(24–28mm 定焦，禁鱼眼畸变)",
             color="#1D4ED8", fontsize=8.4, ha="left", va="bottom", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#93C5FD", alpha=0.95))

    # Highlight upper headroom at far baseline (+6.70m)
    z_top_at_far = cz + (6.70 - cx) * math.tan(ang_top)
    ax2.annotate("", xy=(6.70, min(6.1, z_top_at_far)), xytext=(6.70, 0.0),
                 arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.6))
    ax2.text(7.05, 2.8, "远端上方留空\n≥ 5.5 m\n防止高远/挑球\n飞出画面上沿！", color="#047857",
             fontsize=8.3, ha="left", va="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#34D399"))

    ax2.set_xlim(-16.2, 10.6)
    ax2.set_ylim(-0.6, 6.8)
    ax2.set_xlabel("球场纵向 X [m]", fontsize=9.2)
    ax2.set_ylabel("高度 Z [m]", fontsize=9.2)
    ax2.set_title("(2) 单机位侧视剖面图（高度、下俯角与高远球上沿余量控制）", fontsize=11.0, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=8.3, framealpha=0.95)
    ax2.grid(True, ls=":", alpha=0.35)

    # ── Panel 3 (Top-Right): Camera Framing Guide (16:9 Viewfinder) ────────
    ax3 = fig.add_subplot(gs[0, 1])
    ax3.set_facecolor("#0F172A")
    # Draw 16:9 frame box [0..16, 0..9]
    ax3.add_patch(Rectangle((0, 0), 16, 9, facecolor="#1E293B", edgecolor="#94A3B8", lw=2.0))
    # Sky/headroom zone (top 36%: y=5.7..9.0)
    ax3.add_patch(Rectangle((0.15, 5.65), 15.7, 3.2, facecolor="#312E81", alpha=0.38, edgecolor="#818CF8", lw=1.0, ls="--"))
    ax3.text(8.0, 7.65, "高球留白区（占画面上方 35% ~ 40%）", color="#C7D2FE", fontsize=9.2, ha="center", fontweight="bold")
    ax3.text(8.0, 6.75, "确保 5m+ 高远球与挑球全程在画面内，不截断弧顶", color="#A5B4FC", fontsize=8.0, ha="center")

    # Trapezoid court inside viewfinder
    trap = Polygon([(3.0, 0.75), (13.0, 0.75), (10.7, 5.15), (5.3, 5.15)], closed=True,
                   facecolor="#15803D", edgecolor="white", lw=1.8)
    ax3.add_patch(trap)
    # Singles inner lines & net
    ax3.plot([3.8, 5.75], [0.75, 5.15], color="white", lw=1.2)
    ax3.plot([12.2, 10.25], [0.75, 5.15], color="white", lw=1.2)
    ax3.plot([4.05, 11.95], [3.15, 3.15], color="#EF4444", lw=1.8, ls="--")
    ax3.plot([3.95, 12.05], [4.55, 4.55], color="white", lw=2.0)  # net top tape
    ax3.plot([3.95, 3.95], [3.15, 4.55], color="#F8FAFC", lw=1.5)
    ax3.plot([12.05, 12.05], [3.15, 4.55], color="#F8FAFC", lw=1.5)
    # 4 calibration corner highlights
    ax3.scatter([3.8, 12.2, 10.25, 5.75], [0.75, 0.75, 5.15, 5.15], marker="D", s=35, color="#FACC15", edgecolors="k", lw=0.6, zorder=6)

    # Framing margin labels
    ax3.text(8.0, 0.25, "底线距画面下沿留 7% ~ 10% 余量（含底线退防脚步）", color="#FDE047", fontsize=8.0, ha="center", fontweight="bold")
    ax3.text(8.0, 5.30, "远端底线需明显高于球网白边（避免网带遮挡底线！）", color="#86EFAC", fontsize=8.0, ha="center", fontweight="bold")

    ax3.set_xlim(-0.4, 16.4)
    ax3.set_ylim(-0.3, 9.3)
    ax3.set_aspect("equal")
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.set_title("(3) 相机取景器构图标准（16:9 画面占比红线）", fontsize=11.0, fontweight="bold", pad=8)

    # ── Panel 4 (Bottom-Right): Spec Card & Comparison ─────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")

    spec_text = (
        "【单机位录制硬件与采集硬规范】\n"
        "• 分辨率 / 帧率：1920×1080 @ 60 fps（推荐 120 fps，彻底消除 25 fps 拖影）\n"
        "• 快门速度：手动锁定 1/1000 s ~ 1/2000 s（高速扣杀羽球清晰成点）\n"
        "• 镜头与设置：等效 28~35 mm（禁鱼眼）；关闭防抖(EIS)、锁定 AF/AE/AWB\n"
        "• 编码码率：H.264 MP4，码率 ≥ 18~25 Mbps，三脚架完全固定不晃动\n"
        "• 照明背景：深色纯色幕布/暗墙最佳，避免正对强逆光窗户或顶灯眩光\n\n"
        "【标定与 3D 提取工作流（对应已验证脚本）】\n"
        "1. 开拍前录 10 秒「空场静止画面」→ 用于中值背景建模与 12 点 solvePnP 标定\n"
        "2. 2D 追踪：开源 TrackNetV3（或本仓库纯像素跟踪器）输出逐帧 (u, v)\n"
        "3. 3D 反演：用真实羽球阻力 kappa=0.219 m^-1 的 RK4 模型拟合单目 3D 轨迹\n\n"
        "【实测基准参考 & 单机位边界说明】\n"
        "• BWF 实测转播（刚标定）：H=10.23 m, D=26.5 m, θ=15.4°, PnP=0.90 px\n"
        "• 单机位优势：成本最低（1 台相机/手机即可），部署 5 分钟，直接兼容\n"
        "  TrackNetV3 与 ShuttleSet 生态，适合大规模采集战术与喂球数据\n"
        "• 单机位局限：深度依赖物理阻力反演（深度误差 ~15–30 cm）；若需厘米级\n"
        "  真值 3D 速度/高度，请采用下一张「双机位正交立体方案」"
    )
    ax4.text(0.02, 0.98, spec_text, transform=ax4.transAxes, va="top", ha="left",
             fontsize=8.6, linespacing=1.42, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.65", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=1.4))

    fig.suptitle(
        "图 1：羽毛球真人对打数据采集 — 单机位（后场中轴高位）标准布置示意图",
        fontsize=14.0, fontweight="bold", y=0.955, color="#0F172A",
    )
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def draw_dual_camera_diagram(out_png: str) -> None:
    fig = plt.figure(figsize=(16.5, 10.2), dpi=160, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.15, 1.0],
                          wspace=0.16, hspace=0.26, left=0.05, right=0.97, top=0.89, bottom=0.06)

    # ── Panel 1 (Top-Left): Dual-Camera Orthogonal Stereo Plan View ────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#F1F5F9")
    draw_bwf_court_topdown(ax1, x_offset=0.0)

    # Cam 1: Rear Centerline High (X=-11.7m, Y=0.0m)
    c1x, c1y = -11.7, 0.0
    draw_camera_icon(ax1, c1x, c1y, angle_deg=0.0, color="#1D4ED8",
                     label="主相机 Cam 1\n(后场中轴 D1=4.5~6m\nH1=3.5~4.5m)", label_offset=(-0.2, -3.1),
                     fov_deg=54.0, fov_len=20.8)

    # Cam 2: Side Mid-Court Orthogonal Stereo (X=-0.8m, Y=+6.8m -> 3.75m outside doubles sideline +3.05m!)
    c2x, c2y = -0.8, 6.8
    # Aim at court center (0.0, 0.0)
    ang2 = math.degrees(math.atan2(0.0 - c2y, 0.0 - c2x))
    draw_camera_icon(ax1, c2x, c2y, angle_deg=ang2, color="#D97706",
                     label="副相机 Cam 2 (侧场正交深度机位)\nX2=-1.5~0m, 距边线外 2.5~4.0m\nH2=2.8~4.0m, 24~28mm 定焦",
                     label_offset=(4.8, 0.65),
                     fov_deg=76.0, fov_len=12.5)

    # Highlight a 3D shuttlecock triangulation ray intersection inside court (X=1.8, Y=-0.5)
    bx, by = 1.8, -0.5
    ax1.plot([c1x, bx], [c1y, by], color="#1D4ED8", lw=2.0, ls="-", zorder=8)
    ax1.plot([c2x, bx], [c2y, by], color="#D97706", lw=2.0, ls="-", zorder=8)
    ax1.scatter([bx], [by], s=95, color="#FACC15", edgecolors="#DC2626", lw=2.0, zorder=10)
    # Place callout cleanly outside right sideline with leader arrow (zero overlap with court lines!)
    ax1.annotate(
        "双射线正交三角测量\n夹角 70°~90°\n3D 精度 < 2~4 cm",
        xy=(bx + 0.2, by - 0.1), xytext=(8.6, -1.55),
        color="#991B1B", fontsize=8.2, ha="left", va="center", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#F87171", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4, connectionstyle="arc3,rad=-0.12"),
        zorder=11,
    )

    # Right-angle arc indicator near shuttle
    ax1.plot([bx - 0.55, bx - 0.45, bx + 0.05], [by + 0.02, by + 0.55, by + 0.45], color="#DC2626", lw=1.4, zorder=9)

    # Distance dimension for Cam 2 outside doubles sideline (+3.05 to +6.8)
    ax1.annotate("", xy=(-2.6, 6.8), xytext=(-2.6, 3.05),
                 arrowprops=dict(arrowstyle="<->", color="#D97706", lw=1.7))
    ax1.text(-2.9, 4.9, "边线外退\nD2 = 2.5~4.0 m\n(Y ≈ ±5.5~7.0 m)", color="#B45309",
             fontsize=8.3, ha="right", va="center", fontweight="bold")

    # Sync flash/clapboard marker at center net post
    ax1.scatter([0.0], [-4.15], marker="*", s=160, color="#10B981", edgecolors="#064E3B", lw=1.0, zorder=10)
    ax1.text(0.55, -4.35, "双机时间同步点（闪光灯/手机毫秒表/拍手）\n须同时落入 Cam 1 与 Cam 2 公共视野",
             color="#065F46", fontsize=8.1, ha="left", va="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#34D399", alpha=0.95), zorder=10)

    ax1.set_xlim(-14.2, 13.8)
    ax1.set_ylim(-5.5, 8.6)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("球场纵向 X [m]（球网 X=0，全长 13.40 m）", fontsize=9.2)
    ax1.set_ylabel("球场横向 Y [m]", fontsize=9.2)
    ax1.set_title("(1) 双机位正交立体俯视图（后场主视角 Cam 1 + 侧场正交 Cam 2，夹角 70°~90°）",
                  fontsize=10.8, fontweight="bold", pad=8)
    ax1.grid(True, ls=":", alpha=0.35)

    # ── Panel 2 (Bottom-Left): Dual-View 3D Stereo Geometry Schematic ──────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor("#FFFFFF")

    # Draw side cross-section along Y-Z (looking from near baseline toward far court!) to show Cam 2 height & pitch!
    ax2.axhline(0.0, color="#334155", lw=2.0)
    ax2.plot([-3.05, 3.05], [0.0, 0.0], color="#15803D", lw=5.0, solid_capstyle="butt", zorder=3)
    # Net spanning y in [-3.05, +3.05], z = 1.55m
    ax2.add_patch(Rectangle((-3.05, 0.80), 6.10, 0.75, facecolor="#EF4444", alpha=0.18, edgecolor="#DC2626", lw=1.5, zorder=4))
    ax2.plot([-3.05, -3.05], [0.0, 1.55], color="#991B1B", lw=2.5, zorder=5)
    ax2.plot([3.05, 3.05], [0.0, 1.55], color="#991B1B", lw=2.5, zorder=5)
    ax2.text(0.0, 1.68, "球网横截面 (宽 6.10 m, 高 1.55 m)", color="#DC2626", fontsize=8.4, ha="center", fontweight="bold")

    # Cam 1 projection (at Y=0, Z=4.0m, behind plane)
    ax2.scatter([0.0], [4.0], s=160, marker="s", color="#1D4ED8", edgecolors="white", lw=1.8, zorder=9)
    ax2.text(0.0, 4.45, "Cam 1 投影位置\n(中轴 Y=0, 高 H1=3.5~4.5m,\n位于后方 4.5~6.0m)",
             color="#1D4ED8", fontsize=8.2, ha="center", va="bottom", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    # Cam 2 on side tripod at Y = +6.8m, Z = 3.4m looking left across court
    c2y_s, c2z_s = 6.8, 3.4
    ax2.plot([c2y_s, c2y_s], [0.0, c2z_s], color="#475569", lw=2.6, zorder=4)
    ax2.plot([c2y_s - 0.45, c2y_s, c2y_s + 0.45], [0.0, 0.85, 0.0], color="#475569", lw=1.6, zorder=4)

    # Cam 2 vertical FOV looking across (-Y direction), pitch down 18 deg, VFOV 44 deg
    pitch2 = math.radians(180.0 + 17.0)
    vfov2 = math.radians(44.0)
    rlen2 = 12.2
    p2_top = (c2y_s + rlen2 * math.cos(pitch2 - vfov2 * 0.5), c2z_s + rlen2 * math.sin(pitch2 - vfov2 * 0.5))
    ang2_bot = pitch2 + vfov2 * 0.5
    t2_bot = min(rlen2, -c2z_s / math.sin(ang2_bot))
    p2_bot = (c2y_s + t2_bot * math.cos(ang2_bot), 0.0)
    cone2 = Polygon([(c2y_s, c2z_s), p2_top, (-4.5, 0.0), p2_bot], closed=True,
                    facecolor="#D97706", alpha=0.12, edgecolor="#D97706", lw=1.2, ls="--", zorder=2)
    ax2.add_patch(cone2)
    ax2.scatter([c2y_s], [c2z_s], s=170, marker="s", color="#D97706", edgecolors="white", lw=1.8, zorder=9)

    # Shuttlecock high in air at Y=-0.5, Z=3.2m triangulated by both views
    ax2.scatter([-0.5], [3.1], s=85, color="#FACC15", edgecolors="#DC2626", lw=1.8, zorder=10)
    ax2.plot([c2y_s, -0.5], [c2z_s, 3.1], color="#D97706", lw=1.8, ls="-", zorder=8)
    ax2.plot([0.0, -0.5], [4.0, 3.1], color="#1D4ED8", lw=1.8, ls="--", zorder=8)
    ax2.text(-1.1, 3.25, "羽球 3D 交点 (X, Y, Z)\n彻底消除单目深度-高度歧义", color="#991B1B",
             fontsize=8.2, ha="right", va="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#F87171"))

    # Cam 2 height annotation
    ax2.annotate("", xy=(7.8, c2z_s), xytext=(7.8, 0.0),
                 arrowprops=dict(arrowstyle="<->", color="#D97706", lw=1.6))
    ax2.text(8.05, c2z_s * 0.5, "副机高度\nH2 = 2.8~4.0 m\n俯角 15°~22°", color="#B45309",
             fontsize=8.3, ha="left", va="center", fontweight="bold")

    ax2.set_xlim(-5.2, 10.6)
    ax2.set_ylim(-0.6, 6.2)
    ax2.set_xlabel("球场横向 Y [m]（横截面视角：正对球网方向）", fontsize=9.2)
    ax2.set_ylabel("高度 Z [m]", fontsize=9.2)
    ax2.set_title("(2) 球网横截面高度视图（Cam 2 侧场俯角、视野覆盖全宽及 5m+ 高空）", fontsize=10.8, fontweight="bold", pad=8)
    ax2.grid(True, ls=":", alpha=0.35)

    # ── Panel 3 (Top-Right): Alternative Narrow-Venue Layout ───────────────
    ax3 = fig.add_subplot(gs[0, 1])
    ax3.set_facecolor("#FFFFFF")
    # Compact schematic showing Alternative Layout B when side corridor < 2.5m (Dual Rear-Corner 45 deg)
    ax3.add_patch(Rectangle((-6.7, -3.05), 13.4, 6.1, facecolor="#15803D", edgecolor="white", lw=1.5, zorder=2))
    ax3.plot([0, 0], [-3.05, 3.05], color="#EF4444", lw=2.2, zorder=4)
    ax3.plot([-6.7, 6.7], [2.59, 2.59], color="white", lw=1.0, zorder=3)
    ax3.plot([-6.7, 6.7], [-2.59, -2.59], color="white", lw=1.0, zorder=3)

    # Cam 1A (near-left corner back) & Cam 1B (near-right corner back)
    draw_camera_icon(ax3, -11.2, 3.8, angle_deg=-20.0, color="#1D4ED8",
                     label="备选 Cam 1\n(左后角)", label_offset=(-0.6, 1.9), fov_deg=48.0, fov_len=19.0)
    draw_camera_icon(ax3, -11.2, -3.8, angle_deg=20.0, color="#D97706",
                     label="备选 Cam 2\n(右后角)", label_offset=(-0.6, -1.9), fov_deg=48.0, fov_len=19.0)

    ax3.annotate("", xy=(-12.6, 3.8), xytext=(-12.6, -3.8),
                 arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.4))
    ax3.text(-13.0, 0.0, "基线\n6~8 m", color="#0F172A", fontsize=8.3, ha="right", va="center", fontweight="bold")
    ax3.text(-2.5, -5.6, "适用场景：场馆两侧过道狭窄 (< 2.5 m) 无法架侧机位时\n"
                        "缺点：远端夹角缩小至 ~25°–35°（精度 ~5–10 cm，略逊于正交方案）",
             color="#334155", fontsize=8.0, ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    ax3.set_xlim(-15.5, 8.6)
    ax3.set_ylim(-7.8, 6.8)
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.set_title("(3) 备选方案：若侧墙狭窄，可改「双后角广基线」立体布置", fontsize=10.5, fontweight="bold", pad=8)

    # ── Panel 4 (Bottom-Right): Dual-Cam Sync, Calibration & Accuracy Card ─
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")

    dual_text = (
        "【双机位立体采集硬规范（解决单目全部短板）】\n"
        "• 帧率与快门强制一致：两机均设 1080p @ 60 fps（或 120 fps）、\n"
        "  快门 1/1000~1/2000 s、关闭防抖(EIS)、手动锁定对焦/曝光/白平衡\n"
        "• 时间同步（误差 < 1~2 ms，最关键！）：\n"
        "  ① 专业首选：硬件 Genlock / Timecode 同步盒\n"
        "  ② 零成本实用法：每组开拍前+结束后，在两机共同可见的网柱旁用\n"
        "     「手机毫秒表/闪光灯/响板」各同步一次（同时校准帧偏置与时钟漂移）\n"
        "• 联合外参标定（免大型 3D 标定板）：\n"
        "  两机同时拍摄 10 秒空场，共享相同的 12 个标准球场+网柱(1.55m) 3D 点\n"
        "  → 联合 solvePnP + 光束平差即可直接解出精确相对位姿 [R12 | t12]\n\n"
        "【为什么双机正交方案远优于单机位？】\n"
        "1. 彻底消除「高速杀球方向反转」与「高远球深度-高度耦合」\n"
        "2. 任意一机被球员身体遮挡时，另一机无遮挡接续（召回率 74% → 98%+）\n"
        "3. 直接输出真实 3D (x,y,z) 厘米级轨迹（误差 < 2~4 cm），既能标定真实\n"
        "   羽球阻力 kappa，也能直接重建「人机/双人 3D 击球点 + 精确球速」"
    )
    ax4.text(0.02, 0.98, dual_text, transform=ax4.transAxes, va="top", ha="left",
             fontsize=8.55, linespacing=1.42, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.65", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=1.4))

    fig.suptitle(
        "图 2：羽毛球真人对打数据采集 — 双机位（后场+侧场正交立体 3D）标准布置示意图",
        fontsize=14.0, fontweight="bold", y=0.955, color="#0F172A",
    )
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    setup_cjk_font()
    p1 = os.path.join(OUT_DIR, "camera_layout_single_cam.png")
    p2 = os.path.join(OUT_DIR, "camera_layout_dual_cam.png")
    draw_single_camera_diagram(p1)
    draw_dual_camera_diagram(p2)
    print("Generated:")
    print(" ", p1)
    print(" ", p2)


if __name__ == "__main__":
    main()
