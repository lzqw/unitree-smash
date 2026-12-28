"""Closed-Loop FZMotion Auto-Positioning + Seamless Low-Level RL Jump-Smash Coordinator.

Eliminates the fragile Unitree high-level `mcf` / `StandUp()` mode switching entirely by running
both positioning and RL jump-smash inside ONE continuous 100 Hz low-level control session:

  1. Reads previous FZMotion ball calibration data (`round2_verify_report.json`,
     `20261225_*_report.json`, or any `quadsmash-launcher-angle-calib-v1` / `manual-coach-v1` JSON)
     to determine the exact target Go2 floor standing pose `(target_x_w, target_y_w, target_yaw_deg)`
     and real measured aerodynamic `--drag-vterm`.
  2. Walks Go2 autonomously to the target pose using `SmallAreaWalkController` (defaulting to
     real-robot 20.71 kg verified `cpg_ik` — `< 1 cm` lateral drift, zero tipping — with optional
     `--walk-gait-mode mlp` for `go2_walk_baryn_mlp.npz`) while holding PiPER in its low-CG
     spine-centered folded carry pose `(0, 70, -142, 0, -54, 0) deg`.
  3. Smoothly plants all 4 feet, transitions leg gains & raises PiPER to `q_ready`, locks Go2's
     exact settled FZMotion `(x_w, y_w, yaw_rad)` as the live `launch_origin` transform, and
     announces `[READY]` so the user can feed the shuttlecock immediately.
  4. Transforms live `fzm_world` shuttlecock frames into Go2's exact settled `launch_origin` frame
     and triggers the trained RL jump-smash controller (`stage10a_adv_highz_smash` /
     `step22b_triband_jump_profiles.npz` + `LowDimRealCalibConfig` fine-tuning).
  5. Optionally auto-repositions back onto the mark after each jump landing if Go2 drifted!

Pure Python + NumPy (zero PyTorch required on the laptop).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .small_area_walk_controller import _wrap_angle

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAUNCHER_CALIB_DIR = _REPO_ROOT / "sim2real_test" / "live_logs" / "launcher_calib"
WALK_CARRY_ARM_DEG: tuple[float, ...] = (0.0, 58.0, -140.0, 0.0, -50.0, 0.0)


@dataclass(frozen=True)
class BallReportTargetSpec:
    """Resolved Go2 standing target & ball physics extracted from a mocap calibration report."""

    source_report: str
    target_go2_xy_w: tuple[float, float]
    target_go2_yaw_deg: float
    drag_vterm_mps: float
    target_hit_z_m: float = 1.24
    expected_hit_xy_w: tuple[float, float] | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_latest_ball_report(search_dir: Path = DEFAULT_LAUNCHER_CALIB_DIR) -> Path | None:
    """Return the newest `*report*.json` inside `sim2real_test/live_logs/launcher_calib/`."""
    if not search_dir.is_dir():
        return None
    cands = sorted(
        search_dir.glob("*report*.json"),
        key=lambda p: (p.stat().st_mtime, p.name),
        reverse=True,
    )
    return cands[0] if cands else None


def load_ball_intercept_target_from_report(
    report_path: Path | str | None = "auto",
    *,
    extra_stand_back_m: float = 0.06,
) -> BallReportTargetSpec:
    """Extract target Go2 standing pose `(x_w, y_w, yaw_deg)` and `drag_vterm` from a mocap report.

    Supports:
      - `quadsmash-launcher-angle-calib-v1` (e.g., `round2_verify_report.json`)
      - `quadsmash-manual-coach-v1` (e.g., `20261225_manual_coach_report.json`)
    Adds a gentle `extra_stand_back_m` (default `6 cm`) away from the launcher when reading raw
    launcher reports so deeper shots stay safely inside Go2's `[0.12, 0.54] m` strike box.
    """
    if report_path is None or str(report_path).strip().lower() == "auto":
        resolved = find_latest_ball_report()
        if resolved is None:
            raise FileNotFoundError(
                f"No ball calibration '*report*.json' found in {DEFAULT_LAUNCHER_CALIB_DIR}"
            )
    else:
        resolved = Path(report_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Ball calibration report not found: {resolved}")

    data = json.loads(resolved.read_text(encoding="utf-8"))
    schema = str(data.get("schema", ""))

    # 1. Manual-coach report format
    if schema == "quadsmash-manual-coach-v1":
        xy = data.get("go2_xy_w", [-2.12, 0.13])
        yaw_deg = float(data.get("go2_yaw_deg", 3.0))
        vterm = float(data.get("v_terminal_mps_median", 7.75))
        return BallReportTargetSpec(
            source_report=str(resolved),
            target_go2_xy_w=(round(float(xy[0]), 3), round(float(xy[1]), 3)),
            target_go2_yaw_deg=round(yaw_deg, 1),
            drag_vterm_mps=round(vterm, 3),
            target_hit_z_m=1.24,
            notes=f"manual-coach report ({data.get('shots_total', 0)} shots, ready={data.get('smash_ready_count', 0)})",
        )

    # 2. Launcher calibration report (`round2_verify_report.json`, etc.)
    fn = data.get("field_notes") if isinstance(data.get("field_notes"), dict) else {}
    prof = data.get("measured_launcher_profile") if isinstance(data.get("measured_launcher_profile"), dict) else {}
    wxy = data.get("recommended_world_xy_m") if isinstance(data.get("recommended_world_xy_m"), dict) else {}
    rec = data.get("primary_recommendation_jump_smash") if isinstance(data.get("primary_recommendation_jump_smash"), dict) else {}

    vterm = float(
        fn.get(
            "recommended_drag_vterm_mps",
            prof.get("v_terminal_mps_median", 7.75),
        )
    )
    target_z = float(rec.get("target_hit_z_m", 1.24))

    # Prefer curated `field_notes.recommended_go2_stand_xy_w_m`, then current mean hit + 0.30 m behind,
    # then `recommended_world_xy_m.go2_stand_xy_w`.
    yaw_deg = float(
        fn.get(
            "recommended_go2_facing_yaw_deg",
            wxy.get("go2_facing_yaw_deg", 3.0),
        )
    )
    facing_rad = math.radians(yaw_deg)
    e_face = np.array([math.cos(facing_rad), math.sin(facing_rad)], dtype=np.float64)

    expected_hit_xy: tuple[float, float] | None = None
    hit_mean = prof.get("current_hit_mean_xyz_w")
    if isinstance(hit_mean, list) and len(hit_mean) >= 2:
        expected_hit_xy = (round(float(hit_mean[0]), 3), round(float(hit_mean[1]), 3))

    if isinstance(fn.get("recommended_go2_stand_xy_w_m"), list) and len(fn["recommended_go2_stand_xy_w_m"]) >= 2:
        base_xy = np.asarray(fn["recommended_go2_stand_xy_w_m"][:2], dtype=np.float64)
        # Step back `extra_stand_back_m` opposite Go2 facing direction so deep balls stay in [0.12, 0.54] m
        go2_xy = base_xy - float(extra_stand_back_m) * e_face
        note = f"field_notes lock ({fn.get('selected_plan', 'Plan A')}) + {extra_stand_back_m*100:.0f}cm deep-ball margin"
    elif expected_hit_xy is not None:
        # Stand 0.30 m + extra_stand_back_m behind the measured hit point along -e_face
        go2_xy = np.asarray(expected_hit_xy, dtype=np.float64) - (0.30 + float(extra_stand_back_m)) * e_face
        note = f"derived from current_hit_mean_xyz_w ({data.get('shots_total', 0)} shots)"
    elif isinstance(wxy.get("go2_stand_xy_w"), list) and len(wxy["go2_stand_xy_w"]) >= 2:
        go2_xy = np.asarray(wxy["go2_stand_xy_w"][:2], dtype=np.float64) - float(extra_stand_back_m) * e_face
        note = "derived from recommended_world_xy_m"
    else:
        go2_xy = np.array([-2.12, 0.13], dtype=np.float64)
        note = "fallback default Plan-A mark"

    return BallReportTargetSpec(
        source_report=str(resolved),
        target_go2_xy_w=(round(float(go2_xy[0]), 3), round(float(go2_xy[1]), 3)),
        target_go2_yaw_deg=round(yaw_deg, 1),
        drag_vterm_mps=round(vterm, 3),
        target_hit_z_m=round(target_z, 3),
        expected_hit_xy_w=expected_hit_xy,
        notes=note,
    )


def quat_wxyz_to_yaw_rad(quat_wxyz: np.ndarray | list[float]) -> float:
    """Extract Z-up world yaw (rad) from unit quaternion `[w, x, y, z]`."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def world_ball_to_settled_launch_origin(
    ball_pos_w: np.ndarray | list[float],
    settled_xy_w: tuple[float, float],
    settled_yaw_rad: float,
) -> np.ndarray:
    """Transform an `fzm_world` Z-up 3D shuttlecock point into Go2's exact settled `launch_origin` frame."""
    p = np.asarray(ball_pos_w, dtype=np.float64).reshape(3)
    dx = float(p[0]) - float(settled_xy_w[0])
    dy = float(p[1]) - float(settled_xy_w[1])
    c = math.cos(float(settled_yaw_rad))
    s = math.sin(float(settled_yaw_rad))
    return np.array([c * dx + s * dy, -s * dx + c * dy, float(p[2])], dtype=np.float64)


@dataclass
class MocapAutoPosConfig:
    """Conservative, real-robot-safe closed-loop walking gains & arrival gates for 20.71 kg Go2+PiPER."""

    pos_kp_xy: float = 1.15
    yaw_kp: float = 1.15
    vx_max_mps: float = 0.24
    vx_min_mps: float = -0.18
    vy_max_mps: float = 0.14
    wz_max_rad_s: float = 0.28
    min_eff_vxy_mps: float = 0.13
    xy_tol_m: float = 0.11
    yaw_tol_deg: float = 6.5
    settle_hold_s: float = 0.25
    stall_near_xy_m: float = 0.22
    stall_window_s: float = 1.45
    stall_min_progress_m: float = 0.025
    mocap_stale_brake_s: float = 0.35
    max_walk_s: float = 8.5
    max_walk_dist_m: float = 2.20
    # After a jump, re-walk if Go2 drifted > 17 cm or > 9 deg (hysteresis above 13 cm arrival gate)
    reposition_trigger_xy_m: float = 0.17
    reposition_trigger_yaw_deg: float = 9.0


class MocapClosedLoopWalkSupervisor:
    """Pure-NumPy mocap feedback supervisor computing bounded `(vx, vy, wz)` for `SmallAreaWalkController`."""

    def __init__(
        self,
        target_xy_w: tuple[float, float],
        target_yaw_deg: float,
        cfg: MocapAutoPosConfig | None = None,
    ) -> None:
        self.target_xy_w = np.asarray(target_xy_w, dtype=np.float64).reshape(2)
        self.target_yaw_rad = math.radians(float(target_yaw_deg))
        self.cfg = cfg or MocapAutoPosConfig()
        self._start_xy_w: np.ndarray | None = None
        self._t_start: float | None = None
        self._settle_since: float | None = None
        self._progress_ref_t: float | None = None
        self._progress_ref_err_m: float = float("inf")
        self.arrived: bool = False
        self.timed_out: bool = False
        self.fence_tripped: bool = False
        self.last_xy_err_m: float = float("inf")
        self.last_yaw_err_deg: float = float("inf")
        self.last_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.status_reason: str = "init"

    def reset(self, target_xy_w: tuple[float, float] | None = None, target_yaw_deg: float | None = None) -> None:
        if target_xy_w is not None:
            self.target_xy_w = np.asarray(target_xy_w, dtype=np.float64).reshape(2)
        if target_yaw_deg is not None:
            self.target_yaw_rad = math.radians(float(target_yaw_deg))
        self._start_xy_w = None
        self._t_start = None
        self._settle_since = None
        self._progress_ref_t = None
        self._progress_ref_err_m = float("inf")
        self.arrived = False
        self.timed_out = False
        self.fence_tripped = False
        self.last_xy_err_m = float("inf")
        self.last_yaw_err_deg = float("inf")
        self.last_cmd = (0.0, 0.0, 0.0)
        self.status_reason = "init"

    def needs_reposition(self, cur_xy_w: np.ndarray | list[float], cur_yaw_rad: float) -> bool:
        xy = np.asarray(cur_xy_w, dtype=np.float64).reshape(2)
        xy_err = float(np.linalg.norm(self.target_xy_w - xy))
        yaw_err_deg = abs(math.degrees(_wrap_angle(self.target_yaw_rad - float(cur_yaw_rad))))
        return bool(xy_err > self.cfg.reposition_trigger_xy_m or yaw_err_deg > self.cfg.reposition_trigger_yaw_deg)

    def compute_cmd(
        self,
        *,
        now_s: float,
        cur_xy_w: np.ndarray | list[float] | None,
        cur_yaw_rad: float | None,
        mocap_age_s: float,
    ) -> tuple[float, float, float, bool]:
        """Compute `(vx, vy, wz, done)` in Go2 body frame.

        Returns `done=True` when arrived cleanly (or safety timeout/fence reached with zero velocity).
        """
        t_now = float(now_s)
        if self._t_start is None:
            self._t_start = t_now

        if cur_xy_w is None or cur_yaw_rad is None or mocap_age_s > self.cfg.mocap_stale_brake_s:
            self._settle_since = None
            self.last_cmd = (0.0, 0.0, 0.0)
            self.status_reason = "waiting_mocap_pose"
            if (t_now - self._t_start) >= self.cfg.max_walk_s:
                self.timed_out = True
                self.status_reason = "timeout_no_mocap"
                return 0.0, 0.0, 0.0, True
            return 0.0, 0.0, 0.0, False

        xy = np.asarray(cur_xy_w, dtype=np.float64).reshape(2)
        yaw = float(cur_yaw_rad)
        if self._start_xy_w is None:
            self._start_xy_w = xy.copy()

        # Check safety distance fence & duration timeout
        traveled = float(np.linalg.norm(xy - self._start_xy_w))
        if traveled > self.cfg.max_walk_dist_m:
            self.fence_tripped = True
            self.last_cmd = (0.0, 0.0, 0.0)
            self.status_reason = f"safety_fence_traveled_{traveled:.2f}m"
            return 0.0, 0.0, 0.0, True

        if (t_now - self._t_start) >= self.cfg.max_walk_s:
            self.timed_out = True
            self.last_cmd = (0.0, 0.0, 0.0)
            self.status_reason = f"timeout_{self.cfg.max_walk_s:.1f}s"
            return 0.0, 0.0, 0.0, True

        # World -> body frame error
        d_w = self.target_xy_w - xy
        xy_err = float(np.linalg.norm(d_w))
        c, s = math.cos(yaw), math.sin(yaw)
        ex_b = c * float(d_w[0]) + s * float(d_w[1])
        ey_b = -s * float(d_w[0]) + c * float(d_w[1])
        eyaw = _wrap_angle(self.target_yaw_rad - yaw)
        eyaw_deg = abs(math.degrees(eyaw))

        self.last_xy_err_m = xy_err
        self.last_yaw_err_deg = eyaw_deg

        # Arrival & settle window check
        if xy_err <= self.cfg.xy_tol_m and eyaw_deg <= self.cfg.yaw_tol_deg:
            if self._settle_since is None:
                self._settle_since = t_now
            self.last_cmd = (0.0, 0.0, 0.0)
            if (t_now - self._settle_since) >= self.cfg.settle_hold_s:
                self.arrived = True
                self.status_reason = "arrived_clean"
                return 0.0, 0.0, 0.0, True
            self.status_reason = "settling_on_target"
            return 0.0, 0.0, 0.0, False

        self._settle_since = None

        # Anti-march-in-place guard: if Go2 is already near the mark (<= 24 cm & <= 9 deg) and has made
        # < 2.5 cm progress over 1.6 s (due to mat friction deadzone or snug cable/tether), immediately
        # plant all 4 feet and lock exact mocap settled_origin_xy_w instead of shuffling in place!
        if self._progress_ref_t is None or (self._progress_ref_err_m - xy_err) >= self.cfg.stall_min_progress_m:
            self._progress_ref_t = t_now
            self._progress_ref_err_m = xy_err
        elif (
            xy_err <= self.cfg.stall_near_xy_m
            and eyaw_deg <= max(self.cfg.yaw_tol_deg, 9.0)
            and (t_now - self._progress_ref_t) >= self.cfg.stall_window_s
        ):
            self.arrived = True
            self.last_cmd = (0.0, 0.0, 0.0)
            self.status_reason = "settled_near_target_no_shuffle"
            return 0.0, 0.0, 0.0, True

        # If heading error is large (> 25 deg), prioritize turning gently in place before translating fast
        trans_scale = 0.35 if eyaw_deg > 25.0 else 1.0
        vx = float(np.clip(self.cfg.pos_kp_xy * ex_b * trans_scale, self.cfg.vx_min_mps, self.cfg.vx_max_mps))
        vy = float(np.clip(self.cfg.pos_kp_xy * ey_b * trans_scale, -self.cfg.vy_max_mps, self.cfg.vy_max_mps))
        wz = float(np.clip(self.cfg.yaw_kp * eyaw, -self.cfg.wz_max_rad_s, self.cfg.wz_max_rad_s))

        # If already inside XY tolerance and only correcting yaw, turn cleanly in place without translating!
        # Otherwise use smooth single-dominant-axis motion above minimum effective stride speed (0.13 m/s).
        if xy_err <= self.cfg.xy_tol_m:
            vx = 0.0
            vy = 0.0
        else:
            min_v = float(self.cfg.min_eff_vxy_mps) * trans_scale
            if abs(ex_b) >= abs(ey_b):
                vy = 0.0
                if abs(ex_b) < 0.04:
                    vx = 0.0
                elif abs(vx) < min_v:
                    vx = math.copysign(min_v, ex_b)
                    vx = float(np.clip(vx, self.cfg.vx_min_mps, self.cfg.vx_max_mps))
            else:
                vx = 0.0
                if abs(ey_b) < 0.04:
                    vy = 0.0
                elif abs(vy) < min_v:
                    vy = math.copysign(min(min_v, self.cfg.vy_max_mps), ey_b)
        if eyaw_deg < 3.0:
            wz = 0.0

        self.last_cmd = (vx, vy, wz)
        self.status_reason = "walking_to_target"
        return vx, vy, wz, False
