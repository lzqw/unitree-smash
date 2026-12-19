"""Phase 2 Real 794D Step32B Jump-Smash Adapter v2 (Clean Multi-Shot Continuous Handovers).

Fixes ALL multi-shot state-leakage bugs found in P0-5 L2 audits without modifying any existing file:
  1. Per-lane `env.rally.reset(ids)`, `env.contact_recovery.reset(ids)`, and `env.first_string_time[ids] = nan`
     before every new shot launch (prevents Shot 0's `had_contact/released/release_time` from firing
     `recovery_gate = 1.0` + `settle_kd = 1.45` prematurely on Shot 1 of `N->J` and `J->J`!).
  2. Per-lane `self.loco.reset(env_ids)` on every new jump activation (eliminates stale `int_err_xy` /
     `last_raw` / `arm_cmd_init` from previous shots).
  3. Safe per-lane `bms_guard` window reset on shot boundary (does NOT relax 225 Nm BMS limit).
  4. Entry kinematics telemetry `(pos_err, spd_xy, yaw_deg, tilt_deg)` logged at exact `enter_now` tick
     for every `N->J` and `J->J` transition so failures can be audited quantitatively.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eth_normal_hit.next_l41.real_jump_adapter import (
    DEFAULT_BRIDGE_CKPT,
    DEFAULT_LOCO_CKPT,
    DEFAULT_STEP32B_CKPT,
    VectorizedPDGainRampMixer,
    VectorizedRealJumpSmash794D,
    ensure_allowed_jump_paths,
)


def reset_env_shot_latches(env, lane_ids: torch.Tensor) -> None:
    """Cleanly reset per-shot shuttle/rally latches WITHOUT resetting robot physical state (`robot_reset_count = 0`)."""
    if lane_ids.numel() == 0:
        return
    if hasattr(env, "rally") and hasattr(env.rally, "reset"):
        env.rally.reset(lane_ids)
    if getattr(env, "contact_recovery", None) is not None and hasattr(env.contact_recovery, "reset"):
        env.contact_recovery.reset(lane_ids)
    if hasattr(env, "first_string_time"):
        env.first_string_time[lane_ids] = float("nan")
    if hasattr(env, "first_string_point"):
        env.first_string_point[lane_ids] = float("nan")
    if hasattr(env, "_sm_reset_events"):
        env._sm_reset_events(lane_ids)


class VectorizedRealJumpSmash794DV2(VectorizedRealJumpSmash794D):
    """Upgraded continuous multi-shot 794D Step32B adapter with clean per-lane resets & entry telemetry."""

    def __init__(
        self,
        env,
        *,
        actor_ckpt: Path = DEFAULT_STEP32B_CKPT,
        bridge_ckpt: Path = DEFAULT_BRIDGE_CKPT,
        loco_ckpt: Path = DEFAULT_LOCO_CKPT,
        drag_k: float = 1.0 / 4.1,
    ):
        super().__init__(
            env,
            actor_ckpt=actor_ckpt,
            bridge_ckpt=bridge_ckpt,
            loco_ckpt=loco_ckpt,
            drag_k=drag_k,
        )
        # Per-lane takeoff entry diagnostics captured right when `enter_now` triggers
        self.last_entry_diag: list[dict[str, float]] = [{} for _ in range(self.lanes)]

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        super().reset(env_ids)
        if env_ids is not None and env_ids.numel() > 0:
            # Critical fix #2: reset BasicLocomotionPolicy per-lane state (integral err, arm init, gait phase)!
            self.loco.reset(env_ids)
            if hasattr(self.bms_guard, "reset"):
                try:
                    self.bms_guard.reset(env_ids)
                except TypeError:
                    pass

    def step_100hz(
        self,
        *,
        p_obs_794: torch.Tensor,
        t_now: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Capture entry kinematics right before parent transitions `~in_jump -> in_jump`
        was_in_jump = self.in_jump.clone()
        out = super().step_100hz(p_obs_794=p_obs_794, t_now=t_now, active_mask=active_mask)
        entered = (~was_in_jump) & self.in_jump
        if bool(entered.any()):
            eids = torch.where(entered)[0]
            rloc = self.env.robot.data.root_link_pos_w - self.env.scene.env_origins
            rvel = self.env.robot.data.root_com_lin_vel_w[:, :2]
            yaw_now = self._yaw_fn(self.env.robot.data.root_link_quat_w)
            g_b = self.env.robot.data.projected_gravity_b
            tilt_deg = torch.rad2deg(torch.asin(torch.hypot(g_b[:, 0], g_b[:, 1]).clamp(0.0, 1.0)))
            pos_err = (rloc[:, :2] - self.tgt_xy).norm(dim=-1)
            spd_xy = rvel.norm(dim=-1)
            for li in eids.detach().cpu().tolist():
                self.last_entry_diag[li] = {
                    "entry_pos_err_m": round(float(pos_err[li].item()), 3),
                    "entry_spd_xy_mps": round(float(spd_xy[li].item()), 3),
                    "entry_yaw_deg": round(float(math.degrees(yaw_now[li].item())), 2),
                    "entry_tilt_deg": round(float(tilt_deg[li].item()), 2),
                    "entry_base_x": round(float(rloc[li, 0].item()), 3),
                    "entry_base_y": round(float(rloc[li, 1].item()), 3),
                    "entry_tgt_x": round(float(self.tgt_xy[li, 0].item()), 3),
                    "entry_tgt_y": round(float(self.tgt_xy[li, 1].item()), 3),
                }
        return out
