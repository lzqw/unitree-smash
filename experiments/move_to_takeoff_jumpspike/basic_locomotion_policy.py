"""Basic omnidirectional locomotion policy (基础移动策略) for Go2 + PiPER + Racket.

Moves the loaded robot across a small range (omnidirectional X/Y translation +
Yaw rotation) from any perturbed initial pose to the planned optimal takeoff /
handoff point, stabilizes the chassis and arm posture, and signals a clean
causal readiness latch to hand off into the 100% frozen jump-spike policy.

Design:
  - Neural backbone: pinned omnidirectional Go2 flat-walk MLP
    (``assets/vendor/go2_flat_baryn20251217/policy.pt``, 48->128->128->128->12,
    executed at 50 Hz = 2-tick zero-order hold at 100 Hz control).
  - Optional trainable ``LocomotionResidualMLP`` (48->64->64->12, zero-init)
    strictly decoupled from frozen Approach/Recovery actors so locomotion can
    be fine-tuned without touching a single bit of the jump-spike policy.
  - Full 3-DOF SE(2) body-frame closed-loop velocity command generator
    ``(vx_cmd, vy_cmd, wz_cmd)`` with yaw-priority slowdown & fine deadband.
  - Loaded-payload leg compensation offsets + 5.0 rad/s rate-limited arm
    carrier smoothly transitioning into the pre-jump ready posture.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn


DEFAULT_WALK_MANIFEST = Path(
    "/home/autodrive/LZQW/unitree_smash/configs/g07_go2_walk_transfer.json"
)
DEFAULT_EXECUTION_ROOT = Path("/home/autodrive/LZQW/unitree_smash")

# Neutral collision-free folded arm pose at reset (full_racket_reset_v4.json)
DEFAULT_NEUTRAL_ARM_RAD = (
    0.0786861032,
    1.20102334,
    -2.585356,
    -0.156469598,
    -1.056915283,
    0.13533029,
)

# Measured pre-jump ready arm pose of frozen V33d / G07 policy at t=1.60..2.00s
PREJUMP_READY_ARM_RAD = (
    -0.980,
    1.182,
    -2.370,
    -1.739,
    -0.992,
    -0.706,
)

# Measured wide-splayed pre-takeoff crouch stance of frozen V33d at t=2.00s
# (symmetrized front thighs for clean symmetric forward run-in at z~0.215m)
Q_ENTRY_200_SYM = (
    0.450, -0.340,  0.350, -0.300,
    1.120,  1.050,  1.460,  1.440,
    -1.920, -1.960, -1.760, -1.680,
)


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """Extract yaw angle (rad) from quaternion in (w, x, y, z) convention."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def roll_pitch_from_projected_gravity(g_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal roll and pitch estimate from body-frame projected gravity (0, 0, -1 upright)."""
    roll = torch.atan2(-g_b[:, 1], -g_b[:, 2].clamp(max=-1e-6))
    pitch = torch.atan2(g_b[:, 0], -g_b[:, 2].clamp(max=-1e-6))
    return roll, pitch


@dataclass
class BasicLocomotionConfig:
    """Tunable parameters for the loaded Go2+PiPER omnidirectional basic move policy."""

    # 3-DOF SE(2) closed-loop velocity controller gains & limits
    kp_x: float = 1.60
    kd_x: float = 0.25
    vx_max_fwd: float = 0.55
    vx_max_bwd: float = 0.42

    kp_y: float = 1.60
    kd_y: float = 0.25
    vy_max: float = 0.38

    # Optional bounded anti-windup integral micro-positioning (default 0.0 preserves legacy behavior bit-for-bit)
    ki_xy: float = 0.0
    i_max_mps: float = 0.16
    i_radius_m: float = 0.18

    kp_yaw: float = 1.80
    kd_yaw: float = 0.15
    wz_max: float = 0.70

    # Smooth startup ramp & yaw-priority attenuation
    ramp_delay_s: float = 0.05
    ramp_duration_s: float = 0.25
    yaw_slowdown_min_scale: float = 0.30

    # Fine deadband to stop micro-stepping once inside target tolerance
    deadband_pos_m: float = 0.022
    deadband_yaw_rad: float = 0.030  # ~1.7 deg

    # Loaded-payload posture compensation (calibrated from Go2+PiPER walk transfer)
    walk_actor_gain: float = 0.94
    thigh_offset_rad: float = -0.05
    front_rear_thigh_bias_rad: float = 0.00
    calf_offset_rad: float = 0.05
    roll_hip_gain: float = 0.00

    # Arm posture & 5.0 rad/s slew limiter (identical to native contract)
    arm_rate_limit_rad_s: float = 5.0
    arm_prepose_mode: str = "neutral"  # "neutral", "prejump", or "blend_near_target"
    arm_blend_radius_m: float = 0.30

    # Arrival / settling readiness criterion for Phase 0 -> Phase 1 handoff
    tol_pos_m: float = 0.050
    tol_yaw_rad: float = 0.085  # ~4.9 deg
    tol_vel_mps: float = 0.16
    tol_tilt_rad: float = 0.26  # ~15 deg
    min_support_feet: int = 3
    settle_ticks: int = 12  # 0.12 s continuous settled hold
    settle_leg_blend_alpha: float = 0.35  # smooth blend toward default stance while settling

    # Safety timeout for movement phase
    move_timeout_s: float = 5.5

    # Two-subphase pre-takeoff crouch run-in (Subphase 0A stage -> Subphase 0B crouch glide into t=2.00s)
    use_crouch_run_in: bool = False
    run_in_dist_m: float = 0.26
    run_in_stage_tol_pos_m: float = 0.045
    run_in_stage_tol_yaw_rad: float = 0.085
    run_in_stage_tol_vel_mps: float = 0.16
    run_in_stage_ticks: int = 5
    crouch_ramp_s: float = 0.45
    run_in_vx_mps: float = 0.28
    run_in_kp_y: float = 2.00
    run_in_kd_y: float = 0.25
    run_in_kp_yaw: float = 2.40
    run_in_kd_yaw: float = 0.18
    run_in_x_lead_m: float = 0.008
    run_in_min_s: float = 0.55
    run_in_max_s: float = 2.00

    # Optional trainable residual adapter scale (0.0 disables residual)
    residual_scale_rad: float = 0.0


class RunningObsNorm(nn.Module):
    """Empirical observation normalizer for trained loaded-Go2 locomotion actors."""

    def __init__(self, dim: int, eps: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1])
        b_mean = flat.mean(dim=0)
        b_var = flat.var(dim=0, unbiased=False)
        b_count = float(flat.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * (b_count / tot)
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + delta.square() * (self.count * b_count / tot)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot).clamp_min(1e-4))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.sqrt() + 1e-4)).clamp(-10.0, 10.0)


class RunInBridgeActor(nn.Module):
    """55D -> 12D closed-loop pre-takeoff run-in bridge actor (Subphase 0B)."""

    def __init__(self, obs_dim: int = 55, act_dim: int = 12, action_scale: float = 0.40):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.action_scale = float(action_scale)
        self.obs_norm = RunningObsNorm(obs_dim)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.90))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.obs_norm(obs)).clamp(-4.0, 4.0)


class LoadedGo2LocomotionActor(nn.Module):
    """48D -> 12D omnidirectional locomotion actor trained specifically on loaded Go2+PiPER."""

    def __init__(self, obs_dim: int = 48, act_dim: int = 12, action_scale: float = 0.25):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.action_scale = float(action_scale)
        self.obs_norm = RunningObsNorm(obs_dim)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.6))

    def forward(self, obs_48: torch.Tensor) -> torch.Tensor:
        return self.net(self.obs_norm(obs_48)).clamp(-4.0, 4.0)


class LocomotionResidualMLP(nn.Module):
    """Optional compact zero-initialized leg residual actor for loaded locomotion tuning."""

    def __init__(self, obs_dim: int = 48, hidden: tuple[int, int] = (64, 64), out_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden[0]),
            nn.ELU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ELU(),
            nn.Linear(hidden[1], out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs_48: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs_48))


class BasicLocomotionPolicy(nn.Module):
    """Omnidirectional small-range basic movement policy for loaded Go2 + PiPER + Racket.

    Takes causal proprioception and relative target takeoff pose ``(target_xy, target_yaw)``
    and produces full-range normalized 18D joint targets in ``[-1, 1]`` plus a per-lane
    ``settled_ready`` boolean latch for seamless handoff to the frozen jump-spike policy.
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        cfg: BasicLocomotionConfig | None = None,
        locomotion_checkpoint: Path | None = None,
        run_in_bridge_checkpoint: Path | None = None,
        manifest_path: Path = DEFAULT_WALK_MANIFEST,
        execution_root: Path = DEFAULT_EXECUTION_ROOT,
        dt_s: float = 0.01,
    ):
        super().__init__()
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = BasicLocomotionConfig() if cfg is None else cfg
        self.dt_s = float(dt_s)

        if locomotion_checkpoint is not None:
            ckpt_path = Path(locomotion_checkpoint).resolve()
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ckpt.get("schema") != "loaded-go2-basic-locomotion-v1":
                raise ValueError(f"Unsupported locomotion checkpoint schema: {ckpt.get('schema')!r}")
            self.backbone_path = str(ckpt_path)
            self.backbone_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            self.backbone_action_scale = float(ckpt.get("action_scale", 0.25))
            self.backbone_obs_dim = int(ckpt.get("obs_dim", 48))
            self.gait_freq_hz = float(ckpt.get("gait_freq_hz", 2.2))
            self.entry_conditioned = bool(ckpt.get("entry_conditioned", self.backbone_obs_dim == 51))
            q_entry_vals = ckpt.get("q_entry_sym", list(Q_ENTRY_200_SYM))
            self.backbone_kind = "loaded_go2_ppo_v3_entry" if self.entry_conditioned else "loaded_go2_ppo_v1"
            backbone = LoadedGo2LocomotionActor(
                self.backbone_obs_dim,
                int(ckpt.get("act_dim", 12)),
                action_scale=self.backbone_action_scale,
            ).to(self.device)
            backbone.load_state_dict(ckpt["actor_state_dict"], strict=True)
            backbone.eval()
            for p in backbone.parameters():
                p.requires_grad_(False)
            self.walk_backbone = backbone
        else:
            spec = json.loads(Path(manifest_path).read_text())
            policy_path = Path(spec["policy_path"])
            if not policy_path.is_absolute():
                policy_path = Path(execution_root) / policy_path
            actual_sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()
            if actual_sha != spec["policy_sha256"]:
                raise ValueError(
                    f"Pinned Go2 walk backbone hash mismatch: {actual_sha} != {spec['policy_sha256']}"
                )
            self.backbone_path = str(policy_path.resolve())
            self.backbone_sha256 = actual_sha
            self.backbone_action_scale = float(spec.get("action_scale_rad", 0.25))
            self.backbone_obs_dim = 48
            self.gait_freq_hz = 2.2
            self.entry_conditioned = False
            q_entry_vals = list(Q_ENTRY_200_SYM)
            self.backbone_kind = "vendor_go2_flat_jit"

            self.walk_backbone = torch.jit.load(str(policy_path), map_location=self.device).eval()
            for p in self.walk_backbone.parameters():
                p.requires_grad_(False)

        self.residual_mlp = LocomotionResidualMLP(48, (64, 64), 12).to(self.device)

        # Optional dedicated Subphase 0B closed-loop trajectory bridge actor
        self.run_in_bridge: RunInBridgeActor | None = None
        self.bridge_path: str | None = None
        self.bridge_sha256: str | None = None
        self.bridge_action_scale: float = 0.40
        if run_in_bridge_checkpoint is not None:
            bpath = Path(run_in_bridge_checkpoint).resolve()
            bck = torch.load(bpath, map_location="cpu", weights_only=False)
            if bck.get("schema") != "loaded-go2-run-in-bridge-v1":
                raise ValueError(f"Unsupported run-in bridge schema: {bck.get('schema')!r}")
            self.bridge_path = str(bpath)
            self.bridge_sha256 = hashlib.sha256(bpath.read_bytes()).hexdigest()
            self.bridge_action_scale = float(bck.get("action_scale", 0.40))
            bridge_actor = RunInBridgeActor(
                int(bck.get("obs_dim", 55)),
                int(bck.get("act_dim", 12)),
                action_scale=self.bridge_action_scale,
            ).to(self.device)
            bridge_actor.load_state_dict(bck["actor_state_dict"], strict=True)
            bridge_actor.eval()
            for p in bridge_actor.parameters():
                p.requires_grad_(False)
            self.run_in_bridge = bridge_actor
            ra = bck["ref_arrays"]
            self.register_buffer("bridge_ref_pos", torch.tensor(ra["pos"], dtype=torch.float32, device=self.device))
            self.register_buffer("bridge_ref_rpy", torch.tensor(ra["rpy"], dtype=torch.float32, device=self.device))
            self.register_buffer("bridge_ref_vb", torch.tensor(ra["v_b"], dtype=torch.float32, device=self.device))
            self.register_buffer("bridge_ref_gb", torch.tensor(ra["g_b"], dtype=torch.float32, device=self.device))
            self.register_buffer("bridge_ref_leg_q", torch.tensor(ra["leg_q"], dtype=torch.float32, device=self.device))
            self.register_buffer("bridge_ref_arm_q", torch.tensor(ra["arm_q"], dtype=torch.float32, device=self.device))

        self.register_buffer("last_raw", torch.zeros((self.num_envs, 12), device=self.device))
        self.register_buffer("tick", torch.zeros(self.num_envs, dtype=torch.long, device=self.device))
        self.register_buffer("move_time_s", torch.zeros(self.num_envs, device=self.device))
        self.register_buffer("gait_phase", torch.zeros(self.num_envs, device=self.device))
        self.register_buffer("settle_counter", torch.zeros(self.num_envs, dtype=torch.long, device=self.device))
        self.register_buffer("settled_ready", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
        self.register_buffer("subphase", torch.zeros(self.num_envs, dtype=torch.long, device=self.device))
        self.register_buffer("stage_counter", torch.zeros(self.num_envs, dtype=torch.long, device=self.device))
        self.register_buffer("crouch_mode", torch.zeros(self.num_envs, device=self.device))
        self.register_buffer("run_in_time_s", torch.zeros(self.num_envs, device=self.device))
        self.register_buffer("bridge_idx", torch.zeros(self.num_envs, dtype=torch.long, device=self.device))
        self.register_buffer("bridge_last_act", torch.zeros((self.num_envs, 12), device=self.device))
        self.register_buffer("bridge_anchor_xy", torch.zeros((self.num_envs, 2), device=self.device))
        self.register_buffer("last_arm_cmd", torch.zeros((self.num_envs, 6), device=self.device))
        self.register_buffer("arm_cmd_init", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
        self.register_buffer("last_vel_cmd", torch.zeros((self.num_envs, 3), device=self.device))
        self.register_buffer("int_err_xy", torch.zeros((self.num_envs, 2), device=self.device))
        self.register_buffer(
            "q_entry_sym", torch.tensor(q_entry_vals, dtype=torch.float32, device=self.device)
        )
        self.register_buffer(
            "neutral_arm", torch.tensor(DEFAULT_NEUTRAL_ARM_RAD, dtype=torch.float32, device=self.device)
        )
        self.register_buffer(
            "prejump_arm", torch.tensor(PREJUMP_READY_ARM_RAD, dtype=torch.float32, device=self.device)
        )

    def reset(self, ids: torch.Tensor | None = None) -> None:
        if ids is None:
            self.last_raw.zero_()
            self.tick.zero_()
            self.move_time_s.zero_()
            self.gait_phase.zero_()
            self.settle_counter.zero_()
            self.settled_ready.zero_()
            self.subphase.zero_()
            self.stage_counter.zero_()
            self.crouch_mode.zero_()
            self.run_in_time_s.zero_()
            self.bridge_idx.zero_()
            self.bridge_last_act.zero_()
            self.bridge_anchor_xy.zero_()
            self.last_arm_cmd.zero_()
            self.arm_cmd_init.zero_()
            self.last_vel_cmd.zero_()
            self.int_err_xy.zero_()
        else:
            self.last_raw[ids] = 0.0
            self.tick[ids] = 0
            self.move_time_s[ids] = 0.0
            self.gait_phase[ids] = 0.0
            self.settle_counter[ids] = 0
            self.settled_ready[ids] = False
            self.subphase[ids] = 0
            self.stage_counter[ids] = 0
            self.crouch_mode[ids] = 0.0
            self.run_in_time_s[ids] = 0.0
            self.bridge_idx[ids] = 0
            self.bridge_last_act[ids] = 0.0
            self.bridge_anchor_xy[ids] = 0.0
            self.last_arm_cmd[ids] = 0.0
            self.arm_cmd_init[ids] = False
            self.last_vel_cmd[ids] = 0.0
            self.int_err_xy[ids] = 0.0

    def compute_velocity_command(
        self,
        root_xy: torch.Tensor,
        root_yaw: torch.Tensor,
        v_b: torch.Tensor,
        w_b: torch.Tensor,
        target_xy: torch.Tensor,
        target_yaw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute smooth 3-DOF body-frame velocity command ``(vx, vy, wz)`` and errors."""
        c = self.cfg
        d_xy = target_xy - root_xy
        pos_err = d_xy.norm(dim=-1)
        cos_y = torch.cos(root_yaw)
        sin_y = torch.sin(root_yaw)
        err_x_b = cos_y * d_xy[:, 0] + sin_y * d_xy[:, 1]
        err_y_b = -sin_y * d_xy[:, 0] + cos_y * d_xy[:, 1]
        err_yaw = wrap_to_pi(target_yaw - root_yaw)

        ramp = ((self.move_time_s - c.ramp_delay_s) / max(c.ramp_duration_s, 1e-4)).clamp(0.0, 1.0)

        vx_raw = c.kp_x * err_x_b - c.kd_x * v_b[:, 0]
        vy_raw = c.kp_y * err_y_b - c.kd_y * v_b[:, 1]
        if c.ki_xy > 0.0:
            in_i_zone = (pos_err < c.i_radius_m) & (pos_err >= c.deadband_pos_m) & (self.subphase == 0)
            i_lim = c.i_max_mps / max(c.ki_xy, 1e-6)
            # Zero-crossing anti-windup reset + gentle leak -> strictly eliminates overshoot
            same_sign = (self.int_err_xy * d_xy) >= 0.0
            base_i = torch.where(same_sign, 0.990 * self.int_err_xy, torch.zeros_like(self.int_err_xy))
            updated_i = (base_i + d_xy * self.dt_s).clamp(-i_lim, i_lim)
            self.int_err_xy = torch.where(in_i_zone[:, None], updated_i, 0.85 * self.int_err_xy)
            ix_b = cos_y * self.int_err_xy[:, 0] + sin_y * self.int_err_xy[:, 1]
            iy_b = -sin_y * self.int_err_xy[:, 0] + cos_y * self.int_err_xy[:, 1]
            vx_raw = vx_raw + (c.ki_xy * ix_b).clamp(-c.i_max_mps, c.i_max_mps)
            vy_raw = vy_raw + (c.ki_xy * iy_b).clamp(-c.i_max_mps, c.i_max_mps)
        wz_raw = c.kp_yaw * err_yaw - c.kd_yaw * w_b[:, 2]

        vx_fwd = c.vx_max_fwd * torch.tanh(vx_raw / max(c.vx_max_fwd, 1e-4))
        vx_bwd = c.vx_max_bwd * torch.tanh(vx_raw / max(c.vx_max_bwd, 1e-4))
        vx = torch.where(vx_raw >= 0.0, vx_fwd, vx_bwd)
        vy = c.vy_max * torch.tanh(vy_raw / max(c.vy_max, 1e-4))
        wz = c.wz_max * torch.tanh(wz_raw / max(c.wz_max, 1e-4))

        # Reduce translation speed while executing a large heading turn for stability
        yaw_scale = torch.cos(err_yaw).clamp(c.yaw_slowdown_min_scale, 1.0)
        vx = vx * yaw_scale * ramp
        vy = vy * yaw_scale * ramp
        wz = wz * ramp

        in_deadband = (pos_err < c.deadband_pos_m) & (err_yaw.abs() < c.deadband_yaw_rad)
        cmd = torch.stack((vx, vy, wz), dim=-1)
        cmd = torch.where(in_deadband[:, None], torch.zeros_like(cmd), cmd)
        return cmd, pos_err, err_yaw

    def _compute_arm_target(
        self,
        actual_arm: torch.Tensor,
        default_arm: torch.Tensor,
        pos_err: torch.Tensor,
        err_yaw: torch.Tensor,
        arm_limits: torch.Tensor,
    ) -> torch.Tensor:
        c = self.cfg
        n = actual_arm.shape[0]
        neutral = default_arm[None, :].expand(n, -1)
        prejump = self.prejump_arm[None, :].expand(n, -1)

        if c.arm_prepose_mode == "neutral":
            desired = neutral
        elif c.arm_prepose_mode == "prejump":
            ramp = (self.move_time_s / 0.80).clamp(0.0, 1.0)[:, None]
            desired = torch.lerp(neutral, prejump, ramp)
        elif c.arm_prepose_mode == "blend_near_target":
            # Keep arm compact while walking; smoothly pre-pose when nearing takeoff point
            dist_blend = (1.0 - pos_err / max(c.arm_blend_radius_m, 1e-4)).clamp(0.0, 1.0)
            yaw_ok = (err_yaw.abs() < 0.35).float()
            alpha = (dist_blend * yaw_ok)[:, None]
            desired = torch.lerp(neutral, prejump, alpha)
        else:
            raise ValueError(f"Unknown arm_prepose_mode: {c.arm_prepose_mode!r}")

        # Respect the exact 5.0 rad/s hardware arm target slew limiter
        prev = torch.where(self.arm_cmd_init[:, None], self.last_arm_cmd, actual_arm)
        max_step = c.arm_rate_limit_rad_s * self.dt_s
        bounded = prev + (desired - prev).clamp(-max_step, max_step)
        bounded = bounded.clamp(arm_limits[:, 0], arm_limits[:, 1])
        self.last_arm_cmd.copy_(bounded.detach())
        self.arm_cmd_init[:] = True
        return bounded

    @torch.inference_mode()
    def act(
        self,
        *,
        public_obs: torch.Tensor,
        root_xy: torch.Tensor,
        root_yaw: torch.Tensor,
        target_xy: torch.Tensor,
        target_yaw: torch.Tensor,
        default_joint_pos: torch.Tensor,
        joint_limits: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute normalized 18D full-range joint targets in ``[-1, 1]`` and diagnostics.

        Uses the exact 69D latest frame layout from ``observation_contract.py``:
          - 0:3   body linear velocity
          - 3:6   body angular velocity
          - 6:9   projected gravity
          - 9:21  leg joint position offsets (12)
          - 21:27 arm joint position offsets (6)
          - 27:39 leg joint velocities (12)
          - 57:61 foot contact booleans (4)
        """
        c = self.cfg
        n = public_obs.shape[0]
        if active_mask is None:
            active_mask = torch.ones(n, dtype=torch.bool, device=self.device)

        v_b = public_obs[:, 0:3]
        w_b = public_obs[:, 3:6]
        g_b = public_obs[:, 6:9]
        leg_q_off = public_obs[:, 9:21]
        arm_q_off = public_obs[:, 21:27]
        leg_qd = public_obs[:, 27:39]
        foot_contact = public_obs[:, 57:61]

        roll, pitch = roll_pitch_from_projected_gravity(g_b)
        horiz_speed = v_b[:, :2].norm(dim=-1)
        support_feet = (foot_contact > 0.5).sum(dim=-1)

        # True error relative to final takeoff/handoff target (always reported in info!)
        pos_err_final = (target_xy - root_xy).norm(dim=-1)
        err_yaw = wrap_to_pi(target_yaw - root_yaw)

        if self.run_in_bridge is not None:
            # Two-subphase modular Move -> Closed-Loop Run-In Bridge:
            #   Subphase 0A (subphase == 0): Omnidirectional walk (v2_polish) to anchor_xy = target_xy - ref_pos[200, :2], yaw = 0
            #   Subphase 0B (subphase == 1): Closed-loop 55D RunInBridgeActor tracking exact 16kHz 0..2.00s curve into t=2.00s!
            anchor_xy = target_xy - self.bridge_ref_pos[-1, :2][None, :]
            anchor_yaw = self.bridge_ref_rpy[0, 2].expand(n)
            vel_cmd_stage, stage_pos_err, stage_yaw_err = self.compute_velocity_command(
                root_xy, root_yaw, v_b, w_b, anchor_xy, anchor_yaw
            )
            at_stage = (
                (self.subphase == 0)
                & (stage_pos_err < c.run_in_stage_tol_pos_m)
                & (stage_yaw_err.abs() < c.run_in_stage_tol_yaw_rad)
                & (horiz_speed < c.run_in_stage_tol_vel_mps)
                & (roll.abs() < c.tol_tilt_rad)
                & (pitch.abs() < c.tol_tilt_rad)
                & (support_feet >= c.min_support_feet)
                & (self.move_time_s >= c.ramp_delay_s + 0.05)
            )
            next_sc = torch.where(at_stage, self.stage_counter + 1, torch.zeros_like(self.stage_counter))
            self.stage_counter = torch.where(active_mask & (self.subphase == 0), next_sc, self.stage_counter)
            enter_bridge = active_mask & (self.subphase == 0) & (self.stage_counter >= c.run_in_stage_ticks)
            if bool(enter_bridge.any()):
                self.subphase = torch.where(enter_bridge, torch.ones_like(self.subphase), self.subphase)
                self.bridge_anchor_xy = torch.where(enter_bridge[:, None], anchor_xy, self.bridge_anchor_xy)
                self.bridge_idx = torch.where(enter_bridge, torch.zeros_like(self.bridge_idx), self.bridge_idx)
                self.bridge_last_act = torch.where(enter_bridge[:, None], torch.zeros_like(self.bridge_last_act), self.bridge_last_act)

            in_bridge = self.subphase == 1
            vel_cmd = torch.where(in_bridge[:, None], torch.zeros_like(vel_cmd_stage), vel_cmd_stage)
            pos_err = pos_err_final
            arm_err_ref = stage_pos_err
            at_target = in_bridge & (self.bridge_idx >= 200)
            self.settled_ready |= active_mask & at_target
        elif c.use_crouch_run_in:
            # Subphase 0A: omnidirectional approach to staging point behind takeoff entry
            stage_xy = target_xy.clone()
            stage_xy[:, 0] = stage_xy[:, 0] - c.run_in_dist_m
            vel_cmd_stage, stage_pos_err, _ = self.compute_velocity_command(
                root_xy, root_yaw, v_b, w_b, stage_xy, target_yaw
            )
            at_stage = (
                (self.subphase == 0)
                & (stage_pos_err < c.run_in_stage_tol_pos_m)
                & (err_yaw.abs() < c.run_in_stage_tol_yaw_rad)
                & (horiz_speed < c.run_in_stage_tol_vel_mps)
                & (roll.abs() < c.tol_tilt_rad)
                & (pitch.abs() < c.tol_tilt_rad)
                & (support_feet >= c.min_support_feet)
                & (self.move_time_s >= c.ramp_delay_s + 0.05)
            )
            next_sc = torch.where(at_stage, self.stage_counter + 1, torch.zeros_like(self.stage_counter))
            self.stage_counter = torch.where(active_mask & (self.subphase == 0), next_sc, self.stage_counter)
            enter_run_in = active_mask & (self.subphase == 0) & (self.stage_counter >= c.run_in_stage_ticks)
            self.subphase = torch.where(enter_run_in, torch.ones_like(self.subphase), self.subphase)

            in_run_in = self.subphase == 1
            # Advance crouch ramp & run-in timer on active Subphase 0B lanes
            dm = self.dt_s / max(c.crouch_ramp_s, 1e-4)
            next_cm = torch.where(in_run_in, (self.crouch_mode + dm).clamp(0.0, 1.0), torch.zeros_like(self.crouch_mode))
            self.crouch_mode = torch.where(active_mask, next_cm, self.crouch_mode)
            self.run_in_time_s = torch.where(active_mask & in_run_in, self.run_in_time_s + self.dt_s, self.run_in_time_s)

            # Subphase 0B: world-+X forward crouch glide with closed-loop Y & Yaw alignment
            cos_y = torch.cos(root_yaw)
            sin_y = torch.sin(root_yaw)
            vy_world = sin_y * v_b[:, 0] + cos_y * v_b[:, 1]
            vx_w_cmd = torch.full_like(root_yaw, float(c.run_in_vx_mps))
            vy_w_cmd = (c.run_in_kp_y * (target_xy[:, 1] - root_xy[:, 1]) - c.run_in_kd_y * vy_world).clamp(-0.20, 0.20)
            vx_b_ri = cos_y * vx_w_cmd + sin_y * vy_w_cmd
            vy_b_ri = -sin_y * vx_w_cmd + cos_y * vy_w_cmd
            wz_ri = (c.run_in_kp_yaw * err_yaw - c.run_in_kd_yaw * w_b[:, 2]).clamp(-0.40, 0.40)
            vel_cmd_ri = torch.stack((vx_b_ri, vy_b_ri, wz_ri), dim=-1)

            vel_cmd = torch.where(in_run_in[:, None], vel_cmd_ri, vel_cmd_stage)
            pos_err = pos_err_final
            arm_err_ref = torch.where(in_run_in, torch.zeros_like(stage_pos_err), stage_pos_err)
            at_target = (
                in_run_in
                & (self.crouch_mode >= 0.98)
                & (self.run_in_time_s >= c.run_in_min_s)
                & (
                    ((root_xy[:, 0] >= target_xy[:, 0] - c.run_in_x_lead_m) & (support_feet >= 4))
                    | (root_xy[:, 0] >= target_xy[:, 0] + 0.015)
                    | (self.run_in_time_s >= c.run_in_max_s)
                )
            )
            self.settled_ready |= active_mask & at_target
        else:
            vel_cmd, pos_err, err_yaw = self.compute_velocity_command(
                root_xy, root_yaw, v_b, w_b, target_xy, target_yaw
            )
            # Zero commands on lanes already latched as settled
            vel_cmd = torch.where(self.settled_ready[:, None], torch.zeros_like(vel_cmd), vel_cmd)
            arm_err_ref = pos_err
            at_target = (
                (pos_err < c.tol_pos_m)
                & (err_yaw.abs() < c.tol_yaw_rad)
                & (horiz_speed < c.tol_vel_mps)
                & (roll.abs() < c.tol_tilt_rad)
                & (pitch.abs() < c.tol_tilt_rad)
                & (support_feet >= c.min_support_feet)
                & (self.move_time_s >= c.ramp_delay_s + 0.05)
            )
            new_count = torch.where(at_target, self.settle_counter + 1, torch.zeros_like(self.settle_counter))
            self.settle_counter = torch.where(active_mask, new_count, self.settle_counter)
            self.settled_ready |= active_mask & (self.settle_counter >= c.settle_ticks)

        self.last_vel_cmd.copy_(vel_cmd)

        obs_48 = torch.cat((v_b, w_b, g_b, vel_cmd, leg_q_off, leg_qd, self.last_raw), dim=-1)
        update_backbone = active_mask & ((self.tick % 2) == 0)
        if bool(update_backbone.any()):
            moving = vel_cmd.norm(dim=-1) >= 0.03
            next_phase = torch.where(
                moving,
                (self.gait_phase + 2.0 * math.pi * self.gait_freq_hz * (2.0 * self.dt_s)) % (2.0 * math.pi),
                torch.zeros_like(self.gait_phase),
            )
            self.gait_phase = torch.where(update_backbone, next_phase, self.gait_phase)
            if self.backbone_obs_dim == 51:
                phase_sc = torch.stack((torch.sin(self.gait_phase), torch.cos(self.gait_phase)), dim=-1)
                backbone_in = torch.cat((obs_48, phase_sc, self.crouch_mode[:, None]), dim=-1)
            elif self.backbone_obs_dim == 50:
                phase_sc = torch.stack((torch.sin(self.gait_phase), torch.cos(self.gait_phase)), dim=-1)
                backbone_in = torch.cat((obs_48, phase_sc), dim=-1)
            else:
                backbone_in = obs_48
            raw_pred = self.walk_backbone(backbone_in)
            if c.residual_scale_rad > 0.0:
                raw_pred = raw_pred + (c.residual_scale_rad / self.backbone_action_scale) * self.residual_mlp(obs_48)
            self.last_raw = torch.where(update_backbone[:, None], raw_pred, self.last_raw)

        # Decode 12 leg joint position targets (blending center to Q_ENTRY_200_SYM during crouch run-in)
        q = default_joint_pos[None, :].repeat(n, 1)
        if self.entry_conditioned:
            q_center = torch.lerp(
                default_joint_pos[None, :12].expand(n, -1),
                self.q_entry_sym[None, :].expand(n, -1),
                self.crouch_mode[:, None],
            )
            q[:, :12] = q_center + self.backbone_action_scale * c.walk_actor_gain * self.last_raw
        else:
            q[:, :12] += self.backbone_action_scale * c.walk_actor_gain * self.last_raw
        q[:, 4:8] += c.thigh_offset_rad
        q[:, 4:6] += c.front_rear_thigh_bias_rad
        q[:, 6:8] -= c.front_rear_thigh_bias_rad
        q[:, 8:12] += c.calf_offset_rad
        if c.roll_hip_gain != 0.0:
            q[:, :4] += c.roll_hip_gain * g_b[:, 1:2]

        # While settling inside tolerance (non-run-in mode), gently damp leg gait amplitude toward stance
        settling_now = (at_target | self.settled_ready) & (~torch.full_like(at_target, c.use_crouch_run_in))
        if c.settle_leg_blend_alpha > 0.0:
            stance_legs = default_joint_pos[None, :12].expand(n, -1).clone()
            stance_legs[:, 4:8] += c.thigh_offset_rad
            stance_legs[:, 8:12] += c.calf_offset_rad
            blended_legs = torch.lerp(q[:, :12], stance_legs, c.settle_leg_blend_alpha)
            q[:, :12] = torch.where(settling_now[:, None], blended_legs, q[:, :12])

        # Compute 6-DoF PiPER arm target (strictly 5.0 rad/s rate-limited)
        actual_arm = (default_joint_pos[12:][None, :] + arm_q_off).clamp(
            joint_limits[12:, 0], joint_limits[12:, 1]
        )
        q[:, 12:] = self._compute_arm_target(
            actual_arm, default_joint_pos[12:], arm_err_ref, err_yaw, joint_limits[12:]
        )

        # Override Subphase 0B lanes with dedicated closed-loop RunInBridgeActor
        if self.run_in_bridge is not None:
            in_bridge = active_mask & (self.subphase == 1)
            if bool(in_bridge.any()):
                b_idx = self.bridge_idx.clamp(0, 200)
                update_b = in_bridge & ((b_idx % 2) == 0) & (b_idx < 200)
                if bool(update_b.any()):
                    p_loc = root_xy - self.bridge_anchor_xy
                    d_xy = self.bridge_ref_pos[b_idx, :2] - p_loc
                    cy, sy = torch.cos(root_yaw), torch.sin(root_yaw)
                    pos_err_b = torch.stack((cy * d_xy[:, 0] + sy * d_xy[:, 1], -sy * d_xy[:, 0] + cy * d_xy[:, 1]), dim=-1)
                    b_yaw_err = wrap_to_pi(self.bridge_ref_rpy[b_idx, 2] - root_yaw)[:, None]
                    g_err_xy = self.bridge_ref_gb[b_idx, :2] - g_b[:, :2]
                    vb_err = self.bridge_ref_vb[b_idx, :2] - v_b[:, :2]
                    actual_leg_q = default_joint_pos[None, :12] + leg_q_off
                    leg_q_err = actual_leg_q - self.bridge_ref_leg_q[b_idx]
                    t_norm = b_idx.float() / 200.0
                    b_phase = torch.stack((t_norm, torch.sin(math.pi * t_norm), torch.cos(math.pi * t_norm)), dim=-1)
                    obs_55 = torch.cat(
                        (v_b, w_b, g_b, pos_err_b, b_yaw_err, g_err_xy, vb_err, leg_q_err, leg_qd, self.bridge_last_act, b_phase),
                        dim=-1,
                    )
                    b_act = self.run_in_bridge(obs_55)
                    self.bridge_last_act = torch.where(update_b[:, None], b_act, self.bridge_last_act)

                idx_cmd = ((b_idx // 2) * 2 + 2).clamp(max=200)
                q_bridge_legs = self.bridge_ref_leg_q[idx_cmd] + self.bridge_action_scale * self.bridge_last_act
                q[:, :12] = torch.where(in_bridge[:, None], q_bridge_legs, q[:, :12])

                # Rate-limited 5.0 rad/s arm tracking exact ref_arm_q[idx_cmd]
                desired_b_arm = self.bridge_ref_arm_q[idx_cmd]
                max_arm_step = c.arm_rate_limit_rad_s * self.dt_s
                b_arm = (actual_arm + (desired_b_arm - actual_arm).clamp(-max_arm_step, max_arm_step)).clamp(
                    joint_limits[12:, 0], joint_limits[12:, 1]
                )
                q[:, 12:] = torch.where(in_bridge[:, None], b_arm, q[:, 12:])
                self.last_arm_cmd = torch.where(in_bridge[:, None], b_arm.detach(), self.last_arm_cmd)

                next_b_idx = (self.bridge_idx + 1).clamp(max=200)
                self.bridge_idx = torch.where(in_bridge, next_b_idx, self.bridge_idx)

        # Advance active-lane clocks
        self.tick = torch.where(active_mask, self.tick + 1, self.tick)
        self.move_time_s = torch.where(active_mask, self.move_time_s + self.dt_s, self.move_time_s)

        # Encode to normalized [-1, 1] full-range joint action contract
        q_clamped = q.clamp(joint_limits[:, 0], joint_limits[:, 1])
        action_norm = (
            2.0 * (q_clamped - joint_limits[:, 0]) / (joint_limits[:, 1] - joint_limits[:, 0]) - 1.0
        ).clamp(-1.0, 1.0)

        info = {
            "pos_err_m": pos_err,
            "yaw_err_rad": err_yaw,
            "horiz_speed_mps": horiz_speed,
            "settled_ready": self.settled_ready.clone(),
            "timed_out": (self.move_time_s >= c.move_timeout_s),
            "vel_cmd": vel_cmd,
            "subphase": self.subphase.clone(),
            "crouch_mode": self.crouch_mode.clone(),
        }
        return action_norm, info

    def export_state(self) -> dict[str, Any]:
        return {
            "schema": "basic-locomotion-policy-v1",
            "backbone_path": self.backbone_path,
            "backbone_sha256": self.backbone_sha256,
            "config": dict(self.cfg.__dict__),
            "residual_mlp_state_dict": {
                k: v.detach().cpu() for k, v in self.residual_mlp.state_dict().items()
            },
        }
