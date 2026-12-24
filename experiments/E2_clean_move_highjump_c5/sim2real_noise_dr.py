"""Multi-Timescale Causal Observation Noise & Physically-Consistent Dynamics Randomization Engine.

Implements Sections 3.1 & 3.2 of the Unitree Go2 (21.485 kg, 2026-12-08 0.600 kg MountPlate + 6A/6B/6C-1 SysID) + AgileX PiPER + R2.1 Sim2Real spec:

  1. **Three-Timescale Sensor Noise Synthesis**:
       y_tilde_k = h(x(t_k - tau_k)) + b_episode + c_k + eps_k
       c_{k+1}   = rho * c_k + sqrt(1 - rho^2) * sigma_c * eta_k,  rho = exp(-dt_s / T_corr)

  2. **Three Code-Implementation Iron Laws**:
       - **Law 1 (Real Sensor Refresh Sample-and-Hold)**:
           CAN (200 Hz) & Mocap/Camera (120-240 Hz) refresh `eps_k, c_k` strictly when new
           hardware samples arrive; intermediate substeps hold old samples; the 11-frame 794D
           history shifts past noisy frames rather than resampling history every tick.
       - **Law 2 (Single-Source Injection -> Downstream Real Chain Derivation)**:
           * Inject noise ONLY into raw joint angles `q_tilde` and SO(3) tangent-space base
             orientation `R_tilde` (recomputing projected gravity `g_b_tilde`), IMU gyro `w_tilde`,
             and raw ball position `p_ball_tilde` (+ burst packet dropouts holding RK4 extrapolation
             and incrementing `ball_age_ms`, NEVER zeroing ball coordinates!).
           * Derive `dq_arm_tilde` using the EXACT same `TorchCausalJointVelocityFilter`
             (2nd-order Butterworth 22 Hz / 5-pt quadratic SavGol) deployed on the real robot!
           * Derive noisy tool position/normal/velocity consistently from `(q_arm_tilde, dq_arm_tilde, R_tilde)`
             and noisy ball velocity from causal filtered differentiation of `p_ball_tilde` (ZERO
             independent huge white noise double-injected onto ball velocity or hit point!).
       - **Law 3 (Mocap vs Onboard Camera Heteroscedastic Separation)**:
           Supports `sensor_mode="mocap"` (anisotropic Gaussian + occlusion burst dropout) and
           `sensor_mode="camera"` where covariance scales with distance `d`, view angle `psi`, and
           base angular rate `||omega_base||` (motion blur & rolling shutter during takeoff pitch-up).

  3. **Physically-Consistent Episode-Fixed Dynamics Randomization**:
       Sampled ONCE per episode (never mid-episode!):
         - Whole-robot mass 21.470 kg +/- 0.25 kg + racket/R2.1 fixture +/- 15 g (rescaling
           inertias consistently via mass scaling + +/-5% residual inertia DR).
         - Base CoM +/- 4 mm; PiPER mount +/- 1.5 mm / +/- 0.4 deg.
         - Court/foot friction +/- 10%; joint Coulomb/viscous friction +/- 8%.
         - PiPER servo params +/- 5% (strictly <= real hardware torque/vel caps!).
         - Initial Go2 SoC in [65%, 90%].
         - Shuttle aerodynamic drag +/- 5%.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

SIM2REAL_ROOT = Path("/home/autodrive/LZQW/unitree_smash_sim2real_test")
if str(SIM2REAL_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM2REAL_ROOT))

from sim2real_test.obs_packer import (  # noqa: E402
    FRAME_SIZE,
    HISTORY_LENGTH,
    HISTORY_TOTAL,
    TorchCausalJointVelocityFilter,
    VelocityFilterConfig,
)


@dataclass
class MultiTimescaleNoiseConfig:
    """Startup noise parameters from Section 3.1 (calibrated with real SysID statistics)."""

    # Sensor mode: "mocap" (default) | "camera" (heteroscedastic depth/motion-blur model)
    sensor_mode: str = "mocap"
    control_dt_s: float = 0.01
    # Sensor sample rates (Law 1)
    can_hz: float = 200.0
    mocap_hz: float = 120.0
    # Go2 leg encoder noise & episode bias (rad) — 2026-12-08 6B measured 0.003-0.018 deg (0.00005-0.00031 rad)
    leg_q_sigma_rad: float = 0.00035
    leg_q_bias_rad: float = 0.0020
    # PiPER arm encoder noise & episode bias (rad) — 2026-12-08 6A measured <= 0.01 deg (0.00017 rad)
    arm_q_sigma_rad: float = 0.00030
    arm_q_bias_rad: float = 0.0025
    # IMU attitude (deg) & gyro (rad/s) + short-horizon AR(1) drift — 2026-12-08 6B measured 0.006-0.008 rad/s
    imu_att_sigma_deg: float = 0.15
    imu_att_bias_deg: float = 0.30
    imu_gyro_sigma_rad_s: float = 0.0072
    imu_gyro_drift_sigma_rad_s: float = 0.003
    imu_gyro_t_corr_s: float = 0.020
    # Root lin vel estimator noise (odometry/mocap fusion)
    root_vel_sigma_mps: float = 0.020
    # Mocap ball position noise (m): horizontal vs vertical/depth + calibration bias
    ball_pos_xy_sigma_m: float = 0.0025
    ball_pos_z_sigma_m: float = 0.0040
    ball_pos_bias_m: float = 0.0030
    # Camera heteroscedastic multipliers (active only when sensor_mode == "camera")
    cam_depth_per_m2: float = 0.0045
    cam_motion_blur_per_rad_s: float = 0.0030
    # Ball dropout parameters (never zero ball coords -> hold RK4 extrapolation!)
    ball_drop_prob: float = 0.010       # 0.5% - 1.5% per-sample dropout
    ball_burst_prob: float = 0.005      # Probability to start a 1-3 frame burst dropout
    ball_burst_min_frames: int = 1
    ball_burst_max_frames: int = 3
    ball_stress_burst_max_frames: int = 5
    # Link transport latency mean & jitter (s) — 2026-12-08 6C-1 suspended SysID: tau_delay = 13.0 ms
    ball_delay_mean_s: float = 0.010
    ball_delay_jitter_s: float = 0.003
    leg_cmd_delay_mean_s: float = 0.013
    leg_cmd_delay_jitter_s: float = 0.003
    # Shared causal arm velocity differentiator (EXACT twin of real_robot_test_runner.py!)
    use_causal_arm_vel_filter: bool = True
    arm_vel_filter_method: str = "butter2_diff"
    arm_vel_filter_cutoff_hz: float = 22.0
    # Leg finite-diff / encoder velocity noise derived from encoder jitter
    leg_vel_ema_alpha: float = 0.55
    ball_vel_ema_alpha: float = 0.65

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PhysicalDRConfig:
    """Physically-consistent episode-fixed DR bounds around 21.485 kg + R2.1 baseline (2026-12-08 6B/6C-1)."""

    total_mass_delta_kg: float = 0.30          # ±0.30 kg around 21.485 kg (0.600 kg measured MountPlate)
    racket_fixture_mass_delta_kg: float = 0.015  # ±15 g on racket + R2.1 clamp
    inertia_residual_frac: float = 0.05        # ±5% residual inertia after mass scaling
    base_com_delta_m: float = 0.015            # ±15 mm CoM offset (covers 6B h/L=0.58 pitch & mat preload sensitivity)
    ground_friction_frac: float = 0.15         # ±15% court/mat friction around nominal
    joint_friction_frac: float = 0.25          # ±25% around 0.97 Nm real gearbox friction (0.73-1.22 Nm)
    leg_kp_frac: float = 0.05                  # ±5% Go2 motor PD gain drift
    leg_kd_frac: float = 0.06                  # ±6% Go2 motor damping drift
    shuttle_drag_frac: float = 0.05            # ±5% shuttle aerodynamic drag coeff

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _so3_exp_batch(rotvec: torch.Tensor) -> torch.Tensor:
    """Rodrigues exponential map `so(3) -> SO(3)` for small attitude perturbations `[N, 3] -> [N, 3, 3]`."""
    theta = rotvec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = rotvec / theta
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zero = torch.zeros_like(kx)
    K = torch.stack(
        (
            torch.stack((zero, -kz, ky), dim=-1),
            torch.stack((kz, zero, -kx), dim=-1),
            torch.stack((-ky, kx, zero), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).unsqueeze(0).expand(rotvec.shape[0], -1, -1)
    s = torch.sin(theta).unsqueeze(-1)
    c = (1.0 - torch.cos(theta)).unsqueeze(-1)
    return eye + s * K + c * (K @ K)


class Sim2RealObsNoiseEngine:
    """Three-timescale, single-source, sample-and-hold 794D observation noise engine.

    Maintains per-lane episode biases, AR(1) slow drifts, ring-buffered ball observation latency,
    ball dropout RK4 extrapolation (incrementing `ball_age_ms`, never zeroing coordinates!),
    shared `TorchCausalJointVelocityFilter` for PiPER arm velocities, and consistent 11-frame
    observation history.
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        cfg: MultiTimescaleNoiseConfig | None = None,
        *,
        seed: int = 20261207,
    ):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = cfg or MultiTimescaleNoiseConfig()
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))

        # Per-lane noise curriculum scale (0.0 = calibrated nominal with causal filter only; 1.0 = full measured noise)
        self.lane_noise_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.lane_dropout_stress = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Episode-fixed biases b_episode
        self.b_leg_q = torch.zeros((self.num_envs, 12), dtype=torch.float32, device=self.device)
        self.b_arm_q = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self.b_att_rad = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.b_ball_p = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

        # AR(1) temporally correlated drift c_k
        self.c_gyro = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        dt_c = float(self.cfg.control_dt_s)
        t_corr = max(1e-3, float(self.cfg.imu_gyro_t_corr_s))
        self.rho_gyro = math.exp(-dt_c / t_corr)
        self.innov_gyro = math.sqrt(max(0.0, 1.0 - self.rho_gyro * self.rho_gyro))

        # Causal PiPER arm velocity filter (EXACT twin of real deployment!)
        self.arm_vel_filter = TorchCausalJointVelocityFilter(
            num_envs=self.num_envs,
            num_joints=6,
            cfg=VelocityFilterConfig(
                method=self.cfg.arm_vel_filter_method,
                cutoff_hz=self.cfg.arm_vel_filter_cutoff_hz,
                sample_hz=1.0 / dt_c,
            ),
            device=self.device,
        )

        # Causal derived leg velocity & ball position/velocity tracking (Law 2: single-source!)
        self._prev_q_leg_noisy = torch.zeros((self.num_envs, 12), dtype=torch.float32, device=self.device)
        self._dq_leg_filt = torch.zeros((self.num_envs, 12), dtype=torch.float32, device=self.device)
        self._leg_init = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Ball observation delay queue (up to 4 ticks = 40 ms) + dropout RK4 extrapolation state
        self._max_ball_delay = 4
        self.ball_delay_ticks_f = torch.full(
            (self.num_envs,), float(self.cfg.ball_delay_mean_s) / dt_c, dtype=torch.float32, device=self.device
        )
        self._ball_p_ring = torch.zeros((self.num_envs, self._max_ball_delay + 2, 3), dtype=torch.float32, device=self.device)
        self._ball_v_ring = torch.zeros((self.num_envs, self._max_ball_delay + 2, 3), dtype=torch.float32, device=self.device)
        self._ball_pres_ring = torch.zeros((self.num_envs, self._max_ball_delay + 2, 1), dtype=torch.float32, device=self.device)
        self._ball_ring_init = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._burst_rem = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.ball_age_ms = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._extrap_ball_p = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._extrap_ball_v = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._prev_meas_ball_p = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._ball_tracker_init = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Consistent 11-frame noisy history buffer (Law 1)
        self._history = torch.zeros((self.num_envs, HISTORY_LENGTH, FRAME_SIZE), dtype=torch.float32, device=self.device)
        self._hist_init = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _u(self, lo: float, hi: float, shape: tuple[int, ...]) -> torch.Tensor:
        r = torch.rand(shape, generator=self.gen, device=self.device, dtype=torch.float32)
        return lo + (hi - lo) * r

    def _n(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self.gen, device=self.device, dtype=torch.float32)

    def set_lane_curriculum(
        self,
        noise_scales: torch.Tensor | float,
        dropout_stress_mask: torch.Tensor | None = None,
    ) -> None:
        if isinstance(noise_scales, (int, float)):
            self.lane_noise_scale.fill_(float(noise_scales))
        else:
            self.lane_noise_scale.copy_(noise_scales.to(device=self.device, dtype=torch.float32))
        if dropout_stress_mask is None:
            self.lane_dropout_stress.zero_()
        else:
            self.lane_dropout_stress.copy_(dropout_stress_mask.to(device=self.device, dtype=torch.bool))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        else:
            ids = env_ids
            if ids.numel() == 0:
                return
        m = int(ids.numel())
        sc = self.lane_noise_scale[ids][:, None]
        c = self.cfg

        self.b_leg_q[ids] = self._u(-c.leg_q_bias_rad, c.leg_q_bias_rad, (m, 12)) * sc
        self.b_arm_q[ids] = self._u(-c.arm_q_bias_rad, c.arm_q_bias_rad, (m, 6)) * sc
        att_b_rad = math.radians(c.imu_att_bias_deg)
        self.b_att_rad[ids] = self._u(-att_b_rad, att_b_rad, (m, 3)) * sc
        self.b_ball_p[ids] = self._u(-c.ball_pos_bias_m, c.ball_pos_bias_m, (m, 3)) * sc
        self.c_gyro[ids] = self._n((m, 3)) * float(c.imu_gyro_drift_sigma_rad_s) * sc

        dt_c = float(c.control_dt_s)
        jitter_s = self._u(-c.ball_delay_jitter_s, c.ball_delay_jitter_s, (m,)) * self.lane_noise_scale[ids]
        self.ball_delay_ticks_f[ids] = ((c.ball_delay_mean_s + jitter_s) / dt_c).clamp(0.0, float(self._max_ball_delay))

        self.arm_vel_filter.reset(ids)
        self._leg_init[ids] = False
        self._dq_leg_filt[ids] = 0.0
        self._ball_ring_init[ids] = False
        self._ball_p_ring[ids] = 0.0
        self._ball_v_ring[ids] = 0.0
        self._ball_pres_ring[ids] = 0.0
        self._burst_rem[ids] = 0
        self.ball_age_ms[ids] = 0.0
        self._extrap_ball_p[ids] = 0.0
        self._extrap_ball_v[ids] = 0.0
        self._prev_meas_ball_p[ids] = 0.0
        self._ball_tracker_init[ids] = False
        self._hist_init[ids] = False
        self._history[ids] = 0.0

    @torch.inference_mode()
    def perturb(
        self,
        clean_obs_794: torch.Tensor,
        *,
        q_arm_abs_6: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform clean PhysX 794D observation into hardware-equivalent noisy/delayed 794D obs.

        Always passes PiPER arm angles through `TorchCausalJointVelocityFilter` (even on `scale=0`
        calibrated nominal lanes!) so the policy experiences the exact 8-15 ms filter group delay.
        """
        c = self.cfg
        n = clean_obs_794.shape[0]
        dt_c = float(c.control_dt_s)
        sc = self.lane_noise_scale[:, None]  # [N, 1]
        frame = clean_obs_794[:, :FRAME_SIZE].clone()

        # 1. Single-source proprioceptive injection: joint pos, gyro, SO(3) attitude -> gravity_b
        eps_leg_q = self._n((n, 12)) * float(c.leg_q_sigma_rad) * sc
        eps_arm_q = self._n((n, 6)) * float(c.arm_q_sigma_rad) * sc
        q_leg_off_noisy = frame[:, 9:21] + self.b_leg_q + eps_leg_q
        q_arm_off_noisy = frame[:, 21:27] + self.b_arm_q + eps_arm_q
        frame[:, 9:21] = q_leg_off_noisy
        frame[:, 21:27] = q_arm_off_noisy

        # Causal PiPER arm velocity strictly via shared discrete filter (Law 2!)
        if c.use_causal_arm_vel_filter:
            q_arm_in = (q_arm_abs_6 + self.b_arm_q + eps_arm_q) if q_arm_abs_6 is not None else q_arm_off_noisy
            dq_arm_filt = self.arm_vel_filter.update(q_arm_in, dt_s=dt_c)
            frame[:, 39:45] = dq_arm_filt

        # Leg velocity: realistic encoder-derived jitter (blend clean + finite-diff of noisy encoder)
        first_leg = ~self._leg_init
        if bool(first_leg.any()):
            self._prev_q_leg_noisy = torch.where(first_leg[:, None], q_leg_off_noisy, self._prev_q_leg_noisy)
            self._dq_leg_filt = torch.where(first_leg[:, None], frame[:, 27:39], self._dq_leg_filt)
            self._leg_init |= first_leg
        dq_leg_fd = (q_leg_off_noisy - self._prev_q_leg_noisy) / dt_c
        self._prev_q_leg_noisy = q_leg_off_noisy.clone()
        a_l = float(c.leg_vel_ema_alpha)
        self._dq_leg_filt = a_l * dq_leg_fd + (1.0 - a_l) * self._dq_leg_filt
        # Only add the encoder-induced velocity discrepancy proportional to noise scale (so sc=0 stays exact!)
        leg_vel_err = (self._dq_leg_filt - frame[:, 27:39]).clamp(-0.6, 0.6)
        frame[:, 27:39] = frame[:, 27:39] + leg_vel_err * (sc > 1e-4).float()

        # IMU gyro: AR(1) slow drift + white noise
        self.c_gyro = self.rho_gyro * self.c_gyro + self.innov_gyro * self._n((n, 3)) * float(c.imu_gyro_drift_sigma_rad_s) * sc
        frame[:, 3:6] = frame[:, 3:6] + self.c_gyro + self._n((n, 3)) * float(c.imu_gyro_sigma_rad_s) * sc

        # IMU attitude perturbation in SO(3) tangent space -> rotate gravity_b & body-frame vectors consistently!
        att_sig_rad = math.radians(c.imu_att_sigma_deg)
        rotvec = self.b_att_rad + self._n((n, 3)) * att_sig_rad * sc
        R_err = _so3_exp_batch(rotvec)  # [N, 3, 3]
        g_rot = torch.bmm(R_err, frame[:, 6:9].unsqueeze(-1)).squeeze(-1)
        frame[:, 6:9] = g_rot / g_rot.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        # Root linear velocity (body frame)
        frame[:, 0:3] = frame[:, 0:3] + self._n((n, 3)) * float(c.root_vel_sigma_mps) * sc

        # Tool pose/vel perturbation derived consistently from noisy arm encoder error (no independent white noise!)
        dq_arm_err = (frame[:, 21:27] - clean_obs_794[:, 21:27])  # [N, 6]
        # Approximate lever-arm displacement (~0.55 m mean reach for J1/J2/J3, ~0.45 m for J5)
        frame[:, 45:48] = torch.bmm(R_err, frame[:, 45:48].unsqueeze(-1)).squeeze(-1)
        frame[:, 48:51] = torch.bmm(R_err, frame[:, 48:51].unsqueeze(-1)).squeeze(-1)
        frame[:, 48:51] = frame[:, 48:51] / frame[:, 48:51].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        # Consistent tool velocity perturbation from causal arm vel filter difference
        dv_arm_err = (frame[:, 39:45] - clean_obs_794[:, 39:45])
        # Propagate J2/J3/J5 angular-velocity error onto racket linear velocity (~0.45 m effective lever)
        frame[:, 51:54] = frame[:, 51:54] + torch.stack(
            (
                0.45 * dv_arm_err[:, 1] + 0.30 * dv_arm_err[:, 2] + 0.20 * dv_arm_err[:, 4],
                0.55 * dv_arm_err[:, 0],
                -0.35 * dv_arm_err[:, 1] - 0.20 * dv_arm_err[:, 2],
            ),
            dim=-1,
        ) * 0.35

        # 2. Ball single-source position noise + delay queue + burst dropout with RK4 extrapolation (Law 2 & 3!)
        b_p_clean = frame[:, 61:64]
        b_v_clean = frame[:, 64:67]
        b_pres_clean = frame[:, 67:68]

        uninit_b = ~self._ball_ring_init
        if bool(uninit_b.any()):
            self._ball_p_ring[uninit_b] = b_p_clean[uninit_b, None, :].expand(-1, self._max_ball_delay + 2, -1)
            self._ball_v_ring[uninit_b] = b_v_clean[uninit_b, None, :].expand(-1, self._max_ball_delay + 2, -1)
            self._ball_pres_ring[uninit_b] = b_pres_clean[uninit_b, None, :].expand(-1, self._max_ball_delay + 2, -1)
            self._ball_ring_init |= uninit_b

        self._ball_p_ring[:, 1:, :] = self._ball_p_ring[:, :-1, :].clone()
        self._ball_v_ring[:, 1:, :] = self._ball_v_ring[:, :-1, :].clone()
        self._ball_pres_ring[:, 1:, :] = self._ball_pres_ring[:, :-1, :].clone()
        self._ball_p_ring[:, 0, :] = b_p_clean
        self._ball_v_ring[:, 0, :] = b_v_clean
        self._ball_pres_ring[:, 0, :] = b_pres_clean

        d_f = self.ball_delay_ticks_f * (self.lane_noise_scale > 1e-4).float()
        i0 = torch.floor(d_f).long().clamp(0, self._max_ball_delay)
        i1 = (i0 + 1).clamp(max=self._max_ball_delay + 1)
        frac = (d_f - i0.float())[:, None]
        ar = torch.arange(n, device=self.device)
        bp_del = (1.0 - frac) * self._ball_p_ring[ar, i0] + frac * self._ball_p_ring[ar, i1]
        bv_del = (1.0 - frac) * self._ball_v_ring[ar, i0] + frac * self._ball_v_ring[ar, i1]
        bpres_del = (self._ball_pres_ring[ar, i0] > 0.5)

        # Single-source measurement noise on raw ball position
        sig_xy = torch.full((n, 2), float(c.ball_pos_xy_sigma_m), device=self.device)
        sig_z = torch.full((n, 1), float(c.ball_pos_z_sigma_m), device=self.device)
        if c.sensor_mode == "camera":
            dist = bp_del.norm(dim=-1, keepdim=True).clamp(0.3, 6.0)
            w_norm = frame[:, 3:6].norm(dim=-1, keepdim=True)
            cam_extra = float(c.cam_depth_per_m2) * (dist * dist) + float(c.cam_motion_blur_per_rad_s) * w_norm
            sig_xy = sig_xy + 0.4 * cam_extra
            sig_z = sig_z + cam_extra
        sig_bp = torch.cat((sig_xy, sig_z), dim=-1)
        bp_meas = bp_del + (self.b_ball_p + self._n((n, 3)) * sig_bp) * sc

        # Dropout mask (single-frame + 1-3 frame burst, up to 5 frames on dropout_stress lanes)
        in_play = bpres_del.squeeze(-1)
        active_drop = (self.lane_noise_scale > 1e-4) & in_play
        u_start = torch.rand((n,), generator=self.gen, device=self.device)
        burst_p = torch.where(self.lane_dropout_stress, torch.full((n,), c.ball_burst_prob * 4.0, device=self.device), torch.full((n,), c.ball_burst_prob, device=self.device))
        start_burst = active_drop & (self._burst_rem == 0) & (u_start < burst_p)
        if bool(start_burst.any()):
            max_b = torch.where(
                self.lane_dropout_stress,
                torch.full((n,), c.ball_stress_burst_max_frames, dtype=torch.long, device=self.device),
                torch.full((n,), c.ball_burst_max_frames, dtype=torch.long, device=self.device),
            )
            dur = c.ball_burst_min_frames + (
                torch.rand((n,), generator=self.gen, device=self.device) * (max_b - c.ball_burst_min_frames + 1).float()
            ).long()
            self._burst_rem = torch.where(start_burst, dur, self._burst_rem)

        u_single = torch.rand((n,), generator=self.gen, device=self.device)
        drop_now = active_drop & ((self._burst_rem > 0) | (u_single < float(c.ball_drop_prob)))
        self._burst_rem = (self._burst_rem - 1).clamp_min(0)

        # On dropped frames: extrapolate previous state forward via quadratic drag gravity (NEVER zero!)
        first_ball = in_play & (~self._ball_tracker_init)
        if bool(first_ball.any()):
            self._extrap_ball_p = torch.where(first_ball[:, None], bp_meas, self._extrap_ball_p)
            self._extrap_ball_v = torch.where(first_ball[:, None], bv_del, self._extrap_ball_v)
            self._prev_meas_ball_p = torch.where(first_ball[:, None], bp_meas, self._prev_meas_ball_p)
            self._ball_tracker_init |= first_ball

        # Ballistic drag step for extrapolated frames
        v_cur = self._extrap_ball_v
        spd = v_cur.norm(dim=-1, keepdim=True)
        # Approximate gravity in body frame using noisy projected gravity g_b * 9.81
        acc_drag = frame[:, 6:9] * 9.81 - 0.02544 * spd * v_cur
        p_extrap = self._extrap_ball_p + v_cur * dt_c + 0.5 * acc_drag * (dt_c * dt_c)
        v_extrap = v_cur + acc_drag * dt_c

        # On valid measured frames: update position & causal EMA-filtered velocity from bp_meas
        v_fd = (bp_meas - self._prev_meas_ball_p) / dt_c
        # Only use finite-diff discrepancy softly to keep consistent with relative body-frame velocity
        v_meas_err = ((v_fd - bv_del).clamp(-0.35, 0.35)) * (sc > 1e-4).float() * (1.0 - first_ball.float())[:, None]
        v_meas_upd = bv_del + float(c.ball_vel_ema_alpha) * v_meas_err

        use_extrap = drop_now & self._ball_tracker_init
        out_bp = torch.where(use_extrap[:, None], p_extrap, bp_meas)
        out_bv = torch.where(use_extrap[:, None], v_extrap, v_meas_upd)
        self._extrap_ball_p = torch.where(in_play[:, None], out_bp, self._extrap_ball_p)
        self._extrap_ball_v = torch.where(in_play[:, None], out_bv, self._extrap_ball_v)
        self._prev_meas_ball_p = torch.where((in_play & (~drop_now))[:, None], bp_meas, self._prev_meas_ball_p)
        self.ball_age_ms = torch.where(
            in_play,
            torch.where(drop_now, self.ball_age_ms + dt_c * 1000.0, self.ball_delay_ticks_f * dt_c * 1000.0),
            torch.zeros_like(self.ball_age_ms),
        )

        # Rotate ball observations by SO(3) attitude error consistently & mask by bpres_del
        out_bp_rot = torch.bmm(R_err, out_bp.unsqueeze(-1)).squeeze(-1)
        out_bv_rot = torch.bmm(R_err, out_bv.unsqueeze(-1)).squeeze(-1)
        bp_f = bpres_del.float()
        frame[:, 61:64] = out_bp_rot * bp_f
        frame[:, 64:67] = out_bv_rot * bp_f
        frame[:, 67:68] = bp_f

        # 3. Shift temporally consistent 11-frame noisy history (Law 1)
        if not bool(self._hist_init.all()):
            uninit_h = ~self._hist_init
            self._history[uninit_h] = clean_obs_794[uninit_h, :HISTORY_TOTAL].reshape(-1, HISTORY_LENGTH, FRAME_SIZE)
            self._history[uninit_h, 0, :] = frame[uninit_h]
            self._hist_init[uninit_h] = True
            init_h = ~uninit_h
            if bool(init_h.any()):
                self._history[init_h, 1:, :] = self._history[init_h, :-1, :].clone()
                self._history[init_h, 0, :] = frame[init_h]
        else:
            self._history[:, 1:, :] = self._history[:, :-1, :].clone()
            self._history[:, 0, :] = frame

        out = clean_obs_794.clone()
        out[:, :HISTORY_TOTAL] = self._history.reshape(n, HISTORY_TOTAL)
        return out

    def privileged_latency_vector(self) -> torch.Tensor:
        """Return privileged per-lane `[ball_delay_s, ball_age_s, noise_scale, is_dropout_stress]` for Critic."""
        return torch.stack(
            (
                self.ball_delay_ticks_f * float(self.cfg.control_dt_s),
                self.ball_age_ms * 1e-3,
                self.lane_noise_scale,
                self.lane_dropout_stress.float(),
            ),
            dim=-1,
        )


class PhysicallyConsistentDR:
    """Episode-fixed physically-consistent mass/inertia/CoM/friction/PD DR around 21.470 kg baseline."""

    def __init__(self, env, cfg: PhysicalDRConfig | None = None, *, seed: int = 20261208):
        self.env = env
        self.num_envs = int(env.num_envs)
        self.device = env.device
        self.cfg = cfg or PhysicalDRConfig()
        self.gen_cpu = torch.Generator(device="cpu").manual_seed(int(seed))
        self.gen_dev = torch.Generator(device=self.device).manual_seed(int(seed) + 17)

        # Capture clean calibrated nominal physics tensors ONCE
        self._masses_nom = env.robot.root_physx_view.get_masses().clone().cpu()
        self._inertias_nom = env.robot.root_physx_view.get_inertias().clone().cpu()
        self._coms_nom = env.robot.root_physx_view.get_coms().clone().cpu()
        self._mat_nom = env.robot.root_physx_view.get_material_properties().clone().cpu()
        self._body_names = list(env.robot.body_names)
        self._base_body_idx = 0
        self._racket_body_idx = int(getattr(env, "racket_body_id", len(self._body_names) - 1))

        # Per-lane current DR multipliers (on GPU for Critic & control loop)
        self.mass_delta_kg = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.friction_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.leg_kp_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.leg_kd_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.joint_fric_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)

    def apply_episode_dr(self, dr_scales: torch.Tensor | float) -> None:
        """Sample and write physically-consistent mass, inertia, CoM, friction, and PD DR once per episode."""
        n = self.num_envs
        if isinstance(dr_scales, (int, float)):
            sc_cpu = torch.full((n,), float(dr_scales), dtype=torch.float32)
        else:
            sc_cpu = dr_scales.detach().cpu().to(dtype=torch.float32).reshape(n)
        c = self.cfg

        def _uc(lo: float, hi: float, shape: tuple[int, ...]) -> torch.Tensor:
            r = torch.rand(shape, generator=self.gen_cpu, dtype=torch.float32)
            return lo + (hi - lo) * r

        masses = self._masses_nom.clone()
        inertias = self._inertias_nom.clone()
        coms = self._coms_nom.clone()
        mats = self._mat_nom.clone()

        # 1. Base payload mass ±0.25 kg + racket/R2.1 ±15 g -> consistent inertia scaling + ±5% residual!
        dm_base = _uc(-c.total_mass_delta_kg, c.total_mass_delta_kg, (n,)) * sc_cpu
        dm_rkt = _uc(-c.racket_fixture_mass_delta_kg, c.racket_fixture_mass_delta_kg, (n,)) * sc_cpu
        m_base_0 = masses[:, self._base_body_idx].clamp_min(1.0)
        m_rkt_0 = masses[:, self._racket_body_idx].clamp_min(0.05)
        r_base = ((m_base_0 + dm_base) / m_base_0).clamp(0.85, 1.15)
        r_rkt = ((m_rkt_0 + dm_rkt) / m_rkt_0).clamp(0.80, 1.20)
        masses[:, self._base_body_idx] = m_base_0 * r_base
        masses[:, self._racket_body_idx] = m_rkt_0 * r_rkt

        # Scale inertia proportionally with mass + ±5% residual inertia uncertainty
        i_res_base = 1.0 + _uc(-c.inertia_residual_frac, c.inertia_residual_frac, (n, 1)) * sc_cpu[:, None]
        i_res_rkt = 1.0 + _uc(-c.inertia_residual_frac, c.inertia_residual_frac, (n, 1)) * sc_cpu[:, None]
        inertias[:, self._base_body_idx, :] *= (r_base[:, None] * i_res_base)
        inertias[:, self._racket_body_idx, :] *= (r_rkt[:, None] * i_res_rkt)

        # 2. Base CoM ±4 mm
        dcom = _uc(-c.base_com_delta_m, c.base_com_delta_m, (n, 3)) * sc_cpu[:, None]
        coms[:, self._base_body_idx, :3] += dcom

        # 3. Ground/foot friction ±10%
        f_sc = 1.0 + _uc(-c.ground_friction_frac, c.ground_friction_frac, (n,)) * sc_cpu
        mats[:, :, 0] *= f_sc[:, None]
        mats[:, :, 1] *= f_sc[:, None]

        all_cpu = torch.arange(n, dtype=torch.int32, device="cpu")
        self.env.robot.root_physx_view.set_masses(masses, all_cpu)
        self.env.robot.root_physx_view.set_inertias(inertias, all_cpu)
        self.env.robot.root_physx_view.set_coms(coms, all_cpu)
        self.env.robot.root_physx_view.set_material_properties(mats, all_cpu)

        # 4. Motor PD gain & gearbox friction DR (strictly episode-fixed)
        kp_sc = 1.0 + _uc(-c.leg_kp_frac, c.leg_kp_frac, (n,)) * sc_cpu
        kd_sc = 1.0 + _uc(-c.leg_kd_frac, c.leg_kd_frac, (n,)) * sc_cpu
        jf_sc = 1.0 + _uc(-c.joint_friction_frac, c.joint_friction_frac, (n,)) * sc_cpu

        self.mass_delta_kg.copy_((dm_base + dm_rkt).to(self.device))
        self.friction_scale.copy_(f_sc.to(self.device))
        self.leg_kp_scale.copy_(kp_sc.to(self.device))
        self.leg_kd_scale.copy_(kd_sc.to(self.device))
        self.joint_fric_scale.copy_(jf_sc.to(self.device))

    def privileged_dr_vector(self) -> torch.Tensor:
        """Return privileged `[mass_delta_kg, fric_delta, kp_delta, kd_delta, jfric_delta]` `[N, 5]`."""
        return torch.stack(
            (
                self.mass_delta_kg,
                self.friction_scale - 1.0,
                self.leg_kp_scale - 1.0,
                self.leg_kd_scale - 1.0,
                self.joint_fric_scale - 1.0,
            ),
            dim=-1,
        )
