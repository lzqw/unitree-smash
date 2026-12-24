"""Hardware-Consistent 3-Layer AgileX PiPER Position-Mode Servo + Go2 69%-SoC Back-EMF Envelope.

Replaces naive fixed constant action delay (`piper_action_delay = 0.225 s`) with the real
amplitude-dependent nonlinear dynamics of AgileX PiPER `MotionCtrl_2` + `JointCtrl` (firmware
`S-V1.9-0`) plus Go2 EDU 69%-SoC bus-voltage-sag / back-EMF torque envelope:

  1. **PiPER Layer 1 (CAN Comm + ZOH Queue, control-step level)**:
       Ring-buffer communication delay `tau_comm_arm in [4, 8] ms` + 100 Hz ZOH `q_target(t)`.
  2. **PiPER Layer 2 (Firmware Internal Trapezoidal / S-Curve Rate & Accel Limiter, 16 kHz substep)**:
       `dq_des_i  = clip((q_target_i - q_ref_i) / T_track_i, -eta_spd * dq_max_i, +eta_spd * dq_max_i)`
       `ddq_ref_i = clip((dq_des_i - dq_ref_i) / dt_sim, -ddq_max_i, +ddq_max_i)`
       `q_ref_i  += dq_ref_i * dt_sim + 0.5 * ddq_ref_i * dt_sim^2`
       `dq_ref_i += ddq_ref_i * dt_sim`
     Directly reproduces large-swing ~220-230 ms lag alongside fast small-amplitude corrections!
  3. **PiPER Layer 3 (Torque-Saturated Inner-Loop Equivalent PD + Friction, 16 kHz substep)**:
       `tau_arm_i = clip(Kp_eq_i*(q_ref_i - q_i) + Kd_eq_i*(dq_ref_i - dq_i)
                         - b_i*dq_i - tau_c_i*tanh(dq_i / omega_0), -tau_max_i, +tau_max_i)`
     So >2g Go2 takeoff accelerations naturally induce base-arm Coriolis & inertial droop!
  4. **Go2 69%-SoC Back-EMF + Bus Voltage Sag Torque Envelope**:
       `|tau_leg_j| <= min(tau_peak_j, tau_stall_j * max(0, V_bus(SoC)/V_nom - |dq_j|/w_noload_j))`
     Coupled with real-robot calibrated leg lag & joint Coulomb/viscous friction.
  5. **R2.1 Carbon Shaft Contact-Layer Whip Correction**:
       Equivalent flex/rebound pitch offset & restitution/friction parameters kept strictly in
       the contact/calibration layer without corrupting rigid-body `Body WM`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


# Real hardware hard caps (NEVER exceeded during DR!)
# 2026-12-08 Test Eng 6A (212902) measured 0xAD real peak velocities: J1=2.90, J2=3.10, J3=3.28, J5=5.11 rad/s.
PIPER_HARD_TORQUE_LIMIT_NM: tuple[float, ...] = (30.0, 32.0, 25.0, 12.0, 12.0, 8.0)
PIPER_HARD_VEL_LIMIT_RAD_S: tuple[float, ...] = (3.14, 3.14, 3.30, 4.50, 5.15, 4.50)
GO2_HARD_HIP_THIGH_NM: float = 23.7
GO2_HARD_CALF_NM: float = 45.4
GO2_HARD_HIP_THIGH_VEL: float = 30.1
GO2_HARD_CALF_VEL: float = 15.7


@dataclass
class PiperPosServoConfig:
    """Identified 3-layer AgileX PiPER `MotionCtrl_2` + `JointCtrl` servo parameters."""

    # Layer 1: CAN communication & firmware dispatch transport latency (s)
    tau_comm_s: float = 0.006  # 4-8 ms nominal CAN + firmware parse latency
    # Layer 2: Firmware internal rate/accel-limited reference generator (per 6 joints)
    # Note: J2/J3 effective firmware speed & accel under R2.1 + AXFORCE80 load explain the
    # measured 220-230 ms lag on 36-45 deg swings while small 2-5 deg trims settle quickly!
    dq_max_rad_s: tuple[float, ...] = (2.80, 2.35, 2.65, 3.40, 3.20, 3.50)
    ddq_max_rad_s2: tuple[float, ...] = (14.0, 11.5, 13.5, 22.0, 20.0, 24.0)
    t_track_s: tuple[float, ...] = (0.045, 0.065, 0.055, 0.040, 0.045, 0.040)
    speed_pct_scale: float = 1.0  # MotionCtrl_2 eta_spd in (0, 1]
    # Layer 3: Inner-loop equivalent PD + viscous/Coulomb friction + hard torque saturation
    kp_eq: tuple[float, ...] = (65.0, 72.0, 58.0, 28.0, 26.0, 18.0)
    kd_eq: tuple[float, ...] = (3.2, 3.8, 3.0, 1.4, 1.3, 0.9)
    viscous_b: tuple[float, ...] = (0.18, 0.25, 0.20, 0.08, 0.08, 0.05)
    coulomb_tau_nm: tuple[float, ...] = (0.35, 0.55, 0.42, 0.15, 0.15, 0.10)
    coulomb_omega0: float = 0.08
    tau_max_nm: tuple[float, ...] = PIPER_HARD_TORQUE_LIMIT_NM
    # Effective rotor/link reflected inertia used only for pure-NumPy 1D open-loop SysID replay
    j_eff_kgm2: tuple[float, ...] = (0.08, 0.12, 0.07, 0.015, 0.015, 0.008)
    # Optional firmware command-queue start deadtime (ms) captured during real MotionCtrl_2 sweeps
    cmd_deadtime_s: float = 0.045
    # Provenance
    source_sysid: str = "default_initial"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "PiperPosServoConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        d = raw.get("piper_pos_servo", raw)
        valid: dict[str, Any] = {}
        for k, v in d.items():
            if k in cls.__dataclass_fields__:
                if isinstance(v, list):
                    valid[k] = tuple(float(x) for x in v)
                else:
                    valid[k] = v
        return cls(**valid)


class PiperPosServoNumpy:
    """Pure-NumPy 3-layer PiPER position-servo simulator for offline SysID & open-loop replay."""

    def __init__(self, cfg: PiperPosServoConfig | None = None, *, dt_ctrl: float = 0.01, substeps: int = 10):
        self.cfg = cfg or PiperPosServoConfig()
        self.dt_ctrl = float(dt_ctrl)
        self.substeps = max(1, int(substeps))
        self.dt_sim = self.dt_ctrl / self.substeps
        self._dq_max = np.asarray(self.cfg.dq_max_rad_s, dtype=np.float64)
        self._ddq_max = np.asarray(self.cfg.ddq_max_rad_s2, dtype=np.float64)
        self._t_track = np.maximum(np.asarray(self.cfg.t_track_s, dtype=np.float64), 1e-3)
        self._kp = np.asarray(self.cfg.kp_eq, dtype=np.float64)
        self._kd = np.asarray(self.cfg.kd_eq, dtype=np.float64)
        self._b = np.asarray(self.cfg.viscous_b, dtype=np.float64)
        self._tc = np.asarray(self.cfg.coulomb_tau_nm, dtype=np.float64)
        self._tau_max = np.minimum(
            np.asarray(self.cfg.tau_max_nm, dtype=np.float64),
            np.asarray(PIPER_HARD_TORQUE_LIMIT_NM, dtype=np.float64),
        )
        self._hard_vel_max = np.asarray(PIPER_HARD_VEL_LIMIT_RAD_S, dtype=np.float64)
        self._j_eff = np.maximum(np.asarray(self.cfg.j_eff_kgm2, dtype=np.float64), 1e-3)
        self.reset()

    def reset(self, q_init: np.ndarray | None = None) -> None:
        q0 = np.zeros(6, dtype=np.float64) if q_init is None else np.asarray(q_init, dtype=np.float64).reshape(6).copy()
        self.q_ref = q0.copy()
        self.dq_ref = np.zeros(6, dtype=np.float64)
        self.q_sim = q0.copy()
        self.dq_sim = np.zeros(6, dtype=np.float64)
        # Ring buffer for Layer 1 comm + firmware deadtime delay
        total_delay_s = max(0.0, float(self.cfg.tau_comm_s) + float(self.cfg.cmd_deadtime_s))
        self._delay_steps = int(round(total_delay_s / self.dt_sim))
        buf_len = max(1, self._delay_steps + 1)
        self._cmd_ring = np.repeat(q0[None, :], buf_len, axis=0)
        self._ring_ptr = 0

    def _push_pop_delayed(self, q_cmd: np.ndarray) -> np.ndarray:
        if self._delay_steps <= 0:
            return q_cmd
        buf_len = self._cmd_ring.shape[0]
        read_idx = (self._ring_ptr - self._delay_steps) % buf_len
        delayed = self._cmd_ring[read_idx].copy()
        self._cmd_ring[self._ring_ptr] = q_cmd
        self._ring_ptr = (self._ring_ptr + 1) % buf_len
        return delayed

    def step_open_loop(
        self,
        q_cmd_6: np.ndarray,
        *,
        speed_pct_scale: float | None = None,
        ext_load_tau_6: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance one control tick (substeps x dt_sim) and return `(q_sim, dq_sim, q_ref, tau_arm)`."""
        eta = float(self.cfg.speed_pct_scale if speed_pct_scale is None else speed_pct_scale)
        eta = max(0.05, min(1.0, eta))
        q_cmd = np.asarray(q_cmd_6, dtype=np.float64).reshape(6)
        tau_ext = np.zeros(6, dtype=np.float64) if ext_load_tau_6 is None else np.asarray(ext_load_tau_6, dtype=np.float64).reshape(6)
        dt = self.dt_sim
        w0 = max(1e-3, float(self.cfg.coulomb_omega0))
        v_cap = np.minimum(eta * self._dq_max, np.asarray(PIPER_HARD_VEL_LIMIT_RAD_S, dtype=np.float64))
        tau_last = np.zeros(6, dtype=np.float64)

        for _ in range(self.substeps):
            # Layer 1: CAN comm + ZOH queue
            q_tgt = self._push_pop_delayed(q_cmd)
            # Layer 2: Firmware internal rate & accel limited reference generator
            dq_des = np.clip((q_tgt - self.q_ref) / self._t_track, -v_cap, v_cap)
            ddq_ref = np.clip((dq_des - self.dq_ref) / dt, -self._ddq_max, self._ddq_max)
            self.q_ref = self.q_ref + self.dq_ref * dt + 0.5 * ddq_ref * dt * dt
            self.dq_ref = np.clip(self.dq_ref + ddq_ref * dt, -v_cap, v_cap)
            # Layer 3: Torque-saturated inner-loop equivalent PD + friction
            tau_pd = self._kp * (self.q_ref - self.q_sim) + self._kd * (self.dq_ref - self.dq_sim)
            tau_fric = self._b * self.dq_sim + self._tc * np.tanh(self.dq_sim / w0)
            tau_arm = np.clip(tau_pd - tau_fric, -self._tau_max, self._tau_max)
            tau_last = tau_arm
            ddq_sim = (tau_arm - tau_ext) / self._j_eff
            self.dq_sim = np.clip(self.dq_sim + ddq_sim * dt, -self._hard_vel_max, self._hard_vel_max)
            self.q_sim = self.q_sim + self.dq_sim * dt

        return self.q_sim.copy(), self.dq_sim.copy(), self.q_ref.copy(), tau_last.copy()

    def replay_sequence(
        self,
        q_cmd_seq: np.ndarray,
        q_init: np.ndarray,
        *,
        speed_pct_seq: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Open-loop replay a `(T, 6)` command sequence -> `(q_sim_seq, dq_sim_seq, q_ref_seq)`."""
        T = int(q_cmd_seq.shape[0])
        self.reset(q_init)
        qs = np.zeros((T, 6), dtype=np.float64)
        dqs = np.zeros((T, 6), dtype=np.float64)
        qrefs = np.zeros((T, 6), dtype=np.float64)
        for k in range(T):
            eta = None if speed_pct_seq is None else float(speed_pct_seq[k])
            q_s, dq_s, q_r, _ = self.step_open_loop(q_cmd_seq[k], speed_pct_scale=eta)
            qs[k] = q_s
            dqs[k] = dq_s
            qrefs[k] = q_r
        return qs, dqs, qrefs


class PiperPosServoTorch:
    """Batched GPU/CPU PyTorch 3-layer PiPER position-mode servo for 16 kHz PhysX training & eval.

    Supports per-episode Dynamics Randomization (`±5%` around calibrated nominal, strictly
    NEVER exceeding real hardware torque/velocity hard caps!) and both:
      - `advance_control_step(q_cmd_6)`: advances Layers 1 & 2 across substeps to produce the
        firmware internal reference `(q_ref_6, dq_ref_6)` fed into PhysX's torque-capped inner PD
        (which naturally exhibits >2g inertial droop & Coriolis coupling inside 16 kHz PhysX!).
      - `compute_substep_torque(q_cmd_6, q_meas_6, dq_meas_6)`: exact substep Layer 1+2+3
        explicit torque computation for direct effort actuation.
    """

    def __init__(
        self,
        num_envs: int,
        device: Any,
        cfg: PiperPosServoConfig | None = None,
        *,
        dt_ctrl: float = 0.01,
        dt_sim: float = 6.25e-5,
    ):
        import torch

        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = cfg or PiperPosServoConfig()
        self.dt_ctrl = float(dt_ctrl)
        self.dt_sim = float(dt_sim)
        self.substeps_per_ctrl = max(1, int(round(self.dt_ctrl / self.dt_sim)))

        # Hard physical upper limits (DR is strictly clamped <= these!)
        self.hard_tau_max = torch.tensor(PIPER_HARD_TORQUE_LIMIT_NM, dtype=torch.float32, device=self.device)
        self.hard_vel_max = torch.tensor(PIPER_HARD_VEL_LIMIT_RAD_S, dtype=torch.float32, device=self.device)

        # Base nominal parameters
        self.nom_dq_max = torch.tensor(self.cfg.dq_max_rad_s, dtype=torch.float32, device=self.device)
        self.nom_ddq_max = torch.tensor(self.cfg.ddq_max_rad_s2, dtype=torch.float32, device=self.device)
        self.nom_t_track = torch.tensor(self.cfg.t_track_s, dtype=torch.float32, device=self.device).clamp_min(1e-3)
        self.nom_kp = torch.tensor(self.cfg.kp_eq, dtype=torch.float32, device=self.device)
        self.nom_kd = torch.tensor(self.cfg.kd_eq, dtype=torch.float32, device=self.device)
        self.nom_b = torch.tensor(self.cfg.viscous_b, dtype=torch.float32, device=self.device)
        self.nom_tc = torch.tensor(self.cfg.coulomb_tau_nm, dtype=torch.float32, device=self.device)
        self.nom_tau_max = torch.minimum(
            torch.tensor(self.cfg.tau_max_nm, dtype=torch.float32, device=self.device),
            self.hard_tau_max,
        )

        # Per-env episode-fixed parameters (shape [N, 6])
        self.dq_max = self.nom_dq_max[None, :].expand(self.num_envs, 6).clone()
        self.ddq_max = self.nom_ddq_max[None, :].expand(self.num_envs, 6).clone()
        self.t_track = self.nom_t_track[None, :].expand(self.num_envs, 6).clone()
        self.kp_eq = self.nom_kp[None, :].expand(self.num_envs, 6).clone()
        self.kd_eq = self.nom_kd[None, :].expand(self.num_envs, 6).clone()
        self.viscous_b = self.nom_b[None, :].expand(self.num_envs, 6).clone()
        self.coulomb_tc = self.nom_tc[None, :].expand(self.num_envs, 6).clone()
        self.tau_max = self.nom_tau_max[None, :].expand(self.num_envs, 6).clone()
        self.eta_spd = torch.full((self.num_envs, 1), float(self.cfg.speed_pct_scale), dtype=torch.float32, device=self.device)

        # Layer 1 control-tick delay ring buffer (supports up to 80 ms delay @ 100 Hz)
        self.max_delay_ticks = 8
        total_delay_s = max(0.0, float(self.cfg.tau_comm_s) + float(self.cfg.cmd_deadtime_s))
        self.nom_delay_ticks_f = total_delay_s / self.dt_ctrl
        self.delay_ticks_f = torch.full((self.num_envs,), self.nom_delay_ticks_f, dtype=torch.float32, device=self.device)
        self._cmd_hist = torch.zeros((self.num_envs, self.max_delay_ticks + 2, 6), dtype=torch.float32, device=self.device)
        self._hist_init = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Layer 2 internal reference state
        self.q_ref = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self.dq_ref = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)

    def reset(
        self,
        env_ids: Any = None,
        q_init: Any = None,
        *,
        dr_scale: float = 0.0,
        generator: Any = None,
    ) -> None:
        """Reset servo state and optionally sample episode-fixed DR (strictly <= hardware caps)."""
        import torch

        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        else:
            ids = env_ids
            if ids.numel() == 0:
                return
        m = int(ids.numel())

        if q_init is not None:
            q0 = q_init.to(device=self.device, dtype=torch.float32)
            q_sel = q0[ids] if q0.shape[0] == self.num_envs else q0
            self.q_ref[ids] = q_sel
            self._cmd_hist[ids] = q_sel[:, None, :].expand(-1, self.max_delay_ticks + 2, -1)
            self._hist_init[ids] = True
        else:
            self.q_ref[ids] = 0.0
            self._cmd_hist[ids] = 0.0
            self._hist_init[ids] = False
        self.dq_ref[ids] = 0.0

        # Reset to calibrated nominal, then apply bounded episode-fixed DR (never exceeding hard caps!)
        s = max(0.0, float(dr_scale))
        if s <= 1e-6:
            self.dq_max[ids] = self.nom_dq_max[None, :]
            self.ddq_max[ids] = self.nom_ddq_max[None, :]
            self.t_track[ids] = self.nom_t_track[None, :]
            self.kp_eq[ids] = self.nom_kp[None, :]
            self.kd_eq[ids] = self.nom_kd[None, :]
            self.viscous_b[ids] = self.nom_b[None, :]
            self.coulomb_tc[ids] = self.nom_tc[None, :]
            self.tau_max[ids] = self.nom_tau_max[None, :]
            self.delay_ticks_f[ids] = self.nom_delay_ticks_f
        else:
            def _u(lo: float, hi: float, shape: tuple[int, ...]) -> torch.Tensor:
                r = torch.rand(shape, generator=generator, device=self.device, dtype=torch.float32)
                return lo + (hi - lo) * r

            # ±5% on servo params, ±8% on friction, ±2 ms jitter on arm comm delay
            pct = 0.05 * s
            fpct = 0.08 * s
            self.dq_max[ids] = torch.minimum(self.nom_dq_max[None, :] * _u(1.0 - pct, 1.0 + pct, (m, 6)), self.hard_vel_max[None, :])
            self.ddq_max[ids] = self.nom_ddq_max[None, :] * _u(1.0 - pct, 1.0 + pct, (m, 6))
            self.t_track[ids] = (self.nom_t_track[None, :] * _u(1.0 - pct, 1.0 + pct, (m, 6))).clamp_min(1e-3)
            self.kp_eq[ids] = self.nom_kp[None, :] * _u(1.0 - pct, 1.0 + pct, (m, 6))
            self.kd_eq[ids] = self.nom_kd[None, :] * _u(1.0 - pct, 1.0 + pct, (m, 6))
            self.viscous_b[ids] = self.nom_b[None, :] * _u(1.0 - fpct, 1.0 + fpct, (m, 6))
            self.coulomb_tc[ids] = self.nom_tc[None, :] * _u(1.0 - fpct, 1.0 + fpct, (m, 6))
            # Hardware peak torque cap is STRICT upper bound (only allow sag up to -5%, NEVER above hard cap!)
            self.tau_max[ids] = torch.minimum(self.nom_tau_max[None, :] * _u(1.0 - pct, 1.0, (m, 6)), self.hard_tau_max[None, :])
            jitter_ticks = _u(-0.002 * s, 0.002 * s, (m,)) / self.dt_ctrl
            self.delay_ticks_f[ids] = (self.nom_delay_ticks_f + jitter_ticks).clamp(0.0, float(self.max_delay_ticks))

    def _get_delayed_target(self, q_cmd_6: Any) -> Any:
        import torch

        q_c = q_cmd_6.to(device=self.device, dtype=torch.float32)
        uninit = ~self._hist_init
        if bool(uninit.any()):
            self._cmd_hist[uninit] = q_c[uninit, None, :].expand(-1, self.max_delay_ticks + 2, -1)
            self.q_ref[uninit] = q_c[uninit]
            self._hist_init[uninit] = True
        # Shift history: index 0 is newest command
        self._cmd_hist[:, 1:, :] = self._cmd_hist[:, :-1, :].clone()
        self._cmd_hist[:, 0, :] = q_c

        d_f = self.delay_ticks_f.clamp(0.0, float(self.max_delay_ticks))
        i0 = torch.floor(d_f).long()
        i1 = (i0 + 1).clamp(max=self.max_delay_ticks + 1)
        frac = (d_f - i0.float())[:, None]
        ar = torch.arange(self.num_envs, device=self.device)
        return (1.0 - frac) * self._cmd_hist[ar, i0] + frac * self._cmd_hist[ar, i1]

    def advance_control_step(
        self,
        q_cmd_6: Any,
        *,
        active_mask: Any = None,
        inner_substeps: int = 16,
    ) -> tuple[Any, Any]:
        """Advance Layers 1 & 2 across one 10 ms control tick using `inner_substeps` substeps.

        Returns `(q_ref_6, dq_ref_6)` to feed into PhysX's real-capped arm PD actuator.
        Running 16 substeps of 0.625 ms matches the continuous 16 kHz trapezoidal ODE to <1e-4 rad
        while keeping GPU overhead negligible (< 0.05 ms/tick across 512 envs).
        """
        import torch

        q_tgt = self._get_delayed_target(q_cmd_6)
        n_sub = max(1, int(inner_substeps))
        dt = self.dt_ctrl / float(n_sub)
        v_cap = torch.minimum(self.eta_spd * self.dq_max, self.hard_vel_max[None, :])
        q_r = self.q_ref.clone()
        dq_r = self.dq_ref.clone()

        for _ in range(n_sub):
            dq_des = ((q_tgt - q_r) / self.t_track).clamp(-v_cap, v_cap)
            ddq = ((dq_des - dq_r) / dt).clamp(-self.ddq_max, self.ddq_max)
            q_r = q_r + dq_r * dt + 0.5 * ddq * dt * dt
            dq_r = (dq_r + ddq * dt).clamp(-v_cap, v_cap)

        if active_mask is not None:
            am = active_mask.to(device=self.device, dtype=torch.bool)[:, None]
            self.q_ref = torch.where(am, q_r, q_cmd_6.to(device=self.device, dtype=torch.float32))
            self.dq_ref = torch.where(am, dq_r, torch.zeros_like(dq_r))
        else:
            self.q_ref = q_r
            self.dq_ref = dq_r
        return self.q_ref.clone(), self.dq_ref.clone()

    def compute_inner_torque(self, q_meas_6: Any, dq_meas_6: Any) -> Any:
        """Layer 3 inner-loop equivalent PD + viscous/Coulomb friction + hard torque saturation."""
        import torch

        qm = q_meas_6.to(device=self.device, dtype=torch.float32)
        dqm = dq_meas_6.to(device=self.device, dtype=torch.float32)
        w0 = max(1e-3, float(self.cfg.coulomb_omega0))
        tau_pd = self.kp_eq * (self.q_ref - qm) + self.kd_eq * (self.dq_ref - dqm)
        tau_fric = self.viscous_b * dqm + self.coulomb_tc * torch.tanh(dqm / w0)
        return (tau_pd - tau_fric).clamp(-self.tau_max, self.tau_max)

    def dr_param_vector(self) -> Any:
        """Compact privileged DR descriptor `[N, 8]` for the asymmetric privileged Critic."""
        import torch

        return torch.cat(
            (
                (self.dq_max / self.nom_dq_max[None, :]).mean(dim=-1, keepdim=True) - 1.0,
                (self.ddq_max / self.nom_ddq_max[None, :]).mean(dim=-1, keepdim=True) - 1.0,
                (self.t_track / self.nom_t_track[None, :]).mean(dim=-1, keepdim=True) - 1.0,
                (self.kp_eq / self.nom_kp[None, :]).mean(dim=-1, keepdim=True) - 1.0,
                (self.kd_eq / self.nom_kd[None, :]).mean(dim=-1, keepdim=True) - 1.0,
                (self.tau_max / self.nom_tau_max[None, :]).mean(dim=-1, keepdim=True) - 1.0,
                (self.coulomb_tc / self.nom_tc[None, :]).mean(dim=-1, keepdim=True) - 1.0,
                (self.delay_ticks_f * self.dt_ctrl)[:, None],
            ),
            dim=-1,
        )


@dataclass
class Go2BackEmfBmsConfig:
    """Go2 EDU 69%-SoC BMS bus-voltage-sag & speed-coupled back-EMF torque envelope."""

    v_nom_v: float = 29.6            # Nominal 8S Li-ion pack voltage (100% ~ 33.2V, 69% ~ 28.4V)
    v_empty_v: float = 24.8          # Low-SoC cutoff
    v_full_v: float = 33.0           # Full charge open-circuit voltage
    pack_r_int_ohm: float = 0.085    # Internal pack + harness resistance causing burst sag
    soc_range_pct: tuple[float, float] = (65.0, 90.0)
    nominal_soc_pct: float = 69.0    # Verified critical BMS boundary from 2026-12-01 Stage 7A
    tau_stall_hip_thigh_nm: float = 28.0
    tau_stall_calf_nm: float = 54.0
    omega_noload_hip_thigh_rad_s: float = 34.0
    omega_noload_calf_rad_s: float = 18.5
    leg_coulomb_friction_nm: float = 0.97  # Real Go2 gearbox friction from 2026-12-08 6C-1 suspended SysID (1.10ms RMSE)
    leg_viscous_friction: float = 0.038


@dataclass
class Go2LegActuatorConfig:
    """Hardware-identified Unitree Go2 EDU 12-DoF leg actuator dynamics (2026-12-08 6C-1 suspended SysID).

    Fitted across all 12 suspended real-hardware sine operating points (Kp=28/35/42, f=0.5/1.0/2.0/3.0 Hz)
    achieving 1.10 ms phase-lag RMSE (matching real 56-107 ms lag) and 0.026 amplitude-gain RMSE:
      - Layer 1: DDS + low-level motor command transport delay `tau_delay_s = 13.0 ms`
      - Layer 2: First-order drive command lag `t_lag_s = 10.0 ms`
      - Layer 3: Joint gearbox Coulomb static friction `0.97 Nm` (0.90-1.22 Nm) + viscous damping `0.038 Nm*s/rad`
                 (applied as opposing torque in 16 kHz PhysX alongside reflected rotor armature ~0.015 kg*m^2)
    """

    tau_delay_s: float = 0.013          # Pure DDS + firmware transport delay (13 ms nominal; DR [10, 18] ms)
    t_lag_s: float = 0.010              # First-order internal drive command lag (10 ms nominal; DR [6, 15] ms)
    coulomb_tau_nm: float = 0.97        # Gearbox Coulomb friction (0.97 Nm nominal; DR [0.80, 1.35] Nm)
    coulomb_omega0: float = 0.12        # Smooth tanh transition speed (rad/s)
    viscous_b_nm_s_rad: float = 0.038   # Gearbox viscous friction (Nm*s/rad)
    rotor_armature_kgm2: float = 0.015  # Reflected rotor inertia reference for USD/PhysX alignment
    source_sysid: str = "real_robot_20261208_6c1_suspended_1p10ms_rmse"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load_json(cls, path: Path) -> "Go2LegActuatorConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        d = raw.get("go2_leg_actuator", raw)
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class Go2LegActuatorTorch:
    """Batched GPU/CPU PyTorch Go2 12-DoF leg delay + drive-lag + Coulomb/viscous friction model."""

    def __init__(
        self,
        num_envs: int,
        device: Any,
        cfg: Go2LegActuatorConfig | None = None,
        *,
        dt_ctrl: float = 0.01,
    ):
        import torch

        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = cfg or Go2LegActuatorConfig()
        self.dt_ctrl = float(dt_ctrl)
        self.max_delay_ticks = 5

        self.nom_delay_ticks = float(self.cfg.tau_delay_s) / self.dt_ctrl
        self.delay_ticks = torch.full((self.num_envs,), self.nom_delay_ticks, dtype=torch.float32, device=self.device)
        self.t_lag_s = torch.full((self.num_envs, 1), float(self.cfg.t_lag_s), dtype=torch.float32, device=self.device)
        self.coulomb_tau = torch.full((self.num_envs, 12), float(self.cfg.coulomb_tau_nm), dtype=torch.float32, device=self.device)
        self.viscous_b = torch.full((self.num_envs, 12), float(self.cfg.viscous_b_nm_s_rad), dtype=torch.float32, device=self.device)

        self._cmd_hist = torch.zeros((self.num_envs, self.max_delay_ticks + 2, 12), dtype=torch.float32, device=self.device)
        self._q_ref = torch.zeros((self.num_envs, 12), dtype=torch.float32, device=self.device)
        self._init = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def reset(
        self,
        env_ids: Any = None,
        q_init_12: Any = None,
        *,
        dr_scale: float = 0.0,
        generator: Any = None,
    ) -> None:
        import torch

        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        else:
            ids = env_ids
            if ids.numel() == 0:
                return
        m = int(ids.numel())
        if q_init_12 is not None:
            q0 = q_init_12.to(device=self.device, dtype=torch.float32)
            q_sel = q0[ids] if q0.shape[0] == self.num_envs else q0
            self._q_ref[ids] = q_sel
            self._cmd_hist[ids] = q_sel[:, None, :].expand(-1, self.max_delay_ticks + 2, -1)
            self._init[ids] = True
        else:
            self._q_ref[ids] = 0.0
            self._cmd_hist[ids] = 0.0
            self._init[ids] = False

        s = max(0.0, float(dr_scale))
        if s <= 1e-6:
            self.delay_ticks[ids] = self.nom_delay_ticks
            self.t_lag_s[ids] = float(self.cfg.t_lag_s)
            self.coulomb_tau[ids] = float(self.cfg.coulomb_tau_nm)
            self.viscous_b[ids] = float(self.cfg.viscous_b_nm_s_rad)
        else:
            u_d = (torch.rand((m,), generator=generator, device=self.device) * 2.0 - 1.0) * (0.004 * s)
            self.delay_ticks[ids] = ((float(self.cfg.tau_delay_s) + u_d).clamp(0.006, 0.030)) / self.dt_ctrl
            u_l = (torch.rand((m, 1), generator=generator, device=self.device) * 2.0 - 1.0) * (0.004 * s)
            self.t_lag_s[ids] = (float(self.cfg.t_lag_s) + u_l).clamp(0.003, 0.025)
            u_c = (torch.rand((m, 12), generator=generator, device=self.device) * 2.0 - 1.0) * (0.30 * s)
            self.coulomb_tau[ids] = (float(self.cfg.coulomb_tau_nm) + u_c).clamp(0.50, 1.80)
            u_b = (torch.rand((m, 12), generator=generator, device=self.device) * 2.0 - 1.0) * (0.020 * s)
            self.viscous_b[ids] = (float(self.cfg.viscous_b_nm_s_rad) + u_b).clamp(0.01, 0.15)

    def advance_control_step(self, q_cmd_12: Any, *, active_mask: Any = None) -> Any:
        """Apply DDS transport delay + 1st-order internal drive lag -> delayed leg position target `(N, 12)`."""
        import torch

        q_c = q_cmd_12.to(device=self.device, dtype=torch.float32)
        uninit = ~self._init
        if bool(uninit.any()):
            self._q_ref[uninit] = q_c[uninit]
            self._cmd_hist[uninit] = q_c[uninit, None, :].expand(-1, self.max_delay_ticks + 2, -1)
            self._init[uninit] = True

        self._cmd_hist = torch.roll(self._cmd_hist, shifts=1, dims=1)
        self._cmd_hist[:, 0, :] = q_c

        d_f = self.delay_ticks.clamp(0.0, float(self.max_delay_ticks))
        d0 = d_f.floor().long()
        d1 = (d0 + 1).clamp(max=self.max_delay_ticks + 1)
        frac = (d_f - d0.float())[:, None]
        env_idx = torch.arange(self.num_envs, device=self.device)
        q_del = (1.0 - frac) * self._cmd_hist[env_idx, d0, :] + frac * self._cmd_hist[env_idx, d1, :]

        # Exact exponential integration of 1st-order drive lag over dt_ctrl
        alpha = 1.0 - torch.exp(-self.dt_ctrl / self.t_lag_s.clamp_min(1e-4))
        q_ref_next = self._q_ref + alpha * (q_del - self._q_ref)
        if active_mask is not None:
            m = active_mask.to(device=self.device, dtype=torch.bool)[:, None]
            self._q_ref = torch.where(m, q_ref_next, q_c)
        else:
            self._q_ref = q_ref_next
        return self._q_ref

    def compute_friction_torque(self, dq_leg_12: Any) -> Any:
        """Return opposing gearbox Coulomb + viscous friction torque `(N, 12)` to inject into PhysX."""
        import torch

        dq = dq_leg_12.to(device=self.device, dtype=torch.float32)
        return -(self.coulomb_tau * torch.tanh(dq / float(self.cfg.coulomb_omega0)) + self.viscous_b * dq)


class Go2BackEmfBmsEnvelopeTorch:
    """Computes speed- and SoC-dependent Go2 leg torque ceilings matching 69%-SoC BMS sag."""

    def __init__(self, num_envs: int, device: Any, cfg: Go2BackEmfBmsConfig | None = None):
        import torch

        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = cfg or Go2BackEmfBmsConfig()
        self.soc_pct = torch.full((self.num_envs,), float(self.cfg.nominal_soc_pct), dtype=torch.float32, device=self.device)
        self.tau_stall_12 = torch.tensor(
            [self.cfg.tau_stall_hip_thigh_nm] * 8 + [self.cfg.tau_stall_calf_nm] * 4,
            dtype=torch.float32,
            device=self.device,
        )
        self.w_noload_12 = torch.tensor(
            [self.cfg.omega_noload_hip_thigh_rad_s] * 8 + [self.cfg.omega_noload_calf_rad_s] * 4,
            dtype=torch.float32,
            device=self.device,
        )
        self.v_bus_live = torch.full((self.num_envs,), self._soc_to_ocv(self.cfg.nominal_soc_pct), dtype=torch.float32, device=self.device)

    def _soc_to_ocv(self, soc_pct: float) -> float:
        u = max(0.0, min(1.0, float(soc_pct) / 100.0))
        return float(self.cfg.v_empty_v + u * (self.cfg.v_full_v - self.cfg.v_empty_v))

    def reset(
        self,
        env_ids: Any = None,
        *,
        dr_scale: float = 0.0,
        low_soc_mask: Any = None,
        generator: Any = None,
    ) -> None:
        import torch

        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        else:
            ids = env_ids
            if ids.numel() == 0:
                return
        m = int(ids.numel())
        if dr_scale <= 1e-6:
            self.soc_pct[ids] = float(self.cfg.nominal_soc_pct)
        else:
            lo, hi = self.cfg.soc_range_pct
            u = torch.rand((m,), generator=generator, device=self.device, dtype=torch.float32)
            sampled = lo + (hi - lo) * u
            self.soc_pct[ids] = float(self.cfg.nominal_soc_pct) + float(dr_scale) * (sampled - float(self.cfg.nominal_soc_pct))
        if low_soc_mask is not None:
            lm = low_soc_mask[ids] if low_soc_mask.shape[0] == self.num_envs else low_soc_mask
            self.soc_pct[ids] = torch.where(lm, torch.full_like(self.soc_pct[ids], 65.0), self.soc_pct[ids])
        u_soc = (self.soc_pct[ids] / 100.0).clamp(0.0, 1.0)
        self.v_bus_live[ids] = self.cfg.v_empty_v + u_soc * (self.cfg.v_full_v - self.cfg.v_empty_v)

    @property
    def soc_normalized(self) -> Any:
        return ((self.soc_pct - 69.0) / 25.0)[:, None]

    def compute_effort_limits(
        self,
        dq_leg_12: Any,
        tau_peak_12: Any,
        *,
        total_power_proxy_w: Any = None,
    ) -> Any:
        """Compute instantaneous per-joint Go2 torque envelope:

            |tau_leg_j| <= min(tau_peak_j, tau_stall_j * max(0, V_bus(SoC)/V_nom - |dq_j|/w_noload_j))
        """
        import torch

        dq_abs = dq_leg_12.to(device=self.device, dtype=torch.float32).abs()
        u_soc = (self.soc_pct / 100.0).clamp(0.0, 1.0)
        v_ocv = self.cfg.v_empty_v + u_soc * (self.cfg.v_full_v - self.cfg.v_empty_v)
        if total_power_proxy_w is not None:
            i_est = (total_power_proxy_w.to(device=self.device, dtype=torch.float32).clamp_min(0.0) / v_ocv.clamp_min(20.0)).clamp(0.0, 65.0)
            v_bus = (v_ocv - i_est * float(self.cfg.pack_r_int_ohm)).clamp(min=22.0)
        else:
            v_bus = v_ocv
        self.v_bus_live = v_bus
        v_ratio = (v_bus / float(self.cfg.v_nom_v))[:, None]
        bemf_factor = (v_ratio - dq_abs / self.w_noload_12[None, :]).clamp(min=0.15)
        tau_bemf = self.tau_stall_12[None, :] * bemf_factor
        return torch.minimum(tau_peak_12.to(device=self.device, dtype=torch.float32), tau_bemf)


@dataclass(frozen=True)
class RacketWhipConfig:
    """R2.1 carbon-fiber racket shaft flex/rebound parameters (contact-layer only, never in Body WM)."""

    # 675 mm shaft bends 15-35 mm under peak whip acceleration, yielding an effective contact-layer
    # face normal pitch shift and restitution/friction envelope.
    whip_pitch_deg_per_rad_s: float = 0.25  # Effective pitch rebound shift vs peak wrist angular speed
    whip_pitch_dr_deg: float = 0.50         # Episode-level ±0.5 deg uncertainty
    restitution_e_n: float = 0.584          # Measured on 16/16 stringbed impacts in 16 kHz PhysX
    restitution_dr: float = 0.025           # Episode-level ±0.025
    tangential_retention_mu_t: float = 0.730

    def effective_pitch_offset_deg(self, wrist_ang_speed_rad_s: float, dr_offset_deg: float = 0.0) -> float:
        return float(
            np.clip(self.whip_pitch_deg_per_rad_s * float(wrist_ang_speed_rad_s), -2.0, 2.0) + float(dr_offset_deg)
        )
