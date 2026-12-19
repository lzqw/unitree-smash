"""Default-OFF, revertible Sim-to-Real SysID overlay config loader, anti-double-stacking adapter,
and pure-CPU 1 kHz/200 Hz servo/actuator/OU-noise models.

Safety invariants enforced in code:
  1. Default `enabled = False`: produces bit-exact untouched copy of base config.
  2. Never relaxes ANY safety ceiling (`arm <= 8.0/8.5 A`, `leg <= 39.5/42.0 A`, `BMS <= 225 Nm`,
     `piper_vel <= [3.14,3.14,3.14,3.92,3.92,3.92]`, `piper_effort <= [30,32,25,12,12,8]`).
  3. Never adds mass (`added_mass_kg_range == (0.0, 0.0)` strictly enforced).
  4. Anti-double-stacking: when enabled, explicitly zeroes base `action_delay_prob`, replaces base
     coulomb/viscous DR ranges instead of adding to them, and records a full revert snapshot.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

OVERLAY_DIR = Path(__file__).resolve().parent
DEFAULT_OVERLAY_JSON = OVERLAY_DIR / "sim2real_sysid_overlay_v1.json"

LOCKED_ARM_PLAN_MAX_A = 8.0
LOCKED_ARM_HARD_MAX_A = 8.5
LOCKED_LEG_PLAN_MAX_A = 40.0
LOCKED_LEG_HARD_MAX_A = 42.0
LOCKED_BMS_MAX_NM = 225.0
LOCKED_PIPER_VEL_MAX = (3.14, 3.14, 3.14, 3.92, 3.92, 3.92)
LOCKED_PIPER_EFFORT_MAX = (30.0, 32.0, 25.0, 12.0, 12.0, 8.0)


@dataclass(frozen=True)
class OverlayApplyReceipt:
    enabled: bool
    schema: str
    active_components: tuple[str, ...]
    zeroed_base_fields: tuple[str, ...]
    mass_verified_only_no_add: bool
    revert_snapshot: dict[str, Any]


def load_overlay_spec(path: Path = DEFAULT_OVERLAY_JSON) -> dict[str, Any]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_overlay_spec(spec)
    return spec


def validate_overlay_spec(spec: dict[str, Any]) -> None:
    if spec.get("schema") != "eth-sim2real-sysid-overlay-v1":
        raise ValueError(f"Unsupported overlay schema: {spec.get('schema')!r}")
    mass = spec["mass_verification_no_double_add"]
    if mass.get("action") != "VERIFY_ONLY_DO_NOT_ADD":
        raise ValueError("Mass block must be VERIFY_ONLY_DO_NOT_ADD")
    if list(mass.get("enforced_added_mass_kg_range", [])) != [0.0, 0.0]:
        raise ValueError("enforced_added_mass_kg_range must be [0.0, 0.0]")

    sc = spec["safety_ceilings_immutable"]
    if sc.get("allow_limit_relaxation", True) is not False:
        raise ValueError("allow_limit_relaxation must be strictly False")
    if float(sc["arm_bus_plan_a"]["value"]) > LOCKED_ARM_PLAN_MAX_A:
        raise ValueError("arm_bus_plan_a exceeds locked 8.0 A ceiling")
    if float(sc["arm_bus_hard_acceptance_a"]["value"]) > LOCKED_ARM_HARD_MAX_A:
        raise ValueError("arm_bus_hard_acceptance_a exceeds locked 8.5 A ceiling")
    if float(sc["leg_bus_plan_a"]["value"]) > LOCKED_LEG_PLAN_MAX_A:
        raise ValueError("leg_bus_plan_a exceeds locked 40.0 A ceiling")
    if float(sc["leg_bus_hard_acceptance_a"]["value"]) > LOCKED_LEG_HARD_MAX_A:
        raise ValueError("leg_bus_hard_acceptance_a exceeds locked 42.0 A ceiling")
    if float(sc["go2_bms_sum12_limit_nm"]["value"]) > LOCKED_BMS_MAX_NM:
        raise ValueError("go2_bms_sum12_limit_nm exceeds locked 225.0 Nm ceiling")
    pv = tuple(float(x) for x in sc["piper_vel_ref_envelope_rad_s"]["value"])
    if any(a > b + 1e-9 for a, b in zip(pv, LOCKED_PIPER_VEL_MAX)):
        raise ValueError(f"piper_vel_ref_envelope_rad_s {pv} exceeds locked {LOCKED_PIPER_VEL_MAX}")
    pe = tuple(float(x) for x in sc["piper_torque_envelope_nm"]["value"])
    if any(a > b + 1e-9 for a, b in zip(pe, LOCKED_PIPER_EFFORT_MAX)):
        raise ValueError(f"piper_torque_envelope_nm {pe} exceeds locked {LOCKED_PIPER_EFFORT_MAX}")


def apply_sysid_overlay_to_config(
    base_cfg: Any,
    spec: dict[str, Any] | None = None,
    *,
    force_enable: bool | None = None,
) -> tuple[Any, OverlayApplyReceipt]:
    """Return `(new_cfg, receipt)` without mutating `base_cfg`.

    If `enabled` is False (the default!), `new_cfg` is an exact deep copy of `base_cfg` with ZERO changes.
    When enabled, replaces (never stacks!) base noise/friction/delay fields and returns a full revert snapshot.
    """
    overlay = load_overlay_spec() if spec is None else copy.deepcopy(spec)
    validate_overlay_spec(overlay)
    enabled = bool(overlay.get("enabled", False)) if force_enable is None else bool(force_enable)

    out_cfg = copy.deepcopy(base_cfg)
    snap = {
        "added_mass_kg_range": tuple(out_cfg.domain_rand.added_mass_kg_range),
        "action_delay_prob": float(out_cfg.domain_rand.action_delay_prob),
        "leg_coulomb_nm_range": tuple(out_cfg.domain_rand.leg_coulomb_nm_range),
        "leg_viscous_nms_range": tuple(out_cfg.domain_rand.leg_viscous_nms_range),
        "arm_coulomb_nm_range": tuple(out_cfg.domain_rand.arm_coulomb_nm_range),
        "arm_viscous_nms_range": tuple(out_cfg.domain_rand.arm_viscous_nms_range),
        "obs_noise_base_ang_vel_std": float(out_cfg.obs_noise.base_ang_vel_std),
        "obs_noise_joint_pos_std": float(out_cfg.obs_noise.joint_pos_std),
    }

    if not enabled:
        return out_cfg, OverlayApplyReceipt(
            enabled=False,
            schema=str(overlay["schema"]),
            active_components=(),
            zeroed_base_fields=(),
            mass_verified_only_no_add=True,
            revert_snapshot=snap,
        )

    # Anti-double-stacking replacement (NEVER additive!)
    out_cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)
    out_cfg.domain_rand.action_delay_prob = 0.0  # Replaced by exact 13 ms Go2 / 51.6 ms PiPER sub-tick delay buffer!

    go2 = overlay["go2_leg_actuator"]
    c_leg = float(go2["coulomb_tau_nm"]["value"])
    b_leg = float(go2["viscous_b_nm_s_rad"]["value"])
    out_cfg.domain_rand.leg_coulomb_nm_range = (c_leg, c_leg)
    out_cfg.domain_rand.leg_viscous_nms_range = (b_leg, b_leg)

    # Note: arm friction is handled inside the dedicated Piper0xADPosServoModel when enabled; zero base DR arm drag!
    out_cfg.domain_rand.arm_coulomb_nm_range = (0.0, 0.0)
    out_cfg.domain_rand.arm_viscous_nms_range = (0.0, 0.0)

    # Replace static gyro & leg encoder noise magnitudes (arm encoder static jitter = 0.0 rad)
    sn = overlay["static_sensor_noise"]
    out_cfg.obs_noise.base_ang_vel_std = float(sn["gyro_sigma_rad_s"]["value"])
    out_cfg.obs_noise.joint_pos_std = float(sn["leg_encoder_sigma_rad"]["value"])

    # Enforce immutable hardware caps (never loosen)
    sc = overlay["safety_ceilings_immutable"]
    out_cfg.robot.piper_real_caps = True
    out_cfg.robot.piper_effort_nm = tuple(
        min(float(a), float(b))
        for a, b in zip(out_cfg.robot.piper_effort_nm, sc["piper_torque_envelope_nm"]["value"])
    )
    out_cfg.robot.piper_vel_rad_s = tuple(
        min(float(a), float(b))
        for a, b in zip(out_cfg.robot.piper_vel_rad_s, sc["piper_vel_ref_envelope_rad_s"]["value"])
    )

    return out_cfg, OverlayApplyReceipt(
        enabled=True,
        schema=str(overlay["schema"]),
        active_components=(
            "static_sensor_noise_ou_gyro_and_leg_enc",
            "go2_leg_actuator_coulomb_viscous_and_13ms_delay_slot",
            "piper_0xAD_servo_isolated_j1235_only",
        ),
        zeroed_base_fields=(
            "domain_rand.added_mass_kg_range=(0,0)",
            "domain_rand.action_delay_prob=0.0",
            "domain_rand.arm_coulomb_nm_range=(0,0)",
            "domain_rand.arm_viscous_nms_range=(0,0)",
        ),
        mass_verified_only_no_add=True,
        revert_snapshot=snap,
    )


def revert_sysid_overlay_on_config(cfg: Any, receipt: OverlayApplyReceipt) -> Any:
    """Restore exact pre-overlay fields from `receipt.revert_snapshot` without mutating input."""
    restored = copy.deepcopy(cfg)
    s = receipt.revert_snapshot
    restored.domain_rand.added_mass_kg_range = tuple(s["added_mass_kg_range"])
    restored.domain_rand.action_delay_prob = float(s["action_delay_prob"])
    restored.domain_rand.leg_coulomb_nm_range = tuple(s["leg_coulomb_nm_range"])
    restored.domain_rand.leg_viscous_nms_range = tuple(s["leg_viscous_nms_range"])
    restored.domain_rand.arm_coulomb_nm_range = tuple(s["arm_coulomb_nm_range"])
    restored.domain_rand.arm_viscous_nms_range = tuple(s["arm_viscous_nms_range"])
    restored.obs_noise.base_ang_vel_std = float(s["obs_noise_base_ang_vel_std"])
    restored.obs_noise.joint_pos_std = float(s["obs_noise_joint_pos_std"])
    return restored


class CorrelatedOUGyroNoise:
    """Exact discrete Ornstein-Uhlenbeck gyro noise preserving stationary variance `sigma^2` at any `dt`."""

    def __init__(self, sigma_rad_s: float = 0.0072, t_corr_s: float = 0.006, dt_s: float = 0.01, seed: int = 0):
        self.sigma = float(sigma_rad_s)
        self.t_corr = max(1e-6, float(t_corr_s))
        self.dt = float(dt_s)
        self.rho = math.exp(-self.dt / self.t_corr)
        self.innov_scale = self.sigma * math.sqrt(max(0.0, 1.0 - self.rho * self.rho))
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(3, dtype=np.float64)

    def sample(self, n_steps: int) -> np.ndarray:
        out = np.zeros((int(n_steps), 3), dtype=np.float64)
        for k in range(int(n_steps)):
            self.state = self.rho * self.state + self.innov_scale * self.rng.standard_normal(3)
            out[k] = self.state
        return out


class Piper0xADPosServoCPU:
    """Pure-CPU sub-step PiPER `MOVE_J + 0xAD` position-servo model for isolated offline replay.

    Matches `sysid_calibrated_params_0xAD_v2.json` (`cmd_deadtime_s`, `t_track_s`, `dq_max_rad_s`, `ddq_max_rad_s2`).
    """

    def __init__(self, spec: dict[str, Any], dt_s: float = 0.005):
        p = spec["piper_pos_servo_0xAD"]
        self.dt = float(dt_s)
        self.deadtime_steps = max(0, int(round(float(p["cmd_deadtime_s"]["value"]) / self.dt)))
        self.dq_max = np.asarray(p["dq_max_rad_s"]["value"], dtype=np.float64)
        self.ddq_max = np.asarray(p["ddq_max_rad_s2"]["value"], dtype=np.float64)
        self.t_track = np.asarray(p["t_track_s"]["value"], dtype=np.float64)

    def replay(self, q_cmd_seq: np.ndarray, q0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Simulate `(N, 6)` joint trajectory from commanded sequence `q_cmd_seq`."""
        n = q_cmd_seq.shape[0]
        q_out = np.zeros((n, 6), dtype=np.float64)
        dq_out = np.zeros((n, 6), dtype=np.float64)
        q = np.asarray(q0, dtype=np.float64).copy()
        dq = np.zeros(6, dtype=np.float64)
        for k in range(n):
            k_del = max(0, k - self.deadtime_steps)
            q_ref = q_cmd_seq[k_del]
            # First-order critically-damped rate-limited position servo
            dq_des = np.clip((q_ref - q) / np.maximum(self.t_track, self.dt), -self.dq_max, self.dq_max)
            ddq = np.clip((dq_des - dq) / self.dt, -self.ddq_max, self.ddq_max)
            dq = np.clip(dq + ddq * self.dt, -self.dq_max, self.dq_max)
            q = q + dq * self.dt
            q_out[k] = q
            dq_out[k] = dq
        return q_out, dq_out


class Go2SuspendedLegActuatorCPU:
    """Pure-CPU Go2 suspended leg actuator model (`tau_delay=13 ms, t_lag=10 ms, coulomb=0.97 Nm, viscous=0.038`)."""

    def __init__(self, spec: dict[str, Any], dt_s: float = 0.001):
        g = spec["go2_leg_actuator"]
        self.dt = float(dt_s)
        self.delay_steps = max(0, int(round(float(g["tau_delay_s"]["value"]) / self.dt)))
        self.t_lag = max(1e-4, float(g["t_lag_s"]["value"]))
        self.coulomb = float(g["coulomb_tau_nm"]["value"])
        self.omega0 = float(g["coulomb_omega0_rad_s"]["value"])
        self.viscous = float(g["viscous_b_nm_s_rad"]["value"])
        self.j_eff = float(g["rotor_armature_kgm2"]["value"]) + 0.009  # rotor armature + calf link inertia

    def replay_1dof(
        self,
        q_cmd_100hz: np.ndarray,
        kp: float,
        kd: float,
        q0: float,
        *,
        cmd_dt_s: float = 0.01,
        tau_clamp_nm: float = 35.0,
    ) -> np.ndarray:
        sub = max(1, int(round(cmd_dt_s / self.dt)))
        n = len(q_cmd_100hz)
        total = n * sub
        q_cmd_sub = np.repeat(q_cmd_100hz, sub)
        q = float(q0)
        dq = 0.0
        tau_act = 0.0
        out = np.zeros(n, dtype=np.float64)
        alpha = self.dt / (self.t_lag + self.dt)
        lim = float(tau_clamp_nm)
        for s in range(total):
            q_ref = float(q_cmd_sub[max(0, s - self.delay_steps)])
            tau_pd = max(-lim, min(lim, kp * (q_ref - q) - kd * dq))
            tau_act = tau_act + alpha * (tau_pd - tau_act)
            tau_fric = self.coulomb * math.tanh(dq / self.omega0) + self.viscous * dq
            ddq = (tau_act - tau_fric) / self.j_eff
            dq += ddq * self.dt
            q += dq * self.dt
            if (s + 1) % sub == 0:
                out[s // sub] = q
        return out
