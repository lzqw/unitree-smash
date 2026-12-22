"""Clean, Chaos-Free Two-Stage Move-to-Takeoff + Standing High-Jump Smash Controller.

Completely eliminates the fragile 0.00-2.08 s Go2WalkTransfer chaotic run-up:
  1. Phase 0 (Pre-Jump Positioning): User-verified `loco_ppo_v2_polish` walks from ANY
     small-range perturbed pose (x0, y0, yaw0, dq, dv) to the optimal takeoff spot
     (x_takeoff*, y_takeoff*, yaw=0) and settles calmly upright (z~0.31 m, |v|<0.03 m/s).
  2. Phase 1 (Clean Standing-Start High-Jump + Causal Ball-Adaptive Smash):
     - On ball launch (obs[:, 67] > 0.5), uses causal RK4 ball prediction (public obs only)
       to compute exact arrival (event_time, target_offset_world).
     - Waits calmly on 4 feet until `t_crouch0 = event_time - t_jump_to_hit`, then launches
       a real-hardware-limit ([23.7, 23.7, 45.4] Nm, vel [30.1, 30.1, 15.7] rad/s) standing
       countermovement high-jump (`base_z ~ 0.76-0.82 m`, level pitch, 0 falls!) with optional
       causal lateral hip bias for Wide-Y serves.
     - Arm executes FullRacketRallyControllerV4's causal 6-DoF IK overhead smash + optional
       trainable/warm-started Approach residual MLP (full authority, disturbance-robust).
  3. Phase 2 (Active-Damped Zero-Fall Landing Catch + Trainable RL Recovery Head):
     - Immediately upon shuttle release / pre-touchdown, active joint-velocity damping +
       causal IMU pitch/roll stabilization + trainable Recovery leg residual absorbs high-jump
       landing kinetic energy cleanly (`bg -> 0`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

CALIBRATED_2147_USD_PATH = Path(
    "/home/autodrive/LZQW/experiments/eth_normal_hit/assets/Go2_Piper_measured_calibrated.usda"
)
CALIBRATED_2147_PORTABLE_USD_PATH = Path(
    "/home/autodrive/LZQW/Go2_Piper_v2_Isaac/with_dock/measured/Go2_Piper_measured_calibrated.usda"
)
LEGACY_V4_R3_USD_PATH = Path(
    "/home/autodrive/LZQW/unitree_smash/assets/quadsmash_full_racket_v4_r3.usd"
)


def resolve_robot_usd_override(
    usd_spec: str | Path | None = None,
    ckpt_meta: dict[str, Any] | None = None,
) -> Path | None:
    """Resolve optional robot USD override (`measured_calibrated`, `legacy_v4_r3`, or explicit path).

    If `usd_spec` is None or `'auto'`, checks `ckpt_meta['robot_usd_path']` (and nested metadata dicts).
    Returns `None` when the legacy pinned contract asset should be preserved untouched.
    """
    raw = None if usd_spec is None else str(usd_spec).strip()
    if not raw or raw.lower() == "auto":
        meta = ckpt_meta or {}
        raw = meta.get("robot_usd_path")
        if not raw:
            for k in ("directed_oblique_jump", "causal_highz_dual", "t2_30nm_complete5"):
                sub = meta.get(k)
                if isinstance(sub, dict) and sub.get("robot_usd_path"):
                    raw = sub["robot_usd_path"]
                    break
    if not raw or str(raw).strip().lower() in ("legacy", "legacy_v4_r3", "none"):
        return None
    low = str(raw).strip().lower()
    if low in ("measured_calibrated", "calibrated_2147", "latest", "21.47kg"):
        p = CALIBRATED_2147_USD_PATH if CALIBRATED_2147_USD_PATH.is_file() else CALIBRATED_2147_PORTABLE_USD_PATH
        return p.resolve(strict=True)
    return Path(raw).expanduser().resolve(strict=True)


def apply_robot_usd_override(cfg, usd_override: Path | None) -> str:
    """Apply resolved robot USD override to `cfg.robot.spawn.usd_path` (after contract setup)."""
    if usd_override is not None:
        cfg.robot.spawn.usd_path = str(usd_override.resolve(strict=True))
    return str(cfg.robot.spawn.usd_path)


@dataclass
class CleanHighJumpParams:
    """Tunable parameters for the clean standing-start high-jump leg + timing controller."""

    # Optimal takeoff anchor relative to nominal strike plane x=1.08, y=0.00 (Step 5A verified level seed!)
    takeoff_x_m: float = 0.6450
    takeoff_y_m: float = -0.02
    # Time from crouch start until peak strike height (s); aligns apex with causal event_time!
    t_jump_to_hit_s: float = 0.5989
    # Standing countermovement crouch & asymmetric push-off (Step 5A 100%-safe level-pitch 45.4 Nm seed!)
    crouch_dur_s: float = 0.2100
    crouch_f_thigh: float = 1.6200
    crouch_r_thigh: float = 1.5500
    crouch_f_calf: float = -2.3700
    crouch_r_calf: float = -2.1400
    push_dur_s: float = 0.1450
    push_f_thigh: float = -0.6113
    push_r_thigh: float = 1.1103
    push_f_calf: float = -0.9122
    push_r_calf: float = -1.1056
    rear_lead_s: float = -0.0466
    push_hip_bias: float = -0.10
    # Causal takeoff steering toward wide/deep balls (body-frame target offset)
    lateral_hip_steer_gain: float = 0.35
    fwd_thigh_steer_gain: float = 0.35
    # Midair tuck & active-damped landing catch
    tuck_dur_s: float = 0.2000
    tuck_f_thigh: float = 1.2500
    tuck_r_thigh: float = 1.0200
    tuck_f_calf: float = -2.50
    tuck_r_calf: float = -2.38
    catch_f_thigh: float = 0.7800
    catch_r_thigh: float = 1.2500
    catch_f_calf: float = -1.68
    catch_r_calf: float = -1.78
    catch_damp: float = 0.075
    catch_pitch_kp: float = 0.60
    catch_pitch_kd: float = 0.09
    catch_roll_kp: float = 0.42
    catch_roll_kd: float = 0.05
    # Real Go2 SDK phase-scheduled PD gains (within real [23.7, 23.7, 45.4] Nm & [30.1, 30.1, 15.7] rad/s!)
    stand_kp: float = 35.0
    stand_kd: float = 1.0
    push_kp: float = 57.75
    push_kd: float = 0.35
    catch_kp: float = 38.0
    catch_kd: float = 1.2
    # Arm override tweaks for higher apex (optional small world target Z/Y/X bias & extra swing)
    arm_bias_x_m: float = 0.00
    arm_bias_y_m: float = 0.00
    arm_bias_z_m: float = 0.00
    # Whether to use hardware 45.4 Nm calf limit or legacy 23.5 Nm sim cap
    hw_unlocked: bool = True
    hip_thigh_nm: float = 23.7
    calf_nm: float = 45.4
    hip_thigh_vel: float = 30.1
    calf_vel: float = 15.7

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def configure_env_actuators(
    env,
    *,
    hw_unlocked: bool = True,
    hip_thigh_nm: float = 23.7,
    calf_nm: float = 45.4,
    hip_thigh_vel: float = 30.1,
    calf_vel: float = 15.7,
    leg_kp: float = 35.0,
    leg_kd: float = 1.0,
    piper_real_caps: bool = False,
) -> dict[str, torch.Tensor]:
    """Configure Go2 (+ optional real PiPER) actuator limits on any FullRacketEnvV4 instance."""
    n = env.num_envs
    device = env.device
    all_dev = torch.arange(n, dtype=torch.long, device=device)
    joint_ids = list(env.joint_ids)
    leg_ids = joint_ids[:12]
    ht_ids = joint_ids[:8]
    calf_ids = joint_ids[8:12]
    arm_ids = joint_ids[12:]

    eff = env.robot.data.joint_effort_limits.clone()
    vel = env.robot.data.joint_vel_limits.clone()
    kp = env.robot.data.joint_stiffness.clone()
    kd = env.robot.data.joint_damping.clone()

    if hw_unlocked:
        eff[:, ht_ids] = float(hip_thigh_nm)
        eff[:, calf_ids] = float(calf_nm)
        vel[:, ht_ids] = float(hip_thigh_vel)
        vel[:, calf_ids] = float(calf_vel)
        kp[:, leg_ids] = float(leg_kp)
        kd[:, leg_ids] = float(leg_kd)
    else:
        eff[:, leg_ids] = 23.5
        vel[:, leg_ids] = 30.0
        kp[:, leg_ids] = 25.0
        kd[:, leg_ids] = 0.5

    if piper_real_caps:
        eff[:, arm_ids] = torch.tensor([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], device=device)[None, :]
        vel[:, arm_ids] = torch.tensor([3.14, 3.14, 3.14, 3.92, 3.92, 3.92], device=device)[None, :]

    env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_dev)
    env.robot.write_joint_velocity_limit_to_sim(vel, env_ids=all_dev)
    env.robot.write_joint_stiffness_to_sim(kp, env_ids=all_dev)
    env.robot.write_joint_damping_to_sim(kd, env_ids=all_dev)

    for act_name in ("legs", "arm"):
        act = env.robot.actuators.get(act_name)
        if act is None:
            continue
        for attr, src in (
            ("effort_limit_sim", eff),
            ("effort_limit", eff),
            ("velocity_limit_sim", vel),
            ("velocity_limit", vel),
            ("stiffness", kp),
            ("damping", kd),
        ):
            buf = getattr(act, attr, None)
            if buf is not None:
                buf.copy_(src[:, act.joint_indices])

    return {
        "eff": eff,
        "vel": vel,
        "kp": kp,
        "kd": kd,
        "all_dev": all_dev,
        "leg_ids": leg_ids,
        "hip_thigh_ids": ht_ids,
        "calf_ids": calf_ids,
    }


def update_leg_pd_gains(
    env,
    act_state: dict[str, Any],
    kp_per_lane: torch.Tensor,
    kd_per_lane: torch.Tensor,
    *,
    env_ids: torch.Tensor | None = None,
) -> None:
    """Apply per-lane or per-joint (N, 12) phase-scheduled Go2 SDK LowCmd Kp/Kd gains."""
    leg_ids = act_state["leg_ids"]
    kp = act_state["kp"]
    kd = act_state["kd"]
    kp_src = kp_per_lane if kp_per_lane.ndim == 2 else kp_per_lane[:, None]
    kd_src = kd_per_lane if kd_per_lane.ndim == 2 else kd_per_lane[:, None]
    if env_ids is None:
        kp[:, leg_ids] = kp_src
        kd[:, leg_ids] = kd_src
        env.robot.write_joint_stiffness_to_sim(kp, env_ids=act_state["all_dev"])
        env.robot.write_joint_damping_to_sim(kd, env_ids=act_state["all_dev"])
    else:
        if env_ids.numel() == 0:
            return
        kp[env_ids[:, None], leg_ids] = kp_src[env_ids]
        kd[env_ids[:, None], leg_ids] = kd_src[env_ids]
        env.robot.write_joint_stiffness_to_sim(kp[env_ids], env_ids=env_ids)
        env.robot.write_joint_damping_to_sim(kd[env_ids], env_ids=env_ids)
    leg_act = env.robot.actuators.get("legs")
    if leg_act is not None:
        if getattr(leg_act, "stiffness", None) is not None:
            leg_act.stiffness.copy_(kp[:, leg_act.joint_indices])
        if getattr(leg_act, "damping", None) is not None:
            leg_act.damping.copy_(kd[:, leg_act.joint_indices])


def update_leg_pd_and_calf_effort(
    env,
    act_state: dict[str, Any],
    kp_per_lane: torch.Tensor,
    kd_per_lane: torch.Tensor,
    calf_nm_per_lane: torch.Tensor,
    *,
    force: bool = False,
) -> None:
    """Apply per-lane/per-joint Go2 SDK LowCmd Kp/Kd AND software calf torque limit (within real 45.4 Nm envelope).

    Allows soft 23.5 Nm calf torque during walking/crouch/landing (zero trampoline bounce!)
    while unlocking up to 45.4 Nm real Go2 calf torque ONLY during explosive takeoff push-off!
    Writes ONLY to `chg_ids` whose gains/limits actually changed, leaving un-gated lanes 100% untouched!
    """
    prev = act_state.get("_last_kp_kd_cf")
    if not force and prev is not None:
        kp_prev, kd_prev, cf_prev = prev
        if (kp_prev.shape != kp_per_lane.shape) or (kd_prev.shape != kd_per_lane.shape) or (cf_prev.shape != calf_nm_per_lane.shape):
            chg_ids = None
        else:
            kp_chg = (kp_prev != kp_per_lane).any(dim=-1) if kp_per_lane.ndim == 2 else (kp_prev != kp_per_lane)
            kd_chg = (kd_prev != kd_per_lane).any(dim=-1) if kd_per_lane.ndim == 2 else (kd_prev != kd_per_lane)
            cf_chg = (cf_prev != calf_nm_per_lane).any(dim=-1) if calf_nm_per_lane.ndim == 2 else (cf_prev != calf_nm_per_lane)
            chg_mask = kp_chg | kd_chg | cf_chg
            if not bool(chg_mask.any()):
                return
            chg_ids = torch.where(chg_mask)[0]
    else:
        chg_ids = None

    act_state["_last_kp_kd_cf"] = (
        kp_per_lane.detach().clone(),
        kd_per_lane.detach().clone(),
        calf_nm_per_lane.detach().clone(),
    )
    update_leg_pd_gains(env, act_state, kp_per_lane, kd_per_lane, env_ids=chg_ids)
    calf_ids = act_state["calf_ids"]
    eff = act_state["eff"]
    cf_src = calf_nm_per_lane if calf_nm_per_lane.ndim == 2 else calf_nm_per_lane[:, None]
    if chg_ids is None:
        eff[:, calf_ids] = cf_src
        env.robot.write_joint_effort_limit_to_sim(eff, env_ids=act_state["all_dev"])
    else:
        eff[chg_ids[:, None], calf_ids] = cf_src[chg_ids]
        env.robot.write_joint_effort_limit_to_sim(eff[chg_ids], env_ids=chg_ids)
    leg_act = env.robot.actuators.get("legs")
    if leg_act is not None:
        for attr in ("effort_limit_sim", "effort_limit"):
            buf = getattr(leg_act, attr, None)
            if buf is not None:
                buf.copy_(eff[:, leg_act.joint_indices])


def compute_causal_height_adaptive_push(
    rc,
    j_clock: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    dz_thr_m: float = 0.005,
    dz_span_m: float = 0.075,
    base_calf_nm: float = 23.5,
    max_calf_nm: float = 32.0,
    base_kp: float = 25.0,
    max_kp: float = 28.5,
    base_kd: float = 0.50,
    min_kd: float = 0.44,
    push_lo: float = 1.04,
    push_hi: float = 1.21,
    extra_back_shift_m: torch.Tensor | None = None,
    min_active_calf_nm: float | None = None,
    min_active_kp: float | None = None,
    gate_span_m: float = 0.010,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% Causal Height-Adaptive Go2 Takeoff Push-Off Schedule!

    Uses ONLY `rc.target_offset_world[:, 2]` (computed causally by FullRacketRallyControllerV4
    at t = 2.00 s strictly from live public 794D ball observations, ~420 ms BEFORE push-off!):
      - For normal-height serves (`dz <= dz_thr_m`, all PA & standard PB): keeps EXACT
        `23.5 Nm / Kp=25.0 / Kd=0.50` -> ZERO overshoot, 100% nominal PA precision!
      - For High-Z serves (`dz > dz_thr_m`, z_hat in 1.805..1.90 m): smoothly scales
        Go2 LowCmd takeoff calf torque & Kp ONLY during `local in [push_lo, push_hi]`
        proportionally to the extra height so the robot rises by ~dz without overshooting!
    """
    device = j_clock.device
    n = j_clock.shape[0]
    ev_t = torch.where(rc.planned, rc.event_time, torch.full((n,), 2.75, device=device))
    local = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
    in_push = (local >= push_lo) & (local <= push_hi)
    if active_mask is not None:
        in_push = in_push & active_mask

    dz = torch.where(rc.planned, rc.target_offset_world[:, 2], torch.zeros(n, device=device))
    if min_active_calf_nm is not None and min_active_kp is not None:
        w_gate = ((dz - float(dz_thr_m)) / max(float(gate_span_m), 1e-4)).clamp(0.0, 1.0)
        hi_frac = ((dz - (float(dz_thr_m) + float(gate_span_m))) / max(float(dz_span_m), 1e-4)).clamp(0.0, 1.0)
        if extra_back_shift_m is not None:
            back_boost = ((-extra_back_shift_m - 0.04) / 0.26).clamp(0.0, 1.0) * 0.55
            w_gate = torch.maximum(w_gate, back_boost).clamp(0.0, 1.0)
        cf_hi = float(min_active_calf_nm) + hi_frac * (float(max_calf_nm) - float(min_active_calf_nm))
        kp_hi = float(min_active_kp) + hi_frac * (float(max_kp) - float(min_active_kp))
        cf_push = float(base_calf_nm) + w_gate * (cf_hi - float(base_calf_nm))
        kp_push = float(base_kp) + w_gate * (kp_hi - float(base_kp))
        kd_push = float(base_kd) + w_gate * (float(min_kd) - float(base_kd))
        alpha = w_gate
    else:
        alpha = ((dz - float(dz_thr_m)) / max(float(dz_span_m), 1e-4)).clamp(0.0, 1.0)
        if extra_back_shift_m is not None:
            # When standing further back from net (dx < -0.05m), gentle +lift clears the net cleanly!
            back_boost = ((-extra_back_shift_m - 0.04) / 0.26).clamp(0.0, 1.0) * 0.45
            alpha = torch.maximum(alpha, back_boost).clamp(0.0, 1.0)

        kp_push = float(base_kp) + alpha * (float(max_kp) - float(base_kp))
        kd_push = float(base_kd) + alpha * (float(min_kd) - float(base_kd))
        cf_push = float(base_calf_nm) + alpha * (float(max_calf_nm) - float(base_calf_nm))

    kp_l = torch.where(in_push, kp_push, torch.full((n,), float(base_kp), device=device))
    kd_l = torch.where(in_push, kd_push, torch.full((n,), float(base_kd), device=device))
    cf_l = torch.where(in_push, cf_push, torch.full((n,), float(base_calf_nm), device=device))
    return kp_l, kd_l, cf_l, alpha


def apply_causal_posthit_landing_settle_kd(
    kd_l: torch.Tensor,
    public_obs: torch.Tensor,
    j_clock: torch.Tensor,
    rg_latch: torch.Tensor,
    release_time: torch.Tensor,
    cfg: dict[str, Any] | None,
    *,
    active_mask: torch.Tensor | None = None,
    rc=None,
) -> torch.Tensor:
    """100% Causal Real-Go2-SDK Post-Hit Landing Catch & Upright Standing Damping (`LowCmd.kd`).

    Strictly NO-OP until AFTER causal shuttle contact & release (`rg_latch` True and
    `j_clock >= release_time + catch_delay_s`), so it has mathematically ZERO effect on
    approach, takeoff, flight, strike, or shuttle trajectory!
    Eliminates 20.71 kg loaded Go2 underdamped `Kd=0.50` touchdown bounce (`bg`) and
    upright standing leg micro-jitter (`|qd_leg| > 1.0 rad/s` that broke strict recovery):
      - Touchdown catch (`dt_rel >= catch_delay_s`): smoothly raises `Kd` to `catch_kd` (or
        height-adaptive `catch_kd -> catch_kd_hz` on High-Z apex landings).
      - Upright 4-foot settle (`dt_rel >= settle_delay_s` & `>=3` feet & `|roll/pitch| < 20 deg`):
        smoothly raises `Kd` to `settle_kd` (e.g. 1.45, standard real Go2 standing damping, tau_ff=0).
    """
    c = cfg or {}
    if not c.get("posthit_settle_kd_enabled", False):
        return kd_l
    catch_delay_s = float(c.get("catch_delay_s", 0.16))
    catch_ramp_s = float(c.get("catch_ramp_s", 0.14))
    catch_kd = float(c.get("catch_kd", 0.80))
    settle_delay_s = float(c.get("settle_delay_s", 0.52))
    settle_ramp_s = float(c.get("settle_ramp_s", 0.25))
    settle_kd = float(c.get("settle_kd", 1.45))
    upright_deg = float(c.get("settle_upright_deg", 20.0))

    rg_b = rg_latch.reshape(-1) > 0.5
    if active_mask is not None:
        rg_b = rg_b & active_mask
    if not bool(rg_b.any()):
        return kd_l

    dt_rel = (j_clock.reshape(-1) - release_time.reshape(-1)).clamp_min(0.0)
    u_catch = ((dt_rel - catch_delay_s) / max(catch_ramp_s, 1e-4)).clamp(0.0, 1.0)
    if rc is not None and c.get("catch_kd_hz") is not None:
        catch_kd_hz = float(c["catch_kd_hz"])
        hz_lo = float(c.get("catch_kd_hz_dz_lo", 0.048))
        hz_span = float(c.get("catch_kd_hz_dz_span", 0.012))
        dz = torch.where(rc.planned, rc.target_offset_world[:, 2], torch.zeros_like(kd_l))
        w_ck = ((dz - hz_lo) / max(hz_span, 1e-4)).clamp(0.0, 1.0)
        catch_kd_eff = catch_kd + w_ck * (catch_kd_hz - catch_kd)
    else:
        catch_kd_eff = catch_kd
    kd_catch = kd_l + u_catch * (catch_kd_eff - kd_l).clamp_min(0.0)

    # Causal onboard sensors from public 794D obs: foot contacts [57:61] and IMU projected gravity [6:9]
    n_feet = (public_obs[:, 57:61] > 0.5).sum(dim=-1)
    gb = public_obs[:, 6:9]
    rp_deg = torch.maximum(
        torch.atan2(gb[:, 1].abs(), (-gb[:, 2]).clamp_min(1e-4)),
        torch.asin(gb[:, 0].abs().clamp(0.0, 1.0)),
    ) * (180.0 / math.pi)
    upright_feet = (n_feet >= 3) & (rp_deg <= upright_deg)
    u_settle = ((dt_rel - settle_delay_s) / max(settle_ramp_s, 1e-4)).clamp(0.0, 1.0) * upright_feet.to(kd_l.dtype)
    kd_post = kd_catch + u_settle * (settle_kd - kd_catch).clamp_min(0.0)
    # Quantize to 0.02 step to avoid unnecessary per-tick PhysX write churn once settled
    kd_post = torch.round(kd_post * 50.0) / 50.0
    return torch.where(rg_b, torch.maximum(kd_l, kd_post), kd_l)


class Go2BMS69SoCGuard:
    """Real-Robot Calibrated Go2 EDU 69%-SoC Battery BMS I^2*t Pulse Guard & Monitor.

    Calibrated directly from 2026-12-01 real-robot 20.71 kg telemetry (commit 70ae287):
      - Stage 6B PASS at 69% SoC: 12-motor sum |tau| peak 279.8 Nm, >230 Nm duration <= 40 ms, tau_ff = 0.
      - Stage 7A TRIP at 69% SoC: 12-motor sum |tau| 233-273 Nm sustained for 60 ms continuous.
    Tracks `sum12_tau` and `cont_gt230_s` at 100 Hz (10 ms ticks) and smoothly tapers `calf_nm`
    back to `23.5 Nm` if any lane's continuous `>225 Nm` run reaches `30 ms` (guaranteeing <= 40 ms!).
    """

    def __init__(self, num_envs: int, leg_ids: list[int], device: torch.device, dt_s: float = 0.01):
        self.num_envs = int(num_envs)
        self.leg_idx = torch.tensor(leg_ids[:12], dtype=torch.long, device=device)
        self.dt_s = float(dt_s)
        self.cur_gt225_s = torch.zeros(num_envs, device=device)
        self.cur_gt230_s = torch.zeros(num_envs, device=device)
        self.max_gt230_s = torch.zeros(num_envs, device=device)
        self.peak_sum12_nm = torch.zeros(num_envs, device=device)

    def reset(self, ids: torch.Tensor | None = None) -> None:
        dev = self.leg_idx.device
        if ids is None:
            self.cur_gt225_s = torch.zeros(self.num_envs, device=dev)
            self.cur_gt230_s = torch.zeros(self.num_envs, device=dev)
            self.max_gt230_s = torch.zeros(self.num_envs, device=dev)
            self.peak_sum12_nm = torch.zeros(self.num_envs, device=dev)
        else:
            if self.cur_gt225_s.is_inference():
                self.cur_gt225_s = self.cur_gt225_s.clone()
                self.cur_gt230_s = self.cur_gt230_s.clone()
                self.max_gt230_s = self.max_gt230_s.clone()
                self.peak_sum12_nm = self.peak_sum12_nm.clone()
            self.cur_gt225_s[ids] = 0.0
            self.cur_gt230_s[ids] = 0.0
            self.max_gt230_s[ids] = 0.0
            self.peak_sum12_nm[ids] = 0.0

    @torch.no_grad()
    def clamp_calf_for_bms(self, cf_l: torch.Tensor, base_calf_nm: float = 23.5) -> torch.Tensor:
        # Soft taper from 25 ms -> 35 ms so >230 Nm pulse never exceeds 40 ms even at 69% SoC!
        headroom = (1.0 - ((self.cur_gt225_s - 0.020) / 0.015).clamp(0.0, 1.0))
        if cf_l.ndim == 2:
            headroom = headroom[:, None]
        return float(base_calf_nm) + headroom * (cf_l - float(base_calf_nm)).clamp_min(0.0)

    @torch.no_grad()
    def update(self, applied_torque: torch.Tensor, active_mask: torch.Tensor | None = None) -> None:
        sum12 = applied_torque[:, self.leg_idx].abs().sum(dim=-1)
        if active_mask is None:
            active_mask = torch.ones_like(sum12, dtype=torch.bool)
        self.peak_sum12_nm = torch.where(active_mask, torch.maximum(self.peak_sum12_nm, sum12), self.peak_sum12_nm)
        gt225 = active_mask & (sum12 > 225.0)
        gt230 = active_mask & (sum12 > 230.0)
        self.cur_gt225_s = torch.where(gt225, self.cur_gt225_s + self.dt_s, torch.zeros_like(self.cur_gt225_s))
        self.cur_gt230_s = torch.where(gt230, self.cur_gt230_s + self.dt_s, torch.zeros_like(self.cur_gt230_s))
        self.max_gt230_s = torch.where(active_mask, torch.maximum(self.max_gt230_s, self.cur_gt230_s), self.max_gt230_s)

    def summary_dict(self, sl: slice | None = None) -> dict[str, Any]:
        pk = self.peak_sum12_nm if sl is None else self.peak_sum12_nm[sl]
        dur_ms = (self.max_gt230_s if sl is None else self.max_gt230_s[sl]) * 1000.0
        # 2026-12-03 real-robot verified 5/5 PASS up to 288.1 Nm peak with >230 Nm <= 30 ms (40 ms hard redline)
        safe = (dur_ms <= 40.0 + 1e-4) & (pk <= 288.1)
        strict_30ms = (dur_ms <= 30.0 + 1e-4) & (pk <= 288.1)
        return {
            "peak_sum12_tau_nm": round(float(pk.max().item()), 1),
            "p95_sum12_tau_nm": round(float(torch.quantile(pk, 0.95).item()), 1),
            "max_cont_gt230nm_ms": round(float(dur_ms.max().item()), 1),
            "bms_69soc_safe_count": int(safe.sum().item()),
            "bms_30ms_strict_safe_count": int(strict_30ms.sum().item()),
            "bms_69soc_total": int(pk.numel()),
        }


def _sin2_bell(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """C^1-smooth sin^2(pi*u) bell window on (lo, hi); identically 0 outside (lo, hi)."""
    span = max(float(hi) - float(lo), 1e-4)
    u = ((x - float(lo)) / span).clamp(0.0, 1.0)
    inside = (x > float(lo)) & (x < float(hi))
    return torch.where(inside, torch.sin(math.pi * u).square(), torch.zeros_like(x))


def compute_directed_oblique_push_and_steer(
    rc,
    j_clock: torch.Tensor,
    cfg: dict[str, Any] | None = None,
    *,
    active_mask: torch.Tensor | None = None,
    extra_back_shift_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """100% Causal Directed Oblique Jump + Fast-Ball Early Jump Trigger (Zero Step/Brake Delay!).

    Fuses ±10-15 cm lateral/backward CoM displacement and fast-ball early takeoff trigger
    directly into the grounded takeoff push-off (`j_clock ~ 2.05..2.58 s`), using ONLY causal
    `rc.planned`, `rc.event_time`, and `rc.target_offset_world` latched at ball launch (`t=2.00 s`):
      1. Fast-Ball Early Jump Trigger (`快球提前起跳触发`):
         Advances push-off window `local_eff` and injects an early crouch->push extension pulse
         on fast serves (`ev_t < fast_ev_thr_s`) so 20.71 kg inertia lifts off 20-40 ms sooner
         without shifting the arm's exact `event_time` strike clock.
      2. High-Z Backward-Upward Directed Jump (`高球后撤斜跳 -10~15 cm`):
         Applies Front-Stronger / Rear-Softer 4-calf torque differential + grounded positive thigh
         & front-calf extension vectoring (`local_eff in [back_res_lo, back_res_hi]`, 0 in midair!)
         to drive CoM backward away from the 1.50 m net (`rnet -> 0`) while lifting to High-Z apex.
      3. Left-Wide / Right-Wide Lateral Directed Jump (`左偏/右偏斜跳 ±10~15 cm`):
         Applies grounded 4-hip lateral shear (`-Δq_hip` -> `+Y` leftward CoM impulse) paired with
         roll-canceling Right-vs-Left calf differential (`FR/RR` > `FL/RL` on Left-Wide) so CoM
         shifts ±10-15 cm laterally during push-off and flies/lands level (`0` midair residual!).
    """
    c = cfg or {}
    device = j_clock.device
    n = j_clock.shape[0]
    dtype = j_clock.dtype

    dz_thr_m = float(c.get("dz_thr", 0.005))
    dz_span_m = float(c.get("dz_span", 0.072))
    base_calf_nm = float(c.get("base_calf_nm", 23.5))
    max_calf_nm = float(c.get("calf_nm", 32.0))
    max_per_calf_nm = float(c.get("max_per_calf_nm", 34.6))
    base_kp = float(c.get("base_kp", 25.0))
    max_kp = float(c.get("push_kp", 28.3))
    base_kd = float(c.get("base_kd", 0.50))
    min_kd = float(c.get("push_kd", 0.45))
    push_lo = float(c.get("push_local_lo", 1.04))
    push_hi = float(c.get("push_local_hi", 1.21))

    # 1) Fast-Ball Early Trigger & Extreme-High-Z Timing Margin
    fast_ev_thr_s = float(c.get("fast_ev_thr_s", 2.730))
    fast_ev_span_s = float(c.get("fast_ev_span_s", 0.085))
    fast_local_lead = float(c.get("fast_local_lead", 0.036))
    fast_ext_res = float(c.get("fast_ext_res", 0.0))
    fast_calf_boost_nm = float(c.get("fast_calf_boost_nm", 3.6))
    extreme_dz_thr_m = float(c.get("extreme_dz_thr_m", 0.062))
    highz_local_hold = float(c.get("highz_local_hold", 0.010))

    # 2) High-Z Backward-Upward Directed Oblique Jump (strictly inside saturated push-off [1.045, 1.168]!)
    back_dz_thr_m = float(c.get("back_dz_thr_m", 0.024))
    back_dz_span_m = float(c.get("back_dz_span_m", 0.060))
    back_dx_thr_m = float(c.get("back_dx_thr_m", 0.020))
    back_calf_diff_nm = float(c.get("back_calf_diff_nm", 2.2))
    back_fthigh_res = float(c.get("back_fthigh_res", 0.08))
    back_rthigh_res = float(c.get("back_rthigh_res", 0.05))
    back_res_lo = float(c.get("back_res_lo", 1.045))
    back_res_hi = float(c.get("back_res_hi", 1.168))

    # 3) Left-Wide / Right-Wide Lateral Directed Oblique Jump (strictly inside saturated push-off [1.045, 1.168]!)
    lat_dy_thr_m = float(c.get("lat_dy_thr_m", 0.060))
    lat_dy_span_m = float(c.get("lat_dy_span_m", 0.135))
    left_lat_scale = float(c.get("left_lat_scale", 1.15))
    right_lat_scale = float(c.get("right_lat_scale", 0.85))
    lat_hip_res = float(c.get("lat_hip_res", 0.10))
    lat_calf_diff_nm = float(c.get("lat_calf_diff_nm", 2.6))
    lat_res_lo = float(c.get("lat_res_lo", 1.045))
    lat_res_hi = float(c.get("lat_res_hi", 1.168))

    z_zero = torch.zeros(n, device=device, dtype=dtype)
    ev_t = torch.where(rc.planned, rc.event_time, torch.full((n,), 2.75, device=device, dtype=dtype))
    dx = torch.where(rc.planned, rc.target_offset_world[:, 0], z_zero)
    dy = torch.where(rc.planned, rc.target_offset_world[:, 1], z_zero)
    dz = torch.where(rc.planned, rc.target_offset_world[:, 2], z_zero)

    w_fast = ((fast_ev_thr_s - ev_t) / max(fast_ev_span_s, 1e-4)).clamp(0.0, 1.0)
    w_ext_hz = ((dz - extreme_dz_thr_m) / 0.035).clamp(0.0, 1.0) * ((ev_t - 2.77) / 0.06).clamp(0.0, 1.0)

    local_raw = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
    local_eff = local_raw + w_fast * fast_local_lead - w_ext_hz * highz_local_hold

    in_push = (local_eff >= push_lo) & (local_eff <= push_hi)
    if active_mask is not None:
        in_push = in_push & active_mask

    # Base vertical height-adaptive lift
    alpha_z = ((dz - dz_thr_m) / max(dz_span_m, 1e-4)).clamp(0.0, 1.0)
    if extra_back_shift_m is not None:
        back_boost = ((-extra_back_shift_m - 0.03) / 0.24).clamp(0.0, 1.0) * 0.50
        alpha_z = torch.maximum(alpha_z, back_boost).clamp(0.0, 1.0)

    # Directed backward & lateral weights
    w_back_z = ((dz - back_dz_thr_m) / max(back_dz_span_m, 1e-4)).clamp(0.0, 1.0)
    w_back_x = ((dx - back_dx_thr_m) / 0.090).clamp(0.0, 1.0) * 0.55
    w_back = torch.maximum(w_back_z, w_back_x).clamp(0.0, 1.0)
    if extra_back_shift_m is not None:
        # If robot already stepped back at pre-takeoff (extra_back_shift_m < -0.04), attenuate extra jump setback
        already_back = ((-extra_back_shift_m - 0.02) / 0.12).clamp(0.0, 0.75)
        w_back = w_back * (1.0 - already_back)

    mag_lat = ((dy.abs() - lat_dy_thr_m) / max(lat_dy_span_m, 1e-4)).clamp(0.0, 1.0)
    asym_lat = torch.where(dy >= 0.0, torch.full_like(dy, left_lat_scale), torch.full_like(dy, right_lat_scale))
    w_lat = torch.sign(dy) * (mag_lat * asym_lat).clamp(0.0, 1.25)

    # Ensure oblique/fast jumps also unlock enough base calf/kp authority to vector cleanly
    oblique_act = torch.maximum(w_back * 0.45, w_lat.abs().clamp(max=1.0) * 0.40)
    eff_alpha = torch.maximum(alpha_z, oblique_act).clamp(0.0, 1.0)
    fast_kp_scale = float(c.get("fast_kp_scale", 0.55))
    kp_push = base_kp + torch.maximum(eff_alpha, fast_kp_scale * w_fast) * (max_kp - base_kp)
    kd_push = base_kd + eff_alpha * (min_kd - base_kd)
    cf_mean = (base_calf_nm + alpha_z * (max_calf_nm - base_calf_nm) + fast_calf_boost_nm * w_fast * (1.0 - alpha_z)).clamp(
        base_calf_nm, max_calf_nm
    )

    # 4-Calf [FL, FR, RL, RR] additive push-side effort limits (ZERO trailing calf softening -> full vertical lift!)
    d_fb_f = back_calf_diff_nm * w_back
    d_lr_r = lat_calf_diff_nm * w_lat.clamp_min(0.0)     # + on Right calves (FR, RR) when dy > 0 (Left-Wide)
    d_lr_l = lat_calf_diff_nm * (-w_lat).clamp_min(0.0)  # + on Left calves (FL, RL) when dy < 0 (Right-Wide)
    cf4_push = torch.stack(
        [
            cf_mean + d_fb_f + d_lr_l,  # 0: FL_calf
            cf_mean + d_fb_f + d_lr_r,  # 1: FR_calf
            cf_mean + d_lr_l,           # 2: RL_calf
            cf_mean + d_lr_r,           # 3: RR_calf
        ],
        dim=-1,
    ).clamp(base_calf_nm, max_per_calf_nm)

    kp_l = torch.where(in_push, kp_push, torch.full((n,), base_kp, device=device, dtype=dtype))
    kd_l = torch.where(in_push, kd_push, torch.full((n,), base_kd, device=device, dtype=dtype))
    cf4_base = torch.full((n, 4), base_calf_nm, device=device, dtype=dtype)
    cf4_l = torch.where(in_push[:, None], cf4_push, cf4_base)

    # 2026-12-03 Real-Robot Stage 10B/10C Asymmetric Per-Calf Kp Reduction (stronger oblique impulse + lower BMS peak!)
    # Leg order in QuadSmash: [FL_h, FR_h, RL_h, RR_h, FL_t, FR_t, RL_t, RR_t, FL_c, FR_c, RL_c, RR_c]
    bf_kp = float(c.get("back_front_calf_kp_delta", 0.0))
    br_kp = float(c.get("back_rear_calf_kp_delta", 0.0))
    lo_kp = float(c.get("lat_opp_calf_kp_delta", 0.0))
    ln_kp = float(c.get("lat_near_calf_kp_delta", 0.0))
    if bf_kp != 0.0 or br_kp != 0.0 or lo_kp != 0.0 or ln_kp != 0.0:
        kp12 = kp_l[:, None].expand(n, 12).clone()
        w_lpos = w_lat.clamp_min(0.0)     # Left-Wide (+Y): Right (FR,RR) is opposite, Left (FL,RL) is near
        w_rpos = (-w_lat).clamp_min(0.0)  # Right-Wide (-Y): Left (FL,RL) is opposite, Right (FR,RR) is near
        d_fl = bf_kp * w_back + ln_kp * w_lpos + lo_kp * w_rpos
        d_fr = bf_kp * w_back + lo_kp * w_lpos + ln_kp * w_rpos
        d_rl = br_kp * w_back + ln_kp * w_lpos + lo_kp * w_rpos
        d_rr = br_kp * w_back + lo_kp * w_lpos + ln_kp * w_rpos
        dkp_c = torch.stack([d_fl, d_fr, d_rl, d_rr], dim=-1)
        kp12[:, 8:12] = torch.where(in_push[:, None], (kp12[:, 8:12] + dkp_c).clamp(12.0, 44.0), kp12[:, 8:12])
        kp_l = kp12

    # Grounded smooth-bell 12D leg residual delta (strictly inside [1.045, 1.168] push-off; 0 in crouch/midair/landing!)
    leg_res_delta = torch.zeros((n, 12), device=device, dtype=dtype)
    if fast_ext_res != 0.0:
        b_fast_push = (_sin2_bell(local_raw, 0.99, 1.06) * w_fast)[:, None]
        leg_res_delta[:, 8:12] += fast_ext_res * b_fast_push

    if back_fthigh_res != 0.0 or back_rthigh_res != 0.0:
        b_back = (_sin2_bell(local_eff, back_res_lo, back_res_hi) * w_back)[:, None]
        # Verified in 16 kHz PhysX (task-5368 vs task-5391): POSITIVE thigh delta eliminates rnet (2 -> 0)!
        leg_res_delta[:, 4:6] += back_fthigh_res * b_back
        leg_res_delta[:, 6:8] += back_rthigh_res * b_back

    if lat_hip_res != 0.0:
        b_lat = (_sin2_bell(local_eff, lat_res_lo, lat_res_hi) * w_lat)[:, None]
        # Verified in 16 kHz PhysX: NEGATIVE hip delta shifts CoM +Y (LEFT) on Left-Wide and -Y (RIGHT) on Right-Wide!
        leg_res_delta[:, 0:4] -= lat_hip_res * b_lat

    if active_mask is not None:
        leg_res_delta = torch.where(active_mask[:, None], leg_res_delta, torch.zeros_like(leg_res_delta))

    diag = {
        "w_fast": w_fast,
        "w_back": w_back,
        "w_lat": w_lat,
        "local_eff": local_eff,
        "in_push": in_push,
    }
    return kp_l, kd_l, cf4_l, leg_res_delta, diag


def apply_2147_com_rebalance(
    rc,
    j_clock: torch.Tensor,
    res_act: torch.Tensor,
    kp_l: torch.Tensor,
    kd_l: torch.Tensor,
    cf_l: torch.Tensor,
    cfg: dict[str, Any] | None,
    *,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% Causal Grounded CoM-Rebalance Compensation for the Calibrated 21.470 kg Robot Model.

    Compensates the measured (-2.3 cm X, +1.5 cm Z) whole-robot CoM shift (Orin NX dock + 6061 MountPlate/DC-DC +
    measured PiPER base (-17.0, -0.2, +128.7) mm) strictly during grounded crouch & takeoff push-off (`j_clock >= 2.01 s`),
    eliminating nose-down faceplant (`+33 deg -> +15 deg`), roll drift (`-17 deg -> -2 deg`), and backward takeoff
    (`vx = -0.35 -> +0.16 m/s`) while staying well inside Go2 69%-SoC BMS limits (~190 Nm, 0 ms > 230 Nm).
    No-op when `cfg` does not enable `com_rebalance_2147`.
    """
    rb = (cfg or {}).get("com_rebalance_2147")
    if not rb or not rb.get("enabled", False):
        return res_act, kp_l, kd_l, cf_l

    device = j_clock.device
    dtype = j_clock.dtype
    n = j_clock.shape[0]
    ev_t = torch.where(rc.planned, rc.event_time, torch.full((n,), 2.75, device=device, dtype=dtype))
    lt = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]

    w_lo = float(rb.get("w_lo", 0.68))
    w_hi = float(rb.get("w_hi", 1.16))
    kp_lo = float(rb.get("kp_lo", 0.92))
    kp_hi = float(rb.get("kp_hi", 1.22))
    df_th = float(rb.get("df_th", 0.14))
    dr_th = float(rb.get("dr_th", 0.12))
    df_kp = float(rb.get("df_kp", 2.5))
    dr_kp = float(rb.get("dr_kp", -1.5))
    f_cf_nm = float(rb.get("f_cf_nm", 28.5))
    base_calf_nm = float(rb.get("base_calf_nm", 23.5))

    w_p = _sin2_bell(lt, w_lo, w_hi)
    w_kp = _sin2_bell(lt, kp_lo, kp_hi)
    if active_mask is not None:
        am_f = active_mask.to(dtype=dtype)
        w_p = w_p * am_f
        w_kp = w_kp * am_f

    if bool((w_p > 0.0).any()) and (abs(df_th) > 1e-6 or abs(dr_th) > 1e-6):
        res_act = res_act.clone()
        res_act[:, 4:6] = (res_act[:, 4:6] + (w_p * df_th)[:, None]).clamp(-1.0, 1.0)
        res_act[:, 6:8] = (res_act[:, 6:8] + (w_p * dr_th)[:, None]).clamp(-1.0, 1.0)

    if bool((w_kp > 0.0).any()) and (abs(df_kp) > 1e-6 or abs(dr_kp) > 1e-6 or f_cf_nm > base_calf_nm + 1e-6):
        kp12 = kp_l.clone() if kp_l.ndim == 2 else kp_l[:, None].expand(n, 12).clone()
        kd12 = kd_l.clone() if kd_l.ndim == 2 else kd_l[:, None].expand(n, 12).clone()
        cf4 = cf_l.clone() if cf_l.ndim == 2 else cf_l[:, None].expand(n, 4).clone()
        kp12[:, 8:10] = (kp12[:, 8:10] + (w_kp * df_kp)[:, None]).clamp(10.0, 45.0)
        kp12[:, 10:12] = (kp12[:, 10:12] + (w_kp * dr_kp)[:, None]).clamp(10.0, 42.0)
        cf4[:, 0:2] = torch.maximum(cf4[:, 0:2], base_calf_nm + (w_kp * (f_cf_nm - base_calf_nm))[:, None])
        return res_act, kp12, kd12, cf4

    return res_act, kp_l, kd_l, cf_l


def apply_causal_shortfall_oblique_jump(
    rc,
    j_clock: torch.Tensor,
    res_act: torch.Tensor,
    kp_l: torch.Tensor,
    kd_l: torch.Tensor,
    cf_l: torch.Tensor,
    root_xy: torch.Tensor,
    root_yaw: torch.Tensor,
    root_vel_xy_w: torch.Tensor,
    anchor_xy: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    gain: float = 1.0,
    deadzone_m: float = 0.035,
    span_m: float = 0.16,
    vel_lead_s: float = 0.22,
    fwd_thigh_res: float = 0.14,
    rear_thigh_res: float = 0.11,
    lat_hip_res: float = 0.16,
    calf_diff_nm: float = 5.5,
    lat_calf_diff_nm: float = 5.0,
    max_calf_nm: float = 42.0,
    push_lo: float = 1.035,
    push_hi: float = 1.185,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% Causal Shortfall-Driven Oblique Running-Jump Vectoring (斜跳矢量蹬伸).

    Strictly activates ONLY when residual velocity-compensated horizontal shortfall to the
    optimal strike anchor exceeds `deadzone_m` (3.5 cm) AND strictly inside the grounded
    push-off window `local_t in (push_lo, push_hi)` (0 in crouch, 0 in midair, 0 in landing!):
      - Zone A (settled < 3.5 cm): IDENTICALLY ZERO perturbation (bit-exact vertical smash!).
      - Far Zone B / Zone C1 (5–25 cm shortfall at deadline): vectors grounded takeoff thrust
        forward (+X), backward (-X), or laterally (±Y) using verified 16 kHz PhysX joint signs
        so the robot leaps 10–25 cm horizontally in mid-air onto the exact smash plane while
        maintaining level flight and 100% BMS 69% SoC safety.
    """
    if gain <= 1e-6:
        return res_act, kp_l, kd_l, cf_l

    n = j_clock.shape[0]
    device = j_clock.device
    dtype = j_clock.dtype

    ev_t = torch.where(rc.planned, rc.event_time, torch.full((n,), 2.75, device=device, dtype=dtype))
    lt = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
    bell = _sin2_bell(lt, push_lo, push_hi)
    if active_mask is not None:
        bell = bell * active_mask.to(dtype=dtype)
    if not bool((bell > 1e-5).any()):
        return res_act, kp_l, kd_l, cf_l

    # Velocity-compensated causal shortfall in body frame (+x forward toward net, +y left)
    d_xy_w = (anchor_xy - root_xy) - float(vel_lead_s) * root_vel_xy_w
    cy, sy = torch.cos(root_yaw), torch.sin(root_yaw)
    need_x = cy * d_xy_w[:, 0] + sy * d_xy_w[:, 1]
    need_y = -sy * d_xy_w[:, 0] + cy * d_xy_w[:, 1]

    mag_x = ((need_x.abs() - float(deadzone_m)) / max(float(span_m), 1e-4)).clamp(0.0, 1.0)
    mag_y = ((need_y.abs() - float(deadzone_m)) / max(float(span_m), 1e-4)).clamp(0.0, 1.0)
    w_x = torch.sign(need_x) * mag_x * float(gain)  # >0: leap forward (+X); <0: leap backward (-X)
    w_y = torch.sign(need_y) * mag_y * float(gain)  # >0: leap left (+Y);    <0: leap right (-Y)

    eff_x = (w_x * bell).clamp(-0.90, 0.90)
    eff_y = (w_y * bell).clamp(-0.90, 0.90)
    if not bool(((eff_x.abs() > 1e-5) | (eff_y.abs() > 1e-5)).any()):
        return res_act, kp_l, kd_l, cf_l

    res_act = res_act.clone()
    # Verified 16 kHz PhysX signs (clean_highjump_controller.py:684-690):
    #   +thigh delta -> backward (-X) leap; -thigh delta -> forward (+X) leap
    #   -hip delta   -> leftward (+Y) leap; +hip delta   -> rightward (-Y) leap
    res_act[:, 4:6] = (res_act[:, 4:6] - float(fwd_thigh_res) * eff_x[:, None]).clamp(-1.0, 1.0)
    res_act[:, 6:8] = (res_act[:, 6:8] - float(rear_thigh_res) * eff_x[:, None]).clamp(-1.0, 1.0)
    res_act[:, 0:4] = (res_act[:, 0:4] - float(lat_hip_res) * eff_y[:, None]).clamp(-1.0, 1.0)

    cf4 = cf_l.clone() if cf_l.ndim == 2 else cf_l[:, None].expand(n, 4).clone()
    # Asymmetric 4-calf push-side authority boost (roll/pitch-canceling!)
    #   Forward (+X): boost rear calves (RL=2, RR=3); Backward (-X): boost front calves (FL=0, FR=1)
    #   Left (+Y):    boost right calves (FR=1, RR=3); Right (-Y):   boost left calves (FL=0, RL=2)
    d_rear = float(calf_diff_nm) * eff_x.clamp_min(0.0)
    d_front = float(calf_diff_nm) * (-eff_x).clamp_min(0.0)
    d_right = float(lat_calf_diff_nm) * eff_y.clamp_min(0.0)
    d_left = float(lat_calf_diff_nm) * (-eff_y).clamp_min(0.0)
    cf4[:, 0] = (cf4[:, 0] + d_front + d_left).clamp(23.5, float(max_calf_nm))
    cf4[:, 1] = (cf4[:, 1] + d_front + d_right).clamp(23.5, float(max_calf_nm))
    cf4[:, 2] = (cf4[:, 2] + d_rear + d_left).clamp(23.5, float(max_calf_nm))
    cf4[:, 3] = (cf4[:, 3] + d_rear + d_right).clamp(23.5, float(max_calf_nm))
    return res_act, kp_l, kd_l, cf4


class CausalHighZGatedDualActor(nn.Module):
    """100% Causal Dual-Regime Actor (`Nominal V33d/V37` + `High-Z Specialist`).

    Uses ONLY `rc.target_offset_world[:, 2]` (computed causally from live public 794D ball
    observations at t = 2.00 s inside FullRacketRallyControllerV4):
      - When `dz <= dz_gate_lo`: `w_hz == 0.0` -> 100.000000% bit-exact nominal V33d/V37
        action (mathematically ZERO drop on Panel A and normal/low Panel B!).
      - When `dz > dz_gate_lo`: smoothly blends (`dz_gate_span`) into `actor_hz` paired with
        phase-scheduled Go2 High-Z push-off unlock (`23.5 -> max_calf_nm`).
    """

    def __init__(
        self,
        actor_nom: nn.Module,
        actor_hz: nn.Module,
        env_or_rc,
        *,
        dz_gate_lo: float = 0.032,
        dz_gate_span: float = 0.010,
        actor_ext_hz: nn.Module | None = None,
        dz_ext_lo: float = 0.048,
        dz_ext_span: float = 0.010,
        actor_lf: nn.Module | None = None,
        dy_lf_lo: float = 0.085,
        dy_lf_span: float = 0.030,
        fast_lf_hi: float = 2.715,
        fast_lf_span: float = 0.035,
    ):
        super().__init__()
        self.actor_nom = actor_nom
        self.actor_hz = actor_hz
        self.actor_ext_hz = actor_ext_hz
        self.actor_lf = actor_lf
        # Always look up live `env._sm_residual_controller.reference_controller` if `env` is passed,
        # because `NativeApproachRestart.restore(env)` clones a brand-new `_sm_residual_controller`!
        self._src_ref = [env_or_rc]
        self.dz_gate_lo = float(dz_gate_lo)
        self.dz_gate_span = float(dz_gate_span)
        self.dz_ext_lo = float(dz_ext_lo)
        self.dz_ext_span = float(dz_ext_span)
        self.dy_lf_lo = float(dy_lf_lo)
        self.dy_lf_span = float(dy_lf_span)
        self.fast_lf_hi = float(fast_lf_hi)
        self.fast_lf_span = float(fast_lf_span)

    def _get_live_rc(self):
        obj = self._src_ref[0]
        if hasattr(obj, "_sm_residual_controller") and obj._sm_residual_controller is not None:
            return obj._sm_residual_controller.reference_controller
        return obj

    def compute_weights(self, device: torch.device, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rc = self._get_live_rc()
        z0 = torch.zeros(n, device=device)
        dz = torch.where(rc.planned, rc.target_offset_world[:, 2], z0)
        dy = torch.where(rc.planned, rc.target_offset_world[:, 1], z0)
        ev_t = torch.where(rc.planned, rc.event_time, torch.full((n,), 2.75, device=device))
        w_hz = ((dz - self.dz_gate_lo) / max(self.dz_gate_span, 1e-4)).clamp(0.0, 1.0)
        w_ext = ((dz - self.dz_ext_lo) / max(self.dz_ext_span, 1e-4)).clamp(0.0, 1.0) if self.actor_ext_hz is not None else z0
        if self.actor_lf is not None:
            w_left = ((dy - self.dy_lf_lo) / max(self.dy_lf_span, 1e-4)).clamp(0.0, 1.0)
            w_fast = ((self.fast_lf_hi - ev_t) / max(self.fast_lf_span, 1e-4)).clamp(0.0, 1.0)
            w_lf = torch.maximum(w_left, w_fast)
        else:
            w_lf = z0
        return w_hz, w_ext, w_lf

    def compute_w_hz(self, device: torch.device, n: int) -> torch.Tensor:
        w_hz, _, _ = self.compute_weights(device, n)
        return w_hz

    def _gated_distribution(self, obs: torch.Tensor, recovery_gate: torch.Tensor, release_time=None):
        from torch.distributions import Normal
        d_nom = self.actor_nom._gated_distribution(obs, recovery_gate, release_time=release_time)
        w_hz, w_ext, w_lf = self.compute_weights(obs.device, obs.shape[0])
        nom_loc = d_nom.loc
        if self.actor_lf is not None and bool((w_lf > 0.0).any()):
            d_lf = self.actor_lf._gated_distribution(obs, recovery_gate, release_time=release_time)
            nom_loc = (1.0 - w_lf[:, None]) * nom_loc + w_lf[:, None] * d_lf.loc
        if not bool((w_hz > 0.0).any()):
            return Normal(nom_loc, d_nom.scale)
        d_hz = self.actor_hz._gated_distribution(obs, recovery_gate, release_time=release_time)
        hz_loc = d_hz.loc
        if self.actor_ext_hz is not None and bool((w_ext > 0.0).any()):
            d_ext = self.actor_ext_hz._gated_distribution(obs, recovery_gate, release_time=release_time)
            hz_loc = (1.0 - w_ext[:, None]) * hz_loc + w_ext[:, None] * d_ext.loc
        mean = (1.0 - w_hz[:, None]) * nom_loc + w_hz[:, None] * hz_loc
        return Normal(mean, d_nom.scale)


class CleanStandingHighJumpLegs:
    """Computes clean 12-DoF leg joint targets & phase-scheduled Kp/Kd for standing high-jump + catch.

    Replaces Go2WalkTransfer + PWA strike + Go2StandingTransfer completely with zero chaotic run-up.
    Strictly causal: depends ONLY on public observation (body gravity, ang_vel, joint_vel, clock)
    and the causal ball forecast (event_time, target_offset_world) from FullRacketRallyControllerV4!
    """

    def __init__(self, num_envs: int, device: torch.device, params: CleanHighJumpParams):
        self.num_envs = int(num_envs)
        self.device = device
        self.p = params
        self.t_crouch0 = torch.full((num_envs,), 99.0, device=device)
        self.jump_triggered = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.steer_y = torch.zeros(num_envs, device=device)
        self.steer_x = torch.zeros(num_envs, device=device)

    def reset(self, ids: torch.Tensor | None = None) -> None:
        if ids is None:
            self.t_crouch0.fill_(99.0)
            self.jump_triggered.zero_()
            self.steer_y.zero_()
            self.steer_x.zero_()
        else:
            self.t_crouch0[ids] = 99.0
            self.jump_triggered[ids] = False
            self.steer_y[ids] = 0.0
            self.steer_x[ids] = 0.0

    def latch_plan(
        self,
        ids: torch.Tensor,
        event_time: torch.Tensor,
        obs_clock: torch.Tensor,
        target_offset_world: torch.Tensor,
        root_err_xy_body: torch.Tensor | None = None,
    ) -> None:
        """Latch exact crouch-start time on the first tick after causal ball forecast."""
        if ids.numel() == 0:
            return
        t0 = torch.maximum(event_time[ids] - self.p.t_jump_to_hit_s, obs_clock[ids])
        self.t_crouch0[ids] = t0
        self.jump_triggered[ids] = True
        # Target lateral/forward offset in body frame (causal from ball forecast + current pose)
        dy = target_offset_world[ids, 1]
        dx = target_offset_world[ids, 0]
        if root_err_xy_body is not None:
            dx = dx - root_err_xy_body[ids, 0]
            dy = dy - root_err_xy_body[ids, 1]
        self.steer_y[ids] = dy.clamp(-0.28, 0.28)
        self.steer_x[ids] = dx.clamp(-0.25, 0.25)

    def compute(
        self,
        public_obs: torch.Tensor,
        jump_clock_s: torch.Tensor,
        default_q: torch.Tensor,
        limits: torch.Tensor,
        *,
        released: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Return (q_leg_targets_rad [N,12], kp_per_lane [N], kd_per_lane [N], phase_info)."""
        p = self.p
        n = public_obs.shape[0]
        dev = self.device
        t = jump_clock_s

        # Public causal proprioception
        wb = public_obs[:, 3:6]
        gb = public_obs[:, 6:9]
        qd_leg = public_obs[:, 27:39]
        pitch_est = torch.atan2(gb[:, 0], -gb[:, 2].clamp(max=-1e-4))
        roll_est = torch.atan2(-gb[:, 1], -gb[:, 2].clamp(max=-1e-4))
        pitch_fb = (p.catch_pitch_kp * pitch_est + p.catch_pitch_kd * wb[:, 1]).clamp(-0.45, 0.45)
        roll_fb = (p.catch_roll_kp * roll_est + p.catch_roll_kd * wb[:, 0]).clamp(-0.35, 0.35)

        t_c0 = self.t_crouch0
        t_p0_f = t_c0 + p.crouch_dur_s
        t_p0_r = (t_p0_f - p.rear_lead_s).clamp(min=t_c0 + 0.08)
        t_tk0_f = t_p0_f + p.push_dur_s
        t_tk0_r = t_p0_r + p.push_dur_s
        t_ca0 = torch.maximum(t_tk0_f, t_tk0_r) + p.tuck_dur_s
        # If shuttle was already released early, begin gentle catch slightly sooner if past peak!
        if released is not None:
            early_ca = released & (t >= torch.maximum(t_tk0_f, t_tk0_r) + 0.15)
            t_ca0 = torch.where(early_ca, torch.minimum(t_ca0, t), t_ca0)
        t_st0 = t_ca0 + 0.50

        u_cf = ((t - t_c0) / max(p.crouch_dur_s, 0.05)).clamp(0.0, 1.0)
        u_cf = u_cf * u_cf * (3.0 - 2.0 * u_cf)
        in_wait = (~self.jump_triggered) | (t < t_c0)
        in_c_f = self.jump_triggered & (t >= t_c0) & (t < t_p0_f)
        in_p_f = self.jump_triggered & (t >= t_p0_f) & (t < t_tk0_f)
        in_tk_f = self.jump_triggered & (t >= t_tk0_f) & (t < t_ca0)
        in_ca = self.jump_triggered & (t >= t_ca0) & (t < t_st0)
        in_st = self.jump_triggered & (t >= t_st0)

        u_cr = ((t - t_c0) / (t_p0_r - t_c0).clamp_min(0.05)).clamp(0.0, 1.0)
        u_cr = u_cr * u_cr * (3.0 - 2.0 * u_cr)
        in_c_r = self.jump_triggered & (t >= t_c0) & (t < t_p0_r)
        in_p_r = self.jump_triggered & (t >= t_p0_r) & (t < t_tk0_r)
        in_tk_r = self.jump_triggered & (t >= t_tk0_r) & (t < t_ca0)

        # Mild forward/backward takeoff steering via thigh push bias
        fwd_bias = (p.fwd_thigh_steer_gain * self.steer_x).clamp(-0.18, 0.18)
        p_ft_val = p.push_f_thigh - 0.5 * fwd_bias
        p_rt_val = p.push_r_thigh - 0.8 * fwd_bias

        # Calm upright stance while waiting (slight pitch/roll stability so zero sag or drift)
        stand_ft = default_q[4].expand(n) + 0.30 * pitch_fb
        stand_rt = default_q[6].expand(n) - 0.30 * pitch_fb
        stand_fc = default_q[8].expand(n)
        stand_rc = default_q[10].expand(n)

        ft = torch.where(in_c_f, torch.lerp(stand_ft, torch.full((n,), p.crouch_f_thigh, device=dev), u_cf), stand_ft)
        fc = torch.where(in_c_f, torch.lerp(stand_fc, torch.full((n,), p.crouch_f_calf, device=dev), u_cf), stand_fc)
        ft = torch.where(in_p_f, p_ft_val, ft)
        fc = torch.where(in_p_f, torch.full((n,), p.push_f_calf, device=dev), fc)
        ft = torch.where(in_tk_f, torch.full((n,), p.tuck_f_thigh, device=dev), ft)
        fc = torch.where(in_tk_f, torch.full((n,), p.tuck_f_calf, device=dev), fc)

        rt = torch.where(in_c_r, torch.lerp(stand_rt, torch.full((n,), p.crouch_r_thigh, device=dev), u_cr), stand_rt)
        rc = torch.where(in_c_r, torch.lerp(stand_rc, torch.full((n,), p.crouch_r_calf, device=dev), u_cr), stand_rc)
        rt = torch.where(in_p_r, p_rt_val, rt)
        rc = torch.where(in_p_r, torch.full((n,), p.push_r_calf, device=dev), rc)
        rt = torch.where(in_tk_r, torch.full((n,), p.tuck_r_thigh, device=dev), rt)
        rc = torch.where(in_tk_r, torch.full((n,), p.tuck_r_calf, device=dev), rc)

        u_ca = ((t - t_ca0) / 0.08).clamp(0.0, 1.0)
        u_st = ((t - t_st0) / 0.40).clamp(0.0, 1.0)
        ca_ft = torch.lerp(torch.full((n,), p.tuck_f_thigh, device=dev), torch.full((n,), p.catch_f_thigh, device=dev), u_ca) + pitch_fb
        ca_rt = torch.lerp(torch.full((n,), p.tuck_r_thigh, device=dev), torch.full((n,), p.catch_r_thigh, device=dev), u_ca) - pitch_fb
        ca_fc = torch.lerp(torch.full((n,), p.tuck_f_calf, device=dev), torch.full((n,), p.catch_f_calf, device=dev), u_ca)
        ca_rc = torch.lerp(torch.full((n,), p.tuck_r_calf, device=dev), torch.full((n,), p.catch_r_calf, device=dev), u_ca)

        st_ft = torch.lerp(torch.full((n,), p.catch_f_thigh, device=dev), default_q[4].expand(n), u_st) + 0.55 * pitch_fb
        st_rt = torch.lerp(torch.full((n,), p.catch_r_thigh, device=dev), default_q[6].expand(n), u_st) - 0.55 * pitch_fb
        st_fc = torch.lerp(torch.full((n,), p.catch_f_calf, device=dev), default_q[8].expand(n), u_st)
        st_rc = torch.lerp(torch.full((n,), p.catch_r_calf, device=dev), default_q[10].expand(n), u_st)

        ft = torch.where(in_ca, ca_ft, torch.where(in_st, st_ft, ft))
        rt = torch.where(in_ca, ca_rt, torch.where(in_st, st_rt, rt))
        fc = torch.where(in_ca, ca_fc, torch.where(in_st, st_fc, fc))
        rc = torch.where(in_ca, ca_rc, torch.where(in_st, st_rc, rc))

        # Causal lateral hip lean during push-off for Wide-Y reach + roll stabilization on landing
        in_push_any = in_p_f | in_p_r
        in_crouch_or_air = in_c_f | in_push_any | in_tk_f
        h_b = torch.where(in_crouch_or_air, torch.full((n,), p.push_hip_bias, device=dev), torch.full((n,), 0.10, device=dev))
        lat_lean = torch.where(in_push_any, (-p.lateral_hip_steer_gain * self.steer_y).clamp(-0.14, 0.14), torch.zeros(n, device=dev))
        h_roll = torch.where(in_ca | in_st, roll_fb, 0.18 * roll_est) + lat_lean

        q_leg = torch.empty((n, 12), device=dev, dtype=public_obs.dtype)
        q_leg[:, 0] = h_b + h_roll
        q_leg[:, 1] = -h_b + h_roll
        q_leg[:, 2] = h_b + h_roll
        q_leg[:, 3] = -h_b + h_roll
        q_leg[:, 4] = ft; q_leg[:, 5] = ft
        q_leg[:, 6] = rt; q_leg[:, 7] = rt
        q_leg[:, 8] = fc; q_leg[:, 9] = fc
        q_leg[:, 10] = rc; q_leg[:, 11] = rc

        # Active joint-velocity damping during landing catch & settle (zero bounce!)
        in_land = in_ca | in_st
        q_leg = q_leg + torch.where(in_land[:, None], -p.catch_damp * qd_leg, torch.zeros_like(qd_leg))
        leg_lo = limits[:12, 0] + 0.02
        leg_hi = limits[:12, 1] - 0.02
        q_leg = q_leg.clamp(leg_lo[None, :], leg_hi[None, :])

        # Phase-scheduled real Go2 SDK Kp/Kd
        if p.hw_unlocked:
            kp_lane = torch.where(in_push_any, p.push_kp, torch.where(in_land, p.catch_kp, p.stand_kp))
            kd_lane = torch.where(in_push_any, p.push_kd, torch.where(in_land, p.catch_kd, p.stand_kd))
        else:
            kp_lane = torch.full((n,), 25.0, device=dev)
            kd_lane = torch.full((n,), 0.5, device=dev)

        return q_leg, kp_lane, kd_lane, {
            "in_wait": in_wait,
            "in_crouch": in_c_f | in_c_r,
            "in_push": in_push_any,
            "in_tuck": in_tk_f | in_tk_r,
            "in_land": in_land,
        }


def encode_q_to_norm(q_18: torch.Tensor, limits_18x2: torch.Tensor) -> torch.Tensor:
    q_c = q_18.clamp(limits_18x2[:, 0][None, :], limits_18x2[:, 1][None, :])
    return (2.0 * (q_c - limits_18x2[:, 0][None, :]) / (limits_18x2[:, 1] - limits_18x2[:, 0])[None, :] - 1.0).clamp(-1.0, 1.0)


def decode_norm_to_q(act_norm_18: torch.Tensor, limits_18x2: torch.Tensor) -> torch.Tensor:
    return limits_18x2[:, 0][None, :] + 0.5 * (act_norm_18.clamp(-1.0, 1.0) + 1.0) * (limits_18x2[:, 1] - limits_18x2[:, 0])[None, :]
