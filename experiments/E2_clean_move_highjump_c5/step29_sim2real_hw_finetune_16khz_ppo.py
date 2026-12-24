#!/usr/bin/env python3
"""Step 29: Hardware-Consistent Native PhysX PPO Sim2Real Fine-Tuning Pipeline (21.470 kg Go2 + PiPER + R2.1).

Builds directly on Step 28 (`step28_it15_move_pb_champion.pt`) inside the verified Native PhysX PPO
loop, adding ALL four Sim2Real anti-collapse & hardware-alignment mechanisms from the design spec:

  1. **Hardware-Consistent Simulator**:
       - Calibrated 21.4696 kg USD (`Go2_Piper_measured_calibrated.usda`)
       - `piper_real_caps = True` (`[30, 32, 25, 12, 12, 8] Nm`, `[3.14..3.92] rad/s`)
       - SysID-calibrated 3-layer AgileX PiPER position servo (`PiperPosServoTorch`: 7.5 ms CAN
         deadtime + firmware trapezoidal rate/accel limiter + inner-loop PD & torque saturation)
       - Go2 69%-SoC bus-voltage-sag & back-EMF torque envelope (`Go2BackEmfBmsEnvelopeTorch`)
       - Shared discrete causal Butterworth `dq_arm` filter (`TorchCausalJointVelocityFilter`)
       - Multi-timescale causal sensor noise & burst dropouts (`Sim2RealObsNoiseEngine`)
       - Physically-consistent episode-fixed DR (`PhysicallyConsistentDR`)
       - Extended causal `arm_preparation_seconds` (default `0.45 s` vs clean `0.25 s`) so the
         policy can initiate backswing & arm acceleration 150-230 ms earlier to compensate PiPER lag!

  2. **Stage 0: Critic Warm-up (Prevents Advantage Shock)**:
       - Evaluates Zero-Update Baseline on fixed `val` panel under `eval_hw_calibrated_v1`.
       - Freezes ALL Actor parameters (`lr_actor = 0`), trains Asymmetric Privileged Critic
         for `warmup_blocks` blocks until Value Explained Variance >= `0.75` before unfreezing Actor!

  3. **Asymmetric Privileged Critic + N-P3O Cost Constraints + Phase-Gated KL Anchor**:
       - Actor sees ONLY noisy, delayed, dropout-affected, Butterworth-filtered 794D observations.
       - Critic receives clean noise-free state summary + exact remaining time `t_go` + true episode
         latency/age `[4]` + physical DR `[5]` + PiPER servo DR `[8]` + BMS SoC `[1]`.
       - N-P3O Lagrangian cost channels constrain: (0) non-foot body contact, (1) landing impact/tilt,
         (2) joint/PiPER torque envelope margin, (3) Go2 69%-SoC BMS torque & power proxy peak.
       - Phase-gated KL anchor to frozen `pi_step28`:
           * Strong anchor (`beta_safe = 0.08`) on takeoff push & post-hit landing recovery;
           * Relaxed anchor (`beta_swing = 0.005`) on approach/pre-swing/swing windows!

  4. **3-Stage Curriculum (R0 -> R1 -> R2, 8 Blocks x 8 PPO Updates = 64 Updates)**:
       - Fixed evaluation panel (`val_hw_calibrated_v1`) evaluated every block (8 updates) — never moves!
       - R0 (Blocks 1-3): 80% calibrated nominal + 20% 0.3x residual | open `approach` (0.20x LR)
       - R1 (Blocks 4-6): 45% calibrated nominal + 45% 0.7x residual + 10% dropout stress | open `approach` + `base` (0.15x LR)
       - R2 (Blocks 7-8): 20% calibrated nominal + 70% 1.0x residual + 10% low-SoC/dropout boundary | joint small-step polish (0.09x LR)
       - Exports top-2 frozen candidate checkpoints (`step29_top1_candidate.pt`, `step29_top2_candidate.pt`)
         strictly satisfying zero-fall / BMS / PiPER safety gates!

Zero FIXED128 / INDEPENDENT512 training exposure; strictly disjoint serve pools.
"""
from __future__ import annotations

import argparse
import builtins
import copy
import faulthandler
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any

HERE = Path(__file__).resolve().parent
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
APP_SCRIPTS = Path("/home/autodrive/supermimic_e1_v2_approach_scale/scripts")
SIM2REAL_ROOT = Path("/home/autodrive/LZQW/unitree_smash_sim2real_test")
for _p in (str(APP_SCRIPTS), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(SIM2REAL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

PIPER_MAX_NM = [30.0, 32.0, 25.0, 12.0, 12.0, 8.0]
DEFAULT_SYSID_JSON_0XAD = HERE / "actuator_models/sysid_calibrated_params_0xAD_v2.json"
DEFAULT_SYSID_JSON_0X00 = HERE / "actuator_models/sysid_calibrated_params_v1.json"
DEFAULT_SYSID_JSON = DEFAULT_SYSID_JSON_0XAD


def print(*args, **kwargs):
    try:
        builtins.print(*args, **kwargs)
    except BrokenPipeError:
        pass


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def explained_variance(y_pred: Any, y_true: Any) -> float:
    import torch

    yt = y_true.reshape(-1).float()
    yp = y_pred.reshape(-1).float()
    var_y = float(yt.var(unbiased=False).item())
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - (yt - yp).var(unbiased=False).item() / var_y)


def curriculum_stage_for_block(block_idx: int, total_blocks: int) -> dict[str, Any]:
    """Return R0 / R1 / R2 curriculum distribution, unfrozen modules, and LR multiplier for 1-indexed block."""
    if total_blocks <= 3:
        r0_end = 1
        r1_end = 2
    else:
        r0_end = max(1, int(round(total_blocks * 3.0 / 8.0)))
        r1_end = max(r0_end + 1, int(round(total_blocks * 6.0 / 8.0)))

    if block_idx <= r0_end:
        return {
            "stage": "R0_restore_executability",
            "nom_frac": 0.80,
            "res_frac": 0.20,
            "stress_frac": 0.00,
            "res_scale": 0.30,
            "lr_mult": 0.20,
            "open_heads": ("approach",),
            "beta_kl_swing": 0.004,
            "beta_kl_safe": 0.080,
        }
    if block_idx <= r1_end:
        return {
            "stage": "R1_nominal_residual_adapt",
            "nom_frac": 0.45,
            "res_frac": 0.45,
            "stress_frac": 0.10,
            "res_scale": 0.70,
            "lr_mult": 0.15,
            "open_heads": ("approach", "base"),
            "beta_kl_swing": 0.006,
            "beta_kl_safe": 0.070,
        }
    return {
        "stage": "R2_deploy_robust_polish",
        "nom_frac": 0.20,
        "res_frac": 0.70,
        "stress_frac": 0.10,
        "res_scale": 1.00,
        "lr_mult": 0.09,
        "open_heads": ("approach", "base", "recovery"),
        "beta_kl_swing": 0.008,
        "beta_kl_safe": 0.090,
    }


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-ckpt",
        type=Path,
        default=HERE / "final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt",
    )
    p.add_argument(
        "--piper-mode",
        choices=("0xAD", "0x00"),
        default="0xAD",
        help="Default PiPER firmware SysID profile when --sysid-json is omitted (0xAD=2026-12-08 high-follow v2, 0x00=default v1).",
    )
    p.add_argument("--sysid-json", type=Path, default=None)
    p.add_argument(
        "--val-spec",
        type=Path,
        default=Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json"),
    )
    p.add_argument("--robot-usd", type=str, default="measured_calibrated")
    p.add_argument("--output", type=Path, default=HERE / "step29_sim2real_hw_finetune")
    p.add_argument("--lanes", type=int, default=256)
    p.add_argument("--physics-dt", type=float, default=6.25e-5, help="Exact 16 kHz = 6.25e-5 (use 5e-4 for fast curriculum pre-adapt)")
    p.add_argument("--warmup-blocks", type=int, default=2, help="Critic-only warmup blocks before Actor unfreezes (2-4 blocks)")
    p.add_argument("--warmup-ev-target", type=float, default=0.75, help="Target Value Explained Variance to exit Critic Warm-up")
    p.add_argument("--blocks", type=int, default=8, help="Number of training blocks (default 8 blocks x 8 updates = 64 PPO updates)")
    p.add_argument("--updates-per-block", type=int, default=8, help="PPO updates per block before locked eval")
    p.add_argument(
        "--arm-prep-s",
        type=float,
        default=None,
        help="Extended causal arm preparation lead (s); auto-defaults to 0.35s (0xAD, 127ms lag) or 0.45s (0x00, 211ms lag).",
    )
    p.add_argument("--base-lr", type=float, default=1.0e-3, help="Reference stable LR (scaled by 0.20 / 0.15 / 0.09 across R0/R1/R2)")
    p.add_argument("--lr-critic", type=float, default=5.0e-4, help="Asymmetric privileged Critic LR")
    p.add_argument("--kl-target", type=float, default=0.018)
    p.add_argument("--kl-hard", type=float, default=0.036)
    p.add_argument("--sensor-mode", choices=("mocap", "camera"), default="mocap")
    p.add_argument("--train-max-ticks", type=int, default=420)
    p.add_argument("--eval-max-ticks", type=int, default=820)
    p.add_argument("--seed", type=int, default=892072)
    p.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    faulthandler.enable()
    stop_request = {"signal": None}
    for _sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(_sig, lambda s, _f: stop_request.__setitem__("signal", int(s)))

    _ = AppLauncher(args).app

    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.physics.full_racket_v4 import string_polygon
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract,
        recovery_gate,
        contract as policy_exec_contract,
        POSTHIT,
    )
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        apply_causal_posthit_landing_settle_kd,
        apply_robot_usd_override,
        compute_causal_height_adaptive_push,
        configure_env_actuators,
        resolve_robot_usd_override,
        update_leg_pd_and_calf_effort,
    )
    from actuator_models.piper_pos_servo import (
        PIPER_HARD_VEL_LIMIT_RAD_S,
        Go2BackEmfBmsConfig,
        Go2BackEmfBmsEnvelopeTorch,
        Go2LegActuatorConfig,
        Go2LegActuatorTorch,
        PiperPosServoConfig,
        PiperPosServoTorch,
    )
    from sim2real_noise_dr import (
        MultiTimescaleNoiseConfig,
        PhysicalDRConfig,
        PhysicallyConsistentDR,
        Sim2RealObsNoiseEngine,
    )
    from freeze_full_racket_protocol_v4 import incoming_cases
    from train_grpo_physx import reserved_case_ids

    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1)

    # Asymmetric Privileged Critic (Actor gets noisy 794D; Critic gets clean state + latency + DR + t_go!)
    PRIV_DIM = 22  # [t_go(1), had_contact(1), t_frac(1), phase_id(1), lat_vec(4), phys_dr(5), servo_dr(8), soc(1)]

    class AsymmetricPrivilegedCritic(nn.Module):
        def __init__(self, obs_dim: int = 794, priv_dim: int = PRIV_DIM):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(obs_dim + priv_dim, 384),
                nn.LayerNorm(384),
                nn.SiLU(),
                nn.Linear(384, 192),
                nn.LayerNorm(192),
                nn.SiLU(),
                nn.Linear(192, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, clean_norm_obs: torch.Tensor, priv_vec: torch.Tensor) -> torch.Tensor:
            return self.net(torch.cat([clean_norm_obs, priv_vec], dim=-1)).squeeze(-1)

    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    p27 = Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85")

    # === 1. Strictly Disjoint Serve Pools (ZERO FIXED128 / INDEPENDENT512 / val256 leakage!) ===
    forb = set(reserved_case_ids(exec_root))
    for fn in (
        "val256_strict.spec.json",
        "val128_strict.spec.json",
        "val128_strict_tail.spec.json",
        "es_v3_heldout128.spec.json",
        "hz_fl_heldout128.spec.json",
        "val64_hard_monitor.spec.json",
        "resident_dagger_v9_r1to4/iid_mirror128.spec.json",
    ):
        pf = p27 / fn
        if pf.exists():
            forb.update(c["case_id"] for c in json.loads(pf.read_text())["cases"])
    val256_cases = json.loads(args.val_spec.read_text())["cases"]
    assert len(val256_cases) == 256
    forb.update(c["case_id"] for c in val256_cases)

    def draw_bucket(pred, need: int, seed_base: int, panels=("B", "A")) -> list[dict]:
        out, salt = [], 0
        while len(out) < need:
            for pnl in panels:
                s_off = 2 if pnl == "B" else 1
                for c in incoming_cases(1000, seed_base + 10007 * salt + s_off, pnl):
                    if c["case_id"] in forb:
                        continue
                    if pred(c):
                        out.append(c)
                        forb.add(c["case_id"])
                        if len(out) >= need:
                            return out
            salt += 1
        return out

    zf = lambda c: float(c["prediction_only"]["intercept_position_m"][2])
    yf = lambda c: float(c["prediction_only"]["intercept_position_m"][1])
    ff = lambda c: float(c["prediction_only"]["flight_time_s"])

    def draw_nom(need: int, sb: int) -> list[dict]:
        n_pb = need // 2
        n_pa = need - n_pb
        return (
            draw_bucket(lambda c: zf(c) <= 1.824 and yf(c) < 0.082 and ff(c) > 0.715, n_pb, sb + 7, panels=("B",))
            + draw_bucket(lambda c: zf(c) <= 1.824 and yf(c) < 0.082 and ff(c) > 0.715, n_pa, sb + 11, panels=("A",))
        )

    def draw_lf(need: int, sb: int) -> list[dict]:
        n_lt = int(round(need * 0.55))
        return (
            draw_bucket(lambda c: zf(c) <= 1.826 and yf(c) >= 0.088, n_lt, sb + 41, panels=("B",))
            + draw_bucket(lambda c: zf(c) <= 1.826 and ff(c) <= 0.712, need - n_lt, sb + 53, panels=("B", "A"))
        )

    def draw_hz(need: int, sb: int) -> list[dict]:
        return draw_bucket(lambda c: 1.830 <= zf(c) <= 1.849, need, sb + 67, panels=("B", "A"))

    def draw_ext(need: int, sb: int) -> list[dict]:
        return draw_bucket(lambda c: zf(c) >= 1.852, need, sb + 79, panels=("B",))

    # === 2. Build Hardware-Consistent PhysX Environment ===
    ck_base = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    mc_cfg = copy.deepcopy(ck_base["metadata"].get("causal_highz_dual") or {})
    mc_cfg["schema"] = "calibrated-2147kg-sim2real-hw-finetune-step29-v1"
    source_path = Path(ck_base["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    run_contract.pop("approach_ball_scoring", None)
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)

    lanes = int(args.lanes)
    assert lanes % 32 == 0 and lanes >= 64
    n_nom = (lanes * 160 // 512 // 4) * 4
    n_lf = (lanes * 144 // 512 // 4) * 4
    n_hz = (lanes * 80 // 512 // 4) * 4
    n_ext = lanes - n_nom - n_lf - n_hz
    SLICE_MAP = {
        "nom": (0, n_nom),
        "lf": (n_nom, n_nom + n_lf),
        "hz": (n_nom + n_lf, n_nom + n_lf + n_hz),
        "ext": (n_nom + n_lf + n_hz, lanes),
    }
    n_srv = lanes // 4
    n_srv_map = {k: (s1 - s0) // 4 for k, (s0, s1) in SLICE_MAP.items()}

    sysid_path = (
        args.sysid_json
        if args.sysid_json is not None
        else (DEFAULT_SYSID_JSON_0XAD if args.piper_mode == "0xAD" else DEFAULT_SYSID_JSON_0X00)
    )
    if args.arm_prep_s is None:
        args.arm_prep_s = 0.35 if args.piper_mode == "0xAD" else 0.45
    servo_cfg = PiperPosServoConfig.load_json(sysid_path) if sysid_path.is_file() else PiperPosServoConfig()
    leg_cfg = Go2LegActuatorConfig.load_json(sysid_path) if sysid_path.is_file() else Go2LegActuatorConfig()
    usd_ov = resolve_robot_usd_override(args.robot_usd, ck_base.get("metadata", {}))

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 8.5
    cfg.seed = int(args.seed)
    cfg.sim.device = args.physics_device
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    class HwSim2RealTrainEnv(SuperMimicEnvV1, FrozenPanelEnv):
        _hw_piper_servo: Any = None
        _hw_leg_actuator: Any = None
        _hw_obs_override: torch.Tensor | None = None
        _hw_arm_ids_t: torch.Tensor | None = None
        _hw_leg_ids_t: torch.Tensor | None = None
        _hw_leg_ids_list: list[int] | None = None

        def _pre_physics_step(self, actions):
            if (
                self._hw_piper_servo is None
                and self._hw_leg_actuator is None
                and self._hw_obs_override is None
            ):
                return super()._pre_physics_step(actions)
            self._sm_requested_action = actions.detach().clone()
            pub_dict = (
                {"policy": self._hw_obs_override}
                if self._hw_obs_override is not None
                else {"policy": self._get_observations()["policy"]}
            )
            final = self._sm_residual_controller.apply_residual(
                pub_dict, actions, self._sm_residual_default, self._sm_residual_limits
            ).detach()
            self._sm_final_action = final.clone()
            FullRacketEnvV4._pre_physics_step(self, final)
            if self._hw_leg_actuator is not None and self._hw_leg_ids_t is not None:
                q_leg_cmd = self.targets[:, self._hw_leg_ids_t]
                q_leg_ref = self._hw_leg_actuator.advance_control_step(q_leg_cmd)
                lim_leg = self.robot.data.joint_pos_limits[:, self._hw_leg_ids_t]
                self.targets[:, self._hw_leg_ids_t] = q_leg_ref.clamp(lim_leg[..., 0], lim_leg[..., 1])
            if self._hw_piper_servo is not None and self._hw_arm_ids_t is not None:
                q_arm_cmd = self.targets[:, self._hw_arm_ids_t]
                q_arm_ref, _ = self._hw_piper_servo.advance_control_step(q_arm_cmd, inner_substeps=16)
                lim_arm = self.robot.data.joint_pos_limits[:, self._hw_arm_ids_t]
                self.targets[:, self._hw_arm_ids_t] = q_arm_ref.clamp(lim_arm[..., 0], lim_arm[..., 1])
            self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone()

        def _apply_action(self):
            super()._apply_action()
            if self._hw_leg_actuator is not None and self._hw_leg_ids_t is not None and self._hw_leg_ids_list is not None:
                dq_leg = self.robot.data.joint_vel[:, self._hw_leg_ids_t]
                tau_fric = self._hw_leg_actuator.compute_friction_torque(dq_leg)
                self.robot.set_joint_effort_target(tau_fric, joint_ids=self._hw_leg_ids_list)

        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            d = self.robot.data
            root_z = d.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            in_flight = self.rally.in_play & (~self.rally.had_contact)
            d_br = (self.shuttle.data.root_pos_w - d.body_link_pos_w[:, self.racket_body_id]).norm(dim=-1)
            foot_f = self.feet_contact.data.net_forces_w.norm(dim=-1).amax(dim=-1)
            self.step_snap = dict(
                root_z=root_z.detach().clone(),
                in_flight=in_flight.detach().clone(),
                d_br=d_br.detach().clone(),
                body=self.body_ground_seen.detach().clone(),
                net=self.rally.robot_net_fault.detach().clone(),
                applied_torque=d.applied_torque.detach().clone(),
                foot_impact_n=foot_f.detach().clone(),
            )
            return terminated, timed_out

    init_cases = (val256_cases * ((lanes + 255) // 256))[:lanes]
    env = HwSim2RealTrainEnv(
        cfg,
        cases=init_cases,
        reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source,
        g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(
        f"[STEP 29 SIM2REAL PPO] dt={cfg.sim.dt} ({round(1/cfg.sim.dt)} Hz) | lanes={lanes} | mass={mass_kg:.4f} kg | "
        f"mode={args.piper_mode} arm_prep={args.arm_prep_s:.2f}s | servo={servo_cfg.source_sysid} "
        f"(deadtime={servo_cfg.cmd_deadtime_s*1000:.1f}ms) | leg={leg_cfg.source_sysid} "
        f"(delay={leg_cfg.tau_delay_s*1000:.1f}ms, lag={leg_cfg.t_lag_s*1000:.1f}ms, fric={leg_cfg.coulomb_tau_nm:.2f}Nm)",
        flush=True,
    )

    # Configure real hardware actuator caps (piper_real_caps=True + calibrated inner PD + 0xAD vel + Go2 armature!)
    act_state = configure_env_actuators(
        env,
        hw_unlocked=True,
        hip_thigh_nm=float(mc_cfg.get("hip_thigh_nm", 23.5)),
        calf_nm=float(mc_cfg.get("base_calf_nm", 23.5)),
        hip_thigh_vel=float(mc_cfg.get("hip_thigh_vel", 30.0)),
        calf_vel=15.7,
        leg_kp=25.0,
        leg_kd=0.50,
        piper_real_caps=True,
    )
    arm_ids = env.joint_ids[12:]
    leg_ids_list = list(env.joint_ids[:12])
    leg_ids_t = torch.tensor(leg_ids_list, dtype=torch.long, device=device)
    arm_ids_t = torch.tensor(arm_ids, dtype=torch.long, device=device)
    piper_lim_t = torch.tensor(PIPER_MAX_NM, device=device)
    env._hw_arm_ids_t = arm_ids_t
    env._hw_leg_ids_t = leg_ids_t
    env._hw_leg_ids_list = leg_ids_list

    kp_arm_t = torch.tensor(servo_cfg.kp_eq, dtype=torch.float32, device=device)
    kd_arm_t = torch.tensor(servo_cfg.kd_eq, dtype=torch.float32, device=device)
    vel_arm_t = torch.maximum(
        torch.tensor(servo_cfg.dq_max_rad_s, dtype=torch.float32, device=device),
        torch.tensor(PIPER_HARD_VEL_LIMIT_RAD_S, dtype=torch.float32, device=device),
    )
    act_state["kp"][:, arm_ids] = kp_arm_t[None, :]
    act_state["kd"][:, arm_ids] = kd_arm_t[None, :]
    act_state["vel"][:, arm_ids] = torch.maximum(act_state["vel"][:, arm_ids], vel_arm_t[None, :])
    env.robot.write_joint_stiffness_to_sim(act_state["kp"], env_ids=act_state["all_dev"])
    env.robot.write_joint_damping_to_sim(act_state["kd"], env_ids=act_state["all_dev"])
    env.robot.write_joint_velocity_limit_to_sim(act_state["vel"], env_ids=act_state["all_dev"])
    env.robot.write_joint_armature_to_sim(
        torch.full((lanes, 12), float(leg_cfg.rotor_armature_kgm2), dtype=torch.float32, device=device),
        joint_ids=leg_ids_list,
        env_ids=act_state["all_dev"],
    )
    arm_act = env.robot.actuators.get("arm")
    if arm_act is not None:
        if getattr(arm_act, "stiffness", None) is not None:
            arm_act.stiffness.copy_(act_state["kp"][:, arm_act.joint_indices])
        if getattr(arm_act, "damping", None) is not None:
            arm_act.damping.copy_(act_state["kd"][:, arm_act.joint_indices])
        for attr in ("velocity_limit_sim", "velocity_limit"):
            buf = getattr(arm_act, attr, None)
            if buf is not None:
                buf.copy_(act_state["vel"][:, arm_act.joint_indices])

    phys_dr = PhysicallyConsistentDR(env, PhysicalDRConfig(), seed=args.seed + 101)
    piper_servo = PiperPosServoTorch(lanes, device, servo_cfg, dt_ctrl=0.01, dt_sim=cfg.sim.dt)
    go2_leg_act = Go2LegActuatorTorch(lanes, device, leg_cfg, dt_ctrl=0.01)
    go2_bemf = Go2BackEmfBmsEnvelopeTorch(lanes, device, Go2BackEmfBmsConfig())
    noise_eng = Sim2RealObsNoiseEngine(lanes, device, MultiTimescaleNoiseConfig(sensor_mode=args.sensor_mode), seed=args.seed + 202)
    bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
    dr_gen = torch.Generator(device=device).manual_seed(args.seed + 303)
    env._hw_piper_servo = piper_servo
    env._hw_leg_actuator = go2_leg_act

    # === 3. Load 4-Regime Step 28 Actors + Frozen Reference Anchor (`pi_step28`) ===
    rec_mode = resolve_contract(ck_base)[0]["recovery_gate"]

    def _load_reg(key_name: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck_base.get(key_name, ck_base["actor"]), strict=True)
        a.configure_approach_gate(float(args.arm_prep_s))
        a_ref = copy.deepcopy(a).eval()
        for prm in a_ref.parameters():
            prm.requires_grad_(False)
        for prm in a.parameters():
            prm.requires_grad_(False)
        critic = AsymmetricPrivilegedCritic().to(device)
        return dict(
            actor=a,
            ref_actor=a_ref,
            critic=critic,
            opt_c=torch.optim.AdamW(critic.parameters(), lr=float(args.lr_critic), weight_decay=1e-4),
            opt_a=None,
            active_params=[],
        )

    regs = {
        "nom": _load_reg("actor"),
        "lf": _load_reg("actor_lf_specialist"),
        "hz": _load_reg("actor_highz_specialist"),
        "ext": _load_reg("actor_ext_highz_specialist"),
    }
    actor_nom, actor_lf, actor_hz, actor_ext = (regs[k]["actor"] for k in ("nom", "lf", "hz", "ext"))
    norm_mod = actor_nom.actor.normalizer
    rc = env._sm_residual_controller.reference_controller

    eval_actor = CausalHighZGatedDualActor(
        actor_nom,
        actor_hz,
        env,
        dz_gate_lo=float(mc_cfg.get("dz_gate_lo", 0.028)),
        dz_gate_span=float(mc_cfg.get("dz_gate_span", 0.012)),
        actor_ext_hz=actor_ext,
        dz_ext_lo=float(mc_cfg.get("dz_ext_lo", 0.050)),
        dz_ext_span=float(mc_cfg.get("dz_ext_span", 0.010)),
        actor_lf=actor_lf,
        dy_lf_lo=float(mc_cfg.get("dy_lf_lo", 0.085)),
        dy_lf_span=float(mc_cfg.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(mc_cfg.get("fast_lf_hi", 2.715)),
        fast_lf_span=float(mc_cfg.get("fast_lf_span", 0.035)),
    )

    def configure_trainable_heads(open_heads: tuple[str, ...], lr_mult: float) -> None:
        lr_use = float(args.base_lr) * float(lr_mult)
        for rname, r in regs.items():
            a = r["actor"]
            for prm in a.parameters():
                prm.requires_grad_(False)
            active: list[nn.Parameter] = []
            if "approach" in open_heads:
                active.extend(list(a.actor.approach.parameters()))
            if "base" in open_heads:
                # Only open the last 2 layers of base for surgical takeoff/timing adaptation
                for n_p, prm in a.actor.base.named_parameters():
                    if any(tag in n_p for tag in ("4.", "6.")):
                        active.append(prm)
            if "recovery" in open_heads:
                for n_p, prm in a.actor.recovery.named_parameters():
                    if any(tag in n_p for tag in ("4.", "6.")):
                        active.append(prm)
            for prm in active:
                prm.requires_grad_(True)
            r["active_params"] = active
            r["opt_a"] = torch.optim.Adam(active, lr=lr_use, eps=1e-5) if active else None

    polygon = torch.tensor(string_polygon(env.racket_config), dtype=torch.float32, device=device)
    edges = torch.roll(polygon, -1, 0) - polygon
    inward = torch.stack((-edges[:, 1], edges[:, 0]), -1)
    inward = inward / inward.norm(dim=-1, keepdim=True)
    poly_offsets = (polygon * inward).sum(-1)

    def signed_string_margin(motion):
        if not motion or not all(k in motion for k in ("point_m", "racket_center_m", "racket_quaternion_w")):
            return None
        pt = torch.tensor([motion["point_m"]], dtype=torch.float32, device=device)
        ct = torch.tensor([motion["racket_center_m"]], dtype=torch.float32, device=device)
        qt = torch.tensor([motion["racket_quaternion_w"]], dtype=torch.float32, device=device)
        loc = inverse_rotate(qt, pt - ct)[0, 1:3]
        if not loc.isfinite().all():
            return None
        return float((loc @ inward.T - poly_offsets).min())

    def save_ckpt(path: Path, stage_meta: dict[str, Any]) -> None:
        ck_o = copy.deepcopy(ck_base)
        ck_o["actor"] = {k: v.detach().cpu().clone() for k, v in actor_nom.state_dict().items()}
        ck_o["actor_lf_specialist"] = {k: v.detach().cpu().clone() for k, v in actor_lf.state_dict().items()}
        ck_o["actor_highz_specialist"] = {k: v.detach().cpu().clone() for k, v in actor_hz.state_dict().items()}
        ck_o["actor_ext_highz_specialist"] = {k: v.detach().cpu().clone() for k, v in actor_ext.state_dict().items()}
        mc_save = copy.deepcopy(mc_cfg)
        mc_save["stage_meta"] = stage_meta
        mc_save["sim2real_hw_config"] = {
            "piper_real_caps": True,
            "piper_mode": args.piper_mode,
            "piper_servo_sysid": servo_cfg.source_sysid,
            "go2_leg_sysid": leg_cfg.source_sysid,
            "arm_preparation_seconds": float(args.arm_prep_s),
            "sensor_mode": args.sensor_mode,
            "go2_69soc_bemf": True,
        }
        ck_o["metadata"]["robot_usd_path"] = active_usd
        ck_o["metadata"]["robot_mass_kg"] = round(mass_kg, 4)
        ck_o["metadata"]["policy_execution"] = policy_exec_contract(POSTHIT, arm_preparation_seconds=float(args.arm_prep_s))
        ck_o["metadata"]["causal_highz_dual"] = mc_save
        ck_o["metadata"]["t2_30nm_complete5"] = mc_save
        torch.save(ck_o, path)

    def flush_ep0(first_rec: dict[int, dict], cursor_rec: int, cursor_cnt: int):
        with torch.inference_mode():
            rem = torch.tensor([i for i in range(lanes) if i not in first_rec], dtype=torch.long, device=device)
            if rem.numel() > 0:
                env._inside_step = True
                try:
                    env.reset_time_outs[rem] = True
                    env._reset_idx(rem)
                finally:
                    env._inside_step = False
            else:
                env._flush_contact_log()
        for rec in env.rally_records[cursor_rec:]:
            ln = int(rec["env_id"])
            if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                first_rec[ln] = rec
        cnt_map = {}
        for c_ent in env.contact_records[cursor_cnt:]:
            ln = int(c_ent["env_id"])
            if c_ent.get("episode_index", 0) == 0 and c_ent.get("first_racket_contact") and ln not in cnt_map:
                cnt_map[ln] = c_ent
        return [first_rec[i] for i in range(lanes)], cnt_map

    def apply_hw_leg_schedule(obs_in: torch.Tensor, pub_clean: torch.Tensor, rg: torch.Tensor, dr_active: torch.Tensor):
        j_clock = pub_clean[:, 775]
        active_push = j_clock >= 2.00 - 1e-5
        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
            rc,
            j_clock,
            active_mask=active_push,
            dz_thr_m=float(mc_cfg.get("dz_thr", 0.024)),
            dz_span_m=float(mc_cfg.get("dz_span", 0.085)),
            base_calf_nm=float(mc_cfg.get("base_calf_nm", 23.5)),
            max_calf_nm=float(mc_cfg.get("calf_nm", 40.5)),
            base_kp=25.0,
            max_kp=float(mc_cfg.get("push_kp", 31.8)),
            base_kd=0.50,
            min_kd=float(mc_cfg.get("push_kd", 0.44)),
            push_lo=float(mc_cfg.get("push_local_lo", 1.04)),
            push_hi=float(mc_cfg.get("push_local_hi", 1.21)),
        )
        kd_l = apply_causal_posthit_landing_settle_kd(
            kd_l, obs_in, j_clock, rg, env.rally.release_time, mc_cfg, active_mask=active_push, rc=rc
        )
        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=float(mc_cfg.get("base_calf_nm", 23.5)))
        kp_l = torch.where(dr_active, kp_l * phys_dr.leg_kp_scale, kp_l)
        kd_l = torch.where(dr_active, kd_l * phys_dr.leg_kd_scale, kd_l)
        dq_leg = env.robot.data.joint_vel[:, leg_ids_t]
        p_w = (env.robot.data.applied_torque[:, env.joint_ids].abs() * env.robot.data.joint_vel[:, env.joint_ids].abs()).sum(dim=-1)
        tau_peak_12 = torch.cat(
            (torch.full((lanes, 8), float(mc_cfg.get("hip_thigh_nm", 23.5)), device=device), cf_l[:, None].expand(-1, 4)),
            dim=-1,
        )
        tau_env_12 = go2_bemf.compute_effort_limits(dq_leg, tau_peak_12, total_power_proxy_w=p_w)
        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, tau_env_12[:, 8:12])
        return p_w

    # === 4. Locked Evaluation Panel (`val_hw_calibrated_v1` on first `lanes` of val256, NEVER moves!) ===
    val_eval_cases = val256_cases[:lanes]

    def eval_locked_panel(tag: str) -> dict[str, Any]:
        t_ev = time.perf_counter()
        for r in regs.values():
            r["actor"].eval()
        env.cases = list(val_eval_cases)
        env.reset_noise = zero_panel_reset_noise(lanes, args.seed)
        # Half calibrated nominal, half full 1.0x hardware-calibrated noise + DR (fixed deterministic seed!)
        half = lanes // 2
        dr_sc = torch.cat((torch.zeros(half, device=device), torch.ones(lanes - half, device=device)))
        phys_dr.apply_episode_dr(dr_sc)
        eval_gen = torch.Generator(device=device).manual_seed(args.seed + 55555)
        go2_bemf.reset(dr_scale=0.0, generator=eval_gen)
        noise_eng.gen.manual_seed(args.seed + 66666)
        noise_eng.set_lane_curriculum(noise_scales=dr_sc, dropout_stress_mask=None)
        noise_eng.reset()

        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        obs0, _ = wrapper.reset()
        piper_servo.reset(q_init=env.robot.data.joint_pos[:, arm_ids_t], dr_scale=0.0, generator=eval_gen)
        go2_leg_act.reset(q_init_12=env.robot.data.joint_pos[:, leg_ids_t], dr_scale=0.0, generator=eval_gen)
        bms_guard.reset()

        pub = obs0["policy"].clone()
        cursor_rec = len(env.rally_records)
        cursor_cnt = len(env.contact_records)
        first_v: dict[int, dict] = {}
        ep0_v = torch.ones(lanes, dtype=torch.bool, device=device)
        peak_arm_r = torch.zeros(lanes, device=device)
        dr_active = dr_sc > 0.5

        with torch.inference_mode():
            for _tick in range(args.eval_max_ticks):
                obs_in = noise_eng.perturb(pub, q_arm_abs_6=env.robot.data.joint_pos[:, arm_ids_t])
                rg = recovery_gate(env.rally, obs_in, mode=rec_mode).reshape(-1, 1)
                res = eval_actor._gated_distribution(obs_in, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                apply_hw_leg_schedule(obs_in, pub, rg, dr_active)
                env._hw_obs_override = obs_in
                obs_n, _, _, _ = wrapper.step(res)
                pub = obs_n["policy"].clone()
                sn = env.step_snap
                m0 = ep0_v & (pub[:, 775] >= 2.00 - 1e-5)
                if bool(m0.any()):
                    bms_guard.update(sn["applied_torque"], active_mask=m0)
                    arm_r = (sn["applied_torque"][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)
                    peak_arm_r = torch.where(m0, torch.maximum(peak_arm_r, arm_r), peak_arm_r)
                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw["env_id"])
                    if raw.get("episode_index", 0) == 0 and ln not in first_v:
                        first_v[ln] = raw
                        ep0_v[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_v) == lanes:
                    break

        ordered, _ = flush_ep0(first_v, cursor_rec, cursor_cnt)
        sr = [score_terminal_episode(ordered[i], scoring_rel) for i in range(lanes)]
        ss = [score_terminal_episode(ordered[i], scoring_str) for i in range(lanes)]

        def _half_stats(i0: int, i1: int) -> dict[str, Any]:
            m = i1 - i0
            rel_k = sum(1 for i in range(i0, i1) if sr[i]["complete5"])
            str_k = sum(1 for i in range(i0, i1) if ss[i]["complete5"])
            qstr_k = sum(1 for i in range(i0, i1) if sr[i]["qualified_airborne_string_contact"])
            bg_k = sum(1 for i in range(i0, i1) if ordered[i]["jump"].get("body_landing"))
            rnet_k = sum(1 for i in range(i0, i1) if ordered[i].get("robot_net_fault"))
            return dict(
                n=m,
                rel=rel_k,
                rel_pct=round(100.0 * rel_k / m, 2),
                str=str_k,
                str_pct=round(100.0 * str_k / m, 2),
                qstr=qstr_k,
                bg=bg_k,
                rnet=rnet_k,
                piper_pk=round(float(peak_arm_r[i0:i1].max().item()), 3),
                bms=bms_guard.summary_dict(slice(i0, i1)),
            )

        s_nom = _half_stats(0, half)
        s_hw = _half_stats(half, lanes)
        score_comb = (
            0.35 * (s_nom["rel_pct"] + 0.7 * s_nom["str_pct"])
            + 0.65 * (s_hw["rel_pct"] + 0.7 * s_hw["str_pct"])
            - 2.0 * (s_nom["bg"] + s_hw["bg"])
            - 5.0 * (s_nom["rnet"] + s_hw["rnet"])
        )
        res_ev = dict(
            tag=tag,
            dt_s=round(time.perf_counter() - t_ev, 1),
            hw_nominal=s_nom,
            hw_calibrated_v1=s_hw,
            score_comb=round(score_comb, 2),
        )
        print(
            f"\n[STEP 29 LOCKED EVAL {tag:10s}] ({res_ev['dt_s']}s) score={res_ev['score_comb']}\n"
            f"  HW-NOMINAL    : qstr={s_nom['qstr']:3d}/{s_nom['n']} | CSSR_REL={s_nom['rel']:3d}/{s_nom['n']} ({s_nom['rel_pct']:5.2f}%) "
            f"| STR={s_nom['str']:3d} ({s_nom['str_pct']:5.2f}%) | bg={s_nom['bg']:2d} rnet={s_nom['rnet']} PiPER={s_nom['piper_pk']:.2f}x BMS={s_nom['bms']['bms_69soc_safe_count']}/{s_nom['n']}\n"
            f"  HW-CALIB-V1   : qstr={s_hw['qstr']:3d}/{s_hw['n']} | CSSR_REL={s_hw['rel']:3d}/{s_hw['n']} ({s_hw['rel_pct']:5.2f}%) "
            f"| STR={s_hw['str']:3d} ({s_hw['str_pct']:5.2f}%) | bg={s_hw['bg']:2d} rnet={s_hw['rnet']} PiPER={s_hw['piper_pk']:.2f}x BMS={s_hw['bms']['bms_69soc_safe_count']}/{s_hw['n']}",
            flush=True,
        )
        return res_ev

    # === 5. Zero-Update Baseline ===
    val_history: list[dict[str, Any]] = []
    update_logs: list[dict[str, Any]] = []
    zero_eval = eval_locked_panel("zero_upd")
    val_history.append(zero_eval)
    top_candidates: list[tuple[float, str, Path]] = []

    def _register_candidate(score: float, tag: str, ev_dict: dict[str, Any]) -> None:
        p_ck = args.output / f"cand_{tag}.pt"
        save_ckpt(p_ck, dict(tag=tag, eval=ev_dict))
        top_candidates.append((float(score), tag, p_ck))
        top_candidates.sort(key=lambda x: x[0], reverse=True)
        for rank, (_, r_tag, r_path) in enumerate(top_candidates[:2], start=1):
            dst = args.output / f"step29_top{rank}_candidate.pt"
            dst.write_bytes(r_path.read_bytes())

    _register_candidate(zero_eval["score_comb"], "zero_upd", zero_eval)

    # N-P3O Lagrangian dual multipliers for 4 hardware cost channels
    np3o_lambda = torch.tensor([0.30, 0.10, 0.25, 0.25], dtype=torch.float32, device=device)
    np3o_thresh = torch.tensor([0.005, 0.05, 0.03, 0.02], dtype=torch.float32, device=device)

    # Extended block window (`j_clock in [2.16, 3.16] s`, K_blk=5 -> 20 blocks covering early 210 ms lead + swing!)
    K_blk = 5
    T_START_TICK = 216
    B_MAX = 20

    def run_one_ppo_update(
        step_idx: int,
        *,
        stage_cfg: dict[str, Any],
        critic_only: bool,
    ) -> dict[str, Any]:
        t_it = time.perf_counter()
        s_nom = draw_nom(n_srv_map["nom"], 9710000 + 31337 * step_idx)
        s_lf = draw_lf(n_srv_map["lf"], 9720000 + 31337 * step_idx)
        s_hz = draw_hz(n_srv_map["hz"], 9730000 + 31337 * step_idx)
        s_ext = draw_ext(n_srv_map["ext"], 9740000 + 31337 * step_idx)
        serves = s_nom + s_lf + s_hz + s_ext
        cases_t = [c for c in serves for _ in range(4)]

        # Assign lane curriculum mix (calibrated nominal / scaled residual / dropout+SoC stress) identically across 4-lane groups!
        rng_np = np.random.default_rng(args.seed + 1337 * (step_idx + 1))
        u_grp = rng_np.random(n_srv)
        nom_f = float(stage_cfg["nom_frac"])
        res_f = float(stage_cfg["res_frac"])
        res_sc = float(stage_cfg["res_scale"])
        grp_scale = np.where(u_grp < nom_f, 0.0, np.where(u_grp < nom_f + res_f, res_sc, 1.0)).astype(np.float32)
        grp_stress = (u_grp >= nom_f + res_f)
        lane_sc_t = torch.as_tensor(np.repeat(grp_scale, 4), dtype=torch.float32, device=device)
        lane_stress_t = torch.as_tensor(np.repeat(grp_stress, 4), dtype=torch.bool, device=device)

        env.cases = cases_t
        env.reset_noise = zero_panel_reset_noise(lanes, args.seed + step_idx)
        phys_dr.apply_episode_dr(lane_sc_t)
        go2_bemf.reset(dr_scale=float(res_sc), low_soc_mask=lane_stress_t, generator=dr_gen)
        noise_eng.set_lane_curriculum(noise_scales=lane_sc_t, dropout_stress_mask=lane_stress_t)
        noise_eng.reset()

        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        obs0, _ = wrapper.reset()
        piper_servo.reset(q_init=env.robot.data.joint_pos[:, arm_ids_t], dr_scale=float(res_sc), generator=dr_gen)
        go2_leg_act.reset(q_init_12=env.robot.data.joint_pos[:, leg_ids_t], dr_scale=float(res_sc), generator=dr_gen)
        bms_guard.reset()

        pub = obs0["policy"].clone()
        cursor_rec = len(env.rally_records)
        cursor_cnt = len(env.contact_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rn = torch.zeros(lanes, dtype=torch.bool, device=device)
        min_dist = torch.full((lanes,), 10.0, device=device)
        peak_arm_r = torch.zeros(lanes, device=device)
        peak_foot_imp = torch.zeros(lanes, device=device)
        peak_pwr = torch.zeros(lanes, device=device)

        blk_obs_noisy = torch.zeros((B_MAX, lanes, 794), dtype=torch.float32)
        blk_obs_clean = torch.zeros((B_MAX, lanes, 794), dtype=torch.float32)
        blk_priv = torch.zeros((B_MAX, lanes, PRIV_DIM), dtype=torch.float32)
        blk_mu0 = torch.zeros((B_MAX, lanes, 18), dtype=torch.float32)
        blk_ref = torch.zeros((B_MAX, lanes, 18), dtype=torch.float32)
        blk_z = torch.zeros((B_MAX, lanes, 18), dtype=torch.float32)
        blk_rg = torch.zeros((B_MAX, lanes, 1), dtype=torch.float32)
        blk_rt = torch.zeros((B_MAX, lanes), dtype=torch.float32)
        blk_is_safe_ph = torch.zeros((B_MAX, lanes), dtype=torch.bool)
        blk_rew = torch.zeros((B_MAX, lanes), dtype=torch.float32)
        blk_cost = torch.zeros((B_MAX, lanes, 4), dtype=torch.float32)
        blk_mask = torch.zeros((B_MAX, lanes), dtype=torch.bool)
        recorded_blk = torch.zeros((B_MAX, lanes), dtype=torch.bool, device=device)

        # Antithetic exploration noise in residual action space (zero during Critic Warm-up!)
        sig_leg = 0.0 if critic_only else 0.045
        sig_arm = 0.0 if critic_only else 0.085
        sig_vec = torch.tensor([sig_leg] * 12 + [sig_arm] * 6, device=device)
        exp_gen = torch.Generator(device=device).manual_seed(args.seed + 5151 * (step_idx + 1))
        z1 = torch.randn((B_MAX, n_srv, 18), generator=exp_gen, device=device).clamp(-2.2, 2.2)
        z2 = torch.randn((B_MAX, n_srv, 18), generator=exp_gen, device=device).clamp(-2.2, 2.2)
        eps_tbl = torch.zeros((B_MAX, lanes, 18), device=device)
        eps_tbl[:, 1::4] = z1 * sig_vec[None, None, :]
        eps_tbl[:, 2::4] = -z1 * sig_vec[None, None, :]
        eps_tbl[:, 3::4] = z2 * sig_vec[None, None, :]

        for r in regs.values():
            r["actor"].eval()

        dr_active = lane_sc_t > 1e-4
        lane_idx = torch.arange(lanes, device=device)
        with torch.inference_mode():
            for tick in range(args.train_max_ticks):
                obs_in = noise_eng.perturb(pub, q_arm_abs_6=env.robot.data.joint_pos[:, arm_ids_t])
                rg = recovery_gate(env.rally, obs_in, mode=rec_mode).reshape(-1, 1)
                rt = env.rally.release_time
                jc_tick = torch.round(pub[:, 775] * 100.0).long()
                in_win = (jc_tick >= T_START_TICK) & (jc_tick < T_START_TICK + B_MAX * K_blk)
                bid = ((jc_tick - T_START_TICK) // K_blk).clamp(0, B_MAX - 1)

                mu = eval_actor._gated_distribution(obs_in, rg, release_time=rt).loc.clamp(-1.0, 1.0)
                if not critic_only and bool(in_win.any()):
                    eps_now = eps_tbl[bid, lane_idx] * (ep0_active & in_win)[:, None].float()
                    res_act = (mu + eps_now).clamp(-1.0, 1.0)
                else:
                    res_act = mu

                need_rec = in_win & (~recorded_blk[bid, lane_idx])
                if bool(need_rec.any()):
                    r_ids = torch.where(need_rec)[0]
                    r_bids = bid[r_ids]
                    recorded_blk[r_bids, r_ids] = True
                    # Build privileged state vector for Asymmetric Critic
                    ev_t = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device))
                    t_go = (ev_t - pub[:, 775]).clamp(-1.5, 1.5)[:, None]
                    t_frac = ((jc_tick.float() - T_START_TICK) / float(B_MAX * K_blk)).clamp(0.0, 1.0)[:, None]
                    ph_id = pub[:, 770:775].argmax(dim=-1, keepdim=True).float() / 4.0
                    priv_all = torch.cat(
                        (
                            t_go,
                            env.rally.had_contact.float()[:, None],
                            t_frac,
                            ph_id,
                            noise_eng.privileged_latency_vector(),
                            phys_dr.privileged_dr_vector(),
                            piper_servo.dr_param_vector(),
                            go2_bemf.soc_normalized,
                        ),
                        dim=-1,
                    )
                    # Reference pi_step28 mean on same noisy obs for phase-gated KL anchor
                    ref_mu = torch.empty((len(r_ids), 18), device=device)
                    for rn, (s0, s1) in SLICE_MAP.items():
                        m_s = (r_ids >= s0) & (r_ids < s1)
                        if bool(m_s.any()):
                            sub_ids = r_ids[m_s]
                            ref_mu[m_s] = regs[rn]["ref_actor"]._gated_distribution(
                                obs_in[sub_ids], rg[sub_ids], release_time=rt[sub_ids]
                            ).loc.clamp(-1.0, 1.0)

                    # Takeoff push (jc < 2.42s) or post-hit recovery (rg > 0.5) gets high KL anchor!
                    safe_ph = (pub[r_ids, 775] < 2.42) | (rg[r_ids, 0] > 0.5)
                    alive_now = ep0_active[r_ids] & (~prev_bg[r_ids]) & (~prev_rn[r_ids])
                    ri_c, rb_c = r_ids.cpu(), r_bids.cpu()
                    blk_obs_noisy[rb_c, ri_c] = obs_in[r_ids].cpu()
                    blk_obs_clean[rb_c, ri_c] = pub[r_ids].cpu()
                    blk_priv[rb_c, ri_c] = torch.nan_to_num(priv_all[r_ids], nan=0.0, posinf=5.0, neginf=-5.0).cpu()
                    blk_mu0[rb_c, ri_c] = mu[r_ids].cpu()
                    blk_ref[rb_c, ri_c] = ref_mu.cpu()
                    blk_z[rb_c, ri_c] = res_act[r_ids].cpu()
                    blk_rg[rb_c, ri_c] = rg[r_ids].cpu()
                    blk_rt[rb_c, ri_c] = rt[r_ids].cpu()
                    blk_is_safe_ph[rb_c, ri_c] = safe_ph.cpu()
                    blk_mask[rb_c, ri_c] = alive_now.cpu()

                p_w = apply_hw_leg_schedule(obs_in, pub, rg, dr_active)
                env._hw_obs_override = obs_in
                obs_n, _, _, _ = wrapper.step(res_act)
                pub = obs_n["policy"].clone()
                sn = env.step_snap

                m_act = ep0_active & (pub[:, 775] >= 2.00 - 1e-5)
                if bool(m_act.any()):
                    bms_guard.update(sn["applied_torque"], active_mask=m_act)
                    arm_r = (sn["applied_torque"][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)
                    peak_arm_r = torch.where(m_act, torch.maximum(peak_arm_r, arm_r), peak_arm_r)
                    peak_foot_imp = torch.where(m_act, torch.maximum(peak_foot_imp, sn["foot_impact_n"]), peak_foot_imp)
                    peak_pwr = torch.where(m_act, torch.maximum(peak_pwr, p_w), peak_pwr)

                in_fl = ep0_active & sn["in_flight"]
                min_dist = torch.where(in_fl, torch.minimum(min_dist, sn["d_br"]), min_dist)
                cur_bg = sn["body"] & ep0_active
                cur_rn = sn["net"] & ep0_active
                new_bg = cur_bg & (~prev_bg)
                new_rn = cur_rn & (~prev_rn)
                prev_bg |= cur_bg
                prev_rn |= cur_rn

                if bool(in_win.any()):
                    h_ids = torch.where(in_win)[0]
                    h_bids = bid[h_ids]
                    r_prox = torch.where(in_fl[h_ids], 0.30 * torch.exp(-(sn["d_br"][h_ids] / 0.22).square()), torch.zeros_like(sn["d_br"][h_ids]))
                    step_r = r_prox - 30.0 * new_bg[h_ids].float() - 45.0 * new_rn[h_ids].float()
                    blk_rew[h_bids.cpu(), h_ids.cpu()] += step_r.cpu()
                    # 4 N-P3O safety cost channels
                    c0_body = new_bg[h_ids].float()
                    c1_imp = ((sn["foot_impact_n"][h_ids] - 350.0).clamp_min(0.0) / 350.0)
                    arm_ex = ((sn["applied_torque"][h_ids][:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1) - 1.0).clamp_min(0.0)
                    c2_joint = arm_ex
                    sum12 = sn["applied_torque"][h_ids][:, leg_ids_t].abs().sum(dim=-1)
                    c3_bms = ((sum12 - 225.0).clamp_min(0.0) / 60.0) + ((p_w[h_ids] - 950.0).clamp_min(0.0) / 500.0)
                    c_stack = torch.stack((c0_body, c1_imp, c2_joint, c3_bms), dim=-1)
                    blk_cost[h_bids.cpu(), h_ids.cpu()] += c_stack.cpu()

                for raw in env.rally_records[cursor_rec:]:
                    ln = int(raw["env_id"])
                    if raw.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = raw
                        ep0_active[ln] = False
                cursor_rec = len(env.rally_records)
                if len(first_rec) == lanes:
                    break

        ordered_raw, cnt_map = flush_ep0(first_rec, cursor_rec, cursor_cnt)
        min_d_cpu = min_dist.cpu().tolist()
        arm_pk_cpu = peak_arm_r.cpu().tolist()

        term_rews = torch.zeros(lanes, device=device)
        sc_rels, sc_strs = [], []
        for ln in range(lanes):
            raw = ordered_raw[ln]
            sr = score_terminal_episode(raw, scoring_rel)
            ss = score_terminal_episode(raw, scoring_str)
            sc_rels.append(sr)
            sc_strs.append(ss)
            sm_m = signed_string_margin(cnt_map.get(ln))
            qstr = 1.0 if sr["qualified_airborne_string_contact"] else 0.0
            b_rel = 1.0 if sr["ball_side_complete_except_recovery"] else 0.0
            b_str = 1.0 if ss["ball_side_complete_except_recovery"] else 0.0
            bg = 1.0 if raw["jump"].get("body_landing") else 0.0
            rnet = 1.0 if raw.get("robot_net_fault") else 0.0
            bnet = 1.0 if (qstr > 0.5 and raw.get("shuttle_net_contact")) else 0.0
            sm_t = max(-1.5, min(1.0, float(sm_m) / 0.034)) if (sm_m is not None and math.isfinite(sm_m)) else -1.5
            court_p = 0.0
            if qstr > 0.5 and bnet < 0.5:
                land = raw.get("first_landing_m")
                if land and math.isfinite(land[0]) and math.isfinite(land[1]):
                    lx, ly = float(land[0]), float(land[1])
                    court_p = (
                        -12.0 * max(0.0, lx - 3.45)
                        - 24.0 * max(0.0, lx - 3.90)
                        - 8.0 * max(0.0, abs(ly) - 0.88)
                        - 5.0 * max(0.0, 2.35 - lx)
                    )
            dist_p = 0.0 if (qstr > 0.5 or raw.get("frame_hit")) else -16.0 * max(0.0, min(0.50, min_d_cpu[ln] - 0.03))
            arm_p = -1.5 * max(0.0, arm_pk_cpu[ln] - 1.0)
            term_rews[ln] = (
                30.0 * b_rel * (1.0 - bg)
                + 18.0 * b_str * (1.0 - bg)
                + 16.0 * b_rel
                + 12.0 * b_str
                + 12.0 * qstr
                + 4.5 * sm_t
                + court_p
                + dist_p
                + arm_p
                - 20.0 * bnet
                - 30.0 * bg
                - 45.0 * rnet
            )

        # === Critic & (if unfrozen) N-P3O + Phase-Gated KL PPO Updates per Regime ===
        t_obs_n = blk_obs_noisy.to(device)
        t_obs_c = blk_obs_clean.to(device)
        t_priv = blk_priv.to(device)
        t_mu0 = blk_mu0.to(device)
        t_ref = blk_ref.to(device)
        t_z = blk_z.to(device)
        t_rg = blk_rg.to(device)
        t_rt = blk_rt.to(device)
        t_safe = blk_is_safe_ph.to(device)
        t_rews = torch.nan_to_num(blk_rew.to(device), nan=0.0)
        t_cost = torch.nan_to_num(blk_cost.to(device), nan=0.0)
        t_mask = blk_mask.to(device)

        evs: dict[str, float] = {}
        kls_out: dict[str, float] = {}
        mean_costs_all = []

        for rname, (s0, s1) in SLICE_MAP.items():
            n_l = s1 - s0
            n_grp = n_l // 4
            r = regs[rname]
            on_r = t_obs_n[:, s0:s1]
            oc_r = t_obs_c[:, s0:s1]
            pv_r = t_priv[:, s0:s1]
            mu0_r = t_mu0[:, s0:s1]
            ref_r = t_ref[:, s0:s1]
            z_r = t_z[:, s0:s1]
            rg_r = t_rg[:, s0:s1]
            rt_r = t_rt[:, s0:s1]
            sf_r = t_safe[:, s0:s1]
            rw_r = t_rews[:, s0:s1].clone()
            cs_r = t_cost[:, s0:s1]
            mk_r = t_mask[:, s0:s1]
            tr_r = term_rews[s0:s1]

            last_idx = torch.zeros(n_l, dtype=torch.long, device=device)
            has_any = mk_r.any(dim=0)
            for t in range(B_MAX):
                last_idx = torch.where(mk_r[t], torch.full_like(last_idx, t), last_idx)
            rw_r[last_idx, torch.arange(n_l, device=device)] += torch.where(has_any, tr_r, torch.zeros_like(tr_r))

            # Penalize N-P3O costs directly in effective return
            cost_pen = (cs_r * np3o_lambda[None, None, :]).sum(dim=-1)
            rw_eff = rw_r - cost_pen

            gamma, gae_lam = 0.99, 0.95
            rets = torch.zeros((B_MAX, n_l), device=device)
            running = torch.zeros(n_l, device=device)
            for t in range(B_MAX - 1, -1, -1):
                running = torch.where(mk_r[t], rw_eff[t] + gamma * running, running)
                rets[t] = running

            with torch.no_grad():
                oc_norm = norm_mod(oc_r.reshape(-1, 794)).view(B_MAX, n_l, 794)
                vals_pre = r["critic"](oc_norm.reshape(-1, 794), pv_r.reshape(-1, PRIV_DIM)).view(B_MAX, n_l) * mk_r.float()

            c_idx = mk_r.reshape(-1)
            n_c = int(c_idx.sum().item())
            if n_c >= 64:
                cn = oc_norm.reshape(-1, 794)[c_idx]
                cp = pv_r.reshape(-1, PRIV_DIM)[c_idx]
                ct = rets.reshape(-1)[c_idx]
                mean_costs_all.append(cs_r.reshape(-1, 4)[c_idx].mean(dim=0))
                n_c_epochs = 8 if critic_only else 4
                for _ in range(n_c_epochs):
                    pc = torch.randperm(n_c, device=device)
                    for s_i in range(0, n_c, 256):
                        mb = pc[s_i : s_i + 256]
                        r["opt_c"].zero_grad(set_to_none=True)
                        pred_v = r["critic"](cn[mb], cp[mb])
                        F.smooth_l1_loss(pred_v, ct[mb]).backward()
                        torch.nn.utils.clip_grad_norm_(r["critic"].parameters(), 2.0)
                        r["opt_c"].step()
                with torch.no_grad():
                    v_after = r["critic"](cn, cp)
                evs[rname] = round(explained_variance(v_after, ct), 4)
            else:
                evs[rname] = 0.0

            if critic_only or r["opt_a"] is None or not r["active_params"]:
                kls_out[rname] = 0.0
                continue

            # Compute GAE advantages using updated asymmetric privileged Critic
            adv = torch.zeros((B_MAX, n_l), device=device)
            gae = torch.zeros(n_l, device=device)
            for t in range(B_MAX - 1, -1, -1):
                v_next = vals_pre[t + 1] if (t + 1 < B_MAX) else torch.zeros(n_l, device=device)
                r_cent = rw_eff[t] - rw_eff[t].view(n_grp, 4).mean(dim=1, keepdim=True).expand(n_grp, 4).reshape(n_l)
                delta = r_cent + gamma * v_next * (mk_r[t + 1].float() if t + 1 < B_MAX else 0.0) - vals_pre[t]
                gae = torch.where(mk_r[t], delta + gamma * gae_lam * gae, torch.zeros_like(gae))
                adv[t] = gae

            exp_mask = mk_r.clone()
            exp_mask[:, 0::4] = False
            f_idx = exp_mask.reshape(-1)
            n_f = int(f_idx.sum().item())
            if n_f < 64:
                kls_out[rname] = 0.0
                continue

            f_obs = on_r.reshape(-1, 794)[f_idx]
            f_mu0 = mu0_r.reshape(-1, 18)[f_idx]
            f_ref = ref_r.reshape(-1, 18)[f_idx]
            f_z = z_r.reshape(-1, 18)[f_idx]
            f_rg = rg_r.reshape(-1, 1)[f_idx]
            f_rt = rt_r.reshape(-1)[f_idx]
            f_sf = sf_r.reshape(-1)[f_idx]
            f_sig = sig_vec[None, :].expand(n_f, 18).clamp_min(1e-3)
            f_adv = torch.nan_to_num(adv.reshape(-1)[f_idx], nan=0.0)
            f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)

            beta_vec = torch.where(
                f_sf,
                torch.full((n_f,), float(stage_cfg["beta_kl_safe"]), device=device),
                torch.full((n_f,), float(stage_cfg["beta_kl_swing"]), device=device),
            )

            with torch.no_grad():
                logp_old = -0.5 * (((f_z - f_mu0) / f_sig).square()).sum(-1)

            a_mod = r["actor"]
            a_mod.train()
            sd_start = [prm.detach().clone() for prm in r["active_params"]]

            def _kl_step() -> float:
                with torch.no_grad():
                    mu_c = a_mod._gated_distribution(f_obs, f_rg, release_time=f_rt).loc.clamp(-1.0, 1.0)
                    return float((((mu_c - f_mu0) / f_sig).square()).mean().item()) * 0.5

            stop_kl = False
            for _ep in range(5):
                perm = torch.randperm(n_f, device=device)
                for mb_i, s_i in enumerate(range(0, n_f, 256)):
                    mb = perm[s_i : s_i + 256]
                    r["opt_a"].zero_grad(set_to_none=True)
                    mu_new = a_mod._gated_distribution(f_obs[mb], f_rg[mb], release_time=f_rt[mb]).loc.clamp(-1.0, 1.0)
                    logp_new = -0.5 * (((f_z[mb] - mu_new) / f_sig[mb]).square()).sum(-1)
                    ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                    loss_ppo = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.84, 1.16) * f_adv[mb]).mean()
                    # Phase-gated KL behavioral anchor to frozen pi_step28
                    kl_anchor = (beta_vec[mb] * ((mu_new - f_ref[mb]) / f_sig[mb]).square().mean(dim=-1)).mean()
                    loss_tot = loss_ppo + kl_anchor
                    if not torch.isfinite(loss_tot):
                        stop_kl = True
                        break
                    loss_tot.backward()
                    torch.nn.utils.clip_grad_norm_(r["active_params"], 0.5)
                    r["opt_a"].step()
                    if ((mb_i + 1) % 2 == 0) and (_kl_step() >= float(args.kl_target)):
                        stop_kl = True
                        break
                if stop_kl or (_kl_step() >= float(args.kl_target)):
                    break

            ckl = _kl_step()
            if not math.isfinite(ckl):
                with torch.no_grad():
                    for prm, p0 in zip(r["active_params"], sd_start):
                        prm.copy_(p0)
                ckl = 0.0
            halv = 0
            while ckl > float(args.kl_hard) and halv < 8:
                with torch.no_grad():
                    for prm, p0 in zip(r["active_params"], sd_start):
                        prm.lerp_(p0, 0.5)
                halv += 1
                ckl = _kl_step()
            kls_out[rname] = round(ckl, 4)
            a_mod.eval()

        # Dual update for N-P3O multipliers
        if mean_costs_all:
            avg_c = torch.stack(mean_costs_all).mean(dim=0)
            np3o_lambda.copy_((np3o_lambda + 0.05 * (avg_c - np3o_thresh)).clamp(0.0, 2.5))

        det_ids = list(range(0, lanes, 4))
        det_rel = sum(1 for i in det_ids if sc_rels[i]["complete5"])
        det_q = sum(1 for i in det_ids if sc_rels[i]["qualified_airborne_string_contact"])
        det_bg = sum(1 for i in det_ids if ordered_raw[i]["jump"].get("body_landing"))
        bms_s = bms_guard.summary_dict()
        ev_mean = round(float(np.mean(list(evs.values()))), 4) if evs else 0.0
        row = dict(
            step=step_idx,
            stage=("WARMUP_CRITIC" if critic_only else stage_cfg["stage"]),
            dt_s=round(time.perf_counter() - t_it, 1),
            det_rel=f"{det_rel}/{len(det_ids)}",
            det_qstr=f"{det_q}/{len(det_ids)}",
            det_bg=det_bg,
            ev_mean=ev_mean,
            evs=evs,
            kl=kls_out,
            np3o_lambda=[round(float(x), 3) for x in np3o_lambda.cpu().tolist()],
            piper_pk=round(float(peak_arm_r.max().item()), 3),
            bms_pk=bms_s["peak_sum12_tau_nm"],
            bms_ms=bms_s["max_cont_gt230nm_ms"],
        )
        update_logs.append(row)
        print(
            f"[Step29 {row['stage']:25s} u={step_idx:02d}] ({row['dt_s']:5.1f}s) "
            f"det_REL={row['det_rel']} q={row['det_qstr']} bg={det_bg:2d} | EV={ev_mean:.3f} | "
            f"kl={kls_out} | PiPER={row['piper_pk']:.2f}x BMS={row['bms_pk']}Nm({row['bms_ms']}ms)",
            flush=True,
        )
        return row

    # === 6. Stage 0: Critic Warm-up (Actor 100% Frozen until EV >= 0.75!) ===
    print(f"\n=== [STAGE 0: CRITIC WARM-UP] Actor frozen (lr_actor=0), target EV >= {args.warmup_ev_target:.2f} ===", flush=True)
    configure_trainable_heads((), 0.0)
    warmup_cfg = {"stage": "WARMUP_CRITIC", "nom_frac": 1.0, "res_frac": 0.0, "stress_frac": 0.0, "res_scale": 0.0, "beta_kl_swing": 0.0, "beta_kl_safe": 0.0}
    step_counter = 0
    for wb in range(max(1, int(args.warmup_blocks))):
        if stop_request["signal"]:
            break
        ev_blk = []
        for _u in range(max(1, int(args.updates_per_block))):
            if stop_request["signal"]:
                break
            row = run_one_ppo_update(step_counter, stage_cfg=warmup_cfg, critic_only=True)
            ev_blk.append(row["ev_mean"])
            step_counter += 1
        mean_ev = float(np.mean(ev_blk)) if ev_blk else 0.0
        print(f"  [WARMUP Block {wb+1}/{args.warmup_blocks}] mean EV = {mean_ev:.4f} (target >= {args.warmup_ev_target:.2f})", flush=True)
        if mean_ev >= float(args.warmup_ev_target):
            print("  -> Critic Warm-up gate PASSED! Proceeding to R0-R2 curriculum.", flush=True)
            break

    # === 7. R0 -> R1 -> R2 Three-Stage Curriculum (Blocks 1..B, Locked Eval every Block) ===
    prev_good_state = {k: copy.deepcopy(regs[k]["actor"].state_dict()) for k in regs}
    for blk in range(1, int(args.blocks) + 1):
        if stop_request["signal"]:
            break
        st_cfg = curriculum_stage_for_block(blk, int(args.blocks))
        print(
            f"\n=== [BLOCK {blk}/{args.blocks}: {st_cfg['stage']}] "
            f"mix=(nom={st_cfg['nom_frac']:.0%}, res={st_cfg['res_frac']:.0%}@{st_cfg['res_scale']:.1f}x, stress={st_cfg['stress_frac']:.0%}) "
            f"| open={st_cfg['open_heads']} | lr_mult={st_cfg['lr_mult']} ===",
            flush=True,
        )
        configure_trainable_heads(st_cfg["open_heads"], st_cfg["lr_mult"])

        for _u in range(int(args.updates_per_block)):
            if stop_request["signal"]:
                break
            run_one_ppo_update(step_counter, stage_cfg=st_cfg, critic_only=False)
            step_counter += 1

        ev_res = eval_locked_panel(f"blk{blk:02d}_{st_cfg['stage'][:2]}")
        val_history.append(ev_res)

        # Rollback guard: if body falls spike sharply (>15% of lanes), roll back to previous clean block!
        bg_rate = (ev_res["hw_nominal"]["bg"] + ev_res["hw_calibrated_v1"]["bg"]) / float(lanes)
        if bg_rate > 0.15:
            print(f"  [GUARD ROLLBACK] Block {blk} body_fall rate {bg_rate:.2%} > 15% -> reverting actor to previous block!", flush=True)
            for k in regs:
                regs[k]["actor"].load_state_dict(prev_good_state[k], strict=True)
        else:
            prev_good_state = {k: copy.deepcopy(regs[k]["actor"].state_dict()) for k in regs}
            _register_candidate(ev_res["score_comb"], f"blk{blk:02d}_{st_cfg['stage'][:2]}", ev_res)

        write_json(
            args.output / "step29_progress_summary.json",
            {
                "schema": "quadsmash-step29-sim2real-finetune-v1",
                "base_ckpt": str(args.base_ckpt.resolve()),
                "robot_usd": active_usd,
                "mass_kg": round(mass_kg, 4),
                "physics_dt": float(cfg.sim.dt),
                "arm_prep_s": float(args.arm_prep_s),
                "piper_mode": args.piper_mode,
                "servo_cfg": servo_cfg.to_dict(),
                "leg_cfg": leg_cfg.to_dict(),
                "top2_candidates": [
                    {"rank": i + 1, "score": sc, "tag": tg, "path": str(pth)}
                    for i, (sc, tg, pth) in enumerate(top_candidates[:2])
                ],
                "val_history": val_history,
                "update_logs": update_logs,
            },
        )

    print(f"\n=== [STEP 29 SIM2REAL FINETUNE DONE] Top-2 candidates saved in {args.output} ===", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
