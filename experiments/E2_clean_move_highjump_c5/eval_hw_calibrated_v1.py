#!/usr/bin/env python3
"""Hardware-Calibrated Sim2Real Evaluator (`eval_hw_calibrated_v1`) on Fixed `FIXED128` / Zone-FIXED128.

Evaluates Step 28 (zero-update baseline) and Step 29 Sim2Real-finetuned checkpoints on a LOCKED
benchmark grid across:
  - `clean_nominal`: clean 16 kHz PhysX reference (zero sensor noise, legacy arm caps)
  - `hw_calibrated_nominal`: `piper_real_caps=True` + calibrated 3-layer PiPER servo (`MotionCtrl_2`)
                             + 69%-SoC Go2 back-EMF torque envelope + shared causal Butterworth `dq_arm`
  - `eval_hw_calibrated_v1`: full hardware-consistent Sim2Real panel (3-layer PiPER servo + 69%-SoC
                             back-EMF + 1.0x multi-timescale causal sensor noise & dropouts +
                             physically-consistent episode-fixed DR around 21.470 kg + R2.1)
  - `eval_hw_stress_65soc_drop5`: boundary stress (65% SoC + up to 5-frame burst ball dropouts)
  - `legacy_sim2real_69soc_friction`: exact regression tracker matching Step 18B's `sim2real_69soc_friction`

Outputs the complete 6-level IROS CSSR funnel + BMS/PiPER safety audit JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
SIM2REAL_ROOT = Path("/home/autodrive/LZQW/unitree_smash_sim2real_test")
for _p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(SIM2REAL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

PIPER_MAX_NM = [30.0, 32.0, 25.0, 12.0, 12.0, 8.0]
DEFAULT_SYSID_JSON_0XAD = HERE / "actuator_models/sysid_calibrated_params_0xAD_v2.json"
DEFAULT_SYSID_JSON_0X00 = HERE / "actuator_models/sysid_calibrated_params_v1.json"
DEFAULT_SYSID_JSON = DEFAULT_SYSID_JSON_0XAD


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_6level_funnel(
    cases: list[dict],
    recs: dict[int, dict],
    scored_rel: list[dict],
    scored_str: list[dict],
    hw_tel: dict[str, Any],
) -> dict[str, Any]:
    """6-level IROS Sim2Real CSSR cascade & failure decomposition."""
    n = len(cases)
    l1_air_string = sum(1 for i in range(n) if scored_rel[i]["qualified_airborne_string_contact"])
    l1_frame = sum(1 for i in range(n) if (not scored_rel[i]["qualified_airborne_string_contact"]) and recs[i].get("frame_hit"))
    l1_whiff = n - l1_air_string - l1_frame

    l2_attack_rel = sum(
        1 for i in range(n)
        if scored_rel[i]["qualified_airborne_string_contact"]
        and recs[i].get("released")
        and recs[i].get("outgoing_velocity_mps", [0.0])[0] > 0.0
        and float(np.linalg.norm(recs[i].get("outgoing_velocity_mps", [0.0, 0.0, 0.0]))) >= 4.5
    )
    l2_attack_str = sum(
        1 for i in range(n)
        if scored_str[i]["qualified_airborne_string_contact"]
        and recs[i].get("released")
        and recs[i].get("outgoing_velocity_mps", [0.0])[0] > 0.0
        and recs[i].get("outgoing_velocity_mps", [0.0, 0.0, 0.0])[2] <= -1.0
        and float(np.linalg.norm(recs[i].get("outgoing_velocity_mps", [0.0, 0.0, 0.0]))) >= 5.0
    )
    l3_legal_cross = sum(
        1 for i in range(n)
        if scored_rel[i]["qualified_airborne_string_contact"]
        and recs[i].get("crossed_net")
        and (not recs[i].get("shuttle_net_contact"))
        and (not recs[i].get("robot_net_fault"))
    )
    l4_target_rel = sum(1 for i in range(n) if scored_rel[i]["ball_side_complete_except_recovery"])
    l4_target_str = sum(1 for i in range(n) if scored_str[i]["ball_side_complete_except_recovery"])
    l5_cssr_rel = sum(1 for i in range(n) if scored_rel[i]["complete5"])
    l5_cssr_str = sum(1 for i in range(n) if scored_str[i]["complete5"])
    pa_rel = sum(1 for i in range(n) if cases[i].get("panel") == "A" and scored_rel[i]["complete5"])
    pb_rel = sum(1 for i in range(n) if cases[i].get("panel") == "B" and scored_rel[i]["complete5"])
    pa_str = sum(1 for i in range(n) if cases[i].get("panel") == "A" and scored_str[i]["complete5"])
    pb_str = sum(1 for i in range(n) if cases[i].get("panel") == "B" and scored_str[i]["complete5"])

    bg = sum(1 for i in range(n) if recs[i].get("jump", {}).get("body_landing"))
    rnet = sum(1 for i in range(n) if recs[i].get("robot_net_fault"))
    bnet = sum(1 for i in range(n) if scored_rel[i]["qualified_airborne_string_contact"] and recs[i].get("shuttle_net_contact"))
    loob = sum(
        1 for i in range(n)
        if scored_rel[i]["qualified_airborne_string_contact"]
        and (not recs[i].get("shuttle_net_contact"))
        and math.isfinite(recs[i]["first_landing_m"][0])
        and recs[i]["first_landing_m"][0] > 4.0
    )
    woob = sum(
        1 for i in range(n)
        if scored_rel[i]["qualified_airborne_string_contact"]
        and (not recs[i].get("shuttle_net_contact"))
        and math.isfinite(recs[i]["first_landing_m"][1])
        and abs(recs[i]["first_landing_m"][1]) > 1.0
    )
    bms_safe_n = int(hw_tel.get("bms_69soc_safe_count", n))
    l6_hw_safe_cssr_rel = min(l5_cssr_rel, bms_safe_n)

    return {
        "n": n,
        "funnel_6level": {
            "L1_airborne_string_contact": {"k": l1_air_string, "pct": round(100.0 * l1_air_string / n, 2), "frame_hits": l1_frame, "whiffs": l1_whiff},
            "L2_attack_vel_angle": {"rel_k": l2_attack_rel, "rel_pct": round(100.0 * l2_attack_rel / n, 2), "str_k": l2_attack_str, "str_pct": round(100.0 * l2_attack_str / n, 2)},
            "L3_legal_net_cross": {"k": l3_legal_cross, "pct": round(100.0 * l3_legal_cross / n, 2)},
            "L4_target_zone_hit": {"rel_k": l4_target_rel, "rel_pct": round(100.0 * l4_target_rel / n, 2), "str_k": l4_target_str, "str_pct": round(100.0 * l4_target_str / n, 2)},
            "L5_upright_landing_CSSR": {"rel_k": l5_cssr_rel, "rel_pct": round(100.0 * l5_cssr_rel / n, 2), "str_k": l5_cssr_str, "str_pct": round(100.0 * l5_cssr_str / n, 2)},
            "L6_zero_hw_bms_fault_CSSR": {"rel_k": l6_hw_safe_cssr_rel, "bms_safe_k": bms_safe_n, "body_falls": bg, "robot_net_faults": rnet},
        },
        "pa_rel": pa_rel,
        "pb_rel": pb_rel,
        "pa_str": pa_str,
        "pb_str": pb_str,
        "failures": {"whiff": l1_whiff, "frame_hit": l1_frame, "bnet": bnet, "loob": loob, "woob": woob, "body_fall": bg, "rnet": rnet},
        "hardware_telemetry": hw_tel,
    }


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy-ckpt",
        type=Path,
        default=HERE / "final_2147kg_calibrated_champion/step28_it15_move_pb_champion.pt",
    )
    parser.add_argument(
        "--piper-mode",
        choices=("0xAD", "0x00"),
        default="0xAD",
        help="Default PiPER firmware SysID profile when --sysid-json is omitted (0xAD=2026-12-08 high-follow v2, 0x00=default v1).",
    )
    parser.add_argument("--sysid-json", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=[
            "clean_nominal",
            "hw_calibrated_nominal",
            "eval_hw_calibrated_v1",
            "eval_hw_stress_65soc_drop5",
            "legacy_sim2real_69soc_friction",
        ],
    )
    parser.add_argument("--physics-dt", type=float, default=6.25e-5, help="Exact 16 kHz = 6.25e-5")
    parser.add_argument("--robot-usd", type=str, default="measured_calibrated")
    parser.add_argument("--sensor-mode", choices=("mocap", "camera"), default="mocap")
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg,
        resolve_task_contract,
        zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import (
        relaxed_scoring_protocol,
        score_terminal_episode,
    )
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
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
        decode_norm_to_q,
        encode_q_to_norm,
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

    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)
    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    trained = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    meta_c = (
        trained.get("metadata", {}).get("causal_highz_dual")
        or trained.get("metadata", {}).get("t2_30nm_complete5")
        or {}
    )
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract["relaxed_scoring"])
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    policy_exec = resolve_contract(trained)[0]
    rec_mode = policy_exec["recovery_gate"]

    f128_cases, f128_identity = fixed128_cases(contract["protocol_sha256"], args.seed)
    assert len(f128_cases) == 128

    sysid_path = (
        args.sysid_json
        if args.sysid_json is not None
        else (DEFAULT_SYSID_JSON_0XAD if args.piper_mode == "0xAD" else DEFAULT_SYSID_JSON_0X00)
    )
    servo_cfg = PiperPosServoConfig.load_json(sysid_path) if sysid_path.is_file() else PiperPosServoConfig()
    leg_cfg = Go2LegActuatorConfig.load_json(sysid_path) if sysid_path.is_file() else Go2LegActuatorConfig()
    print(
        f"[EVAL_HW_CAL_V1] ckpt={args.policy_ckpt.name} | dt={args.physics_dt} | mode={args.piper_mode} | "
        f"servo={servo_cfg.source_sysid} (deadtime={servo_cfg.cmd_deadtime_s*1000:.1f}ms) | "
        f"leg={leg_cfg.source_sysid} (delay={leg_cfg.tau_delay_s*1000:.1f}ms, lag={leg_cfg.t_lag_s*1000:.1f}ms, fric={leg_cfg.coulomb_tau_nm:.2f}Nm)",
        flush=True,
    )

    cfg = make_task_cfg(128, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 8.0
    cfg.seed = int(args.seed)
    cfg.sim.device = args.physics_device
    usd_ov = resolve_robot_usd_override(args.robot_usd, trained.get("metadata", {}))
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    class NativeHwCalibEnv(SuperMimicEnvV1, FrozenPanelEnv):
        _hw_piper_servo: Any = None
        _hw_leg_actuator: Any = None
        _hw_obs_override: torch.Tensor | None = None
        _hw_arm_ids_t: torch.Tensor | None = None
        _hw_leg_ids_t: torch.Tensor | None = None
        _hw_leg_ids_list: list[int] | None = None
        _hw_zero_leg_eff: torch.Tensor | None = None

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
            from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4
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
            elif self._hw_zero_leg_eff is not None and self._hw_leg_ids_list is not None:
                self.robot.set_joint_effort_target(self._hw_zero_leg_eff, joint_ids=self._hw_leg_ids_list)

    env = NativeHwCalibEnv(
        cfg,
        cases=f128_cases,
        reset_noise=zero_panel_reset_noise(128, args.seed),
        residual_policy_checkpoint=source,
        g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    print(f"[EVAL_HW_CAL_V1] USD={active_usd} | mass={mass_kg:.4f} kg | profiles={args.profiles}", flush=True)

    # Load 4-regime actor
    def _load_actor(key: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(trained[key], strict=True)
        a.configure_approach_gate(policy_exec.get("arm_preparation_seconds", 0.25))
        a.eval()
        return a

    actor_nom = _load_actor("actor")
    actor_hz = _load_actor("actor_highz_specialist") if "actor_highz_specialist" in trained else None
    actor_ext = _load_actor("actor_ext_highz_specialist") if "actor_ext_highz_specialist" in trained else None
    actor_lf = _load_actor("actor_lf_specialist") if "actor_lf_specialist" in trained else None
    if actor_hz is not None:
        exec_actor = CausalHighZGatedDualActor(
            actor_nom,
            actor_hz,
            env,
            dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)),
            dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
            actor_ext_hz=actor_ext,
            dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)),
            dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
            actor_lf=actor_lf,
            dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)),
            dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
            fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)),
            fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
        )
    else:
        exec_actor = actor_nom

    phys_dr = PhysicallyConsistentDR(env, PhysicalDRConfig(), seed=args.seed + 101)
    piper_servo = PiperPosServoTorch(128, device, servo_cfg, dt_ctrl=0.01, dt_sim=cfg.sim.dt)
    go2_leg_act = Go2LegActuatorTorch(128, device, leg_cfg, dt_ctrl=0.01)
    go2_bemf = Go2BackEmfBmsEnvelopeTorch(128, device, Go2BackEmfBmsConfig())
    noise_cfg = MultiTimescaleNoiseConfig(sensor_mode=args.sensor_mode)
    noise_eng = Sim2RealObsNoiseEngine(128, device, noise_cfg, seed=args.seed + 202)
    dr_gen = torch.Generator(device=device).manual_seed(args.seed + 303)

    arm_ids = env.joint_ids[12:]
    leg_ids_list = list(env.joint_ids[:12])
    leg_ids_t = torch.tensor(leg_ids_list, dtype=torch.long, device=device)
    arm_ids_t = torch.tensor(arm_ids, dtype=torch.long, device=device)
    nom_leg_armature = env.robot.data.joint_armature[:, leg_ids_t].clone()
    env._hw_leg_ids_t = leg_ids_t
    env._hw_leg_ids_list = leg_ids_list
    env._hw_zero_leg_eff = torch.zeros((128, 12), dtype=torch.float32, device=device)
    piper_lim_t = torch.tensor(PIPER_MAX_NM, device=device)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    rc = env._sm_residual_controller.reference_controller

    results_by_profile: dict[str, Any] = {}

    for prof in args.profiles:
        t0 = time.perf_counter()
        use_hw_caps = prof in ("hw_calibrated_nominal", "eval_hw_calibrated_v1", "eval_hw_stress_65soc_drop5")
        use_servo = prof in ("hw_calibrated_nominal", "eval_hw_calibrated_v1", "eval_hw_stress_65soc_drop5")
        use_bemf = prof in ("hw_calibrated_nominal", "eval_hw_calibrated_v1", "eval_hw_stress_65soc_drop5")
        use_causal_filter = prof in ("hw_calibrated_nominal", "eval_hw_calibrated_v1", "eval_hw_stress_65soc_drop5")
        use_full_dr = prof in ("eval_hw_calibrated_v1", "eval_hw_stress_65soc_drop5")
        use_legacy_s2r = (prof == "legacy_sim2real_69soc_friction")

        act_state = configure_env_actuators(
            env,
            hw_unlocked=True,
            hip_thigh_nm=float(meta_c.get("hip_thigh_nm", 23.5)),
            calf_nm=float(meta_c.get("base_calf_nm", 23.5)),
            hip_thigh_vel=float(meta_c.get("hip_thigh_vel", 30.0)),
            calf_vel=15.7 if use_hw_caps else float(meta_c.get("calf_vel", 30.0)),
            leg_kp=25.0,
            leg_kd=0.50,
            piper_real_caps=use_hw_caps,
        )
        # Apply calibrated PiPER inner-loop PD gains, real velocity limits (incl. 0xAD J3/J5), & Go2 leg armature
        if use_hw_caps:
            kp_arm = torch.tensor(servo_cfg.kp_eq, dtype=torch.float32, device=device)
            kd_arm = torch.tensor(servo_cfg.kd_eq, dtype=torch.float32, device=device)
            vel_arm = torch.maximum(
                torch.tensor(servo_cfg.dq_max_rad_s, dtype=torch.float32, device=device),
                torch.tensor(PIPER_HARD_VEL_LIMIT_RAD_S, dtype=torch.float32, device=device),
            )
            act_state["kp"][:, arm_ids] = kp_arm[None, :]
            act_state["kd"][:, arm_ids] = kd_arm[None, :]
            act_state["vel"][:, arm_ids] = torch.maximum(act_state["vel"][:, arm_ids], vel_arm[None, :])
            env.robot.write_joint_stiffness_to_sim(act_state["kp"], env_ids=act_state["all_dev"])
            env.robot.write_joint_damping_to_sim(act_state["kd"], env_ids=act_state["all_dev"])
            env.robot.write_joint_velocity_limit_to_sim(act_state["vel"], env_ids=act_state["all_dev"])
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
            env.robot.write_joint_armature_to_sim(
                torch.full_like(nom_leg_armature, float(leg_cfg.rotor_armature_kgm2)),
                joint_ids=leg_ids_list,
                env_ids=act_state["all_dev"],
            )
        else:
            env.robot.write_joint_armature_to_sim(
                nom_leg_armature,
                joint_ids=leg_ids_list,
                env_ids=act_state["all_dev"],
            )
            env.robot.set_joint_effort_target(env._hw_zero_leg_eff, joint_ids=leg_ids_list)

        phys_dr.apply_episode_dr(1.0 if use_full_dr else 0.0)
        low_soc_mask = torch.ones(128, dtype=torch.bool, device=device) if prof == "eval_hw_stress_65soc_drop5" else None
        go2_bemf.reset(dr_scale=(1.0 if use_full_dr else 0.0), low_soc_mask=low_soc_mask, generator=dr_gen)

        noise_eng.set_lane_curriculum(
            noise_scales=(1.0 if use_full_dr else 0.0),
            dropout_stress_mask=(torch.ones(128, dtype=torch.bool, device=device) if prof == "eval_hw_stress_65soc_drop5" else None),
        )
        noise_eng.reset()

        env._hw_piper_servo = None
        env._hw_leg_actuator = None
        env._hw_obs_override = None
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        obs, _ = wrapper.reset()
        q_arm_0 = env.robot.data.joint_pos[:, arm_ids_t].clone()
        q_leg_0 = env.robot.data.joint_pos[:, leg_ids_t].clone()
        piper_servo.reset(q_init=q_arm_0, dr_scale=(1.0 if use_full_dr else 0.0), generator=dr_gen)
        go2_leg_act.reset(q_init_12=q_leg_0, dr_scale=(1.0 if use_full_dr else 0.0), generator=dr_gen)

        bms_guard = Go2BMS69SoCGuard(128, act_state["leg_ids"], device, dt_s=0.01)
        ep0_active = torch.ones(128, dtype=torch.bool, device=device)
        peak_arm_r = torch.zeros(128, device=device)
        peak_base_z = torch.zeros(128, device=device)
        min_v_bus = torch.full((128,), 35.0, device=device)
        peak_power_w = torch.zeros(128, device=device)

        legacy_gen = torch.Generator(device=device).manual_seed(args.seed + 999)
        cursor = len(env.rally_records)
        first_rec: dict[int, dict[str, Any]] = {}
        pub = obs["policy"].clone()

        with torch.inference_mode():
            for tick in range(820):
                q_arm_meas = env.robot.data.joint_pos[:, arm_ids_t]
                if use_causal_filter:
                    obs_in = noise_eng.perturb(pub, q_arm_abs_6=q_arm_meas)
                elif use_legacy_s2r:
                    obs_in = pub.clone()
                    obs_in[:, 0:3] += torch.randn((128, 3), generator=legacy_gen, device=device) * 0.025
                    obs_in[:, 3:6] += torch.randn((128, 3), generator=legacy_gen, device=device) * 0.020
                    obs_in[:, 6:9] += torch.randn((128, 3), generator=legacy_gen, device=device) * 0.008
                    obs_in[:, 9:21] += torch.randn((128, 12), generator=legacy_gen, device=device) * 0.004
                    obs_in[:, 27:39] += torch.randn((128, 12), generator=legacy_gen, device=device) * 0.04
                    bp = (obs_in[:, 67:68] > 0.5).float()
                    obs_in[:, 61:64] += torch.randn((128, 3), generator=legacy_gen, device=device) * 0.010 * bp
                    obs_in[:, 64:67] += torch.randn((128, 3), generator=legacy_gen, device=device) * 0.10 * bp
                else:
                    obs_in = pub

                rg = recovery_gate(env.rally, obs_in, mode=rec_mode).reshape(-1, 1)
                res = exec_actor._gated_distribution(obs_in, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)

                j_clock = pub[:, 775]
                kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                    rc,
                    j_clock,
                    active_mask=(j_clock >= 2.00 - 1e-5),
                    dz_thr_m=float(meta_c.get("dz_thr", 0.024)),
                    dz_span_m=float(meta_c.get("dz_span", 0.085)),
                    base_calf_nm=float(meta_c.get("base_calf_nm", 23.5)),
                    max_calf_nm=float(meta_c.get("calf_nm", 40.5)),
                    base_kp=25.0,
                    max_kp=float(meta_c.get("push_kp", 31.8)),
                    base_kd=0.50,
                    min_kd=float(meta_c.get("push_kd", 0.44)),
                    push_lo=float(meta_c.get("push_local_lo", 1.04)),
                    push_hi=float(meta_c.get("push_local_hi", 1.21)),
                )
                kd_l = apply_causal_posthit_landing_settle_kd(
                    kd_l, obs_in, j_clock, rg, env.rally.release_time, meta_c, active_mask=(j_clock >= 2.00 - 1e-5), rc=rc
                )
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=float(meta_c.get("base_calf_nm", 23.5)))

                if use_full_dr:
                    kp_l = kp_l * phys_dr.leg_kp_scale
                    kd_l = kd_l * phys_dr.leg_kd_scale
                elif use_legacy_s2r:
                    kp_l = kp_l * 0.95
                    kd_l = kd_l * 1.05
                    cf_l = cf_l * 0.95

                if use_bemf:
                    dq_leg = env.robot.data.joint_vel[:, leg_ids_t]
                    tau_prev = env.robot.data.applied_torque
                    p_w = (tau_prev[:, env.joint_ids].abs() * env.robot.data.joint_vel[:, env.joint_ids].abs()).sum(dim=-1)
                    peak_power_w = torch.where(ep0_active, torch.maximum(peak_power_w, p_w), peak_power_w)
                    tau_peak_12 = torch.cat(
                        (
                            torch.full((128, 8), float(meta_c.get("hip_thigh_nm", 23.5)), device=device),
                            cf_l[:, None].expand(-1, 4),
                        ),
                        dim=-1,
                    )
                    tau_env_12 = go2_bemf.compute_effort_limits(dq_leg, tau_peak_12, total_power_proxy_w=p_w)
                    cf_l = tau_env_12[:, 8:12]
                    min_v_bus = torch.where(ep0_active, torch.minimum(min_v_bus, go2_bemf.v_bus_live), min_v_bus)

                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

                # Step environment cleanly: when hardware-consistent mode is active, NativeHwCalibEnv
                # feeds noisy `obs_in` to `_sm_residual_controller` AND shapes PiPER 6-DoF targets
                # through the calibrated 3-layer `PiperPosServoTorch` without corrupting `last_action`!
                env._hw_arm_ids_t = arm_ids_t
                env._hw_piper_servo = piper_servo if use_servo else None
                env._hw_leg_actuator = go2_leg_act if use_servo else None
                env._hw_obs_override = obs_in if (use_causal_filter or use_legacy_s2r) else None
                obs_n, _, _, _ = wrapper.step(res)

                pub = obs_n["policy"].clone()
                d = env.robot.data
                m0 = ep0_active & (j_clock >= 2.00 - 1e-5)
                if bool(m0.any()):
                    tau = d.applied_torque
                    bms_guard.update(tau, active_mask=m0)
                    arm_r = (tau[:, arm_ids_t].abs() / piper_lim_t[None, :]).amax(dim=1)
                    peak_arm_r = torch.where(m0, torch.maximum(peak_arm_r, arm_r), peak_arm_r)
                    rz = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
                    peak_base_z = torch.where(m0, torch.maximum(peak_base_z, rz), peak_base_z)

                for rec in env.rally_records[cursor:]:
                    ln = int(rec["env_id"])
                    if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec
                        ep0_active[ln] = False
                cursor = len(env.rally_records)
                if len(first_rec) == 128:
                    break

        if len(first_rec) < 128:
            rem = torch.tensor([i for i in range(128) if i not in first_rec], dtype=torch.long, device=device)
            env._inside_step = True
            try:
                env.reset_time_outs[rem] = True
                env._reset_idx(rem)
            finally:
                env._inside_step = False
            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec

        scored_r = [score_terminal_episode(first_rec[i], scoring_rel) for i in range(128)]
        scored_s = [score_terminal_episode(first_rec[i], scoring_str) for i in range(128)]
        hw_tel = {
            "piper_real_caps": use_hw_caps,
            "piper_3layer_servo": use_servo,
            "go2_leg_sysid_actuator": use_servo,
            "go2_69soc_bemf": use_bemf,
            "peak_piper_tau_ratio": round(float(peak_arm_r.max().item()), 3),
            "p95_piper_tau_ratio": round(float(torch.quantile(peak_arm_r, 0.95).item()), 3),
            "median_apex_base_z_m": round(float(peak_base_z.median().item()), 3),
            "min_v_bus_v": round(float(min_v_bus.min().item()), 2) if use_bemf else None,
            "peak_power_proxy_w": round(float(peak_power_w.max().item()), 1) if use_bemf else None,
            **bms_guard.summary_dict(),
        }
        summ = summarize_6level_funnel(f128_cases, first_rec, scored_r, scored_s, hw_tel)
        summ["wall_s"] = round(time.perf_counter() - t0, 1)
        results_by_profile[prof] = summ
        f5 = summ["funnel_6level"]["L5_upright_landing_CSSR"]
        f1 = summ["funnel_6level"]["L1_airborne_string_contact"]
        print(
            f"  [{prof:32s}] ({summ['wall_s']:5.1f}s) "
            f"L1_qstr={f1['k']:3d}/128 | CSSR_REL={f5['rel_k']:3d}/128 ({f5['rel_pct']:5.2f}%) "
            f"[PA={summ['pa_rel']}/64 PB={summ['pb_rel']}/64] | CSSR_STR={f5['str_k']:3d}/128 ({f5['str_pct']:5.2f}%) "
            f"| bg={summ['failures']['body_fall']:2d} rnet={summ['failures']['rnet']} "
            f"| PiPER={hw_tel['peak_piper_tau_ratio']:.2f}x BMS={hw_tel['bms_69soc_safe_count']}/128({hw_tel['peak_sum12_tau_nm']}Nm)",
            flush=True,
        )

    out = {
        "schema": "quadsmash-eval-hw-calibrated-v1",
        "policy_ckpt": str(args.policy_ckpt.resolve()),
        "policy_sha256": sha256_file(args.policy_ckpt),
        "robot_usd": active_usd,
        "mass_kg": round(mass_kg, 4),
        "physics_dt": float(args.physics_dt),
        "sensor_mode": args.sensor_mode,
        "piper_mode": args.piper_mode,
        "sysid_json": str(sysid_path.resolve()) if sysid_path.is_file() else str(sysid_path),
        "piper_servo_cfg": servo_cfg.to_dict(),
        "go2_leg_actuator_cfg": leg_cfg.to_dict(),
        "panel_identity": f128_identity,
        "profiles": results_by_profile,
    }
    out_file = args.output / "eval_hw_calibrated_v1_summary.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[EVAL_HW_CAL_V1 DONE] Saved -> {out_file}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
