"""Typed configuration and presets for Mocap-Driven ETH Normal Badminton Hitting (PPO/N-P3O + WM).

Key design pillars:
  1. Motion-Capture (动捕) Real-Time Shuttle Sensing — NO active perception / camera FoV overhead:
       - Go2 directly observes real-time 3D shuttlecock position & velocity from mocap
         (with configurable tiny mm-level mocap noise & 1-2 frame latency DR) plus
         causal RK4 interception targets `(p*_EE, n*_EE, v*_EE, T)`.
  2. Network & Training Framework Inherited from Jump-Smash (`E2_clean_move_highjump_c5`):
       - `ObsNormalizer` (`clip ±8.0`) + Unified `LayerNorm + ELU` trunk `(512, 256, 128)`
         with decoupled Leg (12D) & Arm (6D) residual heads (`tanh`-bounded, small-gain init,
         separate leg/arm log-std, zero dual-actor mode averaging!).
       - `NormalHitTransitionWorldModel` (`LayerNorm + SiLU`, `384x384`, GPU `TransitionRingBuffer`,
         1-step trust-region imagined gradient guidance with `wm_trust_da` clamp & loss gate).
       - Hit-window sample upweighting (2.5x on pre-hit/strike ticks), Smooth-L1 critic loss,
         KL early-stopping, EMA shadow actor weights, and held-out deterministic `DEV_VAL` selection.
       - Real-robot calibrated Go2 69%-SoC BMS `sum(|tau_12|) > 230 Nm` monitor & N-P3O constraints.
  3. ETH Science Robotics (2025) Whole-Body Normal-Hit Task Formulation:
       - 100 Hz unified 18-DoF whole-body control (12 Go2 legs + 6 PiPER arm).
       - 6 consecutive swing targets per episode (~2.0 s apart) + 10% stand-still envs.
       - Time-based EE position/orientation/velocity tracking rewards (Table S2, Eq. S3-S5) +
         asymmetric privileged/preemptive critic (Table S3).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
import json
from pathlib import Path
from typing import Any


DEFAULT_G07_EXECUTION_ROOT = Path("/home/autodrive/LZQW/unitree_smash")
DEFAULT_QUADSMASH_CODE_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
DEFAULT_SIM2REAL_ROOT = Path("/home/autodrive/LZQW/unitree_smash_sim2real_test")
DEFAULT_WITH_DOCK_RAW_USD_PATH = Path("/home/autodrive/LZQW/Go2_Piper_v2_Isaac/with_dock/Go2_Piper_with_dock.usdc")
DEFAULT_MEASURED_RAW_USD_PATH = Path("/home/autodrive/LZQW/Go2_Piper_v2_Isaac/with_dock/measured/Go2_Piper_measured.usdc")
DEFAULT_WITH_DOCK_6061_USD_PATH = Path(__file__).resolve().parent / "assets" / "Go2_Piper_with_dock_6061.usda"
DEFAULT_MEASURED_CALIBRATED_USD_PATH = Path(__file__).resolve().parent / "assets" / "Go2_Piper_measured_calibrated.usda"
DEFAULT_WITH_DOCK_USD_PATH = DEFAULT_MEASURED_CALIBRATED_USD_PATH
LEGACY_V4_R3_USD_REL = Path("assets/quadsmash_full_racket_v4_r3.usd")


@dataclass
class RobotActuatorConfig:
    """Go2 EDU + PiPER actuator limits, PD gains, and action scaling."""

    # Control & simulation timing (100 Hz control, matching both ETH & jump-smash contract)
    control_dt_s: float = 0.01
    physics_dt_s: float = 0.002  # 500 Hz fast training; use 0.001 s (1 kHz) for sim2real polish

    # Tanh-bounded joint target offsets around default pose (rad), inspired by Clean3HeadResidualActorCritic
    # Using tanh * scale prevents unbounded target spikes and keeps smooth hardware-safe saturation!
    use_tanh_action_bound: bool = True
    leg_action_scale_rad: float = 0.75  # With tanh: bounded in [-0.75, +0.75] rad around default stance
    arm_action_scale_rad: float = 2.65  # With tanh: unlocks 100% of PiPER elbow/wrist workspace (limits clamped cleanly)
    action_clip: float = 1.0  # Bound on raw/tanh action

    # Go2 EDU hardware torque/velocity envelope in QuadSmash order:
    #   [FL/FR/RL/RR hip (4), thigh (4), calf (4)]
    # Mass-scaled PD for 21.47 kg loaded robot calibrated from 1 kHz PhysX sweep (kp=42/38/34/28/25, kd=0.50/0.92/1.45):
    #   kp=38, kd=1.25 cuts peak BMS sum12_tau (~140 Nm) & impact_z while improving landing stability (+2-7% legal)!
    go2_hip_thigh_effort_nm: float = 23.7
    go2_calf_effort_nm: float = 35.0  # Real hardware peak is 45.4 Nm; 35 Nm preserves BMS headroom
    go2_hip_thigh_vel_rad_s: float = 30.1
    go2_calf_vel_rad_s: float = 15.7
    go2_kp: float = 38.0
    go2_kd: float = 1.25

    # AgileX PiPER hardware torque/velocity envelope
    piper_real_caps: bool = True
    piper_effort_nm: tuple[float, ...] = (30.0, 32.0, 25.0, 12.0, 12.0, 8.0)
    piper_vel_rad_s: tuple[float, ...] = (3.14, 3.14, 3.14, 3.92, 3.92, 3.92)
    piper_kp: float = 80.0
    piper_kd: float = 4.0
    enforce_arm_slew_rate: bool = False
    arm_max_slew_rad_s: float = 6.0

    # Go2 neutral standing base height & collision-free badminton-ready arm pose
    nominal_base_height_m: float = 0.315
    use_badminton_ready_arm_default: bool = True
    badminton_ready_arm_rad: tuple[float, ...] = (0.078686, 1.201023, -2.585356, -0.156470, -1.056915, 0.135330)


@dataclass
class TargetSamplingConfig:
    """Multi-target badminton court & interception command distribution calibrated to Go2 + PiPER."""

    num_targets_per_episode: int = 6  # ETH Table S4: 6 consecutive targets
    target_interval_s: float = 2.0  # ~2.0 s between consecutive hits
    # Full 2.0 s uniform phase spread matches target_interval_s -> constant ~100 hits/iter (zero phase-wave starvation!)
    first_target_time_min_s: float = 1.2
    first_target_time_max_s: float = 3.2
    post_last_target_tail_s: float = 1.0
    standing_env_ratio: float = 0.10  # 10% stand-still environments (ETH Table S4)
    no_target_slot_prob: float = 0.08

    # Own-court coordinate frame (matches unitree_smash/configs/court_net_v4.json)
    net_plane_x_m: float = 1.50
    net_center_top_m: float = 1.524
    court_home_xy_m: tuple[float, float] = (-0.50, 0.00)

    # Full-difficulty target interception region calibrated to Go2_Piper_measured_calibrated.usda
    # Expanded upper bound to 1.48 m (closing the 1.30-1.45 m dead zone with jump-smash!)
    # At full difficulty: 80% in [0.78, 1.30] m core sweet-spot + 20% in [1.30, 1.48] m high overlap band
    target_x_range_m: tuple[float, float] = (-2.10, 1.00)
    target_y_range_m: tuple[float, float] = (-1.85, 1.85)
    target_z_range_m: tuple[float, float] = (0.78, 1.48)
    core_z_range_m: tuple[float, float] = (0.78, 1.30)
    high_overlap_z_range_m: tuple[float, float] = (1.30, 1.48)
    high_overlap_z_prob: float = 0.20
    max_step_distance_m: float = 2.20

    # Tactical target landing zones (for future AlphaZero opponent displacement!)
    #   0: deep_left  x=[3.6, 5.8], y=[+0.65, +1.80]
    #   1: deep_center x=[3.8, 5.9], y=[-0.65, +0.65]
    #   2: deep_right x=[3.6, 5.8], y=[-1.80, -0.65]
    #   3: front_drop x=[2.25, 3.35], y=[-1.35, +1.35] (optional prob)
    use_ballistic_return_targets: bool = True
    use_tactical_landing_zones: bool = True
    front_drop_zone_prob: float = 0.12
    opponent_aim_x_range_m: tuple[float, float] = (2.60, 6.00)
    opponent_aim_y_range_m: tuple[float, float] = (-1.80, 1.80)
    normal_elev_deg_range: tuple[float, float] = (6.0, 62.0)
    normal_yaw_deg_range: tuple[float, float] = (-42.0, 42.0)
    swing_speed_range_mps: tuple[float, float] = (-1.2, 6.2)

    # Configurable defensive recovery ready position jitter around court_home_xy_m (for multi-rally agility)
    ready_pos_jitter_xy_m: float = 0.45

    # Shuttlecock physics model
    #   "quadsmash_v2": k = 0.0254423/m (matches pinned unitree_smash FullRacketEnvV4)
    #   "eth_real":     L = 4.1 m (k = 0.2439/m, feathered badminton shuttlecock)
    shuttle_physics_mode: str = "quadsmash_v2"
    eth_aero_length_range_m: tuple[float, float] = (3.7, 4.5)
    quadsmash_drag_k_per_m: float = 0.025442307692307694
    # Measured directly on 16/16 stringbed impacts in locked 16 kHz PhysX FullRacketEnvV4:
    #   e_eff = 0.5841 +/- 0.0040, tangential retention alpha_t = 0.7295 +/- 0.0084!
    shuttle_restitution: float = 0.584
    shuttle_tangential_retention: float = 0.730
    high_drag_pd_lag_comp_mps: float = 0.0  # Optional feed-forward normal speed lead for real PiPER PD phase lag under L=4.1m
    trajectory_pool_size: int = 2048
    trajectory_dt_s: float = 0.01

    # Initial robot spawn perturbation around court_home_xy_m
    init_xy_jitter_m: float = 0.35
    init_yaw_jitter_rad: float = 0.35
    # Mix post-jump-smash `wm_settle` end states into resets (Jump -> Normal smooth handover!)
    post_jump_reset_prob: float = 0.25
    post_jump_tilt_deg_range: tuple[float, float] = (5.0, 10.0)
    post_jump_vel_xy_range_mps: tuple[float, float] = (0.10, 0.25)
    post_jump_qd_max_rad_s: float = 0.60
    post_jump_arm_jitter_rad: float = 0.50


@dataclass
class MocapPerceptionConfig:
    """Motion-capture (动捕) real-time shuttlecock sensing configuration (NO active perception!).

    Models realistic indoor optical motion-capture (e.g., OptiTrack / Vicon / NOKOV):
      - Full 360-degree court coverage (zero camera FoV blind spot, zero active-perception pitching).
      - Optional realistic mm-level 3D position noise, finite-diff velocity noise, brief pipeline
        latency (10-20 ms), and short post-launch registration window (~0.06-0.15 s after serve
        launch before RK4 interception command locks in).
    """

    add_mocap_noise: bool = True
    ball_pos_noise_std_m: float = 0.004  # ~4 mm optical mocap jitter
    ball_vel_noise_std_mps: float = 0.08  # Finite-difference mocap velocity noise
    target_pred_noise_std_m: float = 0.012  # Slight aerodynamic prediction uncertainty before impact
    robot_pose_xy_noise_std_m: float = 0.004  # Mocap robot root XY precision (~4 mm)
    robot_yaw_noise_std_rad: float = 0.008  # ~0.5 deg mocap heading precision
    # Brief delay after shuttle launch before causal RK4 trajectory forecast locks (3-12 frames @ 100 Hz)
    forecast_lock_delay_range_s: tuple[float, float] = (0.05, 0.14)
    mocap_latency_steps: int = 1  # 10 ms mocap streaming latency (0 = zero-latency ideal)
    # Optional brief marker occlusion dropout probability (0.0 = continuous mocap)
    marker_dropout_prob: float = 0.0


@dataclass
class RewardConfig:
    """Modular reward configuration: ETH Table S2 task/reg rewards + Go2/PiPER shaping (NO perception reward)."""

    # === 1. Core ETH Time-Based Swing Tracking Rewards (Table S2, Eq. S3-S5) ===
    # Multiplied by control_dt=0.01 -> +64.0, +12.0, +12.0 impulse per perfect hit!
    ee_pos_scale: float = 6400.0
    ee_pos_sigma: float = 0.018  # Tightened for 8 cm AXFORCE80 sweet-spot precision (was 0.04)
    ee_ori_scale: float = 1200.0
    ee_ori_sigma: float = 0.15
    # Quadratic angle-error kernel O(theta^2) instead of O(theta^4) `(1-cos)^2` which saturated at 11 deg!
    ee_ori_use_angle_sq: bool = True
    ee_ori_angle_sigma_rad2: float = 0.015  # (~7.0 deg)^2 -> strong gradient down to 3-5 deg!
    ee_vel_scale: float = 1200.0
    ee_vel_sigma: float = 2.50
    ee_vel_use_3d_vector: bool = True
    # Curriculum timing window: starts at +/-0.02 s and anneals to strict single-step delta(t_k - T)
    hit_window_half_s_initial: float = 0.02
    hit_window_half_s_final: float = 0.00
    # Lightweight [T - 30 ms, T + 10 ms] swing-plane corridor alignment absorbing +/-10 ms timing jitter
    swing_corridor_scale: float = 80.0
    swing_corridor_pre_s: float = 0.030
    swing_corridor_post_s: float = 0.010

    # Orientation & Stand-Still (ETH Table S2 & Eq. S8)
    face_the_net_scale: float = 0.6
    face_net_deadzone_deg: float = 25.0  # Zero penalty inside +/-25 deg so legs share yaw for deep_left/right!
    stand_still_scale: float = 4.0
    stand_still_sigma: float = 0.25

    # === 2. Core ETH Regularization Rewards (Table S2 & Eq. S7, Fig. S7) ===
    torque_leg_scale: float = -1.0e-5
    torque_arm_scale: float = -1.0e-5
    joint_acc_leg_scale: float = -1.0e-7  # Calibrated for 100 Hz finite-diff (avoids -3.4 stochastic exploration moat)
    joint_acc_arm_scale: float = -1.0e-7
    action_rate_leg_scale: float = -0.008
    action_rate_arm_scale: float = -0.015
    action_smoothness2_scale: float = -0.002
    impact_z_scale: float = -1.5e-5  # Gentle anti-stomping that preserves brisk 2+ m/s Go2 sprint trotting
    collision_scale: float = -2.0
    joint_pos_limit_scale: float = -1.0
    joint_torque_limit_scale: float = -1.0e-3
    joint_vel_limit_scale: float = -0.002  # Soft margin only (physics strictly enforces hardware vel_lim; avoids -4.3 arm exploration moat)
    termination_penalty: float = -15.0

    # === 3. Go2 + PiPER Engineering Shaping (Full-Court Agile Trot + Swing!) ===
    loco_pretrain_mode: bool = False  # Stage 0: pure omnidirectional badminton footwork (arm held ready, zero hit spike)
    ee_ori_vel_pos_gate_sigma: float = 0.36  # Gate ori/vel hit bonus by proximity so robot cannot farm +12 standing 1.5 m away
    ee_pos_coarse_scale: float = 1200.0  # Mid-range funnel pulling base into arm reach
    ee_pos_coarse_sigma: float = 0.36
    base_approach_scale: float = 16.0
    base_approach_standoff_x_m: float = 0.28  # Coarse far-field standoff (>0.60 m); 0.0 inside <=0.60 m at diff=1.0!
    base_approach_anneal_to_zero: bool = True
    base_approach_anneal_floor: float = 0.50  # Active ONLY in far-field >0.35 m (zero conflict inside <=0.35 m!)
    base_approach_coarse_dist_m: float = 0.35  # Only guide far-field approach beyond 0.35 m
    base_vel_track_scale: float = 20.0  # Zero-baseline directed XY sprint-velocity tracking toward standoff (0 at v=0!)
    feet_air_time_scale: float = 12.0  # Quadruped trot gait generator (active when base_dist > 0.28 m)
    pre_swing_ee_scale: float = 4.0  # Gated within 0.25 s before T, anneals to 0
    pre_swing_ee_anneal_to_zero: bool = True
    deflection_quality_scale: float = 400.0  # ETH Eq. S10 deflection quality impulse bonus at T
    deflection_sigma_mps2: float = 4.0
    deflection_y_weight: float = 2.5  # Heavier lateral vy precision weight to eliminate out-wide faults!
    deflection_z_weight: float = 1.5  # Sharper vertical/net-clearance weighting
    legal_return_bonus_scale: float = 24.0  # Direct physical RK4 legal-return & tactical-zone bonus at T
    legal_fault_penalty_frac: float = 0.65  # Fault penalty fraction (net/out-of-bounds) relative to legal_return_bonus_scale
    return_to_center_scale: float = 1.0  # Gentle configurable ready_pos_xy recovery; 0.0 once target locks!

    # Loaded 21.47 kg Go2 posture & sim2real hygiene (no active-perception pitching -> agile sprint lean!)
    base_height_scale: float = 2.5
    base_height_sigma: float = 0.065
    high_ball_base_height_boost_m: float = 0.050  # +5.0 cm taller stance unlocks z in [1.30, 1.48] m cleanly!
    base_flat_tilt_scale: float = -0.25  # Allows athletic forward sprint lean without tipping
    foot_clearance_scale: float = 6.0  # Clean 4-7 cm swing-foot clearance during trotting
    anti_rear_drag_scale: float = -1.5

    # === 4. Sim2Real Anti-Micro-Stepping & Planted-Stance Hygiene (eliminates high-freq foot chatter!) ===
    # Configurable minimum swing-foot air duration so `feet_air_time` rewards clean >=160 ms trot strides (~2.2 Hz)
    # instead of 80 ms 6 Hz buzzing; defaults preserve bit-exact backward compatibility with legacy presets!
    feet_min_air_time_s: float = 0.08
    feet_trot_min_dist_m: float = 0.25
    feet_trot_min_vel_mps: float = 0.20
    # Planted 4-foot stance & leg velocity/delta damping when arrived at strike standoff, bracing in swing window,
    # or settled at recovery ready spot (`in_stance_zone` -> enforces S_hub steady-state grounding!)
    stance_plant_scale: float = 0.0
    stance_leg_vel_scale: float = 0.0
    stance_leg_da_scale: float = 0.0
    # Touchdown penalty against rapid `< micro_step_max_air_s` micro-hops / foot-tapping chatter
    micro_step_penalty_scale: float = 0.0
    micro_step_max_air_s: float = 0.13
    calf_anti_lockup_scale: float = -2.0
    net_safety_scale: float = -4.0
    stand_base_vel_scale: float = -0.6


@dataclass
class HardwareConstraintConfig:
    """N-P3O hardware constraints: PiPER 24V current + Go2 69%-SoC BMS Guard + Joint Limits + Net Safety."""

    use_np3o: bool = True

    # Constraint 0: PiPER arm total electrical current (ETH Eq. 4)
    # Effective joint-side motor constants K_m = K_t / sqrt(R) [Nm / sqrt(W)] for geared PiPER
    # (calibrated to AgileX 24V / 10A peak whole-arm power envelope: brisk swings ~5-9A, saturation >15A)
    arm_bus_voltage_v: float = 24.0
    arm_motor_constants_nm_per_a: tuple[float, ...] = (4.8, 4.8, 4.2, 2.4, 2.4, 1.8)
    # PhysX real actuator peak burst under hardware effort/vel caps reaches ~20-24 A; 25 A avoids false N-P3O arm lock
    arm_current_limit_a: float = 25.0

    # Constraint 1: Go2 69%-SoC BMS surge guard (calibrated from real Go2 telemetry in clean_highjump_controller.py!)
    #   Tracks 12-motor sum |tau| against 225 Nm continuous limit AND total 28V bus current
    leg_bus_voltage_v: float = 28.0
    leg_motor_constant_nm_per_a: float = 1.15
    leg_current_limit_a: float = 42.0
    bms_sum12_tau_limit_nm: float = 225.0  # Real Go2 69%-SoC BMS threshold (trips if >230 Nm for 60 ms)
    bms_max_burst_s: float = 0.030  # Soft guard triggers if >225 Nm sustained past 30 ms

    # Constraint 2: Soft joint limits + Go2 calf straight-leg anti-lockup (allows brisk trot push-off to -1.00 rad)
    joint_limit_soft_margin_rad: float = 0.08
    calf_max_angle_rad: float = -1.00

    # Constraint 3: Net safety plane (robot base strictly on own side x <= 1.08 m, net at 1.50 m)
    net_safety_margin_m: float = 0.42

    # N-P3O penalty weights kappa_k & thresholds d_k
    cost_names: tuple[str, ...] = ("arm_current", "leg_bms", "joint_limits", "net_safety")
    cost_thresholds: tuple[float, ...] = (0.02, 0.02, 0.01, 0.005)
    cost_kappas: tuple[float, ...] = (1.5, 1.2, 1.0, 2.0)


@dataclass
class ObservationNoiseConfig:
    """Causal proprioceptive sensor noise for Go2 IMU & encoders."""

    enabled: bool = True
    base_lin_vel_std: float = 0.035
    base_ang_vel_std: float = 0.025
    gravity_std: float = 0.012
    joint_pos_std: float = 0.006
    joint_vel_std: float = 0.06


@dataclass
class DomainRandConfig:
    """Sim-to-Real domain randomization (Go2 reducer friction, payload/CoM, PD drift, latency, pushes)."""

    enabled: bool = True
    # Balanced mass DR around the calibrated 21.47 kg robot (6061 MountPlate + 24V DC-DC + Orin NX Dock + flange + R2)
    added_mass_kg_range: tuple[float, float] = (-1.0, 1.5)
    com_roll_torque_nm_range: tuple[float, float] = (-1.4, 1.4)
    com_pitch_torque_nm_range: tuple[float, float] = (-1.6, 1.6)
    push_enabled: bool = True
    push_interval_s: float = 4.0
    push_vel_xy_max_mps: float = 0.45
    leg_coulomb_nm_range: tuple[float, float] = (0.12, 0.48)
    leg_viscous_nms_range: tuple[float, float] = (0.08, 0.32)
    arm_coulomb_nm_range: tuple[float, float] = (0.05, 0.25)
    arm_viscous_nms_range: tuple[float, float] = (0.02, 0.12)
    # Widened leg PD DR around kp=38/kd=1.25 spans kp in [23.6, 43.7] & kd in [0.50, 1.625]
    # (covers full jump-smash kp=25/kd=0.50 AND settle_kd=1.45 handover ramp!)
    leg_kp_scale_range: tuple[float, float] = (0.62, 1.15)
    leg_kd_scale_range: tuple[float, float] = (0.40, 1.30)
    arm_kp_scale_range: tuple[float, float] = (0.85, 1.15)
    arm_kd_scale_range: tuple[float, float] = (0.80, 1.25)
    action_delay_prob: float = 0.50
    joint_encoder_bias_std_rad: float = 0.008
    base_vel_bias_std_mps: float = 0.020


@dataclass
class CurriculumConfig:
    """Automatic difficulty curriculum from near-body normal hits to full-court rallies."""

    enabled: bool = True
    initial_difficulty: float = 0.20
    max_difficulty: float = 1.00
    promote_hit_rate_15cm: float = 0.65
    demote_hit_rate_15cm: float = 0.25
    step_up: float = 0.05
    step_down: float = 0.02
    min_hits_before_update: int = 256
    easy_radius_xy_m: float = 0.55
    easy_z_range_m: tuple[float, float] = (0.94, 1.18)
    easy_speed_range_mps: tuple[float, float] = (2.2, 4.2)


@dataclass
class WorldModelConfig:
    """SuperMimic-style 1-step Transition World Model config (from step5 / clean_residual_policy.py)."""

    enabled: bool = True
    hidden_dims: tuple[int, ...] = (384, 384)
    buffer_capacity: int = 200_000
    wm_lr: float = 5.0e-4
    wm_updates_per_iter: int = 16
    wm_batch_size: int = 512
    wm_warmup_iters: int = 15  # Fit WM before enabling actor imagined gradients
    wm_loss_gate: float = 0.30  # Only apply imagined gradient when WM prediction is accurate
    wm_actor_weight: float = 0.008  # Balanced 1-step lookahead guidance alongside PPO + N-P3O
    wm_trust_da: float = 0.025  # Trust-region clamp around behavior action (exact step5 design!)
    wm_aux_upright_weight: float = 0.40
    wm_aux_closeness_weight: float = 0.50


@dataclass
class NP3OConfig:
    """Unified PPO / N-P3O + WM hyperparameters (combining ETH Table S4 & Jump-Smash stability tricks)."""

    num_envs: int = 1024  # Safe for 16 GB RTX 5080
    iterations: int = 4000
    steps_per_iter: int = 48
    ppo_epochs: int = 5
    num_minibatches: int = 4

    # Advantage & return discounting
    gamma: float = 0.995
    gae_lambda: float = 0.975
    cost_gamma: float = 0.99
    cost_gae_lambda: float = 0.95
    clip_eps: float = 0.20
    value_clip_eps: float = 0.20
    use_smooth_l1_value_loss: bool = True  # Matches step5/step10b smash critic stability!
    value_huber_beta: float = 1.0  # Set >1 (e.g. 25.0) so critic gradients don't starve on hit-reward spikes
    value_loss_coef: float = 0.8
    cost_value_loss_coef: float = 1.0
    max_grad_norm: float = 0.8
    stance_actor_reg_weight: float = 0.0  # Causal first-order leg-quieting loss in stance/brace zones
    stance_actor_deadzone: float = 0.10  # Allowed static lean amplitude (|mu_leg| <= deadzone) during brace

    # Hit-window sample upweighting (from step5 line 688: prevent long walk tails drowning swing ticks!)
    hit_window_sample_weight: float = 2.5
    hit_window_pre_s: float = 0.35
    hit_window_post_s: float = 0.05

    # Adaptive KL LR schedule + KL early stopping (step5 + ETH Table S4)
    learning_rate: float = 4.0e-4
    min_lr: float = 1.0e-5
    max_lr: float = 1.5e-3
    desired_kl: float = 0.012
    kl_early_stop: float = 0.030
    lr_schedule: str = "adaptive"  # "adaptive" | "cosine" | "fixed"
    weight_decay: float = 1.0e-4

    # Entropy schedule (prevent premature exploration collapse under N-P3O without upward std drift)
    entropy_coef: float = 0.0015
    entropy_coef_decay: float = 0.9994
    min_entropy_coef: float = 0.0003

    # Smash-inspired Unified Actor-Critic architecture:
    #   LayerNorm + ELU trunk (512, 256, 128) + decoupled Leg (12D) / Arm (6D) heads!
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
    use_layer_norm: bool = True  # Matches Clean3HeadResidualActorCritic & ArmApproachCriticAndWM!
    decoupled_leg_arm_heads: bool = True  # Separate leg/arm MLP heads on shared trunk (no mode averaging!)
    activation: str = "elu"
    state_dependent_std: bool = False  # Per-joint learnable log_std avoids state-wise std collapse under N-P3O
    init_leg_noise_std: float = 0.60  # Matches legged_gym locomotion discovery at 100 Hz (avoids static-leg freeze)
    init_arm_noise_std: float = 0.30
    min_log_std: float = -3.50  # std >= 0.03 allows ~3 deg arm wrist precision (old -2.30 forced >=10.3 deg noise!)
    max_log_std: float = 0.20

    # EMA shadow actor weights (from step10b / step18a smash trainers!)
    ema_decay: float = 0.995

    # Held-out deterministic DEV_VAL selection (from step5 / step14 / step18a zero-leakage protocol!)
    eval_interval: int = 100
    dev_val_trials: int = 128
    log_interval: int = 10
    save_interval: int = 100
    seed: int = 20261203


@dataclass
class EthNormalHitConfig:
    """Top-level configuration bundle for Mocap-Driven ETH Normal Badminton Hitting."""

    preset_name: str = "go2_mocap_ppo_wm"
    g07_execution_root: str = str(DEFAULT_G07_EXECUTION_ROOT)
    quadsmash_code_root: str = str(DEFAULT_QUADSMASH_CODE_ROOT)
    # Robot USD asset: defaults to unified non-destructive calibrated overlay
    # (`assets/Go2_Piper_measured_calibrated.usda`, 21.47 kg).
    # Also supports shortcuts: "measured_calibrated", "with_dock_6061", "measured_raw", "with_dock_raw", "legacy_v4_r3".
    robot_usd_path: str = str(DEFAULT_MEASURED_CALIBRATED_USD_PATH)
    physics_device: str = "cuda:0"
    env_spacing_m: float = 0.0
    ground_size_m: tuple[float, float, float] = (128.0, 128.0, 0.1)

    # Termination safety thresholds (tighter pitch/roll than active-perception since no camera pitch-up needed!)
    min_base_height_m: float = 0.17
    max_roll_deg: float = 48.0
    max_pitch_deg: float = 48.0
    terminate_on_body_ground: bool = True

    robot: RobotActuatorConfig = field(default_factory=RobotActuatorConfig)
    targets: TargetSamplingConfig = field(default_factory=TargetSamplingConfig)
    mocap: MocapPerceptionConfig = field(default_factory=MocapPerceptionConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    constraints: HardwareConstraintConfig = field(default_factory=HardwareConstraintConfig)
    obs_noise: ObservationNoiseConfig = field(default_factory=ObservationNoiseConfig)
    domain_rand: DomainRandConfig = field(default_factory=DomainRandConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    np3o: NP3OConfig = field(default_factory=NP3OConfig)

    @property
    def episode_length_s(self) -> float:
        t = self.targets
        return float(
            t.first_target_time_max_s
            + max(0, t.num_targets_per_episode - 1) * t.target_interval_s
            + t.post_last_target_tail_s
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EthNormalHitConfig":
        return _from_dict_dataclass(cls, data)

    @classmethod
    def from_json(cls, path: Path) -> "EthNormalHitConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def _from_dict_dataclass(dc_cls: type, data: dict[str, Any]) -> Any:
    default_inst = dc_cls()
    kwargs: dict[str, Any] = {}
    valid_names = {f.name: f for f in fields(dc_cls)}
    for k, v in data.items():
        if k not in valid_names:
            raise ValueError(f"Unknown config key {k!r} for {dc_cls.__name__}")
        cur_default = getattr(default_inst, k)
        if is_dataclass(cur_default) and isinstance(v, dict):
            kwargs[k] = _from_dict_dataclass(type(cur_default), v)
        elif isinstance(cur_default, tuple) and isinstance(v, list):
            kwargs[k] = tuple(v)
        else:
            kwargs[k] = v
    return dc_cls(**kwargs)


def build_preset_config(preset: str = "go2_mocap_ppo_wm") -> EthNormalHitConfig:
    """Build a named configuration preset."""
    key = preset.strip().lower()
    cfg = EthNormalHitConfig(preset_name=key)

    if key == "go2_mocap_ppo_wm":
        # Default recommended: Mocap + Smash-style LayerNorm Leg/Arm Actor + N-P3O + SuperMimic WM + BMS Guard
        return cfg

    if key == "eth_mocap_np3o":
        # Pure ETH N-P3O reward & architecture under Mocap (no WM, no custom dense shaping)
        cfg.targets.shuttle_physics_mode = "eth_real"
        cfg.targets.swing_speed_range_mps = (2.5, 8.5)
        cfg.robot.piper_real_caps = False
        cfg.robot.use_tanh_action_bound = False
        cfg.robot.leg_action_scale_rad = 0.35
        cfg.robot.arm_action_scale_rad = 0.85
        cfg.robot.action_clip = 3.0
        cfg.rewards.hit_window_half_s_initial = 0.0
        cfg.rewards.hit_window_half_s_final = 0.0
        cfg.rewards.ee_ori_vel_pos_gate_sigma = 0.0
        cfg.rewards.ee_pos_coarse_scale = 0.0
        cfg.rewards.base_approach_scale = 0.0
        cfg.rewards.base_vel_track_scale = 0.0
        cfg.rewards.feet_air_time_scale = 0.0
        cfg.rewards.pre_swing_ee_scale = 0.0
        cfg.rewards.swing_corridor_scale = 0.0
        cfg.rewards.deflection_quality_scale = 0.0
        cfg.rewards.legal_return_bonus_scale = 0.0
        cfg.rewards.return_to_center_scale = 0.0
        cfg.rewards.base_height_scale = 0.0
        cfg.rewards.base_flat_tilt_scale = 0.0
        cfg.rewards.foot_clearance_scale = 0.0
        cfg.rewards.anti_rear_drag_scale = 0.0
        cfg.rewards.calf_anti_lockup_scale = 0.0
        cfg.curriculum.enabled = False
        cfg.curriculum.initial_difficulty = 1.0
        cfg.world_model.enabled = False
        cfg.np3o.hit_window_sample_weight = 1.0
        cfg.np3o.iterations = 6000
        return cfg

    if key == "go2_mocap_ppo_only":
        # Fast unconstrained PPO ablation (Mocap + Smash-style network + Curriculum, no WM, no N-P3O)
        cfg.world_model.enabled = False
        cfg.constraints.use_np3o = False
        return cfg

    raise ValueError(
        f"Unknown preset {preset!r}. Expected one of: 'go2_mocap_ppo_wm', 'eth_mocap_np3o', 'go2_mocap_ppo_only'."
    )


def resolve_robot_usd_path(cfg: EthNormalHitConfig) -> Path:
    """Resolve the robot USD/USDC asset path cleanly.

    Supports:
      - `"legacy_v4_r3"` or `""`: `<g07_execution_root>/assets/quadsmash_full_racket_v4_r3.usd`
      - `"with_dock_raw"`: uncalibrated `/home/autodrive/LZQW/Go2_Piper_v2_Isaac/with_dock/Go2_Piper_with_dock.usdc`
      - `"with_dock_6061"`: `assets/Go2_Piper_with_dock_6061.usda` (21.16 kg, older dock X=-31.4 mm)
      - `"measured_raw"`: uncalibrated `/home/autodrive/LZQW/Go2_Piper_v2_Isaac/with_dock/measured/Go2_Piper_measured.usdc`
      - Default / `"measured_calibrated"`: `assets/Go2_Piper_measured_calibrated.usda`
        (21.47 kg unified overlay over `Go2_Piper_measured.usdc`: Orin NX Dock +0.415 kg, CNC 6061 MountPlate +
        internal 24V DC-DC = 0.585 kg, flange_link +0.040 kg, R2 Fixture 0.085 kg + collision-free R2 Clamp);
        falls back gracefully to `with_dock_6061` / raw `measured` / `with_dock` / legacy `v4_r3` if upstream is absent.
      - Any explicit custom `.usd/.usda/.usdc` path: validates existence and returns its resolved `Path`.
    """
    exec_root = Path(cfg.g07_execution_root).expanduser().resolve()
    legacy_path = exec_root / LEGACY_V4_R3_USD_REL
    raw = str(cfg.robot_usd_path or "").strip()
    low = raw.lower()
    if raw == "" or low in {"legacy", "legacy_v4_r3", "v4_r3"}:
        if not legacy_path.is_file():
            raise FileNotFoundError(f"Legacy robot USD asset not found: {legacy_path}")
        return legacy_path
    if low in {"with_dock_raw", "raw_dock"}:
        if not DEFAULT_WITH_DOCK_RAW_USD_PATH.is_file():
            raise FileNotFoundError(f"Raw with-dock USD asset not found: {DEFAULT_WITH_DOCK_RAW_USD_PATH}")
        return DEFAULT_WITH_DOCK_RAW_USD_PATH.resolve()
    if low in {"with_dock_6061", "dock_6061"}:
        if not (DEFAULT_WITH_DOCK_6061_USD_PATH.is_file() and DEFAULT_WITH_DOCK_RAW_USD_PATH.is_file()):
            raise FileNotFoundError(f"6061 with-dock USD overlay/upstream not found: {DEFAULT_WITH_DOCK_6061_USD_PATH}")
        return DEFAULT_WITH_DOCK_6061_USD_PATH.resolve()
    if low in {"measured_raw", "raw_measured"}:
        if not DEFAULT_MEASURED_RAW_USD_PATH.is_file():
            raise FileNotFoundError(f"Raw measured USD asset not found: {DEFAULT_MEASURED_RAW_USD_PATH}")
        return DEFAULT_MEASURED_RAW_USD_PATH.resolve()
    if low in {"measured_calibrated", "calibrated"}:
        if DEFAULT_MEASURED_CALIBRATED_USD_PATH.is_file() and DEFAULT_MEASURED_RAW_USD_PATH.is_file():
            return DEFAULT_MEASURED_CALIBRATED_USD_PATH.resolve()
        raise FileNotFoundError(
            f"Calibrated measured USD overlay/upstream not found: {DEFAULT_MEASURED_CALIBRATED_USD_PATH}"
        )

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (exec_root / candidate).resolve()
    else:
        candidate = candidate.resolve()

    if candidate == DEFAULT_MEASURED_CALIBRATED_USD_PATH.resolve():
        if candidate.is_file() and DEFAULT_MEASURED_RAW_USD_PATH.is_file():
            return candidate
        if DEFAULT_WITH_DOCK_6061_USD_PATH.is_file() and DEFAULT_WITH_DOCK_RAW_USD_PATH.is_file():
            return DEFAULT_WITH_DOCK_6061_USD_PATH.resolve()
        if DEFAULT_MEASURED_RAW_USD_PATH.is_file():
            return DEFAULT_MEASURED_RAW_USD_PATH.resolve()
        if DEFAULT_WITH_DOCK_RAW_USD_PATH.is_file():
            return DEFAULT_WITH_DOCK_RAW_USD_PATH.resolve()
        if legacy_path.is_file():
            return legacy_path
    if candidate == DEFAULT_WITH_DOCK_6061_USD_PATH.resolve():
        if candidate.is_file() and DEFAULT_WITH_DOCK_RAW_USD_PATH.is_file():
            return candidate
        if DEFAULT_WITH_DOCK_RAW_USD_PATH.is_file():
            return DEFAULT_WITH_DOCK_RAW_USD_PATH.resolve()
        if legacy_path.is_file():
            return legacy_path
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Configured robot USD asset not found: {candidate}")
