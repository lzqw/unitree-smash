"""ETH-style Normal Badminton Hitting Training Project (Mocap + Smash-Framework PPO/N-P3O + WM).

Defaults to the updated self-contained `Go2_Piper_with_dock.usdc` robot model (with `--robot-usd`
override and `legacy_v4_r3` fallback to `quadsmash_full_racket_v4_r3.usd`), reuses the pinned
QuadSmash court geometry, shuttle physics contract, and Isaac Lab (`JumpEnv` / `FullRacketEnvV4`)
simulation stack while incorporating the user's jump-smash network architecture (`LayerNorm+ELU`
unified trunk with decoupled Leg/Arm heads, `SuperMimic`-style 1-step `TransitionWorldModel` with
trust-region imagined gradients, EMA shadow policy, Go2 69%-SoC BMS guard, and held-out `DEV_VAL`
selection). Zero existing jump-smash scripts or checkpoints are modified.
"""
from .config import (
    CurriculumConfig,
    DomainRandConfig,
    EthNormalHitConfig,
    HardwareConstraintConfig,
    MocapPerceptionConfig,
    NP3OConfig,
    ObservationNoiseConfig,
    RewardConfig,
    RobotActuatorConfig,
    TargetSamplingConfig,
    WorldModelConfig,
    build_preset_config,
    resolve_robot_usd_path,
)

__all__ = [
    "CurriculumConfig",
    "DomainRandConfig",
    "EthNormalHitConfig",
    "HardwareConstraintConfig",
    "MocapPerceptionConfig",
    "NP3OConfig",
    "ObservationNoiseConfig",
    "RewardConfig",
    "RobotActuatorConfig",
    "TargetSamplingConfig",
    "WorldModelConfig",
    "build_preset_config",
    "resolve_robot_usd_path",
]
