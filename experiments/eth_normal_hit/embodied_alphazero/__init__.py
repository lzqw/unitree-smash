"""Physics-Grounded Embodied AlphaZero for Quadruped-Manipulator Badminton (ESMSG + Stochastic MCTS).

Implements the full two-timescale (10 Hz Tactical Stochastic MCTS + 100 Hz SkillExecutor) framework:
  - `esmsg`: 9-tuple Embodied Semi-Markov Stochastic Game state/action spaces, causal RK4 shuttle
    trajectory cluster, interception kinematics inverse solver, and common handover hub `S_hub`.
  - `models_and_mcts`: GMM Mahalanobis Initiation OOD Barrier, Transition-Conditioned Physical Chance
    Model `M_phys`, Natural Transition Prior `P_nat`, Opponent Reachability & Forced-Error Model `T_opp`,
    Skill-Count-Agnostic Dual-Tower Network `(p_theta, v_theta)`, and Naturalness-Weighted Stochastic PUCT.
  - `training_and_eval`: 3-Stage Evolution Pipeline (Stage 1 Exact Discrete CQL -> Stage 2 Opponent League
    Self-Play -> Stage 3 Naturalness + Dyna-PhysX Re-grounding) and all Table 3 paper baselines/ablations.
  - `executor_bridge`: `AlphaZeroMCTSRouter` (`PolicyRouter`) & 100 Hz `DualSkillExecutor` (`PDGainRampMixer`
    + `inverse_map_prev_action` + dual-stream background observation refresh).
"""
from .esmsg import (
    ActionCatalog,
    ESMSGConfig,
    MacroGameState,
    OpponentBeliefTracker,
    RecoveryZoneSpec,
    ShuttleTrajectoryCluster,
    SkillSpec,
    TacticalAction,
    build_causal_trajectory_cluster_rk4,
    check_in_s_hub,
    compute_action_interception_features,
    sample_s_hub_self_state,
)
from .executor_bridge import (
    AlphaZeroMCTSRouter,
    DualSkillExecutor,
    JumpSmashAdapterProtocol,
)
from .models_and_mcts import (
    DualTowerAlphaZeroNet,
    EmbodiedStochasticMCTS,
    GMMInitiationOODBarrier,
    NaturalTransitionPrior,
    OpponentReachabilityModel,
    PhysicalChancePrediction,
    TransitionPhysicalChanceModel,
)
from .training_and_eval import (
    CounterfactualSample,
    EmbodiedAlphaZeroTrainer,
    OpponentLeague,
    ParameterizedAthleteProfile,
    evaluate_table3_benchmark,
)

__all__ = [
    "ActionCatalog",
    "AlphaZeroMCTSRouter",
    "CounterfactualSample",
    "DualSkillExecutor",
    "DualTowerAlphaZeroNet",
    "ESMSGConfig",
    "EmbodiedAlphaZeroTrainer",
    "EmbodiedStochasticMCTS",
    "GMMInitiationOODBarrier",
    "JumpSmashAdapterProtocol",
    "MacroGameState",
    "NaturalTransitionPrior",
    "OpponentBeliefTracker",
    "OpponentLeague",
    "OpponentReachabilityModel",
    "ParameterizedAthleteProfile",
    "PhysicalChancePrediction",
    "RecoveryZoneSpec",
    "ShuttleTrajectoryCluster",
    "SkillSpec",
    "TacticalAction",
    "TransitionPhysicalChanceModel",
    "build_causal_trajectory_cluster_rk4",
    "check_in_s_hub",
    "compute_action_interception_features",
    "evaluate_table3_benchmark",
    "sample_s_hub_self_state",
]
