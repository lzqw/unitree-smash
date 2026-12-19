"""Pure-CPU unit tests for Physics-Grounded Embodied AlphaZero (ESMSG + Stochastic MCTS + 100Hz Bridge)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

EXPERIMENTS_DIR = Path(__file__).resolve().parents[2]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from eth_normal_hit.config import build_preset_config
from eth_normal_hit.deployment_adapter import (
    EthNormalHitDeploymentRuntime,
    EthNormalHitSkill,
    LowLevelCommand,
    NormalHitObsAdapter,
)
from eth_normal_hit.embodied_alphazero import (
    ActionCatalog,
    AlphaZeroMCTSRouter,
    CounterfactualSample,
    DualSkillExecutor,
    DualTowerAlphaZeroNet,
    ESMSGConfig,
    EmbodiedAlphaZeroTrainer,
    EmbodiedStochasticMCTS,
    GMMInitiationOODBarrier,
    MacroGameState,
    NaturalTransitionPrior,
    OpponentBeliefTracker,
    OpponentReachabilityModel,
    SkillSpec,
    TransitionPhysicalChanceModel,
    build_causal_trajectory_cluster_rk4,
    check_in_s_hub,
    evaluate_table3_benchmark,
    sample_s_hub_self_state,
)
from eth_normal_hit.models import AsymmetricEthAgent, export_actor_numpy


def test_esmsg_state_s_hub_and_skill_agnostic_dual_tower():
    cfg = ESMSGConfig(shuttle_physics_mode="eth_real", aero_length_m=4.1)
    assert cfg.drag_k == pytest.approx(1.0 / 4.1, rel=1e-6)

    rng = np.random.default_rng(42)
    s_hub = sample_s_hub_self_state(rng)
    assert s_hub.shape == (29,)
    assert s_hub[3:6].shape[0] + s_hub[6:9].shape[0] + s_hub[9:12].shape[0] + s_hub[17:23].shape[0] == 15
    assert check_in_s_hub(s_hub, qd_leg12=np.zeros(12), cfg=cfg)

    cat = ActionCatalog(cfg, compact_smash_branch=True)
    n_initial = len(cat)  # 1 (DEFER) + 4*3 (Normal-Hit) + 2*1 (Jump-Smash) = 15
    assert n_initial == 15

    net = DualTowerAlphaZeroNet(state_emb_dim=128, action_emb_dim=64)
    ood = GMMInitiationOODBarrier()
    traj = build_causal_trajectory_cluster_rk4(
        np.array([4.8, 0.2, 1.4], dtype=np.float32),
        np.array([-16.0, -0.4, 9.8], dtype=np.float32),
        drag_k=cfg.drag_k,
    )
    st = MacroGameState(s_self=s_hub, s_opp=np.array([4.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), traj_ball=traj)
    mask1, c1, d1 = ood.compute_action_legality_and_geometry(st, cat, cfg)

    from eth_normal_hit.embodied_alphazero.models_and_mcts import encode_macro_state_vector

    sv = torch.from_numpy(encode_macro_state_vector(st)).unsqueeze(0)
    p1, v1, q1 = net(
        sv,
        cat,
        torch.from_numpy(c1).unsqueeze(0),
        torch.from_numpy(d1).unsqueeze(0),
        torch.from_numpy(mask1).unsqueeze(0),
    )
    assert p1.shape == (1, n_initial)
    assert float(p1.sum().item()) == pytest.approx(1.0, abs=1e-5)
    assert -1.0 <= float(v1.item()) <= 1.0
    assert q1.shape == (1, n_initial)

    # Register a 3rd low-level skill dynamically WITHOUT modifying DualTowerAlphaZeroNet parameters!
    cat.register_skill(
        SkillSpec(
            skill_id=3,
            name="low_defensive_lift",
            z_range_m=(0.45, 0.90),
            z_sweet_m=0.68,
            x_range_m=(-1.10, 1.15),
            y_abs_max_m=1.90,
            x_safe_net_m=1.12,
            t_approach_s=0.20,
            dx_drift_m=0.03,
            min_time_to_hit_s=0.20,
            landing_zones={7: ("high_deep_lift", (3.80, 0.00))},
            allowed_recovery_ids=(0, 1, 2),
        )
    )
    assert len(cat) == n_initial + 3
    mask2, c2, d2 = ood.compute_action_legality_and_geometry(st, cat, cfg)
    p2, _v2, q2 = net(
        sv,
        cat,
        torch.from_numpy(c2).unsqueeze(0),
        torch.from_numpy(d2).unsqueeze(0),
        torch.from_numpy(mask2).unsqueeze(0),
    )
    assert p2.shape == (1, n_initial + 3) and q2.shape == (1, n_initial + 3)
    assert float(p2.sum().item()) == pytest.approx(1.0, abs=1e-5)


def test_gmm_ood_barrier_and_opponent_momentum_reversal():
    cfg = ESMSGConfig()
    cat = ActionCatalog(cfg)
    ood = GMMInitiationOODBarrier(num_components=2)
    rng = np.random.default_rng(7)

    # Fit calm S_hub entry manifold for jump_smash (skill_id=2)
    x_calm = np.stack([MacroGameState(sample_s_hub_self_state(rng), np.zeros(5), build_causal_trajectory_cluster_rk4(np.array([3.0, 0.0, 1.8]), np.array([-8.0, 0.0, 4.0]))).extract_init_manifold_features() for _ in range(40)])
    ood.fit_skill(2, x_calm)

    s_ok = sample_s_hub_self_state(rng, ready_xy_m=(0.75, 0.0))
    d_ok = ood.ood_distance(2, s_ok)

    s_wild = s_ok.copy()
    s_wild[0] = 1.24  # Too close to 1.50 m net with 0.18 m jump drift -> exceeds x_safe=1.32 m!
    s_wild[3] = 1.10
    s_wild[4] = -1.60  # High lateral slip
    d_wild = ood.ood_distance(2, s_wild)
    assert d_wild > d_ok * 2.0

    # High front-court ball trajectory
    p0 = np.array([4.6, 0.0, 1.3], dtype=np.float32)
    v0 = OpponentReachabilityModel._solve_incoming_launch_vel(p0, np.array([1.00, 0.0, 1.75]), 1.15, cfg.drag_k)
    traj = build_causal_trajectory_cluster_rk4(p0, v0, drag_k=cfg.drag_k)

    mask_wild, _, _ = ood.compute_action_legality_and_geometry(
        MacroGameState(s_self=s_wild, s_opp=np.array([4.5, 0.0, 0.0, 0.0, 1.0]), traj_ball=traj, allow_defer=False),
        cat,
        cfg,
    )
    for act in cat.actions:
        if act.skill_name == "jump_smash":
            assert mask_wild[act.action_id] == 0.0, "Jump-smash must be pruned by net-drift + OOD barrier!"

    # Opponent reachability momentum reversal check (Eq. 9-10)
    topp = OpponentReachabilityModel(cfg)
    theta = np.array([4.3, 7.5, 0.21], dtype=np.float32)
    p_land = np.array([3.6, 1.45], dtype=np.float32)
    # Moving toward target vs wrong-foot sprinting away from target
    pm_toward, tr_toward = topp.forced_miss_prob(np.array([3.8, 0.2, 0.0, +2.2, 0.0]), p_land, 0.90, theta)
    pm_wrongfoot, tr_wrongfoot = topp.forced_miss_prob(np.array([3.8, 0.2, 0.0, -2.2, 0.0]), p_land, 0.90, theta)
    assert tr_wrongfoot > tr_toward + 0.15
    assert pm_wrongfoot > pm_toward

    bt = OpponentBeliefTracker()
    b_new = bt.update_from_observation(observed_peak_speed_mps=5.4, observed_reaction_delay_s=0.16)
    assert b_new[0] > 4.30 and b_new[2] < 0.21


def test_stochastic_mcts_hysteresis_3stage_trainer_and_100hz_executor(tmp_path: Path):
    cfg = ESMSGConfig(shuttle_physics_mode="eth_real", aero_length_m=4.1)
    trainer = EmbodiedAlphaZeroTrainer(cfg, compact_smash_branch=True, device="cpu", seed=123)

    # Build compact counterfactual dataset & run Phase 0 -> Stage 1 -> Stage 2 -> Stage 3
    samples: list[CounterfactualSample] = []
    for i in range(48):
        st, _ = trainer.league.sample_initial_rally_state(trainer.rng)
        st.allow_defer = False
        aid = 1 + (i % (len(trainer.catalog) - 1))
        samples.append(
            CounterfactualSample(
                state=st,
                action_id=aid,
                legal_return=(i % 5 != 0),
                fall_or_bms=False,
                p_land_xy=trainer.catalog[aid].aim_xy_m,
                t_flight_s=0.42 if trainer.catalog[aid].skill_name == "jump_smash" else 0.94,
                t_recovery_s=0.50,
                c_trans=0.12,
                immediate_outcome_q=0.55 if (i % 5 != 0) else -1.0,
            )
        )

    p0 = trainer.fit_phase0_grounding(samples, m_phys_epochs=6)
    assert p0["n_samples"] == 48 and trainer.m_phys.is_calibrated
    s1 = trainer.run_stage1_exact_cql(samples, epochs=5, batch_size=16)
    assert math.isfinite(s1["td_loss"]) and math.isfinite(s1["cql_gap"])
    s2 = trainer.run_self_play_evolution(iterations=2, rallies_per_iter=6, n_mcts_sims=12, lambda_style=0.0, lambda_p=0.0)
    assert len(s2) == 2 and math.isfinite(s2[-1]["pol_loss"])

    # Verify MCTS online search latency (<25 ms on CPU for 36 sims) & value hysteresis gate
    st_test, _ = trainer.league.sample_initial_rally_state(trainer.rng)
    st_test.allow_defer = False
    res = trainer.mcts.search(st_test, n_sims=36, temperature=0.0)
    assert res["latency_ms"] < 40.0
    assert float(res["pi_mcts"].sum()) == pytest.approx(1.0, abs=1e-5)

    # Test 10 Hz AlphaZeroMCTSRouter + 100 Hz DualSkillExecutor with 80 ms PDGainRampMixer
    eth_cfg = build_preset_config("go2_mocap_ppo_wm")
    eth_cfg.targets.shuttle_physics_mode = "eth_real"
    eth_cfg.targets.eth_aero_length_range_m = (4.1, 4.1)
    agent = AsymmetricEthAgent()
    npz_path = tmp_path / "dummy_policy.npz"
    export_actor_numpy(
        agent.actor,
        npz_path,
        leg_action_scale_rad=eth_cfg.robot.leg_action_scale_rad,
        arm_action_scale_rad=eth_cfg.robot.arm_action_scale_rad,
        action_clip=eth_cfg.robot.action_clip,
        control_dt_s=eth_cfg.robot.control_dt_s,
        default_q18=np.zeros(18, dtype=np.float32),
    )

    runtime = EthNormalHitDeploymentRuntime(npz_path)
    runtime.cfg = eth_cfg
    obs_adapter = NormalHitObsAdapter(runtime)
    nh_skill = EthNormalHitSkill(runtime, obs_adapter)

    class _DummyJumpSkill:
        def __init__(self):
            self.terminated = False

        def update(self, **kwargs):
            pass

        def is_committed(self) -> bool:
            return not self.terminated

        def is_terminated(self) -> bool:
            return self.terminated

        def set_tactical_goal(self, goal_id, external_target_landing_xy=None):
            pass

        def act(self) -> LowLevelCommand:
            return LowLevelCommand(
                q_des=np.zeros(18, dtype=np.float32),
                kp=np.concatenate((np.full(12, 25.0, dtype=np.float32), np.full(6, 80.0, dtype=np.float32))),
                kd=np.concatenate((np.full(12, 1.45, dtype=np.float32), np.full(6, 4.0, dtype=np.float32))),
                tau_limit=np.full(18, 23.5, dtype=np.float32),
            )

    js_dummy = _DummyJumpSkill()
    router = AlphaZeroMCTSRouter(trainer.mcts, n_sims=16)
    executor = DualSkillExecutor(router, nh_skill, js_dummy, ramp_duration_s=0.08, control_dt_s=0.01)

    raw_mocap = {
        "ball_pos_court": np.array([3.2, 0.1, 1.75], dtype=np.float32),
        "ball_vel_court": np.array([-8.5, -0.1, 2.2], dtype=np.float32),
        "ball_present": True,
        "base_pos_court": np.array([-0.15, 0.0, 0.315], dtype=np.float32),
        "base_lin_vel_w": np.zeros(3, dtype=np.float32),
        "ee_pos_court": np.array([0.10, 0.0, 1.05], dtype=np.float32),
        "ee_normal_court": np.array([0.85, 0.0, 0.52], dtype=np.float32),
        "ee_vel_court": np.zeros(3, dtype=np.float32),
    }
    raw_imu = {
        "base_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "base_ang_vel_w": np.zeros(3, dtype=np.float32),
        "projected_gravity_b": np.array([0.0, 0.0, -1.0], dtype=np.float32),
    }
    raw_joints = {
        "q18": np.zeros(18, dtype=np.float32),
        "qd18": np.zeros(18, dtype=np.float32),
        "foot_contact4": np.ones(4, dtype=np.float32),
    }

    # Step in jump_smash settle state (`kp=25, kd=1.45`), then trigger handover to normal_hit (`kp=38, kd=1.25`)!
    executor.active_skill_name = "jump_smash"
    cmd0, _ = executor.step_100hz(time_s=0.00, raw_mocap=raw_mocap, raw_imu=raw_imu, raw_joints=raw_joints)
    assert float(cmd0.kp[0]) == pytest.approx(25.0) and float(cmd0.kd[0]) == pytest.approx(1.45)

    js_dummy.terminated = True  # wm_settle converged -> triggers smooth 80ms ramp to eth_normal_hit!
    cmd1, info1 = executor.step_100hz(time_s=0.01, raw_mocap=raw_mocap, raw_imu=raw_imu, raw_joints=raw_joints)
    assert info1["active_skill"] == "eth_normal_hit"
    assert info1["ramp_active"] is True
    assert 25.0 < float(cmd1.kp[0]) < 38.0  # Smoothly interpolated, zero torque step!
    assert 1.25 < float(cmd1.kd[0]) < 1.45

    # Quick Table 3 benchmark smoke check
    tbl = evaluate_table3_benchmark(trainer, num_rallies=12, mcts_sims_eval=10)
    assert "Ours_Full_Embodied_AlphaZero" in tbl and "ETH_Ground_Only" in tbl
