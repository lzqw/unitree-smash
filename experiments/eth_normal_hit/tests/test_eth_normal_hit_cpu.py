"""Comprehensive pure-CPU unit tests for Mocap + Smash-Architecture `eth_normal_hit` (no training)."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

EXPERIMENTS_DIR = Path(__file__).resolve().parents[2]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from eth_normal_hit.config import (
    DEFAULT_WITH_DOCK_USD_PATH,
    EthNormalHitConfig,
    build_preset_config,
    resolve_robot_usd_path,
)
from eth_normal_hit.deployment_adapter import (
    BadmintonSkillRouter,
    EthNormalHitDeploymentRuntime,
    EthNormalHitSkill,
    HeightFSMRouter,
    LowLevelCommand,
    MocapNormalHitCommandPlanner,
    NormalHitObsAdapter,
    PDGainRampMixer,
    PolicyRouter,
    SkillProtocol,
    assemble_single_actor_obs,
    inverse_map_prev_action,
    make_m_phys_record,
)
from eth_normal_hit.eth_normal_hit_env import (
    CurriculumManager,
    MultiTargetSchedule,
    build_asymmetric_observations,
)
from eth_normal_hit.models import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    NUM_COSTS,
    AsymmetricEthAgent,
    NumpyEthNormalHitPolicy,
    export_actor_numpy,
)
from eth_normal_hit.np3o import NP3OWorldModelTrainer, RolloutStorage
from eth_normal_hit.rewards import (
    EthNormalHitRewardEngine,
    Go2BMSMonitor,
    RewardInputs,
    go2_foot_pos_body,
)
from eth_normal_hit.shuttle_perception import (
    MocapShuttleTracker,
    ShuttleTrajectoryPool,
    classify_landing_zone,
    compute_deflection_error,
    compute_outgoing_velocity,
    predict_mocap_interception_rk4,
    sample_tactical_landing_xy,
    shuttle_rk4_step,
    solve_ballistic_return_command,
)
from eth_normal_hit.train_eth_normal_hit import build_fixed_dev_val_panel


def test_presets_and_json_roundtrip(tmp_path: Path):
    for name in ("go2_mocap_ppo_wm", "eth_mocap_np3o", "go2_mocap_ppo_only"):
        cfg = build_preset_config(name)
        p = tmp_path / f"{name}.json"
        cfg.to_json(p)
        loaded = EthNormalHitConfig.from_json(p)
        assert loaded.to_dict() == cfg.to_dict()
        assert loaded.episode_length_s > 10.0

    wm_cfg = build_preset_config("go2_mocap_ppo_wm")
    assert wm_cfg.world_model.enabled and wm_cfg.constraints.use_np3o
    assert wm_cfg.np3o.decoupled_leg_arm_heads and wm_cfg.np3o.use_layer_norm
    assert wm_cfg.robot.use_tanh_action_bound

    eth_cfg = build_preset_config("eth_mocap_np3o")
    assert (not eth_cfg.world_model.enabled) and eth_cfg.constraints.use_np3o
    assert eth_cfg.rewards.base_approach_scale == 0.0

    ppo_cfg = build_preset_config("go2_mocap_ppo_only")
    assert (not ppo_cfg.world_model.enabled) and (not ppo_cfg.constraints.use_np3o)


@pytest.mark.parametrize("mode", ("quadsmash_v2", "eth_real"))
def test_shuttle_trajectory_pool_and_mocap_tracker(mode: str):
    cfg = build_preset_config("go2_mocap_ppo_wm")
    cfg.targets.shuttle_physics_mode = mode
    cfg.targets.trajectory_pool_size = 64
    pool = ShuttleTrajectoryPool(cfg.targets, device="cpu", seed=123)
    assert pool.pool_size == 64

    tids = pool.sample_indices(16)
    targets = torch.tensor([[0.2, -0.5, 1.05]] * 16, dtype=torch.float32)
    pos_hit, vel_hit, in_flight = pool.query(tids, targets, torch.zeros(16))
    assert bool(in_flight.all())
    assert torch.allclose(pos_hit, targets, atol=1e-5)
    assert bool((vel_hit[:, 2] < -1.0).all())

    # Test position-only MocapShuttleTracker velocity estimation + RK4 interception accuracy
    tracker = MocapShuttleTracker(1, cfg.mocap, device="cpu")
    p = torch.tensor([[6.5, 0.1, 1.5]])
    v = torch.tensor([[-7.5, -0.1, 4.5]])
    drag_k = cfg.targets.quadsmash_drag_k_per_m
    dt = 0.01

    p_sim, v_sim = p.clone(), v.clone()
    true_t, true_p = None, None
    for s in range(1, 200):
        pp = p_sim.clone()
        p_sim, v_sim = shuttle_rk4_step(p_sim, v_sim, dt, drag_k)
        if pp[0, 2] >= 1.00 > p_sim[0, 2] and v_sim[0, 2] < -0.5:
            frac = (pp[0, 2] - 1.00) / (pp[0, 2] - p_sim[0, 2])
            true_t = (s - 1 + float(frac)) * dt
            true_p = pp + frac * (p_sim - pp)
            break
    assert true_t is not None and true_p is not None

    p_cur, v_cur = p.clone(), v.clone()
    mp, mv = None, None
    for _ in range(15):
        mp, mv, mpres = tracker.observe(p_cur, None, torch.tensor([True]), dt_s=dt, add_noise=False)
        p_cur, v_cur = shuttle_rk4_step(p_cur, v_cur, dt, drag_k)
    assert bool(mpres[0])
    pred = predict_mocap_interception_rk4(mp, mv, drag_k=drag_k, target_height_z_m=1.00)
    assert bool(pred["valid"][0])
    err_m = float((pred["pos_court"][0] - true_p[0]).norm().item())
    assert err_m < 0.06, f"Mocap RK4 prediction error too large: {err_m:.3f} m"


def test_ballistic_return_command_clears_net_and_deflection_error():
    p_hit = torch.tensor([[-0.5, 0.0, 0.95], [-1.2, 0.6, 0.85], [0.5, -0.4, 1.10]], dtype=torch.float32)
    v_in = torch.tensor([[-7.0, 0.0, -3.5], [-6.5, 0.3, -3.8], [-7.2, -0.2, -3.2]], dtype=torch.float32)
    aim_xy = torch.tensor([[3.8, 0.0], [4.2, -0.2], [3.5, 0.3]], dtype=torch.float32)
    drag_k = 0.025442307692307694
    e = 0.72

    n_cmd, v_cmd = solve_ballistic_return_command(
        p_hit, v_in, aim_xy, net_x_m=1.50, net_clearance_z_m=1.82, drag_k=drag_k, restitution=e
    )
    assert torch.allclose(n_cmd.norm(dim=-1), torch.ones(3), atol=1e-5)
    d0 = compute_deflection_error(n_cmd, v_cmd, n_cmd, v_cmd, v_incoming=v_in, restitution=e)
    assert float(d0.max().item()) < 1e-5

    v_out = compute_outgoing_velocity(v_in, n_cmd, v_cmd, restitution=e)
    p, v = p_hit.clone(), v_out.clone()
    z_at_net = torch.full((3,), -1.0)
    for _ in range(1500):
        p_prev = p.clone()
        p, v = shuttle_rk4_step(p, v, 0.002, drag_k)
        cross = (p_prev[:, 0] < 1.50) & (p[:, 0] >= 1.50)
        if bool(cross.any()):
            f = (1.50 - p_prev[:, 0]) / (p[:, 0] - p_prev[:, 0]).clamp_min(1e-6)
            z_at_net = torch.where(cross, p_prev[:, 2] + f * (p[:, 2] - p_prev[:, 2]), z_at_net)
    assert bool((z_at_net > 1.524).all())


def test_rewards_bms_guard_and_np3o_constraints():
    cfg = build_preset_config("eth_mocap_np3o")
    engine = EthNormalHitRewardEngine(
        cfg.rewards, cfg.constraints, cfg.targets, cfg.robot, device="cpu"
    )
    n = 4
    q_def = torch.zeros(18)
    q_def[8:12] = -1.5
    q_lim = torch.stack((torch.full((18,), -3.0), torch.full((18,), 3.0)), dim=-1)

    def make_inp(hit_mask, target_active, tau_arm_val=0.0, base_x=-0.5, bms_surge_s=0.0):
        tgt_p = torch.tensor([[0.0, 0.0, 1.0]]).repeat(n, 1)
        tgt_n = torch.tensor([[0.8, 0.0, 0.6]]).repeat(n, 1)
        tgt_v = 4.0 * tgt_n
        tau = torch.zeros((n, 18))
        tau[:, 12:] = tau_arm_val
        qd = torch.zeros((n, 18))
        qd[:, 12:] = 3.0 if tau_arm_val > 0 else 0.0
        return RewardInputs(
            base_pos_court=torch.tensor([[base_x, 0.0, 0.315]]).repeat(n, 1),
            base_lin_vel_w=torch.zeros((n, 3)),
            base_ang_vel_w=torch.zeros((n, 3)),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
            base_heading_xy=torch.tensor([[1.0, 0.0]]).repeat(n, 1),
            q18=q_def.unsqueeze(0).repeat(n, 1),
            q18_default=q_def,
            q18_limits=q_lim,
            qd18=qd,
            qdd18=torch.zeros((n, 18)),
            tau18=tau,
            effort_limits18=torch.full((18,), 30.0),
            vel_limits18=torch.full((18,), 10.0),
            act18=torch.zeros((n, 18)),
            prev_act18=torch.zeros((n, 18)),
            prev_prev_act18=torch.zeros((n, 18)),
            ee_pos_court=tgt_p.clone(),
            ee_normal_court=tgt_n.clone(),
            ee_vel_court=tgt_v.clone(),
            incoming_vel_court=torch.tensor([[-4.5, 0.0, -4.5]]).repeat(n, 1),
            foot_contact=torch.ones((n, 4), dtype=torch.bool),
            foot_z_w=torch.full((n, 4), 0.02),
            body_collision=torch.zeros(n, dtype=torch.bool),
            link_acc_z_sq_sum=torch.zeros(n),
            target_pos_court=tgt_p,
            target_normal_court=tgt_n,
            target_vel_court=tgt_v,
            time_to_hit_s=torch.where(hit_mask, torch.zeros(n), torch.full((n,), 0.5)),
            target_active=target_active,
            target_visible_cmd=target_active,
            hit_step_mask=hit_mask,
            terminated=torch.zeros(n, dtype=torch.bool),
            bms_cont_surge_s=torch.full((n,), float(bms_surge_s)),
        )

    _rew, costs, terms, diag = engine.compute(
        make_inp(torch.ones(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool)), difficulty=1.0
    )
    assert torch.allclose(terms["ee_pos"], torch.full((n,), 64.0), atol=1e-4)
    assert torch.allclose(terms["ee_ori"], torch.full((n,), 12.0), atol=1e-4)
    assert torch.allclose(terms["ee_vel"], torch.full((n,), 12.0), atol=1e-4)
    assert float(costs.max().item()) == 0.0
    assert diag["wm_aux"].shape == (n, 2) and float(diag["wm_aux"][0, 0].item()) == pytest.approx(1.0)

    # Verify Go2BMSMonitor accumulates sustained >225 Nm torque duration and triggers constraint 1!
    bms = Go2BMSMonitor(n, dt_s=0.01, tau_limit_nm=225.0, device="cpu")
    high_leg_tau = torch.full((n, 12), 20.0)  # sum = 240 Nm > 225 Nm
    for _ in range(5):
        sum12, surge_s = bms.update(high_leg_tau)
    assert float(sum12[0].item()) == pytest.approx(240.0)
    assert float(surge_s[0].item()) == pytest.approx(0.05)

    _r3, costs3, _t3, _d3 = engine.compute(
        make_inp(
            torch.zeros(n, dtype=torch.bool),
            torch.ones(n, dtype=torch.bool),
            tau_arm_val=20.0,
            base_x=1.30,
            bms_surge_s=float(surge_s[0].item()),
        ),
        difficulty=1.0,
    )
    assert float(costs3[0, 0].item()) > 0.0  # PiPER arm current
    assert float(costs3[0, 1].item()) > 0.5  # Go2 69%-SoC BMS surge guard
    assert float(costs3[0, 3].item()) > 0.2  # Net safety plane

    fb = go2_foot_pos_body(q_def[:12].unsqueeze(0))
    assert fb.shape == (1, 4, 3) and bool(torch.isfinite(fb).all())

    # Verify zero reward cliff across EVERY curriculum difficulty [0.0..1.0] and sub-dt hit phase
    dt = float(cfg.robot.control_dt_s)
    for diff in [0.0, 0.1, 0.25, 0.4, 0.5, 0.55, 0.6, 0.7, 0.85, 1.0]:
        for t_hit in [1.630, 1.634, 1.635, 1.639]:
            total_ee_pos = 0.0
            for k in range(155, 172):
                elapsed = k * dt
                prev_elapsed = (k - 1) * dt
                t_rem = t_hit - elapsed
                hit_m = (t_hit - prev_elapsed > 0.0) and (t_rem <= 0.0)
                inp_k = make_inp(
                    torch.full((n,), hit_m, dtype=torch.bool),
                    torch.ones(n, dtype=torch.bool),
                )
                inp_k.time_to_hit_s = torch.full((n,), t_rem)
                _, _, tk, _ = engine.compute(inp_k, difficulty=diff)
                total_ee_pos += float(tk["ee_pos"][0].item())
            assert total_ee_pos == pytest.approx(64.0, abs=1e-3), (
                f"Reward cliff at diff={diff}, t_hit={t_hit}: integrated ee_pos={total_ee_pos}"
            )


def test_schedule_curriculum_and_104d_132d_obs():
    cfg = build_preset_config("go2_mocap_ppo_wm")
    cfg.targets.trajectory_pool_size = 64
    pool = ShuttleTrajectoryPool(cfg.targets, device="cpu", seed=9)
    sched = MultiTargetSchedule(16, cfg.targets, cfg.curriculum, pool, device="cpu")
    sched.resample(torch.arange(16), difficulty=0.5)

    total_hits = torch.zeros(16, dtype=torch.long)
    for step in range(int(round(cfg.episode_length_s / 0.01)) + 5):
        t = torch.full((16,), step * 0.01)
        st = sched.current_state(t)
        total_hits += st["hit_now"].long()
        sched.mark_hits_and_advance(t, st["hit_now"])
    assert torch.equal(total_hits, sched.target_active.long().sum(dim=-1))

    curr = CurriculumManager(cfg.curriculum)
    d0 = curr.difficulty
    curr.record_hits(torch.full((300,), 0.05), torch.ones(300, dtype=torch.bool))
    assert curr.difficulty > d0

    n = 8
    a_obs, c_obs = build_asymmetric_observations(
        base_pos_court=torch.zeros((n, 3)),
        base_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        base_lin_vel_w=torch.zeros((n, 3)),
        base_ang_vel_w=torch.zeros((n, 3)),
        base_lin_vel_b=torch.zeros((n, 3)),
        base_ang_vel_b=torch.zeros((n, 3)),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
        heading_xy=torch.tensor([[1.0, 0.0]]).repeat(n, 1),
        q18_off=torch.zeros((n, 18)),
        qd18=torch.zeros((n, 18)),
        prev_act18=torch.zeros((n, 18)),
        foot_contact=torch.ones((n, 4), dtype=torch.bool),
        ee_pos_court=torch.zeros((n, 3)),
        ee_vel_court=torch.zeros((n, 3)),
        ee_normal_court=torch.tensor([[1.0, 0.0, 0.0]]).repeat(n, 1),
        mocap_ball_pos_court=torch.ones((n, 3)),
        mocap_ball_vel_court=-torch.ones((n, 3)),
        mocap_ball_present=torch.ones(n, dtype=torch.bool),
        gt_ball_pos_court=torch.ones((n, 3)),
        gt_ball_vel_court=-torch.ones((n, 3)),
        gt_ball_present=torch.ones(n, dtype=torch.bool),
        est_target_pos_court=torch.ones((n, 3)),
        gt_target_pos_court=torch.ones((n, 3)),
        target_normal_court=torch.tensor([[1.0, 0.0, 0.0]]).repeat(n, 1),
        target_vel_court=torch.ones((n, 3)),
        time_to_hit=torch.ones(n),
        target_visible_cmd=torch.ones(n, dtype=torch.bool),
        dr_params5=torch.zeros((n, 5)),
        t_hidden=torch.zeros(n),
        t_hidden_next=torch.zeros(n),
        next_cmd9=torch.zeros((n, 9)),
        targets_remaining=torch.ones(n),
        target_active=torch.ones(n, dtype=torch.bool),
        next_active=torch.ones(n, dtype=torch.bool),
        noise_cfg=cfg.obs_noise,
        mocap_cfg=cfg.mocap,
    )
    assert a_obs.shape == (n, ACTOR_OBS_DIM) == (n, 104)
    assert c_obs.shape == (n, CRITIC_OBS_DIM) == (n, 132)
    assert bool(torch.isfinite(a_obs).all() and torch.isfinite(c_obs).all())


@pytest.mark.parametrize("decoupled,ln,tanh_b", [(True, True, True), (False, False, False)])
def test_actor_numpy_export_parity(tmp_path: Path, decoupled: bool, ln: bool, tanh_b: bool):
    agent = AsymmetricEthAgent(
        use_layer_norm=ln,
        decoupled_leg_arm_heads=decoupled,
        use_tanh_action_bound=tanh_b,
        state_dependent_std=True,
    )
    torch.manual_seed(42)
    x_warm = torch.randn((32, ACTOR_OBS_DIM))
    agent.actor.obs_norm.update(x_warm)
    x_test = torch.randn((7, ACTOR_OBS_DIM))
    with torch.no_grad():
        y_torch = agent.actor.mean_action(x_test).numpy()

    npz_path = tmp_path / f"actor_{decoupled}_{ln}_{tanh_b}.npz"
    export_actor_numpy(
        agent.actor,
        npz_path,
        leg_action_scale_rad=0.70,
        arm_action_scale_rad=1.80,
        action_clip=1.0,
        control_dt_s=0.01,
        default_q18=np.zeros(18, dtype=np.float32),
    )
    np_pol = NumpyEthNormalHitPolicy(npz_path)
    y_np = np_pol.act(x_test.numpy())
    assert np.allclose(y_torch, y_np, atol=1e-5)


def test_ppo_np3o_world_model_ema_update_and_checkpoint(tmp_path: Path):
    cfg = build_preset_config("go2_mocap_ppo_wm")
    cfg.np3o.num_envs = 16
    cfg.np3o.steps_per_iter = 8
    cfg.np3o.ppo_epochs = 2
    cfg.np3o.num_minibatches = 2
    cfg.world_model.wm_batch_size = 32
    cfg.world_model.wm_updates_per_iter = 6
    cfg.world_model.wm_warmup_iters = 0  # Activate WM imagined gradient immediately in unit test
    cfg.world_model.wm_loss_gate = 10.0

    agent = AsymmetricEthAgent(
        use_layer_norm=cfg.np3o.use_layer_norm,
        decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
        use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
        state_dependent_std=cfg.np3o.state_dependent_std,
    )
    trainer = NP3OWorldModelTrainer(agent, cfg, device="cpu")
    storage = RolloutStorage(8, 16, ACTOR_OBS_DIM, CRITIC_OBS_DIM, ACT_DIM, NUM_COSTS, device="cpu")

    torch.manual_seed(0)
    a_obs = torch.randn((16, ACTOR_OBS_DIM))
    for t in range(8):
        next_a_obs = a_obs + 0.05 * torch.randn_like(a_obs)
        c_obs = torch.randn((16, CRITIC_OBS_DIM))
        agent.update_normalizers(a_obs, c_obs)
        act, logp, mu, std, val, cval = agent.act_and_evaluate(a_obs, c_obs)
        term = torch.zeros(16, dtype=torch.bool)
        trunc = torch.zeros(16, dtype=torch.bool)
        if t == 3:
            term[0] = True
            trunc[1] = True
        storage.add(
            actor_obs=a_obs,
            next_actor_obs=next_a_obs,
            critic_obs=c_obs,
            actions=act,
            logp=logp,
            old_mean=mu,
            old_std=std,
            rewards=torch.ones(16) * 0.5,
            costs=torch.full((16, NUM_COSTS), 0.30),
            values=val,
            cost_values=cval,
            terminated=term,
            truncated=trunc,
            sample_weight=torch.full((16,), 2.5 if t >= 5 else 1.0),
            wm_aux=torch.tensor([[1.0, -0.2]]).repeat(16, 1),
            timeout_bootstrap_val=torch.full((16,), 10.0),
            timeout_bootstrap_cost_val=torch.full((16, NUM_COSTS), 1.0),
            gamma=cfg.np3o.gamma,
            cost_gamma=cfg.np3o.cost_gamma,
        )
        a_obs = next_a_obs

    assert float(storage.rewards[3, 1].item()) == pytest.approx(0.5 + cfg.np3o.gamma * 10.0, abs=1e-4)
    assert float(storage.rewards[3, 0].item()) == pytest.approx(0.5, abs=1e-4)

    storage.compute_gae(
        torch.zeros(16),
        torch.zeros((16, NUM_COSTS)),
        gamma=cfg.np3o.gamma,
        gae_lambda=cfg.np3o.gae_lambda,
        cost_gamma=cfg.np3o.cost_gamma,
        cost_gae_lambda=cfg.np3o.cost_gae_lambda,
    )
    stats = trainer.update(storage)
    assert all(math.isfinite(v) for v in stats.values())
    assert stats["np3o_penalty"] > 0.0
    assert stats["wm_grad_active"] == 1.0
    assert stats["wm_buf_size"] > 0
    assert trainer.iteration == 1

    # Save & reload checkpoint (including EMA actor & WM!)
    pt_path = tmp_path / "best.pt"
    npz_path = tmp_path / "best.npz"
    trainer.save_checkpoint(
        pt_path, default_q18=np.zeros(18, dtype=np.float32), use_ema_for_primary=True, export_numpy_path=npz_path
    )
    test_x = torch.randn((4, ACTOR_OBS_DIM))
    with torch.no_grad():
        y_ema = trainer.ema_actor.mean_action(test_x).numpy()

    np_pol = NumpyEthNormalHitPolicy(npz_path)
    assert np.allclose(y_ema, np_pol.act(test_x.numpy()), atol=1e-5)

    agent2 = AsymmetricEthAgent(
        use_layer_norm=cfg.np3o.use_layer_norm,
        decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
        use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
        state_dependent_std=cfg.np3o.state_dependent_std,
    )
    trainer2 = NP3OWorldModelTrainer(agent2, cfg, device="cpu")
    trainer2.load_checkpoint(pt_path, load_optimizer=True)
    assert trainer2.iteration == 1
    with torch.no_grad():
        assert torch.allclose(trainer2.ema_actor.mean_action(test_x), torch.from_numpy(y_ema), atol=1e-6)


def test_deployment_adapter_dev_val_panel_and_skill_router(tmp_path: Path):
    cfg = build_preset_config("go2_mocap_ppo_wm")
    panel = build_fixed_dev_val_panel(cfg, count=32, seed=77)
    assert panel["pos"].shape == (32, 3) and panel["normal"].shape == (32, 3)

    agent = AsymmetricEthAgent(
        use_layer_norm=cfg.np3o.use_layer_norm,
        decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
        use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
        state_dependent_std=cfg.np3o.state_dependent_std,
    )
    trainer = NP3OWorldModelTrainer(agent, cfg, device="cpu")
    def_q18 = np.array(
        [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5, 0.08, 1.2, -2.5, -0.15, -1.0, 0.13],
        dtype=np.float32,
    )
    pt_path = tmp_path / "best.pt"
    npz_path = tmp_path / "best.npz"
    trainer.save_checkpoint(pt_path, default_q18=def_q18, export_numpy_path=npz_path)

    obs104 = assemble_single_actor_obs(
        base_pos_court=np.array([-0.5, 0.0, 0.315]),
        base_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        base_lin_vel_w=np.zeros(3),
        base_ang_vel_w=np.zeros(3),
        projected_gravity_b=np.array([0.0, 0.0, -1.0]),
        q18=def_q18,
        default_q18=def_q18,
        qd18=np.zeros(18),
        prev_act18=np.zeros(18),
        foot_contact4=np.ones(4),
        ee_pos_court=np.array([-0.2, 0.0, 1.0]),
        ee_normal_court=np.array([0.85, 0.0, 0.52]),
        ee_vel_court=np.zeros(3),
        ball_pos_court=np.array([2.5, 0.1, 1.8]),
        ball_vel_court=np.array([-7.0, 0.0, -2.5]),
        ball_present=True,
        cmd_pos_court=np.array([0.1, 0.3, 1.05]),
        cmd_normal_court=np.array([0.85, 0.0, 0.52]),
        cmd_vel_court=np.array([3.4, 0.0, 2.0]),
        time_to_hit_s=0.65,
        target_valid=True,
    )

    rt_pt = EthNormalHitDeploymentRuntime(pt_path)
    rt_np = EthNormalHitDeploymentRuntime(npz_path)
    _, q_pt = rt_pt.infer_joint_targets(obs104)
    _, q_np = rt_np.infer_joint_targets(obs104)
    assert np.allclose(q_pt, q_np, atol=1e-5)

    limits = np.column_stack((np.full(18, -3.0), np.full(18, 3.0)))
    pkt = rt_np.build_real_robot_packet(tick=1, time_s=0.01, actor_obs_104=obs104, joint_limits_18x2=limits)
    assert len(pkt.go2_q_sdk_rad) == 12 and len(pkt.piper_q_sdk_rad) == 6

    router = BadmintonSkillRouter()
    assert router.route(
        high_intercept_pos_m=(1.05, 0.1, 1.78),
        high_time_to_hit_s=0.75,
        normal_intercept_pos_m=(0.2, 0.1, 1.0),
        normal_time_to_hit_s=0.95,
    ).skill == "jump_smash"
    assert router.route(
        high_intercept_pos_m=None,
        high_time_to_hit_s=None,
        normal_intercept_pos_m=(-1.1, 0.9, 0.95),
        normal_time_to_hit_s=0.80,
    ).skill == "eth_normal_hit"

    # Mocap position-only planner registers valid interception command
    planner = MocapNormalHitCommandPlanner(1, cfg, target_height_z_m=1.00, device="cpu")
    p = torch.tensor([[6.2, 0.0, 1.5]])
    v = torch.tensor([[-7.2, 0.0, 4.4]])
    for s in range(18):
        out = planner.step(dt_s=0.01, now_s=torch.tensor([s * 0.01]), ball_pos_court=p, ball_present=torch.tensor([True]))
        p, v = shuttle_rk4_step(p, v, 0.01, cfg.targets.quadsmash_drag_k_per_m)
    assert bool(out["has_cmd"][0]) and float(out["time_to_hit_s"][0].item()) > 0.1


def test_train_cli_dry_run_config(tmp_path: Path):
    script = Path(__file__).resolve().parents[1] / "train_eth_normal_hit.py"
    out_dir = tmp_path / "dry_run"
    proc = subprocess.run(
        [sys.executable, str(script), "--preset", "go2_mocap_ppo_wm", "--output", str(out_dir), "--dry-run-config"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[DRY-RUN CONFIG]" in proc.stdout
    assert (out_dir / "resolved_config.json").exists()
    loaded = EthNormalHitConfig.from_json(out_dir / "resolved_config.json")
    resolved = resolve_robot_usd_path(loaded)
    assert resolved.is_file()
    if DEFAULT_WITH_DOCK_USD_PATH.is_file():
        assert resolved == DEFAULT_WITH_DOCK_USD_PATH.resolve()

    # Verify `--robot-usd legacy_v4_r3` cleanly switches back to legacy asset
    out_legacy = tmp_path / "dry_run_legacy"
    proc_leg = subprocess.run(
        [
            sys.executable,
            str(script),
            "--preset",
            "go2_mocap_ppo_wm",
            "--robot-usd",
            "legacy_v4_r3",
            "--output",
            str(out_legacy),
            "--dry-run-config",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "quadsmash_full_racket_v4_r3.usd" in proc_leg.stdout
    leg_cfg = EthNormalHitConfig.from_json(out_legacy / "resolved_config.json")
    assert resolve_robot_usd_path(leg_cfg).name == "quadsmash_full_racket_v4_r3.usd"

    raw_cfg = build_preset_config("go2_mocap_ppo_wm")
    raw_cfg.robot_usd_path = "with_dock_raw"
    assert resolve_robot_usd_path(raw_cfg).name == "Go2_Piper_with_dock.usdc"
    raw_cfg.robot_usd_path = "with_dock_6061"
    assert resolve_robot_usd_path(raw_cfg).name == "Go2_Piper_with_dock_6061.usda"
    raw_cfg.robot_usd_path = "measured_raw"
    assert resolve_robot_usd_path(raw_cfg).name == "Go2_Piper_measured.usdc"
    raw_cfg.robot_usd_path = "measured_calibrated"
    assert resolve_robot_usd_path(raw_cfg).name == "Go2_Piper_measured_calibrated.usda"


def test_aligned_interfaces_tactical_zones_overlap_and_pd_ramp(tmp_path: Path):
    cfg = build_preset_config("go2_mocap_ppo_wm")
    # 1. Height overlap [1.30, 1.48] m and tactical landing zones sampled cleanly
    assert cfg.targets.target_z_range_m == (0.78, 1.48)
    assert cfg.domain_rand.leg_kd_scale_range[1] * cfg.robot.go2_kd >= 1.45
    assert cfg.targets.post_jump_reset_prob >= 0.20

    gids, xy = sample_tactical_landing_xy((256,), front_drop_prob=0.12)
    assert set(gids.unique().tolist()).issuperset({0, 1, 2})
    assert classify_landing_zone(4.8, 1.2) == 0
    assert classify_landing_zone(4.8, 0.0) == 1
    assert classify_landing_zone(4.8, -1.2) == 2
    assert classify_landing_zone(2.8, 0.1) == 3

    cfg.targets.trajectory_pool_size = 64
    pool = ShuttleTrajectoryPool(cfg.targets, device="cpu", seed=77)
    sched = MultiTargetSchedule(128, cfg.targets, cfg.curriculum, pool, device="cpu")
    sched.resample(torch.arange(128), difficulty=1.0)
    z_all = sched.target_pos[:, :, 2]
    assert float(z_all.max().item()) > 1.35 and float(z_all.max().item()) <= 1.481
    assert set(sched.target_zone_id.unique().tolist()).issuperset({0, 1, 2})

    # 2. LowLevelCommand + PDGainRampMixer + inverse_map_prev_action
    def_q = np.zeros(18, dtype=np.float32)
    inv_a = inverse_map_prev_action(np.full(18, 0.35, dtype=np.float32), def_q, 0.70, 1.80, 1.0)
    assert np.allclose(inv_a[:12], 0.5, atol=1e-5)

    mixer = PDGainRampMixer(ramp_duration_s=0.08, dt_s=0.01)
    jump_cmd = LowLevelCommand(
        q_des=np.zeros(18, dtype=np.float32),
        kp=np.full(18, 25.0, dtype=np.float32),
        kd=np.full(18, 1.45, dtype=np.float32),
        tau_limit=np.full(18, 33.5, dtype=np.float32),
    )
    norm_cmd = LowLevelCommand(
        q_des=np.zeros(18, dtype=np.float32),
        kp=np.full(18, 28.0, dtype=np.float32),
        kd=np.full(18, 0.75, dtype=np.float32),
        tau_limit=np.full(18, 35.0, dtype=np.float32),
    )
    _ = mixer.mix("jump_smash", jump_cmd)
    mid = mixer.mix("eth_normal_hit", norm_cmd)
    assert 0.75 < float(mid.kd[0]) < 1.45  # smooth ramp, no sudden jump!
    for _ in range(10):
        fin = mixer.mix("eth_normal_hit", norm_cmd)
    assert float(fin.kd[0]) == pytest.approx(0.75, abs=1e-5)

    # 3. NormalHitObsAdapter + EthNormalHitSkill (SkillProtocol) + HeightFSMRouter (PolicyRouter)
    agent = AsymmetricEthAgent()
    npz_path = tmp_path / "skill_actor.npz"
    export_actor_numpy(
        agent.actor,
        npz_path,
        leg_action_scale_rad=0.70,
        arm_action_scale_rad=1.80,
        action_clip=1.0,
        control_dt_s=0.01,
        default_q18=def_q,
    )
    rt = EthNormalHitDeploymentRuntime(npz_path)
    adapter = NormalHitObsAdapter(rt, target_height_z_m=1.05, device="cpu")
    skill = EthNormalHitSkill(rt, adapter)
    assert isinstance(skill, SkillProtocol)
    skill.set_tactical_goal(0)  # deep_left
    assert float(adapter.planner.aim_xy[0, 1].item()) > 0.65

    ok, ood = skill.can_start(
        {"base_pos_court": [-0.4, 0.0, 0.315], "tilt_deg": 6.0, "base_lin_vel_xy": [0.2, 0.0]},
        {"normal_intercept_pos_m": [0.1, 0.3, 1.42], "normal_time_to_hit_s": 0.9},
    )
    assert ok and 0.0 <= ood <= 1.0

    obs104 = adapter.update(
        time_s=0.10,
        raw_mocap={
            "base_pos_court": [-0.4, 0.0, 0.315],
            "base_lin_vel_w": [0.0, 0.0, 0.0],
            "ee_pos_court": [-0.1, 0.0, 1.0],
            "ee_normal_court": [0.85, 0.0, 0.52],
            "ee_vel_court": [0.0, 0.0, 0.0],
            "ball_pos_court": [4.0, 0.0, 1.8],
            "ball_present": True,
        },
        raw_imu={
            "base_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "base_ang_vel_w": [0.0, 0.0, 0.0],
            "projected_gravity_b": [0.0, 0.0, -1.0],
        },
        raw_joints={"q18": def_q, "qd18": np.zeros(18), "foot_contact4": np.ones(4)},
        q_des_prev=def_q,
    )
    assert obs104.shape == (ACTOR_OBS_DIM,)
    ll_cmd = skill.act()
    assert isinstance(ll_cmd, LowLevelCommand) and ll_cmd.q_des.shape == (18,)

    router = HeightFSMRouter()
    assert isinstance(router, PolicyRouter)
    # Near-net base_x=1.05 m must block jump_smash (run-up net collision guard) and route to eth_normal_hit!
    dec = router.route(
        high_intercept_pos_m=(1.05, 0.0, 1.75),
        high_time_to_hit_s=0.80,
        normal_intercept_pos_m=(0.6, 0.0, 1.38),
        normal_time_to_hit_s=0.90,
        robot_state={"base_pos_court": [1.05, 0.0, 0.315]},
    )
    assert dec.skill == "eth_normal_hit"

    rec = make_m_phys_record(
        legal_return=True,
        net_clearance=0.35,
        p_land_xy=(4.6, 1.1),
        v_out_xyz=(8.5, 1.5, 4.2),
        fall=False,
        bms_violation=False,
        peak_sum12_tau=195.0,
        t_recovery=0.45,
        post_robot_state={"base_pos_court": [-0.3, 0.1, 0.315]},
        tactical_goal_id=0,
        zone_hit=True,
    )
    for k in ("legal_return", "net_clearance", "p_land_xy", "v_out_xyz", "fall", "bms_violation", "peak_sum12_tau", "T_recovery", "post_robot_state", "transition_jerk"):
        assert k in rec


def test_six_upgrades_rk4_shooting_optimal_intercept_world_vel_and_corridor():
    from eth_normal_hit.shuttle_perception import rollout_shuttle_flight_rk4, select_optimal_interception_rk4

    cfg = build_preset_config("go2_mocap_ppo_wm")
    # 1. RK4 shooting ballistic command solver: ~100% oracle legal return across all 4 zones incl. front_drop!
    torch.manual_seed(7)
    N = 128
    pool = ShuttleTrajectoryPool(cfg.targets, device="cpu", seed=19)
    pos = torch.stack(
        (
            torch.empty(N).uniform_(*cfg.targets.target_x_range_m),
            torch.empty(N).uniform_(*cfg.targets.target_y_range_m),
            torch.empty(N).uniform_(*cfg.targets.target_z_range_m),
        ),
        dim=-1,
    )
    v_in = pool.v_at_hit[pool.sample_indices(N)]
    gids, aim_xy = sample_tactical_landing_xy((N,), device="cpu", front_drop_prob=0.25)
    n_cmd, v_cmd = solve_ballistic_return_command(
        pos, v_in, aim_xy, drag_k=cfg.targets.quadsmash_drag_k_per_m, restitution=cfg.targets.shuttle_restitution
    )
    v_out = compute_outgoing_velocity(v_in, n_cmd, v_cmd, restitution=cfg.targets.shuttle_restitution)
    lxy, _nz, cleared, legal = rollout_shuttle_flight_rk4(pos, v_out, drag_k=cfg.targets.quadsmash_drag_k_per_m)
    assert float(legal.float().mean().item()) >= 0.98
    drop_mask = gids == 3
    if bool(drop_mask.any()):
        drop_hits = [classify_landing_zone(float(lxy[i, 0]), float(lxy[i, 1])) == 3 for i in torch.where(drop_mask)[0].tolist()]
        assert np.mean(drop_hits) >= 0.95

    # 2. Robot-state-aware optimal intercept selector adapts timing/height to robot distance!
    bp_ball = torch.tensor([[5.8, 0.0, 1.6], [5.8, 0.0, 1.6]], dtype=torch.float32)
    bv_ball = torch.tensor([[-6.8, 0.0, 4.8], [-6.8, 0.0, 4.8]], dtype=torch.float32)
    # Robot 0 is right next to intercept; Robot 1 is 1.6 m away laterally -> should wait slightly longer!
    base_xy = torch.tensor([[0.0, 0.0], [-1.5, 1.6]], dtype=torch.float32)
    base_vxy = torch.zeros((2, 2), dtype=torch.float32)
    sel = select_optimal_interception_rk4(
        bp_ball, bv_ball, drag_k=cfg.targets.quadsmash_drag_k_per_m, base_pos_xy=base_xy, base_vel_xy=base_vxy
    )
    assert bool(sel["valid"].all())
    assert float(sel["time_to_hit_s"][1]) >= float(sel["time_to_hit_s"][0])

    # Planner hard-locks target once t_to_hit <= 0.30 s
    planner = MocapNormalHitCommandPlanner(1, cfg, target_height_z_m=1.10, device="cpu")
    p_s = torch.tensor([[5.8, 0.0, 1.5]])
    v_s = torch.tensor([[-7.0, 0.0, 4.5]])
    locked_pos = None
    for s in range(150):
        out = planner.step(
            dt_s=0.01,
            now_s=torch.tensor([s * 0.01]),
            ball_pos_court=p_s,
            ball_present=torch.tensor([True]),
            base_pos_court=torch.tensor([[-0.5, 0.0, 0.315]]),
            base_vel_xy=torch.zeros((1, 2)),
        )
        if bool(out["has_cmd"][0]) and 0.05 < float(out["time_to_hit_s"][0]) <= 0.28:
            if locked_pos is None:
                locked_pos = out["cmd_pos_court"][0].clone()
            else:
                assert torch.allclose(out["cmd_pos_court"][0], locked_pos, atol=1e-6)
        p_s, v_s = shuttle_rk4_step(p_s, v_s, 0.01, cfg.targets.quadsmash_drag_k_per_m)
    assert locked_pos is not None

    # 3. WORLD-ABSOLUTE velocity frame parity between rkt_v_b and cmd_v_b while sprinting sideways!
    a_obs, _ = build_asymmetric_observations(
        base_pos_court=torch.tensor([[0.0, 0.0, 0.315]]),
        base_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        base_lin_vel_w=torch.tensor([[1.2, -1.8, 0.0]]),
        base_ang_vel_w=torch.tensor([[0.0, 0.0, 0.5]]),
        base_lin_vel_b=torch.tensor([[1.2, -1.8, 0.0]]),
        base_ang_vel_b=torch.tensor([[0.0, 0.0, 0.5]]),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
        heading_xy=torch.tensor([[1.0, 0.0]]),
        q18_off=torch.zeros((1, 18)),
        qd18=torch.zeros((1, 18)),
        prev_act18=torch.zeros((1, 18)),
        foot_contact=torch.ones((1, 4), dtype=torch.bool),
        ee_pos_court=torch.tensor([[0.3, 0.0, 1.0]]),
        ee_vel_court=torch.tensor([[3.5, -0.4, 2.1]]),
        ee_normal_court=torch.tensor([[0.8, 0.0, 0.6]]),
        mocap_ball_pos_court=torch.tensor([[1.0, 0.0, 1.2]]),
        mocap_ball_vel_court=torch.tensor([[-6.0, 0.2, -3.0]]),
        mocap_ball_present=torch.tensor([True]),
        gt_ball_pos_court=torch.tensor([[1.0, 0.0, 1.2]]),
        gt_ball_vel_court=torch.tensor([[-6.0, 0.2, -3.0]]),
        gt_ball_present=torch.tensor([True]),
        est_target_pos_court=torch.tensor([[0.3, 0.0, 1.0]]),
        gt_target_pos_court=torch.tensor([[0.3, 0.0, 1.0]]),
        target_normal_court=torch.tensor([[0.8, 0.0, 0.6]]),
        target_vel_court=torch.tensor([[3.5, -0.4, 2.1]]),
        time_to_hit=torch.tensor([0.1]),
        target_visible_cmd=torch.tensor([True]),
        dr_params5=torch.zeros((1, 5)),
        t_hidden=torch.zeros(1),
        t_hidden_next=torch.zeros(1),
        next_cmd9=torch.zeros((1, 9)),
        targets_remaining=torch.ones(1),
        target_active=torch.tensor([True]),
        next_active=torch.tensor([False]),
    )
    # rkt_v_b is at [77:80], cmd_v_b is at [99:102]; with identity base_quat they MUST equal ee_vel_court exactly!
    assert torch.allclose(a_obs[0, 77:80], torch.tensor([3.5, -0.4, 2.1]), atol=1e-5)
    assert torch.allclose(a_obs[0, 99:102], torch.tensor([3.5, -0.4, 2.1]), atol=1e-5)

    # 4. PD DR lower bound covers jump-smash kp=25.0 + Rewards corridor/deadzone/return_home/high-ball check
    assert cfg.domain_rand.leg_kp_scale_range[0] * cfg.robot.go2_kp <= 25.0
    eng = EthNormalHitRewardEngine(cfg.rewards, cfg.constraints, cfg.targets, cfg.robot, device="cpu")
    q_def = torch.zeros(18); q_def[8:12] = -1.5
    q_lim = torch.stack((torch.full((18,), -3.0), torch.full((18,), 3.0)), dim=-1)
    yaw20 = math.radians(20.0)
    inp_corr = RewardInputs(
        base_pos_court=torch.tensor([[-0.5, 0.0, 0.34]]),
        base_lin_vel_w=torch.zeros((1, 3)),
        base_ang_vel_w=torch.zeros((1, 3)),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
        base_heading_xy=torch.tensor([[math.cos(yaw20), math.sin(yaw20)]]),
        q18=q_def.unsqueeze(0),
        q18_default=q_def,
        q18_limits=q_lim,
        qd18=torch.zeros((1, 18)),
        qdd18=torch.zeros((1, 18)),
        tau18=torch.zeros((1, 18)),
        effort_limits18=torch.full((18,), 30.0),
        vel_limits18=torch.full((18,), 10.0),
        act18=torch.zeros((1, 18)),
        prev_act18=torch.zeros((1, 18)),
        prev_prev_act18=torch.zeros((1, 18)),
        ee_pos_court=torch.tensor([[0.0, 0.0, 1.44]]) - torch.tensor([[3.2, 0.0, 2.4]]) * 0.02,
        ee_normal_court=torch.tensor([[0.8, 0.0, 0.6]]),
        ee_vel_court=torch.tensor([[3.2, 0.0, 2.4]]),
        incoming_vel_court=torch.tensor([[-6.5, 0.0, -3.5]]),
        foot_contact=torch.ones((1, 4), dtype=torch.bool),
        foot_z_w=torch.full((1, 4), 0.02),
        body_collision=torch.zeros(1, dtype=torch.bool),
        link_acc_z_sq_sum=torch.zeros(1),
        target_pos_court=torch.tensor([[0.0, 0.0, 1.44]]),
        target_normal_court=torch.tensor([[0.8, 0.0, 0.6]]),
        target_vel_court=torch.tensor([[3.2, 0.0, 2.4]]),
        time_to_hit_s=torch.tensor([0.02]),  # Inside [T-30ms, T+10ms] corridor!
        target_active=torch.tensor([True]),
        target_visible_cmd=torch.tensor([True]),
        hit_step_mask=torch.tensor([False]),
        terminated=torch.tensor([False]),
        target_aim_xy=torch.tensor([[4.8, 0.0]]),
        ready_pos_xy=torch.tensor([[-0.5, 0.0]]),
    )
    _, _, terms_c, _ = eng.compute(inp_corr, difficulty=1.0)
    assert float(terms_c["swing_corridor"][0]) > 0.1  # Active at T-20ms!
    assert float(terms_c["face_net"][0]) == pytest.approx(cfg.rewards.face_the_net_scale * 0.01, abs=1e-5)  # 20 deg inside +/-25 deg deadzone!
    assert float(terms_c["return_home"][0]) == 0.0  # Strictly disabled when target_visible_cmd == True!

    # 5. Unlocked arm scale + continuous RK4 legal/fault shaping monotonicity
    assert cfg.robot.arm_action_scale_rad >= 2.60
    assert cfg.domain_rand.leg_kd_scale_range[0] * cfg.robot.go2_kd <= 0.51
    assert cfg.domain_rand.leg_kd_scale_range[1] * cfg.robot.go2_kd >= 1.50
    inp_hit_ok = RewardInputs(
        **{
            **inp_corr.__dict__,
            "base_pos_court": torch.tensor([[-0.5, 0.0, 0.315]]),
            "ee_pos_court": torch.tensor([[0.0, 0.0, 1.05]]),
            "ee_normal_court": torch.tensor([[0.82, 0.0, 0.572]]),
            "ee_vel_court": torch.tensor([[2.4, 0.0, 1.8]]),
            "target_pos_court": torch.tensor([[0.0, 0.0, 1.05]]),
            "target_normal_court": torch.tensor([[0.82, 0.0, 0.572]]),
            "target_vel_court": torch.tensor([[2.4, 0.0, 1.8]]),
            "incoming_vel_court": torch.tensor([[-6.5, 0.0, -3.5]]),
            "time_to_hit_s": torch.tensor([0.0]),
            "hit_step_mask": torch.tensor([True]),
            "target_aim_xy": torch.tensor([[5.3, 0.0]]),
        }
    )
    # Net fault: tilt racket downward so ball hits own floor / net
    inp_hit_net = RewardInputs(
        **{
            **inp_hit_ok.__dict__,
            "ee_normal_court": torch.tensor([[0.99, 0.0, -0.14]]),
            "ee_vel_court": torch.tensor([[1.0, 0.0, -1.0]]),
        }
    )
    _, _, terms_ok, _ = eng.compute(inp_hit_ok, difficulty=1.0)
    _, _, terms_net, _ = eng.compute(inp_hit_net, difficulty=1.0)
    assert float(terms_ok["legal_return"][0]) > float(cfg.rewards.legal_return_bonus_scale)
    assert float(terms_net["legal_return"][0]) < 0.0  # Fault explicitly penalized!


def test_eth_real_shuttle_oracle_legal_and_anti_micro_step_rewards():
    from eth_normal_hit.shuttle_perception import resolve_shuttle_drag_k, rollout_shuttle_flight_rk4

    cfg = build_preset_config("go2_mocap_ppo_wm")
    cfg.targets.shuttle_physics_mode = "eth_real"
    cfg.targets.eth_aero_length_range_m = (4.1, 4.1)
    cfg.targets.target_x_range_m = (-1.20, 1.05)
    cfg.targets.target_y_range_m = (-1.85, 1.85)
    cfg.targets.court_home_xy_m = (-0.15, 0.00)
    cfg.targets.swing_speed_range_mps = (-0.8, 4.35)
    cfg.targets.trajectory_pool_size = 128

    drag_k = resolve_shuttle_drag_k(cfg.targets)
    assert drag_k == pytest.approx(1.0 / 4.1, rel=1e-6)

    pool = ShuttleTrajectoryPool(cfg.targets, device="cpu", seed=2026)
    sched = MultiTargetSchedule(64, cfg.targets, cfg.curriculum, pool, device="cpu")
    sched.resample(torch.arange(64), difficulty=1.0)

    pos = sched.target_pos.reshape(-1, 3)
    n_cmd = sched.target_normal.reshape(-1, 3)
    v_cmd = sched.target_vel.reshape(-1, 3)
    v_in = sched.incoming_vel.reshape(-1, 3)
    aim_xy = sched.target_aim_xy.reshape(-1, 2)
    zids = sched.target_zone_id.reshape(-1)

    v_spd = v_cmd.norm(dim=-1)
    assert float(v_spd.max().item()) <= 4.36
    v_out = compute_outgoing_velocity(
        v_in,
        n_cmd,
        v_cmd,
        restitution=cfg.targets.shuttle_restitution,
        tangential_retention=cfg.targets.shuttle_tangential_retention,
    )
    lxy, nz, cleared, legal = rollout_shuttle_flight_rk4(
        pos,
        v_out,
        drag_k=drag_k,
        net_x_m=cfg.targets.net_plane_x_m,
        net_top_z_m=cfg.targets.net_center_top_m,
        dt=0.030,
        n_steps=100,
    )
    oracle_rate = float(legal.float().mean().item())
    assert oracle_rate >= 0.99, f"Expected >=99% eth_real L=4.1m oracle legal rate, got {oracle_rate:.3f}"

    zone_matches = sum(
        1
        for i in range(pos.shape[0])
        if bool(legal[i].item())
        and classify_landing_zone(float(lxy[i, 0].item()), float(lxy[i, 1].item()), shuttle_physics_mode="eth_real")
        == int(zids[i].item())
    )
    assert zone_matches / max(1, int(legal.sum().item())) >= 0.90

    # Verify Sim2Real anti-micro-stepping & planted-stance reward mechanics
    cfg.rewards.stance_plant_scale = 12.0
    cfg.rewards.stance_leg_vel_scale = 0.06
    cfg.rewards.stance_leg_da_scale = 0.15
    cfg.rewards.micro_step_penalty_scale = 14.0
    cfg.rewards.feet_min_air_time_s = 0.16
    cfg.rewards.feet_trot_min_dist_m = 0.32
    cfg.rewards.feet_trot_min_vel_mps = 0.32
    eng = EthNormalHitRewardEngine(cfg.rewards, cfg.constraints, cfg.targets, cfg.robot, device="cpu")

    q_def = torch.zeros(18)
    q_def[8:12] = -1.5
    q_lim = torch.stack((torch.full((18,), -3.0), torch.full((18,), 3.0)), dim=-1)
    base_planted = RewardInputs(
        base_pos_court=torch.tensor([[-0.28, 0.0, 0.315]]),
        base_lin_vel_w=torch.zeros((1, 3)),
        base_ang_vel_w=torch.zeros((1, 3)),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
        base_heading_xy=torch.tensor([[1.0, 0.0]]),
        q18=q_def.unsqueeze(0),
        q18_default=q_def,
        q18_limits=q_lim,
        qd18=torch.zeros((1, 18)),
        qdd18=torch.zeros((1, 18)),
        tau18=torch.zeros((1, 18)),
        effort_limits18=torch.full((18,), 30.0),
        vel_limits18=torch.full((18,), 10.0),
        act18=torch.zeros((1, 18)),
        prev_act18=torch.zeros((1, 18)),
        prev_prev_act18=torch.zeros((1, 18)),
        ee_pos_court=torch.tensor([[0.0, 0.0, 1.05]]),
        ee_normal_court=torch.tensor([[0.8, 0.0, 0.6]]),
        ee_vel_court=torch.zeros((1, 3)),
        incoming_vel_court=torch.tensor([[-2.0, 0.0, -5.0]]),
        foot_contact=torch.ones((1, 4), dtype=torch.bool),
        foot_z_w=torch.full((1, 4), 0.02),
        body_collision=torch.zeros(1, dtype=torch.bool),
        link_acc_z_sq_sum=torch.zeros(1),
        target_pos_court=torch.tensor([[0.0, 0.0, 1.05]]),
        target_normal_court=torch.tensor([[0.8, 0.0, 0.6]]),
        target_vel_court=torch.tensor([[2.8, 0.0, 2.1]]),
        time_to_hit_s=torch.tensor([0.12]),  # Inside swing brace stance zone!
        target_active=torch.tensor([True]),
        target_visible_cmd=torch.tensor([True]),
        hit_step_mask=torch.tensor([False]),
        terminated=torch.tensor([False]),
        feet_first_contact_air_s=torch.zeros((1, 4)),
    )
    shuffling = RewardInputs(
        **{
            **base_planted.__dict__,
            "foot_contact": torch.tensor([[True, False, False, True]]),
            "qd18": torch.cat((torch.full((1, 12), 1.5), torch.zeros((1, 6))), dim=-1),
            "feet_first_contact_air_s": torch.tensor([[0.06, 0.0, 0.0, 0.05]]),  # 50-60ms micro-steps!
        }
    )
    clean_stride = RewardInputs(
        **{
            **base_planted.__dict__,
            "feet_first_contact_air_s": torch.tensor([[0.22, 0.0, 0.0, 0.22]]),  # Clean 220ms trot stride!
        }
    )
    _, _, t_plant, d_plant = eng.compute(base_planted, difficulty=1.0)
    _, _, t_shuf, d_shuf = eng.compute(shuffling, difficulty=1.0)
    _, _, t_stride, _ = eng.compute(clean_stride, difficulty=1.0)
    assert float(d_plant["in_stance_zone"][0]) == 1.0
    assert float(t_plant["stance_plant"][0]) >= 0.0
    assert float(t_shuf["stance_plant"][0]) < -0.05  # Lifting 2 feet + leg chatter penalized!
    assert float(t_shuf["micro_step"][0]) < -1.0  # Rapid 50-60ms foot taps heavily penalized!
    assert float(d_shuf["micro_step_count"][0]) == 2.0
    assert float(t_stride["micro_step"][0]) == 0.0  # Clean >=160ms stride pays zero micro-step penalty!
