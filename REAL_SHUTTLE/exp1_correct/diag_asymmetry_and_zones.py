#!/usr/bin/env python3
"""Fast 2 kHz directional locomotion probe on calibrated 21.485 kg Go2+PiPER:
compares loco_v4_sprint, corrV2_adapt, corrV2_pure, and loco_v5_nat across all 8 rays at r=0.50m & 0.85m."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import torch

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for _p in (str(REAL_ROOT / "gait_pareto"), str(REAL_ROOT / "exp1"), str(REAL_ROOT), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def main():
    from isaaclab.app import AppLauncher
    ap = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args(["--headless"])
    _ = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_task_contract import make_task_cfg, resolve_task_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import apply_robot_usd_override, configure_env_actuators, resolve_robot_usd_override, update_leg_pd_and_calf_effort
    from unitree_action_corrector_policy import UnitreeActionCorrectorPolicy

    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    actor_ckpt = REAL_ROOT / "champions/step32b_real_shuttle_L41_champion.pt"
    trained = torch.load(actor_ckpt, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    if not source_path.is_absolute():
        source_path = exec_root / source_path
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())

    n_envs = 16
    cfg = make_task_cfg(n_envs, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.sim.device = "cuda:0"
    cfg.drag_k_per_m = 1.0 / 4.1
    apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    class ProbeEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, final_actions: torch.Tensor):
            self._sm_final_action = final_actions.detach().clone()
            self._record_action(final_actions)
            lim = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = lim[..., 0] + 0.5 * (self.last_action + 1.0) * (lim[..., 1] - lim[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone()

    import json
    val_cases = json.loads(Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json").read_text())["cases"][:n_envs]
    env = ProbeEnv(
        cfg, cases=val_cases, reset_noise=zero_panel_reset_noise(n_envs, 42),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    default_q = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
    limits = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()

    ax, ay = 0.78637, 0.00983
    rays = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    radii = [0.50, 0.85]
    specs = [(r, phi) for r in radii for phi in rays]

    loco_cfg = BasicLocomotionConfig(
        kp_x=4.20, kd_x=0.50, vx_max_fwd=1.65, vx_max_bwd=1.20,
        kp_y=4.20, kd_y=0.50, vy_max=1.15,
        ki_xy=1.00, i_max_mps=0.16, i_radius_m=0.10,
        kp_yaw=2.80, kd_yaw=0.22, wz_max=1.85,
        deadband_pos_m=0.005, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode="neutral", tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060,
        settle_ticks=999999, settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
    )

    v4_ckpt = HERE / "final_2147kg_calibrated_champion/loco_v4_sprint_champion.pt"
    corr_ckpt = REAL_ROOT / "champions/step33_pareto_breakthrough/checkpoints/unitree_action_corrector_v2_best.pt"
    v5_ckpt = REAL_ROOT / "champions/step33_pareto_breakthrough/checkpoints/loco_v5_natural_agile_best.pt"

    pols = {
        "loco_v4_sprint": BasicLocomotionPolicy(n_envs, device, cfg=loco_cfg, locomotion_checkpoint=v4_ckpt, manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root),
        "corrV2_adapt": UnitreeActionCorrectorPolicy(n_envs, device, corrector_checkpoint=corr_ckpt, cfg=loco_cfg, corrector_alpha=1.0, adaptive_authority=True),
        "corrV2_pure": UnitreeActionCorrectorPolicy(n_envs, device, corrector_checkpoint=corr_ckpt, cfg=loco_cfg, corrector_alpha=1.0, adaptive_authority=False),
        "loco_v5_nat": BasicLocomotionPolicy(n_envs, device, cfg=loco_cfg, locomotion_checkpoint=v5_ckpt, manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root),
    }

    full_25 = torch.full((n_envs,), 25.0, device=device)
    full_05 = torch.full((n_envs,), 0.50, device=device)
    full_35 = torch.full((n_envs,), 35.0, device=device)
    tgt_xy = torch.tensor([[ax - 0.003, ay]], device=device).expand(n_envs, 2).clone()
    tgt_yaw = torch.zeros(n_envs, device=device)

    for pname, pol in pols.items():
        noise = zero_panel_reset_noise(n_envs, 42)
        for i, (r, phi) in enumerate(specs):
            rad = math.radians(phi)
            dx = r * math.sin(rad)
            dy = -r * math.cos(rad)
            noise["root_xy_m"][i, 0] = ax + dx
            noise["root_xy_m"][i, 1] = ay + dy
        env.reset_noise = noise
        update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_35, force=True)
        pol.reset()
        env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
        obs, _ = wrapper.reset()
        p_obs = obs["policy"]
        max_spd = torch.zeros(n_envs, device=device)
        for tick in range(95):
            rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
            yaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
            act, _ = pol.act(
                public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw,
                target_xy=tgt_xy, target_yaw=tgt_yaw,
                default_joint_pos=default_q, joint_limits=limits,
            )
            obs, _, _, _ = wrapper.step(act)
            p_obs = obs["policy"]
            rvel = env.robot.data.root_com_lin_vel_w[:, :2].norm(dim=-1)
            max_spd = torch.maximum(max_spd, rvel)
        rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
        rvel = env.robot.data.root_com_lin_vel_w[:, :2]
        yaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
        perr = (rloc[:, :2] - torch.tensor([[ax, ay]], device=device)).norm(dim=-1)
        print(f"\n=== {pname} @ t=0.95s ===")
        for ri, r in enumerate(radii):
            print(f"  r={r:.2f}m:")
            for pi, phi in enumerate(rays):
                idx = ri * 8 + pi
                dx_rem = ax - float(rloc[idx, 0])
                dy_rem = ay - float(rloc[idx, 1])
                print(f"    phi={phi:5.1f}d: pos_err={float(perr[idx]):.3f}m (dx={dx_rem:+.3f}, dy={dy_rem:+.3f}) | v=({float(rvel[idx,0]):+.2f},{float(rvel[idx,1]):+.2f}) max_v={float(max_spd[idx]):.2f} | z={float(rloc[idx,2]):.3f} yaw={math.degrees(float(yaw[idx])):+.1f}d fall={bool(env.body_ground_seen[idx])}")


if __name__ == "__main__":
    main()
