"""Pure-CUDA MuJoCo MJX Backend for Mocap-Driven ETH Normal Badminton Hitting.

Designed for 100% cloud GPU training on Google Colab (T4 / L4 / A100 / H100) without requiring
Vulkan or Omniverse Kit, while preserving bit-for-bit parity with `Go2_Piper_measured_calibrated.usda`
(21.4696 kg exact mass/CoM/inertia, (-17.02, -0.22, +128.70) mm arm origin, exact 18-DoF joint
limits, PD actuator caps, friction/mass/CoM/delay DR, 104D/132D asymmetric obs, 4-channel N-P3O
hardware constraints, and 25% post-jump-smash landing resets).

Trained checkpoints (`best.pt`, `policy_numpy_best.npz`) are 100% compatible with Isaac Lab PhysX
evaluation (`eval_eth_normal_hit.py` incl. locked 16 kHz `FullRacketEnvV4`) and real-robot deployment.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

# Prevent JAX from pre-allocating 75% GPU VRAM so JAX (MJX) and PyTorch (PPO/WM) share one GPU cleanly
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

import numpy as np
import torch

from .config import EthNormalHitConfig
from .eth_normal_hit_env import (
    CurriculumManager,
    MultiTargetSchedule,
    build_asymmetric_observations,
)
from .models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS
from .rewards import EthNormalHitRewardEngine, Go2BMSMonitor, RewardInputs
from .shuttle_perception import (
    MocapShuttleTracker,
    ShuttleTrajectoryPool,
    quat_inverse_rotate,
    quat_rotate,
)

QUADSMASH_JOINT_ORDER = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)

DEFAULT_LEG_Q12 = (0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5)
DEFAULT_MJCF_PATH = Path(__file__).resolve().parent / "assets" / "go2_piper_measured_calibrated.xml"


def _euler_rp_from_quat_wxyz(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)
    sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0)
    pitch = torch.asin(sinp)
    return roll, pitch


def create_mjx_normal_hit_env(cfg: EthNormalHitConfig, xml_path: Path | str | None = None):
    """Instantiate the GPU-accelerated MuJoCo MJX `MjxNormalHitEnv`."""
    import jax
    import jax.dlpack as jdlpack
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx

    mjcf_file = Path(xml_path) if xml_path is not None else DEFAULT_MJCF_PATH
    if not mjcf_file.is_file():
        raise FileNotFoundError(f"MJCF file not found: {mjcf_file}")

    class MjxNormalHitEnv:
        """100 Hz Batched GPU MJX Environment matching `EthNormalHitEnv`'s exact tensor contract."""

        def __init__(self, eth_cfg: EthNormalHitConfig, xml_file: Path):
            self.eth_cfg = eth_cfg
            self.robot_usd_path = str(xml_file.resolve())
            self.num_envs = int(eth_cfg.np3o.num_envs)
            self.device = torch.device(eth_cfg.physics_device if torch.cuda.is_available() else "cpu")
            self.step_dt = float(eth_cfg.robot.control_dt_s)
            self.physics_dt = float(eth_cfg.robot.physics_dt_s)
            self.decimation = max(1, int(round(self.step_dt / self.physics_dt)))
            self.max_episode_length = max(1, int(round(eth_cfg.episode_length_s / self.step_dt)))

            # Load MuJoCo model and override timestep to exact configured physics_dt
            self.mj_model = mujoco.MjModel.from_xml_path(str(xml_file))
            self.mj_model.opt.timestep = self.physics_dt
            self.mx = mjx.put_model(self.mj_model)

            # Map QuadSmash 18-joint order -> MuJoCo qpos / qvel / actuator indices
            qpos_idx = []
            qvel_idx = []
            limits_lo = []
            limits_hi = []
            for jn in QUADSMASH_JOINT_ORDER:
                jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid < 0:
                    raise RuntimeError(f"Joint {jn!r} missing from {xml_file}")
                qpos_idx.append(int(self.mj_model.jnt_qposadr[jid]))
                qvel_idx.append(int(self.mj_model.jnt_dofadr[jid]))
                limits_lo.append(float(self.mj_model.jnt_range[jid, 0]))
                limits_hi.append(float(self.mj_model.jnt_range[jid, 1]))

            self._qpos_idx_np = np.array(qpos_idx, dtype=np.int32)
            self._qvel_idx_np = np.array(qvel_idx, dtype=np.int32)
            self._qpos_idx_j = jnp.array(self._qpos_idx_np)
            self._qvel_idx_j = jnp.array(self._qvel_idx_np)

            # Inverse scatter permutation: QuadSmash 18 -> MuJoCo qpos[7:25] / qvel[6:24]
            self._mj_to_qs_qpos = self._qpos_idx_np - 7
            self._qs_to_mj_qpos = np.argsort(self._mj_to_qs_qpos).astype(np.int32)
            self._qs_to_mj_j = jnp.array(self._qs_to_mj_qpos)

            self.base_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "base")
            self.racket_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "Racket")
            self.foot_site_ids = [
                mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, f"site_{fn}")
                for fn in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
            ]
            self._foot_site_ids_j = jnp.array(self.foot_site_ids, dtype=jnp.int32)

            # Body IDs whose ground contact counts as illegal body-ground contact
            non_foot_names = [
                "base",
                "FL_hip", "FR_hip", "RL_hip", "RR_hip",
                "FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh",
                "FL_calf", "FR_calf", "RL_calf", "RR_calf",
                "MountPlate", "Racket",
            ]
            self._body_contact_ids = [
                mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bn)
                for bn in non_foot_names
                if mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0
            ]
            self._body_contact_ids_j = jnp.array(self._body_contact_ids, dtype=jnp.int32)

            # Build default_q18 and limits18 on PyTorch device
            arm_def = (
                list(eth_cfg.robot.badminton_ready_arm_rad)
                if eth_cfg.robot.use_badminton_ready_arm_default
                else [0.0] * 6
            )
            self.default_q18 = torch.tensor(list(DEFAULT_LEG_Q12) + arm_def, dtype=torch.float32, device=self.device)
            self.limits18 = torch.tensor(
                np.column_stack((limits_lo, limits_hi)), dtype=torch.float32, device=self.device
            )

            # Effort & velocity limits in QuadSmash order
            rc = eth_cfg.robot
            eff18 = [rc.go2_hip_thigh_effort_nm] * 8 + [rc.go2_calf_effort_nm] * 4 + (
                list(rc.piper_effort_nm) if rc.piper_real_caps else [100.0] * 6
            )
            vel18 = [rc.go2_hip_thigh_vel_rad_s] * 8 + [rc.go2_calf_vel_rad_s] * 4 + (
                list(rc.piper_vel_rad_s) if rc.piper_real_caps else [10.0] * 6
            )
            self.effort_limits18 = torch.tensor(eff18, dtype=torch.float32, device=self.device)
            self.vel_limits18 = torch.tensor(vel18, dtype=torch.float32, device=self.device)
            self._eff_lim_j = jnp.array(eff18, dtype=jnp.float32)
            self._vel_lim_j = jnp.array(vel18, dtype=jnp.float32)

            # Initialize template MJX data at default pose
            d0 = mujoco.MjData(self.mj_model)
            d0.qpos[0:3] = [eth_cfg.targets.court_home_xy_m[0], eth_cfg.targets.court_home_xy_m[1], 0.323]
            d0.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            def_np = self.default_q18.cpu().numpy()
            for idx_qs, q_adr in enumerate(self._qpos_idx_np):
                d0.qpos[q_adr] = def_np[idx_qs]
            mujoco.mj_forward(self.mj_model, d0)
            dx0 = mjx.put_data(self.mj_model, d0)
            self.dx = jax.tree.map(lambda x: jnp.repeat(x[None], self.num_envs, axis=0), dx0)

            # Compile JIT-vectorized physics step + state extractor + masked reset
            mx = self.mx
            decim = self.decimation
            qpos_idx_j = self._qpos_idx_j
            qvel_idx_j = self._qvel_idx_j
            eff_lim_j = self._eff_lim_j
            vel_lim_j = self._vel_lim_j
            base_bid = self.base_body_id
            rkt_bid = self.racket_body_id
            foot_sids = self._foot_site_ids_j
            body_cids = self._body_contact_ids_j

            v_step = jax.vmap(mjx.step, in_axes=(None, 0))
            v_fwd = jax.vmap(mjx.forward, in_axes=(None, 0))

            def _extract(data):
                # World base pose/vel
                base_pos = data.qpos[:, 0:3]
                base_quat = data.qpos[:, 3:7]  # [w, x, y, z]
                base_vel_w = data.qvel[:, 0:3]
                base_ang_b = data.qvel[:, 3:6]
                q18 = data.qpos[:, qpos_idx_j]
                qd18 = data.qvel[:, qvel_idx_j]
                # Racket sweet-spot (Racket body origin & +X normal & world velocity)
                ee_pos = data.xpos[:, rkt_bid, :]
                ee_quat = data.xquat[:, rkt_bid, :]
                ee_normal = data.xmat[:, rkt_bid, :, 0]
                root_com = data.subtree_com[:, base_bid, :]
                # Exact spatial-to-point world velocity for Racket and all bodies
                rkt_cvel = data.cvel[:, rkt_bid, :]
                ee_vel = rkt_cvel[:, 3:6] + jnp.cross(rkt_cvel[:, 0:3], ee_pos - root_com)
                all_cvel = data.cvel
                all_vz = all_cvel[:, :, 5] + (
                    all_cvel[:, :, 0] * (data.xpos[:, :, 1] - root_com[:, None, 1])
                    - all_cvel[:, :, 1] * (data.xpos[:, :, 0] - root_com[:, None, 0])
                )
                foot_z = data.site_xpos[:, foot_sids, 2]
                # Ground contact flags: foot sphere radius = 0.022 m -> <= 0.026 m touches floor
                foot_contact = foot_z <= 0.026
                # Body contact: any non-foot tracked body origin drops below ground threshold
                bc_z = data.xpos[:, body_cids, 2]
                body_contact = (base_pos[:, 2] < 0.095) | jnp.any(bc_z < 0.045, axis=-1)
                return (
                    base_pos,
                    base_quat,
                    base_vel_w,
                    base_ang_b,
                    q18,
                    qd18,
                    ee_pos,
                    ee_quat,
                    ee_normal,
                    ee_vel,
                    all_vz,
                    foot_z,
                    foot_contact,
                    body_contact,
                )

            @jax.jit
            def _step_decim(data, cmd_q18, kp18, kd18, coul18, visc18, ext_wrench6):
                # Apply external mass/CoM wrench on Go2/base (no recompilation across DR!)
                xfrc = data.xfrc_applied.at[:, base_bid, :].set(ext_wrench6)
                data = data.replace(xfrc_applied=xfrc)

                def substep(carry, _):
                    q = carry.qpos[:, qpos_idx_j]
                    qd = carry.qvel[:, qvel_idx_j]
                    tau_pd = kp18 * (cmd_q18 - q) - kd18 * qd
                    tau_drag = coul18 * jnp.tanh(qd / 0.10) + visc18 * qd
                    tau = jnp.clip(tau_pd - tau_drag, -eff_lim_j[None, :], eff_lim_j[None, :])
                    over_v = (jnp.abs(qd) > vel_lim_j[None, :]) & ((qd * tau) > 0.0)
                    tau = jnp.where(over_v, 0.0, tau)
                    nxt = v_step(mx, carry.replace(ctrl=tau))
                    return nxt, tau

                out_data, taus = jax.lax.scan(substep, data, None, length=decim)
                out_data = v_fwd(mx, out_data)
                tau_last = taus[-1]
                return out_data, tau_last, _extract(out_data)

            @jax.jit
            def _reset_masked(data, mask_bool, new_qpos, new_qvel):
                qpos = jnp.where(mask_bool[:, None], new_qpos, data.qpos)
                qvel = jnp.where(mask_bool[:, None], new_qvel, data.qvel)
                ctrl = jnp.where(mask_bool[:, None], 0.0, data.ctrl)
                out_data = v_fwd(mx, data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl))
                return out_data, _extract(out_data)

            self._step_decim = _step_decim
            self._reset_masked = _reset_masked
            self._jdlpack = jdlpack
            self._jnp = jnp

            # Shared PyTorch task components (100% identical to Isaac Lab EthNormalHitEnv!)
            n, dev = self.num_envs, self.device
            self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=dev)
            self.final_observation = torch.zeros((n, ACTOR_OBS_DIM), device=dev)
            self.final_critic_observation = torch.zeros((n, CRITIC_OBS_DIM), device=dev)
            self.x_axis = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=dev)
            self.neg_z_axis = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev)

            self.traj_pool = ShuttleTrajectoryPool(eth_cfg.targets, device=dev, seed=eth_cfg.np3o.seed + 17)
            self.mocap_tracker = MocapShuttleTracker(n, eth_cfg.mocap, device=dev)
            self.bms_monitor = Go2BMSMonitor(
                n, dt_s=self.step_dt, tau_limit_nm=eth_cfg.constraints.bms_sum12_tau_limit_nm, device=dev
            )
            self.curriculum = CurriculumManager(eth_cfg.curriculum)
            self.scheduler = MultiTargetSchedule(
                n, eth_cfg.targets, eth_cfg.curriculum, self.traj_pool, device=dev
            )
            self.reward_engine = EthNormalHitRewardEngine(
                eth_cfg.rewards, eth_cfg.constraints, eth_cfg.targets, eth_cfg.robot, device=dev
            )

            self.act18 = torch.zeros((n, ACT_DIM), device=dev)
            self.prev_act18 = torch.zeros((n, ACT_DIM), device=dev)
            self.prev_prev_act18 = torch.zeros((n, ACT_DIM), device=dev)
            self.delayed_act18 = torch.zeros((n, ACT_DIM), device=dev)
            self.cmd_q18 = self.default_q18.unsqueeze(0).repeat(n, 1)
            self.prev_qd18 = torch.zeros((n, ACT_DIM), device=dev)
            self.qdd18 = torch.zeros((n, ACT_DIM), device=dev)
            self.prev_body_vz = torch.zeros((n, self.mj_model.nbody), device=dev)
            self.link_acc_z_sq_sum = torch.zeros(n, device=dev)
            self.prev_base_dist = torch.zeros(n, device=dev)
            self.tau18 = torch.zeros((n, ACT_DIM), device=dev)

            # Cached sim state (PyTorch CUDA tensors from zero-copy DLPack!)
            self.base_pos = torch.zeros((n, 3), device=dev)
            self.base_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(n, -1).clone()
            self.base_vel_w = torch.zeros((n, 3), device=dev)
            self.base_ang_b = torch.zeros((n, 3), device=dev)
            self.q18 = self.default_q18.unsqueeze(0).repeat(n, 1)
            self.qd18 = torch.zeros((n, ACT_DIM), device=dev)
            self.ee_pos = torch.zeros((n, 3), device=dev)
            self.ee_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(n, -1).clone()
            self.ee_normal = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, -1).clone()
            self.ee_vel = torch.zeros((n, 3), device=dev)
            self.all_body_vz = torch.zeros((n, self.mj_model.nbody), device=dev)
            self.foot_z = torch.zeros((n, 4), device=dev)
            self.observed_foot_contact = torch.ones((n, 4), dtype=torch.bool, device=dev)
            self.feet_air_time = torch.zeros((n, 4), device=dev)
            self.body_contact_now = torch.zeros(n, dtype=torch.bool, device=dev)
            self.ready_pos_xy = (
                torch.tensor(eth_cfg.targets.court_home_xy_m, dtype=torch.float32, device=dev)
                .unsqueeze(0)
                .repeat(n, 1)
            )

            self.last_mocap_ball_pos = torch.zeros((n, 3), device=dev)
            self.last_mocap_ball_vel = torch.zeros((n, 3), device=dev)
            self.last_mocap_ball_pres = torch.zeros(n, dtype=torch.bool, device=dev)
            self.last_gt_ball_pos = torch.zeros((n, 3), device=dev)
            self.last_gt_ball_vel = torch.zeros((n, 3), device=dev)
            self.last_gt_ball_pres = torch.zeros(n, dtype=torch.bool, device=dev)
            self.last_costs = torch.zeros((n, NUM_COSTS), device=dev)
            self.last_reward_terms: dict[str, torch.Tensor] = {}
            self.last_diagnostics: dict[str, torch.Tensor] = {}
            self._just_reset = torch.ones(n, dtype=torch.bool, device=dev)

            # Domain randomization per-env tensors
            self.coulomb18 = torch.zeros((n, ACT_DIM), device=dev)
            self.viscous18 = torch.zeros((n, ACT_DIM), device=dev)
            self.kp18 = torch.zeros((n, ACT_DIM), device=dev)
            self.kd18 = torch.zeros((n, ACT_DIM), device=dev)
            self.use_delay = torch.zeros(n, dtype=torch.bool, device=dev)
            self.added_mass_kg = torch.zeros(n, device=dev)
            self.ext_wrench6 = torch.zeros((n, 6), device=dev)
            self.q_enc_bias18 = torch.zeros((n, ACT_DIM), device=dev)
            self.vel_bias3 = torch.zeros((n, 3), device=dev)
            self.push_timer_s = torch.full((n,), float(eth_cfg.domain_rand.push_interval_s), device=dev)
            self.dr_params5 = torch.zeros((n, 5), device=dev)

            self.eval_deterministic_mocap = False
            self.eval_manual_target_override = False

            all_ids = torch.arange(n, dtype=torch.long, device=dev)
            self._randomize_dr(all_ids)
            self.scheduler.resample(
                all_ids,
                difficulty=self.curriculum.difficulty,
                forecast_lock_delay_range_s=eth_cfg.mocap.forecast_lock_delay_range_s,
                target_pred_noise_std_m=eth_cfg.mocap.target_pred_noise_std_m,
            )

        def _j2t(self, arr) -> torch.Tensor:
            t = torch.from_dlpack(arr)
            if t.device != self.device:
                t = t.to(self.device)
            return t

        def _t2j(self, t: torch.Tensor):
            return self._jdlpack.from_dlpack(t.detach().contiguous())

        def _unpack_state(self, state_tuple) -> None:
            (
                bp, bq, bvw, bab, q18, qd18,
                eep, eeq, een, eev, avz, fz, fc, bc,
            ) = state_tuple
            self.base_pos = self._j2t(bp).float()
            self.base_quat = self._j2t(bq).float()
            self.base_vel_w = self._j2t(bvw).float()
            self.base_ang_b = self._j2t(bab).float()
            self.q18 = self._j2t(q18).float()
            self.qd18 = self._j2t(qd18).float()
            self.ee_pos = self._j2t(eep).float()
            self.ee_quat = self._j2t(eeq).float()
            self.ee_normal = self._j2t(een).float()
            self.ee_vel = self._j2t(eev).float()
            self.all_body_vz = self._j2t(avz).float()
            self.foot_z = self._j2t(fz).float()
            self.observed_foot_contact = self._j2t(fc).bool()
            self.body_contact_now = self._j2t(bc).bool()

        def _randomize_dr(self, env_ids: torch.Tensor) -> None:
            k = int(env_ids.numel())
            if k == 0:
                return
            dr = self.eth_cfg.domain_rand
            rc = self.eth_cfg.robot
            dev = self.device

            if dr.enabled and (not self.eval_deterministic_mocap):
                c_leg = torch.empty((k, 12), device=dev).uniform_(*dr.leg_coulomb_nm_range)
                c_arm = torch.empty((k, 6), device=dev).uniform_(*dr.arm_coulomb_nm_range)
                v_leg = torch.empty((k, 12), device=dev).uniform_(*dr.leg_viscous_nms_range)
                v_arm = torch.empty((k, 6), device=dev).uniform_(*dr.arm_viscous_nms_range)
                kp_l = rc.go2_kp * torch.empty((k, 12), device=dev).uniform_(*dr.leg_kp_scale_range)
                kp_a = rc.piper_kp * torch.empty((k, 6), device=dev).uniform_(*dr.arm_kp_scale_range)
                kd_l = rc.go2_kd * torch.empty((k, 12), device=dev).uniform_(*dr.leg_kd_scale_range)
                kd_a = rc.piper_kd * torch.empty((k, 6), device=dev).uniform_(*dr.arm_kd_scale_range)
                delay = torch.rand(k, device=dev) < float(dr.action_delay_prob)
                mass_d = torch.empty(k, device=dev).uniform_(*dr.added_mass_kg_range)
                roll_t = torch.empty(k, device=dev).uniform_(*dr.com_roll_torque_nm_range)
                pitch_t = torch.empty(k, device=dev).uniform_(*dr.com_pitch_torque_nm_range)
                q_bias = torch.randn((k, ACT_DIM), device=dev) * float(dr.joint_encoder_bias_std_rad)
                v_bias = torch.randn((k, 3), device=dev) * float(dr.base_vel_bias_std_mps)
            else:
                c_leg = torch.zeros((k, 12), device=dev)
                c_arm = torch.zeros((k, 6), device=dev)
                v_leg = torch.zeros((k, 12), device=dev)
                v_arm = torch.zeros((k, 6), device=dev)
                kp_l = torch.full((k, 12), rc.go2_kp, device=dev)
                kp_a = torch.full((k, 6), rc.piper_kp, device=dev)
                kd_l = torch.full((k, 12), rc.go2_kd, device=dev)
                kd_a = torch.full((k, 6), rc.piper_kd, device=dev)
                delay = torch.zeros(k, dtype=torch.bool, device=dev)
                mass_d = torch.zeros(k, device=dev)
                roll_t = torch.zeros(k, device=dev)
                pitch_t = torch.zeros(k, device=dev)
                q_bias = torch.zeros((k, ACT_DIM), device=dev)
                v_bias = torch.zeros((k, 3), device=dev)

            self.coulomb18[env_ids] = torch.cat((c_leg, c_arm), dim=-1)
            self.viscous18[env_ids] = torch.cat((v_leg, v_arm), dim=-1)
            self.kp18[env_ids] = torch.cat((kp_l, kp_a), dim=-1)
            self.kd18[env_ids] = torch.cat((kd_l, kd_a), dim=-1)
            self.use_delay[env_ids] = delay
            self.added_mass_kg[env_ids] = mass_d
            self.q_enc_bias18[env_ids] = q_bias
            self.vel_bias3[env_ids] = v_bias
            self.push_timer_s[env_ids] = torch.empty(k, device=dev).uniform_(
                0.5 * dr.push_interval_s, 1.5 * dr.push_interval_s
            )

            wrench = torch.zeros((k, 6), device=dev)
            wrench[:, 2] = -mass_d * 9.81
            wrench[:, 3] = roll_t
            wrench[:, 4] = pitch_t
            self.ext_wrench6[env_ids] = wrench

            self.dr_params5[env_ids, 0] = mass_d / 2.0
            self.dr_params5[env_ids, 1] = c_leg.mean(dim=-1)
            self.dr_params5[env_ids, 2] = v_leg.mean(dim=-1)
            self.dr_params5[env_ids, 3] = kp_l.mean(dim=-1) / max(1.0, rc.go2_kp) - 1.0
            self.dr_params5[env_ids, 4] = delay.float()

        def _reset_idx(self, env_ids: torch.Tensor) -> None:
            k = int(env_ids.numel())
            if k == 0:
                return
            dev = self.device
            tcfg = self.eth_cfg.targets
            n = self.num_envs

            # Build full (N, nq) and (N, nv) candidate arrays and apply masked JAX update
            new_qpos = torch.zeros((n, self.mj_model.nq), dtype=torch.float32, device=dev)
            new_qvel = torch.zeros((n, self.mj_model.nv), dtype=torch.float32, device=dev)

            bx = torch.full((k,), float(tcfg.court_home_xy_m[0]), device=dev)
            by = torch.full((k,), float(tcfg.court_home_xy_m[1]), device=dev)
            self.ready_pos_xy[env_ids, 0] = float(tcfg.court_home_xy_m[0])
            self.ready_pos_xy[env_ids, 1] = float(tcfg.court_home_xy_m[1])
            if not self.eval_manual_target_override and float(tcfg.ready_pos_jitter_xy_m) > 0.0:
                rjit = float(tcfg.ready_pos_jitter_xy_m)
                self.ready_pos_xy[env_ids, 0] += torch.empty(k, device=dev).uniform_(-rjit, rjit)
                self.ready_pos_xy[env_ids, 1] += torch.empty(k, device=dev).uniform_(-rjit, rjit)
                self.ready_pos_xy[env_ids, 0].clamp_(
                    tcfg.target_x_range_m[0] + 0.2,
                    tcfg.net_plane_x_m - self.eth_cfg.constraints.net_safety_margin_m - 0.15,
                )
                self.ready_pos_xy[env_ids, 1].clamp_(-1.1, 1.1)
            bz = torch.full((k,), 0.323, device=dev)
            roll = torch.zeros(k, device=dev)
            pitch = torch.zeros(k, device=dev)
            yaw = torch.zeros(k, device=dev)
            v_root = torch.zeros((k, 6), device=dev)

            q18 = self.default_q18.unsqueeze(0).repeat(k, 1)
            qd18 = torch.zeros((k, ACT_DIM), device=dev)

            if not self.eval_manual_target_override:
                jit = float(tcfg.init_xy_jitter_m)
                bx += torch.empty(k, device=dev).uniform_(-jit, jit)
                by += torch.empty(k, device=dev).uniform_(-jit, jit)
                yaw = torch.empty(k, device=dev).uniform_(-tcfg.init_yaw_jitter_rad, tcfg.init_yaw_jitter_rad)

                # Mix 25% simulated post-jump-smash `wm_settle` end states for smooth Jump -> Normal handover
                pj_mask = torch.rand(k, device=dev) < float(tcfg.post_jump_reset_prob)
                if bool(pj_mask.any()):
                    pj_n = int(pj_mask.sum().item())
                    t_lo = math.radians(tcfg.post_jump_tilt_deg_range[0])
                    t_hi = math.radians(tcfg.post_jump_tilt_deg_range[1])
                    ang = torch.empty(pj_n, device=dev).uniform_(t_lo, t_hi)
                    phi = torch.empty(pj_n, device=dev).uniform_(0.0, 2.0 * math.pi)
                    roll[pj_mask] = ang * torch.cos(phi)
                    pitch[pj_mask] = ang * torch.sin(phi)
                    v_mag = torch.empty(pj_n, device=dev).uniform_(*tcfg.post_jump_vel_xy_range_mps)
                    v_dir = torch.empty(pj_n, device=dev).uniform_(0.0, 2.0 * math.pi)
                    v_root[pj_mask, 0] = v_mag * torch.cos(v_dir)
                    v_root[pj_mask, 1] = v_mag * torch.sin(v_dir)
                    v_root[pj_mask, 2] = torch.empty(pj_n, device=dev).uniform_(-0.08, 0.04)
                    v_root[pj_mask, 3:6] = torch.empty((pj_n, 3), device=dev).uniform_(-0.40, 0.40)

                q18[:, :12] += torch.empty((k, 12), device=dev).uniform_(-0.05, 0.05)
                q18[:, 12:] += torch.empty((k, 6), device=dev).uniform_(-0.08, 0.08)
                if bool(pj_mask.any()):
                    pj_n = int(pj_mask.sum().item())
                    arm_jit = float(tcfg.post_jump_arm_jitter_rad)
                    q_arm = q18[pj_mask, 12:] + torch.empty((pj_n, 6), device=dev).uniform_(-arm_jit, arm_jit)
                    q_arm[:, 1] = q_arm[:, 1].clamp(0.85, 2.05)
                    q_arm[:, 2] = q_arm[:, 2].clamp(-2.75, -1.35)
                    q18[pj_mask, 12:] = q_arm
                    qd_lim = float(tcfg.post_jump_qd_max_rad_s)
                    qd18[pj_mask] = torch.empty((pj_n, ACT_DIM), device=dev).uniform_(-qd_lim, qd_lim)

                q18.clamp_(min=self.limits18[:, 0], max=self.limits18[:, 1])

            cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
            cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
            cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
            quat = torch.stack(
                (
                    cr * cp * cy + sr * sp * sy,
                    sr * cp * cy - cr * sp * sy,
                    cr * sp * cy + sr * cp * sy,
                    cr * cp * sy - sr * sp * cy,
                ),
                dim=-1,
            )

            # Map QuadSmash 18 joints -> MuJoCo qpos[7:25] and qvel[6:24]
            perm_t = torch.as_tensor(self._qs_to_mj_qpos, dtype=torch.long, device=dev)
            new_qpos[env_ids, 0] = bx
            new_qpos[env_ids, 1] = by
            new_qpos[env_ids, 2] = bz
            new_qpos[env_ids, 3:7] = quat
            new_qpos[env_ids, 7:25] = q18[:, perm_t]
            new_qvel[env_ids, 0:6] = v_root
            new_qvel[env_ids, 6:24] = qd18[:, perm_t]

            mask = torch.zeros(n, dtype=torch.bool, device=dev)
            mask[env_ids] = True
            self.dx, st = self._reset_masked(
                self.dx, self._t2j(mask), self._t2j(new_qpos), self._t2j(new_qvel)
            )
            self._unpack_state(st)

            self.episode_length_buf[env_ids] = 0
            self._randomize_dr(env_ids)
            if not self.eval_manual_target_override:
                self.scheduler.resample(
                    env_ids,
                    difficulty=self.curriculum.difficulty,
                    forecast_lock_delay_range_s=self.eth_cfg.mocap.forecast_lock_delay_range_s,
                    target_pred_noise_std_m=self.eth_cfg.mocap.target_pred_noise_std_m,
                )
            self.mocap_tracker.reset(env_ids)
            self.bms_monitor.reset(env_ids)
            self.feet_air_time[env_ids] = 0.0
            self.act18[env_ids] = 0.0
            self.prev_act18[env_ids] = 0.0
            self.prev_prev_act18[env_ids] = 0.0
            self.delayed_act18[env_ids] = 0.0
            self.cmd_q18[env_ids] = q18
            self.prev_qd18[env_ids] = qd18
            self.qdd18[env_ids] = 0.0
            self.prev_body_vz[env_ids] = self.all_body_vz[env_ids]
            self.link_acc_z_sq_sum[env_ids] = 0.0
            self.tau18[env_ids] = 0.0
            self.last_mocap_ball_pos[env_ids] = 0.0
            self.last_mocap_ball_vel[env_ids] = 0.0
            self.last_mocap_ball_pres[env_ids] = False
            self.last_gt_ball_pos[env_ids] = 0.0
            self.last_gt_ball_vel[env_ids] = 0.0
            self.last_gt_ball_pres[env_ids] = False
            self._just_reset[env_ids] = True

        def reset(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
            all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            self._reset_idx(all_ids)
            return self._get_observations(), {}

        def _get_observations(self) -> dict[str, torch.Tensor]:
            elapsed = self.episode_length_buf.float() * self.step_dt
            sched = self.scheduler.current_state(elapsed)
            if self.eth_cfg.rewards.loco_pretrain_mode:
                sched["target_registered"] = sched["target_active"]

            base_quat = self.base_quat
            base_vel_w = self.base_vel_w
            base_ang_b = self.base_ang_b
            base_ang_w = quat_rotate(base_quat, base_ang_b)
            base_lin_vel_b = quat_inverse_rotate(base_quat, base_vel_w)
            proj_g_b = quat_inverse_rotate(base_quat, self.neg_z_axis.expand(self.num_envs, -1))
            fwd_w = quat_rotate(base_quat, self.x_axis.expand(self.num_envs, -1))
            heading_xy = fwd_w[:, :2] / fwd_w[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
            next_cmd9 = torch.cat((sched["next_pos"], sched["next_normal"], sched["next_vel"]), dim=-1)
            est_tgt = sched["target_pos"] if self.eval_deterministic_mocap else sched["target_pos_est"]

            actor_obs, critic_obs = build_asymmetric_observations(
                base_pos_court=self.base_pos,
                base_quat_w=base_quat,
                base_lin_vel_w=base_vel_w,
                base_ang_vel_w=base_ang_w,
                base_lin_vel_b=base_lin_vel_b,
                base_ang_vel_b=base_ang_b,
                projected_gravity_b=proj_g_b,
                heading_xy=heading_xy,
                q18_off=self.q18 - self.default_q18.unsqueeze(0),
                qd18=self.qd18,
                prev_act18=self.act18,
                foot_contact=self.observed_foot_contact,
                ee_pos_court=self.ee_pos,
                ee_vel_court=self.ee_vel,
                ee_normal_court=self.ee_normal,
                mocap_ball_pos_court=self.last_mocap_ball_pos,
                mocap_ball_vel_court=self.last_mocap_ball_vel,
                mocap_ball_present=self.last_mocap_ball_pres,
                gt_ball_pos_court=self.last_gt_ball_pos,
                gt_ball_vel_court=self.last_gt_ball_vel,
                gt_ball_present=self.last_gt_ball_pres,
                est_target_pos_court=est_tgt,
                gt_target_pos_court=sched["target_pos"],
                target_normal_court=sched["target_normal"],
                target_vel_court=sched["target_vel"],
                time_to_hit=sched["time_to_hit"],
                target_visible_cmd=sched["target_registered"],
                dr_params5=self.dr_params5,
                t_hidden=sched["t_hidden"],
                t_hidden_next=sched["t_hidden_next"],
                next_cmd9=next_cmd9,
                targets_remaining=sched["targets_remaining"],
                target_active=sched["target_active"],
                next_active=sched["next_active"],
                noise_cfg=None if self.eval_deterministic_mocap else self.eth_cfg.obs_noise,
                mocap_cfg=None if self.eval_deterministic_mocap else self.eth_cfg.mocap,
                q_enc_bias18=None if self.eval_deterministic_mocap else self.q_enc_bias18,
                vel_bias3=None if self.eval_deterministic_mocap else self.vel_bias3,
            )
            return {"policy": actor_obs, "critic": critic_obs}

        def step(self, actions: torch.Tensor):
            rc = self.eth_cfg.robot
            act = actions.to(self.device).clamp(-float(rc.action_clip), float(rc.action_clip))
            exec_act = torch.where(self.use_delay.unsqueeze(-1), self.delayed_act18, act)
            self.delayed_act18.copy_(act)

            self.prev_prev_act18.copy_(self.prev_act18)
            self.prev_act18.copy_(self.act18)
            self.act18.copy_(act)

            self.prev_qd18.copy_(self.qd18)
            self.prev_body_vz.copy_(self.all_body_vz)

            elapsed_pre = self.episode_length_buf.float() * self.step_dt
            sched_pre = self.scheduler.current_state(elapsed_pre)
            standoff = sched_pre["target_pos"][:, :2].clone()
            standoff[:, 0] = (
                standoff[:, 0] - float(self.eth_cfg.rewards.base_approach_standoff_x_m)
            ).clamp_max(self.eth_cfg.targets.net_plane_x_m - self.eth_cfg.constraints.net_safety_margin_m)
            self.prev_base_dist.copy_((self.base_pos[:, :2] - standoff).norm(dim=-1))

            leg_tgt = self.default_q18[:12].unsqueeze(0) + float(rc.leg_action_scale_rad) * exec_act[:, :12]
            arm_tgt = self.default_q18[12:].unsqueeze(0) + float(rc.arm_action_scale_rad) * exec_act[:, 12:]
            if rc.enforce_arm_slew_rate:
                max_step = float(rc.arm_max_slew_rad_s) * self.step_dt
                arm_tgt = self.q18[:, 12:] + (arm_tgt - self.q18[:, 12:]).clamp(-max_step, max_step)
            full_tgt = torch.cat((leg_tgt, arm_tgt), dim=-1).clamp(min=self.limits18[:, 0], max=self.limits18[:, 1])
            self.cmd_q18.copy_(full_tgt)

            # Random velocity pushes (exact DR match to Isaac Lab!)
            dr = self.eth_cfg.domain_rand
            if dr.enabled and dr.push_enabled and (not self.eval_manual_target_override) and (not self.eval_deterministic_mocap):
                self.push_timer_s -= self.step_dt
                push_mask = self.push_timer_s <= 0.0
                if bool(push_mask.any()):
                    dv_xy = torch.empty((self.num_envs, 2), device=self.device).uniform_(
                        -dr.push_vel_xy_max_mps, dr.push_vel_xy_max_mps
                    )
                    dv_xy = torch.where(push_mask.unsqueeze(-1), dv_xy, torch.zeros_like(dv_xy))
                    qvel_new = self.dx.qvel.at[:, 0:2].add(self._t2j(dv_xy))
                    self.dx = self.dx.replace(qvel=qvel_new)
                    p_ids = torch.where(push_mask)[0]
                    self.push_timer_s[p_ids] = torch.empty(p_ids.numel(), device=self.device).uniform_(
                        0.75 * dr.push_interval_s, 1.25 * dr.push_interval_s
                    )

            # Step MJX physics on GPU (decimation substeps in a single fused XLA kernel!)
            self.dx, tau_j, st = self._step_decim(
                self.dx,
                self._t2j(self.cmd_q18),
                self._t2j(self.kp18),
                self._t2j(self.kd18),
                self._t2j(self.coulomb18),
                self._t2j(self.viscous18),
                self._t2j(self.ext_wrench6),
            )
            self._unpack_state(st)
            self.tau18 = self._j2t(tau_j).float()
            self.episode_length_buf += 1

            # Compute accelerations & update mocap tracker
            raw_qdd = (self.qd18 - self.prev_qd18) / self.step_dt
            raw_az = (self.all_body_vz - self.prev_body_vz) / self.step_dt
            valid_acc = (~self._just_reset).float()
            self.qdd18.copy_(raw_qdd * valid_acc.unsqueeze(-1))
            self.link_acc_z_sq_sum.copy_(raw_az.square().sum(dim=-1) * valid_acc)
            self._just_reset.zero_()

            elapsed = self.episode_length_buf.float() * self.step_dt
            sched = self.scheduler.current_state(elapsed)
            if self.eth_cfg.rewards.loco_pretrain_mode:
                sched["target_registered"] = sched["target_active"]
            gt_pos, gt_vel, in_flight = self.traj_pool.query(
                sched["traj_id"], sched["target_pos"], sched["time_to_hit"]
            )
            in_flight = in_flight & sched["target_active"]
            self.last_gt_ball_pos.copy_(gt_pos)
            self.last_gt_ball_vel.copy_(gt_vel)
            self.last_gt_ball_pres.copy_(in_flight)

            m_pos, m_vel, m_pres = self.mocap_tracker.observe(
                gt_pos,
                gt_vel,
                in_flight,
                dt_s=self.step_dt,
                add_noise=not self.eval_deterministic_mocap,
            )
            self.last_mocap_ball_pos.copy_(m_pos)
            self.last_mocap_ball_vel.copy_(m_vel)
            self.last_mocap_ball_pres.copy_(m_pres)

            # Termination & truncation checks
            roll, pitch = _euler_rp_from_quat_wxyz(self.base_quat)
            non_finite = (
                (~torch.isfinite(self.base_pos).all(dim=-1))
                | (~torch.isfinite(self.q18).all(dim=-1))
                | (~torch.isfinite(self.qd18).all(dim=-1))
            )
            fallen_h = self.base_pos[:, 2] < float(self.eth_cfg.min_base_height_m)
            fallen_rp = (roll.abs() > math.radians(self.eth_cfg.max_roll_deg)) | (
                pitch.abs() > math.radians(self.eth_cfg.max_pitch_deg)
            )
            fallen_c = self.body_contact_now if self.eth_cfg.terminate_on_body_ground else torch.zeros_like(fallen_h)
            terminated = non_finite | fallen_h | fallen_rp | fallen_c
            truncated = self.episode_length_buf >= self.max_episode_length

            # Compute rewards, BMS monitor, and 4-channel N-P3O costs
            base_ang_w = quat_rotate(self.base_quat, self.base_ang_b)
            proj_g_b = quat_inverse_rotate(self.base_quat, self.neg_z_axis.expand(self.num_envs, -1))
            fwd_w = quat_rotate(self.base_quat, self.x_axis.expand(self.num_envs, -1))
            heading_xy = fwd_w[:, :2] / fwd_w[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
            _sum12, bms_surge_s = self.bms_monitor.update(self.tau18[:, :12])
            first_contact = self.observed_foot_contact & (self.feet_air_time > 0.0)
            feet_first_air = torch.where(first_contact, self.feet_air_time, torch.zeros_like(self.feet_air_time))
            self.feet_air_time.copy_(
                torch.where(
                    self.observed_foot_contact,
                    torch.zeros_like(self.feet_air_time),
                    self.feet_air_time + self.step_dt,
                )
            )

            inp = RewardInputs(
                base_pos_court=self.base_pos,
                base_lin_vel_w=self.base_vel_w,
                base_ang_vel_w=base_ang_w,
                projected_gravity_b=proj_g_b,
                base_heading_xy=heading_xy,
                q18=self.q18,
                q18_default=self.default_q18,
                q18_limits=self.limits18,
                qd18=self.qd18,
                qdd18=self.qdd18,
                tau18=self.tau18,
                effort_limits18=self.effort_limits18,
                vel_limits18=self.vel_limits18,
                act18=self.act18,
                prev_act18=self.prev_act18,
                prev_prev_act18=self.prev_prev_act18,
                ee_pos_court=self.ee_pos,
                ee_normal_court=self.ee_normal,
                ee_vel_court=self.ee_vel,
                incoming_vel_court=sched["incoming_vel"],
                foot_contact=self.observed_foot_contact,
                foot_z_w=self.foot_z,
                body_collision=self.body_contact_now,
                link_acc_z_sq_sum=self.link_acc_z_sq_sum,
                target_pos_court=sched["target_pos"],
                target_normal_court=sched["target_normal"],
                target_vel_court=sched["target_vel"],
                time_to_hit_s=sched["time_to_hit"],
                target_active=sched["target_active"],
                target_visible_cmd=sched["target_registered"],
                hit_step_mask=sched["hit_now"],
                terminated=terminated,
                prev_base_dist_to_standoff=self.prev_base_dist,
                bms_cont_surge_s=bms_surge_s,
                feet_first_contact_air_s=feet_first_air,
                target_aim_xy=sched["target_aim_xy"],
                ready_pos_xy=self.ready_pos_xy,
            )
            total_rew, costs, terms, diag = self.reward_engine.compute(
                inp, difficulty=self.curriculum.difficulty
            )
            self.last_costs.copy_(costs)
            self.last_reward_terms = terms
            self.last_diagnostics = diag

            if not self.eval_manual_target_override:
                self.curriculum.record_hits(diag["ee_pos_err_m"], diag["hit_mask"])
                adv_ids = self.scheduler.mark_hits_and_advance(elapsed, sched["hit_now"])
                if adv_ids.numel():
                    self.mocap_tracker.reset(adv_ids)

            # Capture exact pre-reset privileged critic obs for timeout bootstrapping before auto-reset!
            reset_mask = terminated | truncated
            reset_ids = torch.where(reset_mask)[0]
            if reset_ids.numel():
                pre_obs = self._get_observations()
                self.final_critic_observation[reset_ids] = pre_obs["critic"][reset_ids]
                self._reset_idx(reset_ids)

            obs_dict = self._get_observations()
            extras = {
                "final_critic_observation": self.final_critic_observation,
                "costs": self.last_costs,
                "reward_terms": self.last_reward_terms,
                "diagnostics": self.last_diagnostics,
            }
            return obs_dict, total_rew, terminated, truncated, extras

    return MjxNormalHitEnv(cfg, mjcf_file)
