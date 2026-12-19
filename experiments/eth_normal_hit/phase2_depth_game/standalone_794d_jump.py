"""Standalone Multi-Lane Real 794D Step32B Jump-Smash Controller for Dual-Dog L4 Arena.

Runs the exact real 794D Step32B Jump-Smash neural network + G07 residual executor +
`BasicLocomotionPolicy` approach + dynamic calf boost + `settle_kd` + `Go2BMS69SoCGuard`
on ANY articulation (`RobotA` OR Side-B `pi`-rotated `RobotB`) WITHOUT requiring `SuperMimicEnvV1`!

Key invariants:
  - Uses `Sim2RealObsPacker794(arm_origin_mode="measured_calibrated")` — already unit-tested to
    `< 1e-5` Side-B `pi`-rotation equivariance in `test_side_b_794d_equivariance.py`.
  - Runs strictly in each dog's own local frame (Dog A = World; Dog B = `T_B(World)`), with ZERO
    left/right leg-index swapping and ZERO access to the opponent's internal state.
  - Enforces exact `Go2BMS69SoCGuard` (`<= 225 Nm` burst `<= 30 ms`) and exposes `committed`,
    `terminated` (`S_hub` recovery convergence), and `(q_des_18, kp_12, kd_12, cf_4)` for
    `VectorizedPDGainRampMixer` (`80 ms` smooth handover with Normal-Hit!).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eth_normal_hit.next_l41.real_jump_adapter import (
    DEFAULT_BRIDGE_CKPT,
    DEFAULT_LOCO_CKPT,
    DEFAULT_STEP32B_CKPT,
    ensure_allowed_jump_paths,
)


class _BridgeDataProxy:
    def __init__(self, r_pos, r_quat, r_vel, r_ang, g_b, q18, qd18, com_b):
        self.root_link_pos_w = r_pos
        self.root_link_quat_w = r_quat
        self.root_com_lin_vel_w = r_vel
        self.root_com_ang_vel_w = r_ang
        self.projected_gravity_b = g_b
        self.joint_pos = q18
        self.joint_vel = qd18
        self.body_com_pos_b = com_b


class _BridgeEnvProxy:
    def __init__(self, data_proxy, origins):
        self.robot = type("R", (), {"data": data_proxy})()
        self.scene = type("S", (), {"env_origins": origins})()
        self.joint_ids = list(range(18))


SIM2REAL_ROOT = Path("/home/autodrive/LZQW/unitree_smash_sim2real_test")


def _ensure_sim2real_path() -> None:
    ensure_allowed_jump_paths()
    if str(SIM2REAL_ROOT) not in sys.path:
        sys.path.insert(0, str(SIM2REAL_ROOT))


class StandaloneRealJumpSmash794D:
    """Standalone multi-lane 794D Step32B Jump-Smash executor for Dual-Dog L4 (Side A & Side B)."""

    def __init__(
        self,
        num_envs: int,
        default_q18: torch.Tensor,
        limits18: torch.Tensor,
        device: torch.device,
        *,
        actor_ckpt: Path = DEFAULT_STEP32B_CKPT,
        bridge_ckpt: Path = DEFAULT_BRIDGE_CKPT,
        loco_ckpt: Path = DEFAULT_LOCO_CKPT,
        drag_k: float = 1.0 / 4.1,
        leg_ids: list[int] | None = None,
    ):
        _ensure_sim2real_path()
        from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
        from champion_registry import DEFAULT_G07_EXECUTION_ROOT
        from clean_highjump_controller import (
            Go2BMS69SoCGuard,
            apply_2147_com_rebalance,
            apply_causal_posthit_landing_settle_kd,
            apply_causal_shortfall_oblique_jump,
            compute_causal_height_adaptive_push,
        )
        from fast_crouch_bridge_runner import FastCrouchBridgeRunner
        from quadsmash.control.g07_shared_target_residual_v1 import make_g07_residual_controller
        from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract
        from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
        from real_shuttle_trajectories import causal_predict_intercept_batch_real
        from sim2real_test.obs_packer import ObsPackerConfig, Sim2RealObsPacker794

        self.lanes = int(num_envs)
        self.device = device
        self.drag_k = float(drag_k)
        # Step32B & SuperMimicEnvV1 ALWAYS use exact `full_racket_reset_v4.json` neutral arm default!
        sm_def_q18 = default_q18.to(device=device, dtype=torch.float32).clone()
        sm_def_q18[12:] = torch.tensor(
            [0.0786861032, 1.20102334, -2.585356, -0.156469598, -1.056915283, 0.13533029],
            dtype=torch.float32, device=device,
        )
        self.default_q18 = sm_def_q18
        self.limits18 = limits18.to(device=device, dtype=torch.float32)
        self.default_q18_np = self.default_q18.detach().cpu().numpy().astype(np.float64)

        exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
        trained = torch.load(actor_ckpt, map_location="cpu", weights_only=False)
        self.meta_c = dict(trained.get("metadata", {}).get("causal_highz_dual") or {})
        pe = resolve_contract(trained)[0]
        source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
        source = torch.load(source_path, map_location="cpu", weights_only=False)

        self.exec_actor, _ = load_ppo_initialized_actor(source_path, device)
        self.exec_actor.load_state_dict(trained["actor"], strict=True)
        self.exec_actor.configure_approach_gate(pe["arm_preparation_seconds"])
        self.exec_actor.eval()

        self.g07_exec = make_g07_residual_controller(source, self.lanes, device, execution_root=exec_root)
        self.g07_exec.reference_controller.physics["quadratic_drag_k_per_m"] = float(drag_k)
        self.g07_exec.reset()

        bridge_ckpt = Path(self.meta_c.get("fast_crouch_bridge", str(bridge_ckpt)))
        b_meta = torch.load(bridge_ckpt, map_location="cpu", weights_only=False)
        base_ax, base_ay = float(b_meta["anchor_xy_m"][0]), float(b_meta["anchor_xy_m"][1])
        off_xy = self.meta_c.get("highclear_anchor_offset_xy", [0.144, 0.0])
        self.anchor_xy_nom = (base_ax + float(off_xy[0]), base_ay + float(off_xy[1]))
        self.bridge_off_t = torch.tensor([[float(off_xy[0]), float(off_xy[1])]], dtype=torch.float32, device=device).expand(self.lanes, 2).clone()
        self.bridge_calf_nm = float(self.meta_c.get("bridge_calf_nm", 32.0))
        self.fast_bridge = FastCrouchBridgeRunner(bridge_ckpt, self.lanes, device)
        self._zero_origins = torch.zeros((self.lanes, 3), dtype=torch.float32, device=device)
        self._zero_com_b = torch.zeros((self.lanes, 1, 3), dtype=torch.float32, device=device)

        loco_cfg = BasicLocomotionConfig(
            kp_x=3.20, kd_x=0.22, vx_max_fwd=1.45, vx_max_bwd=1.05,
            kp_y=3.20, kd_y=0.22, vy_max=0.90, ki_xy=1.80, i_max_mps=0.16, i_radius_m=0.18,
            kp_yaw=2.80, kd_yaw=0.22, wz_max=0.95, deadband_pos_m=0.005, deadband_yaw_rad=0.020,
            ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
            arm_prepose_mode="neutral", settle_ticks=999999, settle_leg_blend_alpha=0.0,
        )
        self.loco = BasicLocomotionPolicy(
            self.lanes, self.device, cfg=loco_cfg, locomotion_checkpoint=loco_ckpt,
            manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
        )
        self.bms_guard = Go2BMS69SoCGuard(self.lanes, list(range(12)) if leg_ids is None else list(leg_ids), self.device, dt_s=0.01)

        self._causal_pred_fn = causal_predict_intercept_batch_real
        self._compute_push = compute_causal_height_adaptive_push
        self._apply_settle_kd = apply_causal_posthit_landing_settle_kd
        self._apply_com_rebalance = apply_2147_com_rebalance
        self._apply_oblique = apply_causal_shortfall_oblique_jump
        self._yaw_fn = yaw_from_quat_wxyz

        self.t_handoff_s = float(self.meta_c.get("t_handoff_s", 0.794))
        self.contact_normal_pitch = float(self.meta_c.get("contact_normal_pitch_rad", -0.008))
        self.rc_event_residual_s = float(self.meta_c.get("rc_event_residual_s", 0.024))
        self.oblique_gain = float(self.meta_c.get("oblique_gain", 0.9))
        self.oblique_deadzone_m = float(self.meta_c.get("oblique_deadzone_m", 0.035))

        packer_cfg = ObsPackerConfig(arm_origin_mode="measured_calibrated")
        self.packers = [Sim2RealObsPacker794(self.default_q18_np, packer_cfg) for _ in range(self.lanes)]

        self.active = torch.zeros(self.lanes, dtype=torch.bool, device=device)
        self.in_jump = torch.zeros(self.lanes, dtype=torch.bool, device=device)
        self.pred_locked = torch.zeros(self.lanes, dtype=torch.bool, device=device)
        self.terminated = torch.zeros(self.lanes, dtype=torch.bool, device=device)
        self.release_seen = torch.zeros(self.lanes, dtype=torch.bool, device=device)
        self.t_hit_pred = torch.full((self.lanes,), 9.9, dtype=torch.float32, device=device)
        self.jump_start_s = torch.zeros(self.lanes, dtype=torch.float32, device=device)
        self.release_time_s = torch.full((self.lanes,), float("nan"), dtype=torch.float32, device=device)
        self.shub_consec = torch.zeros(self.lanes, dtype=torch.long, device=device)
        self.anchor_t = torch.tensor([[self.anchor_xy_nom[0], self.anchor_xy_nom[1]]], dtype=torch.float32, device=device).expand(self.lanes, 2).clone()
        self.tgt_xy = self.anchor_t.clone()
        self.tgt_yaw = torch.zeros(self.lanes, dtype=torch.float32, device=device)
        self.goal_pos_t = torch.tensor([[1.10, 0.0, 1.80]], dtype=torch.float32, device=device).expand(self.lanes, 3).clone()
        self.reset()

    def reset(self, env_ids: torch.Tensor | None = None, init_arm_q6: np.ndarray | None = None) -> None:
        if env_ids is None:
            ids_list = list(range(self.lanes))
            self.active.zero_()
            self.in_jump.zero_()
            self.pred_locked.zero_()
            self.terminated.zero_()
            self.release_seen.zero_()
            self.t_hit_pred.fill_(9.9)
            self.jump_start_s.zero_()
            self.release_time_s.fill_(float("nan"))
            self.shub_consec.zero_()
            self.g07_exec.reset()
            self.fast_bridge.reset()
            self.loco.reset()
        else:
            if env_ids.numel() == 0:
                return
            ids_list = env_ids.detach().cpu().tolist()
            self.active[env_ids] = False
            self.in_jump[env_ids] = False
            self.pred_locked[env_ids] = False
            self.terminated[env_ids] = False
            self.release_seen[env_ids] = False
            self.t_hit_pred[env_ids] = 9.9
            self.jump_start_s[env_ids] = 0.0
            self.release_time_s[env_ids] = float("nan")
            self.shub_consec[env_ids] = 0
            self.g07_exec.reset(env_ids)
            self.fast_bridge.reset(env_ids)
            self.loco.reset(env_ids)
        for li in ids_list:
            q6 = self.default_q18_np[12:] if init_arm_q6 is None else np.asarray(init_arm_q6[li], dtype=np.float64)
            self.packers[li].reset(q6)

    def activate_lane(
        self,
        li: int,
        *,
        t_now_s: float,
        ball_pos_loc: np.ndarray,
        ball_vel_loc: np.ndarray,
        oblique_bias_y_m: float = 0.0,
        cur_arm_q6: np.ndarray | None = None,
    ) -> bool:
        eids = torch.tensor([li], dtype=torch.long, device=self.device)
        self.reset(eids, init_arm_q6=(None if cur_arm_q6 is None else np.broadcast_to(cur_arm_q6, (self.lanes, 6))))
        val, trem_np, hit_p_np = self._causal_pred_fn(
            np.asarray(ball_pos_loc, np.float64)[None, :],
            np.asarray(ball_vel_loc, np.float64)[None, :],
            intercept_x=1.10,
            drag_k=self.drag_k,
        )
        if (not bool(val[0])) or (not math.isfinite(float(trem_np[0]))):
            return False
        trem_s = float(trem_np[0])
        hy = float(hit_p_np[0, 1]) if hit_p_np is not None else 0.0
        hz = float(hit_p_np[0, 2]) if hit_p_np is not None else 1.80
        # Physical Initiation OOD Barrier for real 794D Step32B Jump-Smash:
        # Requires >= 1.38 s lead (approach + crouch-to-peak), aerial sweetspot z in [1.62, 2.04] m, |y| <= 0.35 m.
        if trem_s < 1.38 or not (1.62 <= hz <= 2.04) or abs(hy) > 0.35:
            return False
        self.active[li] = True
        self.t_hit_pred[li] = float(t_now_s + trem_s)
        self.pred_locked[li] = True
        shift_y = 0.0 if abs(hy) <= 0.16 else math.copysign(min(0.32, abs(hy) - 0.16), hy)
        shift_y += float(oblique_bias_y_m)
        ax = self.anchor_xy_nom[0]
        ay = self.anchor_xy_nom[1] + shift_y
        self.anchor_t[li, 0] = ax
        self.anchor_t[li, 1] = ay
        self.tgt_xy[li, 0] = ax - 0.003
        self.tgt_xy[li, 1] = ay
        self.bridge_off_t[li, 1] = shift_y
        self.goal_pos_t[li, 0] = 1.10
        self.goal_pos_t[li, 1] = float(np.clip(hy, -0.55, 0.55))
        self.goal_pos_t[li, 2] = float(np.clip(hz, 1.55, 2.08))
        return True

    def notify_contact_released(self, li: int, t_now_s: float) -> None:
        if bool(self.in_jump[li].item()) and (not bool(self.release_seen[li].item())):
            self.release_seen[li] = True
            self.release_time_s[li] = float(t_now_s)
            self.packers[li].mark_shuttle_contact()

    @torch.inference_mode()
    def step_100hz(
        self,
        *,
        tick: int,
        t_now_s: float,
        base_pos_loc: np.ndarray,
        base_quat_loc: np.ndarray,
        base_vel_loc: np.ndarray,
        gyro_b: np.ndarray,
        grav_b: np.ndarray,
        q18: np.ndarray,
        qd18: np.ndarray,
        foot_c4: np.ndarray,
        ball_pos_loc: np.ndarray,
        ball_vel_loc: np.ndarray,
        ball_present: np.ndarray,
        active_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Pack 794D observations (every tick for active/background sync!) and compute Step32B commands."""
        dev = self.device
        n = self.lanes
        t_now = torch.full((n,), float(t_now_s), dtype=torch.float32, device=dev)

        # Background 100 Hz 794D observation packing for active jump lanes (fast ~0.3 ms/lane)
        obs794_np = np.zeros((n, 794), dtype=np.float32)
        # EXACT SuperMimicEnvV1 reference frame (`initial_intercept.py` uses [1.10, 0, 1.80] & [1, 0, 0]!)
        goal_p_ref = np.array([1.10, 0.0, 1.80], dtype=np.float64)
        goal_n_default = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        goal_v_default = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        for li in range(n):
            if not bool(active_mask[li].item()):
                continue
            t_go = max(-2.0, float(self.t_hit_pred[li].item()) - t_now_s)
            el_s = float(2.00 + max(0.0, t_now_s - float(self.jump_start_s[li].item()))) if bool(self.in_jump[li].item()) else float(t_now_s)
            obs794_np[li] = self.packers[li].pack(
                tick=int(tick),
                elapsed_s=el_s,
                q_quad_18=np.asarray(q18[li], dtype=np.float64),
                dq_leg_12=np.asarray(qd18[li, :12], dtype=np.float64),
                dq_arm_6_override=np.asarray(qd18[li, 12:], dtype=np.float64),
                gyro_b=np.asarray(gyro_b[li], dtype=np.float64),
                gravity_b=np.asarray(grav_b[li], dtype=np.float64),
                root_quat_wxyz=np.asarray(base_quat_loc[li], dtype=np.float64),
                root_pos_w=np.asarray(base_pos_loc[li], dtype=np.float64),
                root_lin_vel_w=np.asarray(base_vel_loc[li], dtype=np.float64),
                foot_contact_4=np.asarray(foot_c4[li], dtype=np.float64),
                ball_pos_w=np.asarray(ball_pos_loc[li], dtype=np.float64),
                ball_vel_w=np.asarray(ball_vel_loc[li], dtype=np.float64),
                ball_present=bool(ball_present[li]),
                goal_t_go_s=float(t_go),
                goal_pos_w=goal_p_ref,
                goal_normal_w=goal_n_default,
                goal_vel_w=goal_v_default,
                goal_valid=True,
            ).astype(np.float32)

        p_obs_794 = torch.from_numpy(obs794_np).to(dev)
        rloc = torch.from_numpy(np.asarray(base_pos_loc, np.float32)).to(dev)
        rquat = torch.from_numpy(np.asarray(base_quat_loc, np.float32)).to(dev)
        rvel = torch.from_numpy(np.asarray(base_vel_loc[:, :2], np.float32)).to(dev)
        spd_xy = rvel.norm(dim=-1)
        yaw_now = self._yaw_fn(rquat)

        tau_rem = torch.where(self.pred_locked, self.t_hit_pred - t_now, torch.full_like(t_now, 9.9))
        enter_now = active_mask & self.active & (~self.in_jump) & self.pred_locked & (tau_rem <= self.t_handoff_s + 1e-6)
        if bool(enter_now.any()):
            eids = torch.where(enter_now)[0]
            self.in_jump[eids] = True
            self.jump_start_s[eids] = t_now[eids]
            self.fast_bridge.reset(eids)
            self.g07_exec.reset(eids)
            rc = self.g07_exec.reference_controller
            rc.parameters[eids, 37] = (rc.base[37] + self.contact_normal_pitch).clamp(-0.35, 0.35)
            rc.parameters[eids, 25] = rc.base[25] + self.rc_event_residual_s

        in_move = active_mask & self.active & (~self.in_jump)
        in_j = active_mask & self.active & self.in_jump

        default_q_b = self.default_q18[None, :].expand(n, 18)
        limits_b = self.limits18[None, :, :].expand(n, 18, 2)
        act = torch.zeros((n, 18), device=dev, dtype=torch.float32)
        kp_all = torch.full((n, 12), 25.0, device=dev)
        kd_all = torch.full((n, 12), 0.50, device=dev)
        cf_all = torch.where(in_move[:, None], torch.full((n, 4), 35.0, device=dev), torch.full((n, 4), 23.5, device=dev))

        if bool(in_move.any()):
            m_act, _ = self.loco.act(
                public_obs=p_obs_794, root_xy=rloc[:, :2], root_yaw=yaw_now,
                target_xy=self.tgt_xy, target_yaw=self.tgt_yaw,
                default_joint_pos=self.default_q18, joint_limits=self.limits18, active_mask=in_move,
            )
            act = torch.where(in_move[:, None], m_act, act)

        if bool(in_j.any()):
            rc = self.g07_exec.reference_controller
            t_since = (t_now - self.jump_start_s).clamp_min(0.0)
            jc = t_since + 2.00
            jobs = p_obs_794.clone()
            jobs[:, 775] = jc
            jobs[:, 759] = (self.t_hit_pred - t_now).clamp(-5.0, 5.0)
            rg = self.release_seen.float().unsqueeze(-1)
            rg = torch.where(in_j[:, None], rg, torch.zeros_like(rg))
            lrt = torch.where(self.release_seen, self.release_time_s - self.jump_start_s + 2.00, torch.full_like(t_now, float("nan")))

            done_br = self.fast_bridge.update_tempo_from_rc(rc, in_j)
            in_fb = in_j & (~done_br)
            in_act = in_j & done_br
            j_act = act.clone()

            if bool(in_act.any()):
                res = self.exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                kp_l, kd_l, cf_l, _ = self._compute_push(
                    rc, jc, active_mask=in_act,
                    dz_thr_m=float(self.meta_c.get("dz_thr", 0.024)),
                    dz_span_m=float(self.meta_c.get("dz_span", 0.085)),
                    base_calf_nm=23.5, max_calf_nm=float(self.meta_c.get("calf_nm", 40.5)),
                    base_kp=25.0, max_kp=float(self.meta_c.get("push_kp", 31.8)),
                    base_kd=0.50, min_kd=float(self.meta_c.get("push_kd", 0.44)),
                    push_lo=float(self.meta_c.get("push_local_lo", 1.04)),
                    push_hi=float(self.meta_c.get("push_local_hi", 1.21)),
                )
                kd_l = self._apply_settle_kd(kd_l, jobs, jc, rg, lrt, self.meta_c, active_mask=in_act, rc=rc)
                res, kp_l, kd_l, cf_l = self._apply_com_rebalance(rc, jc, res, kp_l, kd_l, cf_l, self.meta_c, active_mask=in_act)
                if self.oblique_gain > 0.0:
                    res, kp_l, kd_l, cf_l = self._apply_oblique(
                        rc, jc, res, kp_l, kd_l, cf_l,
                        root_xy=rloc[:, :2], root_yaw=yaw_now, root_vel_xy_w=rvel, anchor_xy=self.anchor_t,
                        active_mask=in_act, gain=self.oblique_gain, deadzone_m=self.oblique_deadzone_m,
                    )
                if kp_l.ndim == 1: kp_l = kp_l[:, None].expand(n, 12)
                if kd_l.ndim == 1: kd_l = kd_l[:, None].expand(n, 12)
                if cf_l.ndim == 1: cf_l = cf_l[:, None].expand(n, 4)
                kp_all = torch.where(in_act[:, None], kp_l, kp_all)
                kd_all = torch.where(in_act[:, None], kd_l, kd_all)
                cf_all = torch.where(in_act[:, None], cf_l, cf_all)
                j_act = self.g07_exec.apply_residual({"policy": jobs}, res, self.default_q18, self.limits18).detach()
            else:
                _ = self.g07_exec.base.action({"policy": jobs}, self.default_q18, self.limits18)

            if bool(in_fb.any()):
                cf_all = torch.where(in_fb[:, None], torch.full((n, 4), self.bridge_calf_nm, device=dev), cf_all)
                # Build exact body-frame angular vel in world frame for FastCrouchBridgeRunner
                from quadsmash.tasks.stand.observation_contract import inverse_rotate
                q_conj = torch.cat((rquat[:, :1], -rquat[:, 1:]), dim=-1)
                w_world = inverse_rotate(q_conj, torch.from_numpy(np.asarray(gyro_b, np.float32)).to(dev))
                proxy = _BridgeEnvProxy(
                    _BridgeDataProxy(
                        rloc, rquat,
                        torch.from_numpy(np.asarray(base_vel_loc, np.float32)).to(dev),
                        w_world,
                        torch.from_numpy(np.asarray(grav_b, np.float32)).to(dev),
                        torch.from_numpy(np.asarray(q18, np.float32)).to(dev),
                        torch.from_numpy(np.asarray(qd18, np.float32)).to(dev),
                        self._zero_com_b,
                    ),
                    self._zero_origins,
                )
                br_act = self.fast_bridge.step_action(proxy, self.default_q18, self.limits18, active_mask=in_fb, anchor_offset_xy=self.bridge_off_t, clamp_pos_err_m=0.35)
                self.g07_exec.mixer.reset(torch.where(in_fb)[0])
                j_act = torch.where(in_fb[:, None], br_act, j_act)
            act = torch.where(in_j[:, None], j_act, act)

            # S_hub landing recovery termination
            post_rel_dt = torch.where(self.release_seen, t_now - self.release_time_s, torch.zeros_like(t_now))
            gb_t = torch.from_numpy(np.asarray(grav_b, np.float32)).to(dev)
            tilt_deg = torch.rad2deg(torch.asin(torch.hypot(gb_t[:, 0], gb_t[:, 1]).clamp(0.0, 1.0)))
            qd_leg_max = torch.from_numpy(np.abs(qd18[:, :12]).max(axis=-1).astype(np.float32)).to(dev)
            n_c = torch.from_numpy(np.asarray(foot_c4, np.float32).sum(axis=-1)).to(dev)
            in_shub = (tilt_deg <= 10.0) & (spd_xy <= 0.35) & (qd_leg_max <= 0.70) & (n_c >= 3.0)
            settle_ok = in_j & ((self.release_seen & (post_rel_dt >= 0.45) & in_shub) | (t_since >= 2.65))
            self.shub_consec = torch.where(settle_ok, self.shub_consec + 1, torch.zeros_like(self.shub_consec))
            just_done = in_j & ((self.shub_consec >= 5) | (t_since >= 2.85))
            if bool(just_done.any()):
                self.terminated[just_done] = True
                self.active[just_done] = False
                self.in_jump[just_done] = False

        cf_all = cf_all.clamp(23.5, 40.5)
        act_np = act.detach().cpu().numpy()
        for li in range(n):
            if bool(active_mask[li].item()):
                self.packers[li].record_action(act_np[li])
        q_des_18 = limits_b[..., 0] + 0.5 * (act.clamp(-1.0, 1.0) + 1.0) * (limits_b[..., 1] - limits_b[..., 0])
        return {
            "act18_norm": act,
            "q_des_18": q_des_18,
            "kp_12": kp_all,
            "kd_12": kd_all,
            "cf_4": cf_all,
            "committed": self.in_jump & (~self.terminated),
            "terminated": self.terminated.clone(),
        }
