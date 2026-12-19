"""P0-5 Real `Step32B` 794D Jump-Smash Adapter + Vectorized 80 ms PD Gain Ramp Mixer.

Replaces the legacy stub adapter with the real 21.470 kg calibrated real-shuttle champion:
  - `/home/autodrive/LZQW/REAL_SHUTTLE/champions/step32b_real_shuttle_L41_champion.pt` (4 specialists)
  - `step31_running_jump_bridge_v5_champion.pt` (`FastCrouchBridgeRunner`)
  - `loco_v4_sprint_champion.pt` (`BasicLocomotionPolicy`)
  - `G07 policy.pt` (`_sm_residual_controller`) + `Go2BMS69SoCGuard`

Strictly imports ONLY from allowed directories (`REAL_SHUTTLE`, `supermimic_e1_v2_recovery_scale`,
`experiments/move_to_takeoff_jumpspike`, `experiments/E2_clean_move_highjump_c5`, `unitree_smash`)
and NEVER touches any frozen/protected archive (`EXP.1/`, `EXP2/`, `EXP-paper/`, `champion_physx_v2/`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Allowed runtime dependency roots (NO forbidden directories!)
REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
E2_ROOT = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")

DEFAULT_STEP32B_CKPT = REAL_ROOT / "champions/step32b_real_shuttle_L41_champion.pt"
DEFAULT_BRIDGE_CKPT = E2_ROOT / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt"
DEFAULT_LOCO_CKPT = E2_ROOT / "final_2147kg_calibrated_champion/loco_v4_sprint_champion.pt"


def ensure_allowed_jump_paths() -> None:
    """Register ONLY allowed jump-smash dependency roots on `sys.path` (never `EXP.1/`)."""
    for p in (REAL_ROOT, REC_ROOT / "scripts", REC_ROOT, MOVE_ROOT, E2_ROOT):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)


class VectorizedPDGainRampMixer:
    """GPU-vectorized `80 ms` linear PD gain & calf effort ramp mixer across `N` continuous envs."""

    def __init__(self, num_envs: int, device: torch.device, *, ramp_duration_s: float = 0.08, dt_s: float = 0.01):
        self.num_envs = int(num_envs)
        self.device = device
        self.ramp_steps = max(1, int(round(float(ramp_duration_s) / max(1e-4, float(dt_s)))))
        self.active_skill = torch.ones(self.num_envs, dtype=torch.long, device=device)  # 1=normal, 2=jump
        self.ramp_rem = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.kp_from = torch.full((self.num_envs, 12), 38.0, dtype=torch.float32, device=device)
        self.kd_from = torch.full((self.num_envs, 12), 1.25, dtype=torch.float32, device=device)
        self.cf_from = torch.full((self.num_envs, 4), 35.0, dtype=torch.float32, device=device)
        self.kp_cur = self.kp_from.clone()
        self.kd_cur = self.kd_from.clone()
        self.cf_cur = self.cf_from.clone()

    def reset(self, env_ids: torch.Tensor | None = None, *, init_skill: int = 1) -> None:
        kp0 = 38.0 if init_skill == 1 else 25.0
        kd0 = 1.25 if init_skill == 1 else 0.50
        cf0 = 35.0 if init_skill == 1 else 23.5
        if env_ids is None:
            self.active_skill.fill_(int(init_skill))
            self.ramp_rem.zero_()
            self.kp_from.fill_(kp0); self.kp_cur.fill_(kp0)
            self.kd_from.fill_(kd0); self.kd_cur.fill_(kd0)
            self.cf_from.fill_(cf0); self.cf_cur.fill_(cf0)
        elif env_ids.numel() > 0:
            self.active_skill[env_ids] = int(init_skill)
            self.ramp_rem[env_ids] = 0
            self.kp_from[env_ids] = kp0; self.kp_cur[env_ids] = kp0
            self.kd_from[env_ids] = kd0; self.kd_cur[env_ids] = kd0
            self.cf_from[env_ids] = cf0; self.cf_cur[env_ids] = cf0

    def step(
        self,
        skill_ids: torch.Tensor,
        kp_tgt: torch.Tensor,
        kd_tgt: torch.Tensor,
        cf_tgt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix target gains with `80 ms` linear ramp whenever `skill_ids` transitions."""
        if kp_tgt.ndim == 1:
            kp_tgt = kp_tgt[:, None].expand(self.num_envs, 12)
        if kd_tgt.ndim == 1:
            kd_tgt = kd_tgt[:, None].expand(self.num_envs, 12)
        if cf_tgt.ndim == 1:
            cf_tgt = cf_tgt[:, None].expand(self.num_envs, 4)

        switched = skill_ids != self.active_skill
        if bool(switched.any()):
            self.kp_from[switched] = self.kp_cur[switched]
            self.kd_from[switched] = self.kd_cur[switched]
            self.cf_from[switched] = self.cf_cur[switched]
            self.ramp_rem[switched] = self.ramp_steps
            self.active_skill[switched] = skill_ids[switched]

        ramping = self.ramp_rem > 0
        if bool(ramping.any()):
            self.ramp_rem[ramping] -= 1
            # alpha goes from 1/ramp_steps -> 1.0 linearly across `ramp_steps` ticks
            alpha = (1.0 - self.ramp_rem.float() / float(self.ramp_steps)).clamp(0.0, 1.0).unsqueeze(-1)
            kp_out = torch.where(ramping.unsqueeze(-1), (1.0 - alpha) * self.kp_from + alpha * kp_tgt, kp_tgt)
            kd_out = torch.where(ramping.unsqueeze(-1), (1.0 - alpha) * self.kd_from + alpha * kd_tgt, kd_tgt)
            cf_out = torch.where(ramping.unsqueeze(-1), (1.0 - alpha) * self.cf_from + alpha * cf_tgt, cf_tgt)
        else:
            kp_out, kd_out, cf_out = kp_tgt, kd_tgt, cf_tgt

        self.kp_cur.copy_(kp_out)
        self.kd_cur.copy_(kd_out)
        self.cf_cur.copy_(cf_out)
        return kp_out, kd_out, cf_out


class VectorizedRealJumpSmash794D:
    """Continuous multi-rally GPU-vectorized real 794D `Step32B` Jump-Smash controller on `SuperMimicEnvV1`."""

    def __init__(
        self,
        env,
        *,
        actor_ckpt: Path = DEFAULT_STEP32B_CKPT,
        bridge_ckpt: Path = DEFAULT_BRIDGE_CKPT,
        loco_ckpt: Path = DEFAULT_LOCO_CKPT,
        drag_k: float = 1.0 / 4.1,
    ):
        ensure_allowed_jump_paths()
        from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
        from champion_registry import DEFAULT_G07_EXECUTION_ROOT
        from clean_highjump_controller import (
            CausalHighZGatedDualActor,
            Go2BMS69SoCGuard,
            apply_2147_com_rebalance,
            apply_causal_posthit_landing_settle_kd,
            compute_causal_height_adaptive_push,
        )
        from fast_crouch_bridge_runner import FastCrouchBridgeRunner
        from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
        from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
        from quadsmash.tasks.stand import jump_metrics
        from real_shuttle_trajectories import causal_predict_intercept_batch_real

        self._yaw_fn = yaw_from_quat_wxyz
        self._recovery_gate_fn = recovery_gate
        self._apply_com_rebalance = apply_2147_com_rebalance
        self._apply_settle_kd = apply_causal_posthit_landing_settle_kd
        self._compute_push = compute_causal_height_adaptive_push
        self._jump_metrics = jump_metrics
        self._causal_pred_fn = causal_predict_intercept_batch_real

        self.env = env
        self.lanes = int(env.num_envs)
        self.device = env.device
        self.drag_k = float(drag_k)
        self.exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

        trained = torch.load(actor_ckpt, map_location="cpu", weights_only=False)
        self.meta_c = dict(trained.get("metadata", {}).get("causal_highz_dual") or {})
        pe = resolve_contract(trained)[0]
        self.rec_mode = pe["recovery_gate"]
        source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])

        def _load_spec(key: str):
            a, _ = load_ppo_initialized_actor(source_path, self.device)
            a.load_state_dict(trained.get(key, trained["actor"]), strict=True)
            a.configure_approach_gate(pe["arm_preparation_seconds"])
            a.eval()
            return a

        self.exec_actor = CausalHighZGatedDualActor(
            _load_spec("actor"),
            _load_spec("actor_highz_specialist"),
            env,
            dz_gate_lo=float(self.meta_c.get("dz_gate_lo", -0.008)),
            dz_gate_span=float(self.meta_c.get("dz_gate_span", 0.014)),
            actor_ext_hz=_load_spec("actor_ext_highz_specialist"),
            dz_ext_lo=float(self.meta_c.get("dz_ext_lo", 0.014)),
            dz_ext_span=float(self.meta_c.get("dz_ext_span", 0.014)),
            actor_lf=_load_spec("actor_lf_specialist"),
            dy_lf_lo=float(self.meta_c.get("dy_lf_lo", 0.068)),
            dy_lf_span=float(self.meta_c.get("dy_lf_span", 0.022)),
            fast_lf_hi=float(self.meta_c.get("fast_lf_hi", 2.715)),
            fast_lf_span=float(self.meta_c.get("fast_lf_span", 0.035)),
        )

        b_meta = torch.load(bridge_ckpt, map_location="cpu", weights_only=False)
        base_ax, base_ay = float(b_meta["anchor_xy_m"][0]), float(b_meta["anchor_xy_m"][1])
        off_xy = self.meta_c.get("highclear_anchor_offset_xy", [0.144, 0.0])
        self.anchor_xy_nom = (base_ax + float(off_xy[0]), base_ay + float(off_xy[1]))
        self.bridge_off_t = torch.tensor([[float(off_xy[0]), float(off_xy[1])]], dtype=torch.float32, device=self.device).expand(self.lanes, 2).clone()
        self.t_handoff_s = float(self.meta_c.get("t_handoff_s", 0.794))
        self.contact_normal_pitch = float(self.meta_c.get("contact_normal_pitch_rad", -0.008))
        self.rc_event_residual_s = float(self.meta_c.get("rc_event_residual_s", 0.024))
        self.bridge_calf_nm = float(self.meta_c.get("bridge_calf_nm", 32.0))

        self.fast_bridge = FastCrouchBridgeRunner(bridge_ckpt, self.lanes, self.device)
        loco_cfg = BasicLocomotionConfig(
            kp_x=3.20, kd_x=0.22, vx_max_fwd=1.45, vx_max_bwd=1.05,
            kp_y=3.20, kd_y=0.22, vy_max=0.90, ki_xy=1.80, i_max_mps=0.16, i_radius_m=0.18,
            kp_yaw=2.80, kd_yaw=0.22, wz_max=0.95, deadband_pos_m=0.005, deadband_yaw_rad=0.020,
            ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
            arm_prepose_mode="neutral", settle_ticks=999999, settle_leg_blend_alpha=0.0,
        )
        self.loco = BasicLocomotionPolicy(
            self.lanes, self.device, cfg=loco_cfg, locomotion_checkpoint=loco_ckpt,
            manifest_path=self.exec_root / "configs/g07_go2_walk_transfer.json", execution_root=self.exec_root,
        )
        leg_ids = list(env.joint_ids[:12])
        self.bms_guard = Go2BMS69SoCGuard(self.lanes, leg_ids, self.device, dt_s=0.01)

        # Per-lane continuous SMDP state (supports repeated activations across multi-shot rallies!)
        self.active = torch.zeros(self.lanes, dtype=torch.bool, device=self.device)
        self.in_jump = torch.zeros(self.lanes, dtype=torch.bool, device=self.device)
        self.early_quiet = torch.zeros(self.lanes, dtype=torch.bool, device=self.device)
        self.pred_locked = torch.zeros(self.lanes, dtype=torch.bool, device=self.device)
        self.t_hit_pred = torch.full((self.lanes,), float("nan"), device=self.device)
        self.jump_start_s = torch.zeros(self.lanes, device=self.device)
        self.release_seen = torch.zeros(self.lanes, dtype=torch.bool, device=self.device)
        self.release_time_s = torch.full((self.lanes,), float("nan"), device=self.device)
        self.shub_consec = torch.zeros(self.lanes, dtype=torch.long, device=self.device)
        self.terminated = torch.ones(self.lanes, dtype=torch.bool, device=self.device)
        self.tgt_xy = torch.tensor(self.anchor_xy_nom, dtype=torch.float32, device=self.device).unsqueeze(0).expand(self.lanes, 2).clone()
        self.tgt_yaw = torch.zeros(self.lanes, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.active.zero_()
            self.in_jump.zero_()
            self.early_quiet.zero_()
            self.pred_locked.zero_()
            self.t_hit_pred.fill_(float("nan"))
            self.jump_start_s.zero_()
            self.release_seen.zero_()
            self.release_time_s.fill_(float("nan"))
            self.shub_consec.zero_()
            self.terminated.fill_(True)
            self.bms_guard.reset()
            self.loco.reset()
            self.fast_bridge.reset()
        elif env_ids.numel() > 0:
            self.active[env_ids] = False
            self.in_jump[env_ids] = False
            self.early_quiet[env_ids] = False
            self.pred_locked[env_ids] = False
            self.t_hit_pred[env_ids] = float("nan")
            self.jump_start_s[env_ids] = 0.0
            self.release_seen[env_ids] = False
            self.release_time_s[env_ids] = float("nan")
            self.shub_consec[env_ids] = 0
            self.terminated[env_ids] = True
            self.fast_bridge.reset(env_ids)

    def activate_lanes(
        self,
        env_ids: torch.Tensor,
        *,
        t_now: torch.Tensor,
        ball_pos_local: torch.Tensor,
        ball_vel_w: torch.Tensor,
        target_y_offset: torch.Tensor | None = None,
    ) -> None:
        """Start a new Jump-Smash shot on `env_ids` from their CURRENT continuous robot state (no robot reset!)."""
        if env_ids.numel() == 0:
            return
        self.reset(env_ids)
        self.active[env_ids] = True
        self.terminated[env_ids] = False

        # Compute causal real-shuttle intercept at x=1.10 m and adapt takeoff anchor Y to ball Y!
        bp_np = ball_pos_local[env_ids].detach().cpu().numpy()
        bv_np = ball_vel_w[env_ids].detach().cpu().numpy()
        val, trem_np, hit_p_np = self._causal_pred_fn(bp_np, bv_np, intercept_x=1.10, drag_k=self.drag_k)
        tn_np = t_now[env_ids].detach().cpu().numpy()
        for ki, li in enumerate(env_ids.detach().cpu().tolist()):
            if val[ki] and math.isfinite(float(trem_np[ki])):
                self.t_hit_pred[li] = float(tn_np[ki] + float(trem_np[ki]))
                self.pred_locked[li] = True
                # Align lateral takeoff anchor gently with incoming high-clear Y within safe envelope [-0.45, +0.45]
                hy = float(np.clip(hit_p_np[ki, 1] if hit_p_np is not None else 0.0, -0.45, 0.45))
                self.tgt_xy[li, 0] = self.anchor_xy_nom[0] - 0.003
                self.tgt_xy[li, 1] = hy + (0.0 if target_y_offset is None else float(target_y_offset[ki].item()))
                self.bridge_off_t[li, 1] = self.tgt_xy[li, 1] - self.anchor_xy_nom[1]

    def step_100hz(
        self,
        *,
        p_obs_794: torch.Tensor,
        t_now: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute one 100 Hz Step32B command `(act18_norm, q_des_18, kp_12, kd_12, cf_4, committed, terminated)`."""
        env = self.env
        rc = env._sm_residual_controller.reference_controller
        default_q = env._sm_residual_default
        limits = env._sm_residual_limits
        dev = self.device
        n = self.lanes

        rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
        rvel = env.robot.data.root_com_lin_vel_w[:, :2]
        spd_xy = rvel.norm(dim=-1)
        yaw_now = self._yaw_fn(env.robot.data.root_link_quat_w)

        # Retry causal prediction for any active lane not yet locked
        need_pred = active_mask & self.active & (~self.pred_locked)
        if bool(need_pred.any()):
            pids = torch.where(need_pred)[0]
            bp_w = (env.shuttle.data.root_pos_w[pids] - env.scene.env_origins[pids]).detach().cpu().numpy()
            bv_w = env.shuttle.data.root_lin_vel_w[pids].detach().cpu().numpy()
            val, trem_np, _ = self._causal_pred_fn(bp_w, bv_w, intercept_x=1.10, drag_k=self.drag_k)
            tn = t_now[pids].detach().cpu().numpy()
            for ki, li in enumerate(pids.detach().cpu().tolist()):
                if val[ki] and math.isfinite(float(trem_np[ki])):
                    self.t_hit_pred[li] = float(tn[ki] + float(trem_np[ki]))
                    self.pred_locked[li] = True

        tau_rem = torch.where(self.pred_locked, self.t_hit_pred - t_now, torch.full_like(t_now, 9.9))
        enter_now = active_mask & self.active & (~self.in_jump) & self.pred_locked & (tau_rem <= self.t_handoff_s + 1e-6)
        if bool(enter_now.any()):
            eids = torch.where(enter_now)[0]
            self.in_jump[eids] = True
            self.jump_start_s[eids] = t_now[eids]
            self.fast_bridge.reset(eids)
            env._sm_reset_events(eids)
            env._sm_residual_controller.reset(eids)
            rc.parameters[eids, 37] = (rc.base[37] + self.contact_normal_pitch).clamp(-0.35, 0.35)
            rc.parameters[eids, 25] = rc.base[25] + self.rc_event_residual_s

        in_move = active_mask & self.active & (~self.in_jump)
        in_j = active_mask & self.active & self.in_jump

        act = torch.zeros((n, 18), device=dev, dtype=p_obs_794.dtype)
        kp_all = torch.full((n, 12), 25.0, device=dev)
        kd_all = torch.full((n, 12), 0.50, device=dev)
        cf_all = torch.where(in_move[:, None], torch.full((n, 4), 35.0, device=dev), torch.full((n, 4), 23.5, device=dev))

        if bool(in_move.any()):
            tgt_err = (rloc[:, :2] - self.tgt_xy).norm(dim=-1)
            self.early_quiet |= in_move & self.pred_locked & (tgt_err <= 0.005) & (spd_xy <= 0.06) & (yaw_now.abs() <= 0.06)
            self.early_quiet &= (tgt_err <= 0.014)
            if bool(self.early_quiet.any()):
                self.loco.int_err_xy[self.early_quiet] = 0.0
            hold_cur = (~self.pred_locked) | self.early_quiet
            eff_tgt = torch.where(hold_cur[:, None], rloc[:, :2], self.tgt_xy)
            m_act, _ = self.loco.act(
                public_obs=p_obs_794, root_xy=rloc[:, :2], root_yaw=yaw_now,
                target_xy=eff_tgt, target_yaw=self.tgt_yaw,
                default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
            )
            act = torch.where(in_move[:, None], m_act, act)

        if bool(in_j.any()):
            t_since = (t_now - self.jump_start_s).clamp_min(0.0)
            jc = t_since + 2.00
            jobs = p_obs_794.clone()
            jobs[:, 775] = jc
            jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
            rg = self._recovery_gate_fn(env.rally, jobs, mode=self.rec_mode).reshape(-1, 1)
            rg = torch.where(in_j[:, None], rg, torch.zeros_like(rg))
            lrt = env.rally.release_time - self.jump_start_s + 2.00
            done_br = self.fast_bridge.update_tempo_from_rc(rc, in_j)
            in_fb = in_j & (~done_br)
            in_act = in_j & done_br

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
                if kp_l.ndim == 1: kp_l = kp_l[:, None].expand(n, 12)
                if kd_l.ndim == 1: kd_l = kd_l[:, None].expand(n, 12)
                if cf_l.ndim == 1: cf_l = cf_l[:, None].expand(n, 4)
                kp_all = torch.where(in_act[:, None], kp_l, kp_all)
                kd_all = torch.where(in_act[:, None], kd_l, kd_all)
                cf_all = torch.where(in_act[:, None], cf_l, cf_all)
                j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
            else:
                _ = env._sm_residual_controller.base.action({"policy": jobs}, default_q, limits)
                j_act = act.clone()

            if bool(in_fb.any()):
                cf_all = torch.where(in_fb[:, None], torch.full((n, 4), self.bridge_calf_nm, device=dev), cf_all)
                br_act = self.fast_bridge.step_action(env, default_q, limits, active_mask=in_fb, anchor_offset_xy=self.bridge_off_t, clamp_pos_err_m=0.35)
                env._sm_residual_controller.mixer.reset(torch.where(in_fb)[0])
                j_act = torch.where(in_fb[:, None], br_act, j_act)
            act = torch.where(in_j[:, None], j_act, act)

            # Track SMDP termination (`wm_settle` -> `S_hub` convergence for 5 consecutive ticks after post-hit!)
            rel_now = (rg.squeeze(-1) > 0.5) & (~self.release_seen)
            if bool(rel_now.any()):
                self.release_seen[rel_now] = True
                self.release_time_s[rel_now] = t_now[rel_now]
            post_rel_dt = torch.where(self.release_seen, t_now - self.release_time_s, torch.zeros_like(t_now))
            g_b = env.robot.data.projected_gravity_b
            tilt_deg = torch.rad2deg(torch.asin(torch.hypot(g_b[:, 0], g_b[:, 1]).clamp(0.0, 1.0)))
            qd_leg_max = env.robot.data.joint_vel[:, env.joint_ids[:12]].abs().max(dim=-1).values
            # Contact check via foot forces if available, else upright+low-vel proxy
            if hasattr(env, "observed_foot_contact"):
                n_c = env.observed_foot_contact.float().sum(dim=-1)
            else:
                n_c = torch.full((n,), 4.0, device=dev)
            in_shub = (tilt_deg <= 10.0) & (spd_xy <= 0.35) & (qd_leg_max <= 0.70) & (n_c >= 3.0)
            settle_ok = in_j & ((self.release_seen & (post_rel_dt >= 0.45) & in_shub) | (t_since >= 2.65))
            self.shub_consec = torch.where(settle_ok, self.shub_consec + 1, torch.zeros_like(self.shub_consec))
            just_done = in_j & ((self.shub_consec >= 5) | (t_since >= 2.85))
            if bool(just_done.any()):
                self.terminated[just_done] = True
                self.active[just_done] = False
                self.in_jump[just_done] = False

        cf_all = self.bms_guard.clamp_calf_for_bms(cf_all, base_calf_nm=23.5)
        q_des_18 = limits[..., 0] + 0.5 * (act.clamp(-1.0, 1.0) + 1.0) * (limits[..., 1] - limits[..., 0])
        committed = self.in_jump & (~self.terminated)
        return {
            "act18_norm": act,
            "q_des_18": q_des_18,
            "kp_12": kp_all,
            "kd_12": kd_all,
            "cf_4": cf_all,
            "committed": committed,
            "terminated": self.terminated.clone(),
        }
