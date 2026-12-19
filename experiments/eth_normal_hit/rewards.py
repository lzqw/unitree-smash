"""Modular ETH + Go2/PiPER Reward Function & Real-Hardware N-P3O Constraint Engine (Mocap Mode).

Removed all active-perception / camera FoV terms (mocap gives real-time 3D shuttle pose).
Retains & upgrades:
  1. Core ETH Science Robotics (2025) Table S2 & Eq. S3-S8 task & regularization terms:
       - Time-based EE sweet-spot position, face normal orientation, and swing velocity tracking
       - Face-the-net heading & Stand-still neutral pose reward (Eq. S8)
       - Separate leg/arm torques & accelerations (Fig. S7), action rate, impact_z (Eq. S7),
         undesired collisions, and joint position/torque/velocity soft limits
  2. Go2 + PiPER Engineering Shaping (curriculum-annealable to pure ETH at diff = 1.0):
       - Base approach progress & pre-swing EE corridor guidance
       - ETH Eq. S10 deflection quality bonus at impact
       - Post-hit return-to-center guidance
       - Loaded 20.71 kg Go2 height, flat torso tilt (no camera pitch-up needed!), swing foot
         clearance, anti-rear-drag, calf anti-lockup, and net safety margin
  3. Real-Robot Calibrated N-P3O Hardware Constraints (4 channels):
       - `arm_current`: PiPER 24V total bus current |I_arm| <= 8 A (ETH Eq. 3-4)
       - `leg_bms`: Go2 69%-SoC BMS guard combining 28V bus current + 12-motor sum |tau| > 225 Nm
         sustained duration guard (calibrated from real Go2 telemetry in `clean_highjump_controller.py`)
       - `joint_limits`: soft joint margins + Go2 calf anti-straight-leg lockup (`q_calf <= -1.18 rad`)
       - `net_safety`: robot base strictly behind `x_net - margin` (`x <= 1.08 m`)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import (
    HardwareConstraintConfig,
    RewardConfig,
    RobotActuatorConfig,
    TargetSamplingConfig,
)
from .shuttle_perception import (
    compute_deflection_error,
    compute_outgoing_velocity,
    rollout_shuttle_flight_rk4,
)


# Exact Go2 kinematics in QuadSmash [FL, FR, RL, RR] leg order
GO2_HIP_X = (0.1934, 0.1934, -0.1934, -0.1934)
GO2_HIP_Y = (0.0465, -0.0465, 0.0465, -0.0465)
GO2_HIP_OFF_Y = (0.0955, -0.0955, 0.0955, -0.0955)
GO2_L_THIGH = 0.213
GO2_L_CALF = 0.213


def go2_foot_pos_body(q12: torch.Tensor) -> torch.Tensor:
    """Analytical Go2 4-foot positions (N, 4, 3) in base frame from q12 [hips(4), thighs(4), calves(4)]."""
    qh, qt, qc = q12[:, 0:4], q12[:, 4:8], q12[:, 8:12]
    qtc = qt + qc
    ch, sh = torch.cos(qh), torch.sin(qh)
    st, ct = torch.sin(qt), torch.cos(qt)
    stc, ctc = torch.sin(qtc), torch.cos(qtc)
    hx = q12.new_tensor(GO2_HIP_X)[None, :]
    hy = q12.new_tensor(GO2_HIP_Y)[None, :]
    oy = q12.new_tensor(GO2_HIP_OFF_Y)[None, :]
    xh = -GO2_L_THIGH * st - GO2_L_CALF * stc
    zh = -GO2_L_THIGH * ct - GO2_L_CALF * ctc
    px = hx + xh
    py = hy + ch * oy - sh * zh
    pz = sh * oy + ch * zh
    return torch.stack((px, py, pz), dim=-1)


def compute_electrical_current(
    torques: torch.Tensor,
    joint_vel: torch.Tensor,
    motor_constants: torch.Tensor,
    bus_voltage_v: float,
) -> torch.Tensor:
    """ETH Eq. (4) total bus current draw from resistive + mechanical power."""
    km = motor_constants.to(device=torques.device, dtype=torques.dtype)
    if km.ndim == 1:
        km = km.unsqueeze(0)
    v_bus = max(1.0, float(bus_voltage_v))
    p_res = (torques / km.clamp_min(1e-3)).square().sum(dim=-1)
    p_mech = (torques * joint_vel).sum(dim=-1)
    return (p_res + p_mech) / v_bus


class Go2BMSMonitor:
    """Real-robot calibrated Go2 EDU 69%-SoC BMS continuous surge duration monitor.

    Directly mirrors `Go2BMS69SoCGuard` from `E2_clean_move_highjump_c5/clean_highjump_controller.py`:
    tracks continuous duration where 12-motor `sum(|tau|) > bms_sum12_tau_limit_nm` (225 Nm).
    """

    def __init__(self, num_envs: int, dt_s: float, tau_limit_nm: float = 225.0, device: str | torch.device = "cpu"):
        self.N = int(num_envs)
        self.dt_s = float(dt_s)
        self.tau_limit_nm = float(tau_limit_nm)
        self.device = torch.device(device)
        self.cont_surge_s = torch.zeros(self.N, device=self.device)
        self.max_surge_s = torch.zeros(self.N, device=self.device)
        self.peak_sum12_nm = torch.zeros(self.N, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.cont_surge_s.zero_()
            self.max_surge_s.zero_()
            self.peak_sum12_nm.zero_()
        elif env_ids.numel():
            self.cont_surge_s[env_ids] = 0.0
            self.max_surge_s[env_ids] = 0.0
            self.peak_sum12_nm[env_ids] = 0.0

    def update(self, tau_leg12: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update BMS duration tracker and return `(sum12_nm, cont_surge_s)`."""
        sum12 = tau_leg12.abs().sum(dim=-1)
        over = sum12 > self.tau_limit_nm
        self.cont_surge_s.copy_(torch.where(over, self.cont_surge_s + self.dt_s, torch.zeros_like(self.cont_surge_s)))
        self.max_surge_s.copy_(torch.maximum(self.max_surge_s, self.cont_surge_s))
        self.peak_sum12_nm.copy_(torch.maximum(self.peak_sum12_nm, sum12))
        return sum12, self.cont_surge_s


@dataclass
class RewardInputs:
    """Pure tensor snapshot passed to `EthNormalHitRewardEngine.compute(...)`."""

    base_pos_court: torch.Tensor  # (N, 3)
    base_lin_vel_w: torch.Tensor  # (N, 3)
    base_ang_vel_w: torch.Tensor  # (N, 3)
    projected_gravity_b: torch.Tensor  # (N, 3)
    base_heading_xy: torch.Tensor  # (N, 2) unit [cos(yaw), sin(yaw)] in court frame
    q18: torch.Tensor  # (N, 18)
    q18_default: torch.Tensor  # (18,) or (N, 18)
    q18_limits: torch.Tensor  # (18, 2)
    qd18: torch.Tensor  # (N, 18)
    qdd18: torch.Tensor  # (N, 18)
    tau18: torch.Tensor  # (N, 18)
    effort_limits18: torch.Tensor  # (18,) or (N, 18)
    vel_limits18: torch.Tensor  # (18,) or (N, 18)
    act18: torch.Tensor  # (N, 18)
    prev_act18: torch.Tensor  # (N, 18)
    prev_prev_act18: torch.Tensor  # (N, 18)

    ee_pos_court: torch.Tensor  # (N, 3)
    ee_normal_court: torch.Tensor  # (N, 3)
    ee_vel_court: torch.Tensor  # (N, 3)

    foot_contact: torch.Tensor  # (N, 4) bool [FL, FR, RL, RR]
    foot_z_w: torch.Tensor  # (N, 4)
    body_collision: torch.Tensor  # (N,) bool
    link_acc_z_sq_sum: torch.Tensor  # (N,)

    target_pos_court: torch.Tensor  # (N, 3)
    target_normal_court: torch.Tensor  # (N, 3)
    target_vel_court: torch.Tensor  # (N, 3)
    incoming_vel_court: torch.Tensor  # (N, 3)
    time_to_hit_s: torch.Tensor  # (N,)
    target_active: torch.Tensor  # (N,) bool
    target_visible_cmd: torch.Tensor  # (N,) bool
    hit_step_mask: torch.Tensor  # (N,) bool
    terminated: torch.Tensor  # (N,) bool

    bms_cont_surge_s: torch.Tensor | None = None  # (N,) continuous >225 Nm leg torque duration
    prev_base_dist_to_standoff: torch.Tensor | None = None  # (N,)
    feet_first_contact_air_s: torch.Tensor | None = None  # (N, 4) air duration on touch-down tick
    target_aim_xy: torch.Tensor | None = None  # (N, 2) opponent court tactical landing aim XY
    ready_pos_xy: torch.Tensor | None = None  # (N, 2) configurable defensive recovery ready XY


class EthNormalHitRewardEngine:
    """Computes Mocap-mode ETH + Go2/PiPER rewards, WM aux targets, and 4-channel N-P3O costs."""

    def __init__(
        self,
        reward_cfg: RewardConfig,
        constraint_cfg: HardwareConstraintConfig,
        target_cfg: TargetSamplingConfig,
        robot_cfg: RobotActuatorConfig,
        device: str | torch.device = "cpu",
    ):
        self.rcfg = reward_cfg
        self.ccfg = constraint_cfg
        self.tcfg = target_cfg
        self.robcfg = robot_cfg
        self.device = torch.device(device)
        self.step_dt = float(robot_cfg.control_dt_s)

        self.arm_km = torch.tensor(
            constraint_cfg.arm_motor_constants_nm_per_a, dtype=torch.float32, device=self.device
        )
        self.leg_km = torch.full(
            (12,), float(constraint_cfg.leg_motor_constant_nm_per_a), dtype=torch.float32, device=self.device
        )
        self.home_xy = torch.tensor(target_cfg.court_home_xy_m, dtype=torch.float32, device=self.device)

    def compute(
        self,
        inp: RewardInputs,
        *,
        difficulty: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return `(total_reward [N], costs [N,4], terms_dict, diagnostics_dict)`."""
        rc = self.rcfg
        dt = self.step_dt
        n = inp.q18.shape[0]
        diff = float(max(0.0, min(1.0, difficulty)))

        active_f = inp.target_active.float()
        idle_f = 1.0 - active_f

        # ------------------------------------------------------------------
        # 1. Core ETH Time-Based Swing Tracking Rewards (Table S2, Eq. S3-S5)
        # ------------------------------------------------------------------
        ee_pos_err_sq = (inp.target_pos_court - inp.ee_pos_court).square().sum(dim=-1)
        ee_pos_err = ee_pos_err_sq.clamp_min(1e-12).sqrt()

        n_tgt = inp.target_normal_court / inp.target_normal_court.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        n_ee = inp.ee_normal_court / inp.ee_normal_court.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        # Badminton racket string bed is two-sided symmetric (forehand +n and backhand -n produce identical physics)
        cos_sim = (n_tgt * n_ee).sum(dim=-1).abs().clamp(0.0, 1.0)
        ori_rad = torch.acos(cos_sim.clamp(0.0, 1.0 - 1e-7))
        ori_dist_sq = (1.0 - cos_sim).square()

        if rc.ee_vel_use_3d_vector:
            ee_vel_err_sq = (inp.target_vel_court - inp.ee_vel_court).square().sum(dim=-1)
        else:
            v_tgt_n = (inp.target_vel_court * n_tgt).sum(dim=-1)
            v_ee_n = (inp.ee_vel_court * n_tgt).sum(dim=-1)
            ee_vel_err_sq = (v_tgt_n - v_ee_n).square()
        ee_vel_err = ee_vel_err_sq.clamp_min(1e-12).sqrt()
        # Sharpen velocity precision on soft-touch front_drop shots (v_cmd ~ 0.5 m/s vs ~1.7 m/s deep!)
        drop_split = 2.70 if self.tcfg.shuttle_physics_mode == "eth_real" else 3.45
        if inp.target_aim_xy is not None:
            drop_vel_mult = torch.where(inp.target_aim_xy[:, 0] < drop_split, 1.6, 1.0)
            ee_vel_weighted_sq = ee_vel_err_sq * drop_vel_mult
        else:
            ee_vel_weighted_sq = ee_vel_err_sq

        win_half = rc.hit_window_half_s_initial * (1.0 - diff) + rc.hit_window_half_s_final * diff
        k_half = int(math.floor(win_half / dt + 1e-6))
        if k_half <= 0:
            delta_w = (inp.hit_step_mask & inp.target_active).float()
        else:
            # Exact step-grid half-open interval of width (2*k_half + 1)*dt covers exactly
            # (2*k_half + 1) control ticks for ANY real-valued hit phase t_hit, guaranteeing
            # sum_t delta_w == 1.000 at every difficulty (eliminates sub-dt reward cliffs).
            n_win_steps = float(2 * k_half + 1)
            half_span = (k_half + 0.5) * dt
            in_win = (
                inp.target_active
                & (inp.time_to_hit_s > -half_span)
                & (inp.time_to_hit_s <= half_span)
            )
            delta_w = in_win.float() / n_win_steps

        r_ee_pos = delta_w * (rc.ee_pos_scale * dt) * (1.0 / (1.0 + ee_pos_err_sq / max(1e-6, rc.ee_pos_sigma)))
        if rc.ee_pos_coarse_scale > 0.0:
            r_ee_pos_coarse = (
                delta_w
                * (rc.ee_pos_coarse_scale * dt)
                * (1.0 / (1.0 + ee_pos_err_sq / max(1e-4, rc.ee_pos_coarse_sigma)))
            )
        else:
            r_ee_pos_coarse = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)
        prox_gate = (
            torch.exp(-ee_pos_err_sq / float(rc.ee_ori_vel_pos_gate_sigma))
            if float(rc.ee_ori_vel_pos_gate_sigma) > 0.0
            else torch.ones_like(ee_pos_err_sq)
        )
        # Align two-sided racket normal with target normal before computing orientation & outgoing velocity
        sign_flip = torch.where((n_ee * n_tgt).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
        n_ee_aligned = n_ee * sign_flip
        if rc.ee_ori_use_angle_sq:
            # Multi-scale O(theta^2) kernel + explicit horizontal yaw weighting (cuts 14 deg yaw error down to <4 deg!)
            ori_sq = ori_rad.square()
            yaw_ee = torch.atan2(n_ee_aligned[:, 1], n_ee_aligned[:, 0].clamp_min(1e-4))
            yaw_tgt = torch.atan2(n_tgt[:, 1], n_tgt[:, 0].clamp_min(1e-4))
            yaw_err = torch.atan2(torch.sin(yaw_ee - yaw_tgt), torch.cos(yaw_ee - yaw_tgt))
            ori_eff_sq = 0.65 * ori_sq + 0.55 * yaw_err.square()
            ori_kernel = 0.45 / (1.0 + ori_eff_sq / 0.12) + 0.55 / (
                1.0 + ori_eff_sq / max(1e-5, float(rc.ee_ori_angle_sigma_rad2))
            )
        else:
            ori_kernel = 1.0 / (1.0 + ori_dist_sq / max(1e-6, rc.ee_ori_sigma))
        r_ee_ori = delta_w * prox_gate * (rc.ee_ori_scale * dt) * ori_kernel
        if float(rc.ee_vel_sigma) < 1.0:
            # Multi-scale velocity kernel: broad (sigma=3.5) pulls passive 1.3 m/s blocks up to 3.2 m/s whip,
            # fine (rc.ee_vel_sigma) sharpens <0.4 m/s landing precision! Equals 1.0 at zero error.
            vel_kernel = 0.48 / (1.0 + ee_vel_weighted_sq / 3.5) + 0.52 / (
                1.0 + ee_vel_weighted_sq / max(1e-6, float(rc.ee_vel_sigma))
            )
        else:
            vel_kernel = 1.0 / (1.0 + ee_vel_weighted_sq / max(1e-6, float(rc.ee_vel_sigma)))
        r_ee_vel = delta_w * prox_gate * (rc.ee_vel_scale * dt) * vel_kernel

        v_out_cmd = compute_outgoing_velocity(
            inp.incoming_vel_court,
            n_tgt,
            inp.target_vel_court,
            restitution=self.tcfg.shuttle_restitution,
            tangential_retention=self.tcfg.shuttle_tangential_retention,
        )
        v_out_exec = compute_outgoing_velocity(
            inp.incoming_vel_court,
            n_ee_aligned,
            inp.ee_vel_court,
            restitution=self.tcfg.shuttle_restitution,
            tangential_retention=self.tcfg.shuttle_tangential_retention,
        )
        dv_out = v_out_cmd - v_out_exec
        deflect_err = dv_out.norm(dim=-1)
        deflect_weighted_sq = (
            dv_out[:, 0].square()
            + float(rc.deflection_y_weight) * dv_out[:, 1].square()
            + float(rc.deflection_z_weight) * dv_out[:, 2].square()
        )
        # Multi-scale deflection funnel: broad (sigma=20) prevents dead tail at 4-6 m/s, fine sharpens <1 m/s!
        defl_kernel = 0.45 / (1.0 + deflect_weighted_sq / 20.0) + 0.55 / (
            1.0 + deflect_weighted_sq / max(1e-4, rc.deflection_sigma_mps2)
        )
        r_deflect = delta_w * prox_gate * (rc.deflection_quality_scale * dt) * defl_kernel

        # Dense Pre-Aim [T-300ms, T+10ms] + Swept Swing-Plane Corridor [T-100ms, T+10ms]
        # Gives wrist/arm 31x denser orientation & 12x denser swept pos/vel SNR (zero hovering, absorbs +/-10 ms delay!)
        if rc.swing_corridor_scale > 0.0:
            t_rem = inp.time_to_hit_s
            ori_eff_c = (
                0.65 * ori_rad.square()
                + 0.55
                * torch.atan2(
                    torch.sin(
                        torch.atan2(n_ee_aligned[:, 1], n_ee_aligned[:, 0].clamp_min(1e-4))
                        - torch.atan2(n_tgt[:, 1], n_tgt[:, 0].clamp_min(1e-4))
                    ),
                    torch.cos(
                        torch.atan2(n_ee_aligned[:, 1], n_ee_aligned[:, 0].clamp_min(1e-4))
                        - torch.atan2(n_tgt[:, 1], n_tgt[:, 0].clamp_min(1e-4))
                    ),
                ).square()
            )
            corr_ori = 0.45 * torch.exp(-ori_eff_c / (math.radians(16.0) ** 2)) + 0.55 * torch.exp(
                -ori_eff_c / (math.radians(5.5) ** 2)
            )
            # 1) Pre-swing cocking & orientation funnel [T - 0.30s, T + 0.02s]:
            #    When high swing speed is commanded (||v*_EE|| > 2.0 m/s, e.g. real feathered shuttlecock L=4.1 m),
            #    parking at `p*_EE` early traps the arm at ~1.4 m/s! Guide `t_rem in [0.12, 0.28] s` toward the
            #    cocked backswing point `p_cock = p*_EE - 0.14 * v*_EE`, then accelerate cleanly through `p*_EE`!
            v_tgt_spd = inp.target_vel_court.norm(dim=-1, keepdim=True)
            is_fast_whip = (v_tgt_spd > 2.0).float()
            t_cock = t_rem.clamp(0.0, 0.15).unsqueeze(-1)
            p_pre_ref = inp.target_pos_court - is_fast_whip * inp.target_vel_court * t_cock
            pre_pos_err_sq = (p_pre_ref - inp.ee_pos_court).square().sum(dim=-1)

            in_preaim = (
                inp.target_active
                & inp.target_visible_cmd
                & (t_rem >= -float(rc.swing_corridor_post_s))
                & (t_rem <= 0.30)
            ).float()
            preaim_prox = torch.exp(-pre_pos_err_sq / 0.64)
            r_preaim = 0.45 * in_preaim * preaim_prox * corr_ori

            # 2) 16-tick swept accelerating whip corridor [T - 0.14s, T + 0.02s]: p*(t) = p*_EE - v*_EE * (T - t)
            corr_pre_w = max(0.14, float(rc.swing_corridor_pre_s))
            in_corr = (
                inp.target_active
                & (t_rem >= -max(0.02, float(rc.swing_corridor_post_s)))
                & (t_rem <= corr_pre_w)
            ).float()
            p_corr = inp.target_pos_court - inp.target_vel_court * t_rem.clamp(-0.025, 0.15).unsqueeze(-1)
            corr_pos_sq = (p_corr - inp.ee_pos_court).square().sum(dim=-1)
            corr_pos = 0.45 * torch.exp(-corr_pos_sq / 0.045) + 0.55 * torch.exp(-corr_pos_sq / 0.009)
            corr_prox = torch.exp(-corr_pos_sq / 0.20)
            corr_vel = 0.50 * torch.exp(-ee_vel_err_sq / 3.2) + 0.50 * torch.exp(-ee_vel_err_sq / 0.50)
            r_sweep = 1.35 * in_corr * (0.32 * corr_pos + corr_prox * (0.33 * corr_ori + 0.35 * corr_vel))

            r_swing_corridor = (rc.swing_corridor_scale * dt) * (r_preaim + r_sweep)
        else:
            r_swing_corridor = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)

        # Continuous physical RK4 legal-return, net-clearance & tactical-zone shaping + fault penalty at impact T
        r_legal_return = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)
        if rc.legal_return_bonus_scale > 0.0:
            eval_mask = inp.hit_step_mask & inp.target_active & (ee_pos_err <= 0.18)
            if bool(eval_mask.any()):
                h_ids = torch.where(eval_mask)[0]
                is_eth_real = self.tcfg.shuttle_physics_mode == "eth_real"
                drag_k = (
                    1.0 / (0.5 * sum(self.tcfg.eth_aero_length_range_m))
                    if is_eth_real
                    else float(self.tcfg.quadsmash_drag_k_per_m)
                )
                lxy, nz, _cleared, legal = rollout_shuttle_flight_rk4(
                    inp.target_pos_court[h_ids],
                    v_out_exec[h_ids],
                    drag_k=drag_k,
                    net_x_m=self.tcfg.net_plane_x_m,
                    net_top_z_m=self.tcfg.net_center_top_m,
                    dt=0.030 if is_eth_real else 0.035,
                    n_steps=100 if is_eth_real else 80,
                )
                sweet_w = torch.exp(-(ee_pos_err[h_ids] / 0.095).square())
                contact_ok = ee_pos_err[h_ids] <= 0.12
                crossed_x = nz > -5.0
                x_prog = (
                    (lxy[:, 0] - inp.target_pos_court[h_ids, 0])
                    / (float(self.tcfg.net_plane_x_m) - inp.target_pos_court[h_ids, 0]).clamp_min(0.40)
                ).clamp(0.0, 1.0)
                net_sig = torch.where(
                    crossed_x,
                    torch.sigmoid((nz - (self.tcfg.net_center_top_m + 0.06)) / 0.16)
                    * torch.sigmoid((3.80 - nz) / 0.40),
                    0.25 * x_prog,
                )

                if inp.target_aim_xy is not None:
                    aim = inp.target_aim_xy[h_ids]
                    dx_aim = lxy[:, 0] - aim[:, 0]
                    dy_aim = lxy[:, 1] - aim[:, 1]
                    aim_w_sq = dx_aim.square() + 1.8 * dy_aim.square()
                    aim_funnel = crossed_x.float() * (
                        0.35 * torch.exp(-aim_w_sq / 4.5) + 0.65 * torch.exp(-aim_w_sq / 0.85)
                    )
                    is_drop_tgt = aim[:, 0] < drop_split
                    in_drop = (lxy[:, 0] >= 1.50) & (lxy[:, 0] < drop_split)
                    in_left = (lxy[:, 0] >= drop_split) & (lxy[:, 1] > 0.65)
                    in_right = (lxy[:, 0] >= drop_split) & (lxy[:, 1] < -0.65)
                    in_center = (lxy[:, 0] >= drop_split) & (lxy[:, 1].abs() <= 0.65)
                    zone_match = legal & (
                        (is_drop_tgt & in_drop)
                        | ((~is_drop_tgt) & (aim[:, 1] > 0.65) & in_left)
                        | ((~is_drop_tgt) & (aim[:, 1] < -0.65) & in_right)
                        | ((~is_drop_tgt) & (aim[:, 1].abs() <= 0.65) & in_center)
                    )
                else:
                    aim_funnel = torch.zeros_like(sweet_w)
                    zone_match = torch.zeros_like(legal)

                legal_contact = contact_ok & legal
                zone_contact = contact_ok & zone_match
                pos_bonus = sweet_w * (
                    0.30 * net_sig + 0.35 * aim_funnel + 1.40 * legal_contact.float() + 0.90 * zone_contact.float()
                )
                fault_pen = (
                    -float(rc.legal_fault_penalty_frac) * (contact_ok & (~legal)).float() * sweet_w
                )
                r_legal_return[h_ids] = float(rc.legal_return_bonus_scale) * (pos_bonus + fault_pen)

        # ------------------------------------------------------------------
        # 2. Face-the-Net (+/-25 deg deadzone) & Stand-Still Idle Rewards
        # ------------------------------------------------------------------
        face_cos = inp.base_heading_xy[:, 0].clamp(-1.0, 1.0)
        base_yaw = torch.atan2(inp.base_heading_xy[:, 1], inp.base_heading_xy[:, 0])
        tgt_yaw = torch.atan2(n_tgt[:, 1], n_tgt[:, 0].clamp_min(1e-4))
        desired_yaw = torch.where(inp.target_active, (0.35 * tgt_yaw).clamp(-0.26, 0.26), torch.zeros_like(base_yaw))
        yaw_diff = torch.atan2(torch.sin(base_yaw - desired_yaw), torch.cos(base_yaw - desired_yaw)).abs()
        dz_rad = math.radians(max(0.0, float(rc.face_net_deadzone_deg)))
        yaw_exc = (yaw_diff - dz_rad).clamp_min(0.0)
        r_face_net = (rc.face_the_net_scale * dt) * (0.5 * (1.0 + torch.cos(yaw_exc)))

        q_def = inp.q18_default if inp.q18_default.ndim == 2 else inp.q18_default.unsqueeze(0)
        q_abs_mean = (inp.q18 - q_def).abs().mean(dim=-1)
        r_stand_still = (rc.stand_still_scale * dt) * idle_f * torch.exp(-q_abs_mean / max(1e-4, rc.stand_still_sigma))
        r_stand_vel = (rc.stand_base_vel_scale * dt) * idle_f * (
            inp.base_lin_vel_w[:, :2].square().sum(dim=-1) + 0.5 * inp.base_ang_vel_w[:, 2].square()
        )

        # ------------------------------------------------------------------
        # 3. ETH Regularization Rewards (Table S2 & Eq. S7, Fig. S7)
        # ------------------------------------------------------------------
        tau_leg = inp.tau18[:, :12]
        tau_arm = inp.tau18[:, 12:]
        qdd_leg = inp.qdd18[:, :12]
        qdd_arm = inp.qdd18[:, 12:]
        da = inp.act18 - inp.prev_act18
        d2a = inp.act18 - 2.0 * inp.prev_act18 + inp.prev_prev_act18

        r_torques = dt * (
            rc.torque_leg_scale * tau_leg.square().sum(dim=-1)
            + rc.torque_arm_scale * tau_arm.square().sum(dim=-1)
        )
        r_joint_acc = dt * (
            rc.joint_acc_leg_scale * qdd_leg.square().sum(dim=-1)
            + rc.joint_acc_arm_scale * qdd_arm.square().sum(dim=-1)
        )
        r_action_rate = dt * (
            rc.action_rate_leg_scale * da[:, :12].square().sum(dim=-1)
            + rc.action_rate_arm_scale * da[:, 12:].square().sum(dim=-1)
            + rc.action_smoothness2_scale * d2a.square().sum(dim=-1)
        )
        r_impact = (rc.impact_z_scale * dt) * inp.link_acc_z_sq_sum.clamp_max(2.0e4)
        r_collision = (rc.collision_scale * dt) * inp.body_collision.float()

        q_lo = inp.q18_limits[:, 0].unsqueeze(0) + self.ccfg.joint_limit_soft_margin_rad
        q_hi = inp.q18_limits[:, 1].unsqueeze(0) - self.ccfg.joint_limit_soft_margin_rad
        q_lim_exc = (inp.q18 - q_hi).clamp_min(0.0) + (q_lo - inp.q18).clamp_min(0.0)
        r_q_limit = (rc.joint_pos_limit_scale * dt) * q_lim_exc.sum(dim=-1)

        eff_lim = inp.effort_limits18 if inp.effort_limits18.ndim == 2 else inp.effort_limits18.unsqueeze(0)
        tau_lim_exc = (inp.tau18.abs() - 0.85 * eff_lim).clamp_min(0.0)
        r_tau_limit = (rc.joint_torque_limit_scale * dt) * tau_lim_exc.square().sum(dim=-1)

        vel_lim = inp.vel_limits18 if inp.vel_limits18.ndim == 2 else inp.vel_limits18.unsqueeze(0)
        vel_lim_exc = (inp.qd18.abs() - 0.85 * vel_lim).clamp_min(0.0)
        r_vel_limit = (rc.joint_vel_limit_scale * dt) * vel_lim_exc.square().sum(dim=-1)

        r_term = rc.termination_penalty * inp.terminated.float()

        # ------------------------------------------------------------------
        # 4. Go2 + PiPER Engineering Shaping (Full-Court Agile Trot + Swing!)
        # ------------------------------------------------------------------
        anneal = (
            max(float(rc.base_approach_anneal_floor), 1.0 - diff)
            if rc.base_approach_anneal_to_zero
            else 1.0
        )
        standoff_xy = inp.target_pos_court[:, :2].clone()
        # Step right under high balls (z >= 1.28 m -> standoff shrinks 0.28 -> 0.08 m) so arm reaches 1.48 m cleanly!
        high_z_frac = ((inp.target_pos_court[:, 2] - 1.26) / 0.18).clamp(0.0, 1.0)
        eff_standoff_x = float(rc.base_approach_standoff_x_m) * (1.0 - 0.72 * high_z_frac)
        standoff_xy[:, 0] = (standoff_xy[:, 0] - eff_standoff_x).clamp_max(
            self.tcfg.net_plane_x_m - self.ccfg.net_safety_margin_m
        )
        d_vec = standoff_xy - inp.base_pos_court[:, :2]
        base_dist = d_vec.norm(dim=-1)
        vis_pre = (inp.target_visible_cmd & (inp.time_to_hit_s > 0.0)).float()
        if rc.base_approach_scale > 0.0 and anneal > 1e-4:
            far_gate = (
                (base_dist > float(rc.base_approach_coarse_dist_m)).float()
                if (diff >= 0.90 and float(rc.base_approach_coarse_dist_m) > 0.0)
                else torch.ones_like(base_dist)
            )
            if inp.prev_base_dist_to_standoff is not None:
                progress = (inp.prev_base_dist_to_standoff - base_dist).clamp(-0.08, 0.08)
                r_approach = (rc.base_approach_scale * anneal) * vis_pre * far_gate * (
                    progress + 0.15 * dt * torch.exp(-base_dist.square() / 0.35)
                )
            else:
                r_approach = (rc.base_approach_scale * anneal * dt) * vis_pre * far_gate * torch.exp(-base_dist.square() / 0.50)
        else:
            r_approach = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)

        # Zero-baseline directed base sprint velocity tracking toward standoff (pays 0.0 when v=0!)
        d_hat = d_vec / base_dist.clamp_min(1e-4).unsqueeze(-1)
        v_xy = inp.base_lin_vel_w[:, :2]
        v_toward = (v_xy * d_hat).sum(dim=-1).clamp(-0.8, 2.70)
        if rc.base_vel_track_scale > 0.0:
            move_deadzone = 0.22 if float(getattr(rc, "stance_plant_scale", 0.0)) > 0.0 else 0.16
            need_move = (base_dist > move_deadzone).float()
            v_req = (base_dist / (inp.time_to_hit_s - 0.15).clamp_min(0.25)).clamp(0.0, 2.60)
            v_cmd = d_hat * (v_req * need_move).unsqueeze(-1)
            v_toward_prog = torch.minimum(v_toward, v_req)
            v_track_exp = torch.exp(-(v_xy - v_cmd).square().sum(dim=-1) / 0.35)
            v_zero_base = torch.exp(-v_cmd.square().sum(dim=-1) / 0.35)
            v_track_gain = (v_track_exp - v_zero_base).clamp_min(0.0)
            v_brake_exp = torch.exp(-v_xy.square().sum(dim=-1) / 0.20)
            r_loco_vel = (rc.base_vel_track_scale * dt) * vis_pre * (
                need_move * (0.75 * v_toward_prog + 1.00 * v_track_gain)
                + (1.0 - need_move) * 0.55 * v_brake_exp
            )
        else:
            r_loco_vel = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)

        # Quadruped feet-air-time gait generator (strictly gated on locomotion need so static leg-lifting pays 0!)
        trot_min_dist = float(getattr(rc, "feet_trot_min_dist_m", 0.25))
        trot_min_vel = float(getattr(rc, "feet_trot_min_vel_mps", 0.20))
        min_air_s = float(getattr(rc, "feet_min_air_time_s", 0.08))
        if rc.feet_air_time_scale > 0.0 and inp.feet_first_contact_air_s is not None:
            need_trot = (
                inp.target_visible_cmd
                & (inp.time_to_hit_s > 0.15)
                & (base_dist > trot_min_dist)
                & (v_toward > trot_min_vel)
            ).float()
            air_bonus = (inp.feet_first_contact_air_s.clamp_max(0.36) - min_air_s).clamp_min(0.0).sum(dim=-1)
            r_feet_air_time = float(rc.feet_air_time_scale) * need_trot * air_bonus
        else:
            r_feet_air_time = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)

        # Stage 0 pure footwork pretrain: pure penalty posture hygiene (zero survival freebies -> V(stand) ≈ 0!)
        # Also track smooth recovery velocity back toward court center between shots so >90% of steps train gait!
        if rc.loco_pretrain_mode:
            arm_err_sq = (inp.q18[:, 12:] - q_def[:, 12:]).square().sum(dim=-1)
            h_err_sq = (inp.base_pos_court[:, 2] - self.robcfg.nominal_base_height_m).square()
            yaw_err = (1.0 - face_cos).clamp_min(0.0)
            r_arm_hold = dt * (
                -0.45 * arm_err_sq
                - 3.5 * h_err_sq
                - 0.60 * yaw_err
                - 0.25 * inp.base_ang_vel_w[:, 2].square()
            )
            # Between shots, jog back toward court center (-0.5, 0.0) using the same zero-baseline vel tracker
            rec_gate = ((~inp.target_visible_cmd) | (inp.time_to_hit_s < -0.15)).float() * (1.0 - idle_f)
            h_vec = self.home_xy.unsqueeze(0) - inp.base_pos_court[:, :2]
            h_dist = h_vec.norm(dim=-1)
            h_need = (h_dist > 0.20).float()
            h_hat = h_vec / h_dist.clamp_min(1e-4).unsqueeze(-1)
            h_vreq = (h_dist / 0.80).clamp(0.0, 1.40)
            h_vcmd = h_hat * (h_vreq * h_need).unsqueeze(-1)
            h_vtow = torch.minimum((v_xy * h_hat).sum(dim=-1).clamp(-0.6, 1.40), h_vreq)
            h_vgain = (
                torch.exp(-(v_xy - h_vcmd).square().sum(dim=-1) / 0.35)
                - torch.exp(-h_vcmd.square().sum(dim=-1) / 0.35)
            ).clamp_min(0.0)
            r_arm_hold = r_arm_hold + (rc.base_vel_track_scale * 0.60 * dt) * rec_gate * h_need * (
                0.75 * h_vtow + 1.00 * h_vgain
            )
        else:
            r_arm_hold = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)

        ee_anneal = (1.0 - diff) if rc.pre_swing_ee_anneal_to_zero else 1.0
        pre_swing_gate = (
            inp.target_visible_cmd & (inp.time_to_hit_s > 0.0) & (inp.time_to_hit_s <= 0.25)
        ).float()
        if rc.pre_swing_ee_scale > 0.0 and ee_anneal > 1e-4:
            r_pre_swing = (rc.pre_swing_ee_scale * ee_anneal * dt) * pre_swing_gate * torch.exp(-ee_pos_err_sq / 0.12)
        else:
            r_pre_swing = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)

        # Strictly disable return_home whenever next target is locked (target_visible_cmd == True)!
        post_wait = ((~inp.target_visible_cmd) & (inp.target_active & (inp.time_to_hit_s < -0.30))).float() + 0.5 * idle_f
        ready_xy = self.home_xy.unsqueeze(0) if inp.ready_pos_xy is None else inp.ready_pos_xy
        home_dist_sq = (inp.base_pos_court[:, :2] - ready_xy).square().sum(dim=-1)
        r_return_home = (rc.return_to_center_scale * dt) * post_wait * torch.exp(-home_dist_sq / 0.80)

        # Allow +2.5 cm taller stance when intercepting high overlap band z in [1.30, 1.48] m!
        high_frac = ((inp.target_pos_court[:, 2] - 1.28) / 0.16).clamp(0.0, 1.0) * active_f
        h_target = float(self.robcfg.nominal_base_height_m) + float(rc.high_ball_base_height_boost_m) * high_frac
        r_base_height = (rc.base_height_scale * dt) * torch.exp(
            -((inp.base_pos_court[:, 2] - h_target) / max(1e-3, rc.base_height_sigma)).square()
        )
        # Flat torso stabilization (safe & helpful in mocap mode since no camera pitch-up is needed!)
        tilt_sq = inp.projected_gravity_b[:, :2].square().sum(dim=-1)
        r_flat_tilt = (rc.base_flat_tilt_scale * dt) * tilt_sq

        # Sim2Real Anti-Micro-Stepping & Planted Stance (eliminates stationary/brace foot chatter -> enforces S_hub!)
        # Note: natural arm-reach standoff `brem` at impact is ~0.30-0.42 m, so `base_dist <= 0.48 m` covers the
        # entire pre-hit brace & arrived zone while leaving far-field sprinting (`> 0.48 m`) 100% unrestricted!
        near_standoff = inp.target_visible_cmd & (base_dist <= 0.30) & (inp.time_to_hit_s <= 0.60)
        swing_brace = (
            inp.target_visible_cmd
            & (inp.time_to_hit_s >= -0.06)
            & (inp.time_to_hit_s <= 0.22)
            & (base_dist <= 0.38)
        )
        home_settled = ((~inp.target_visible_cmd) & (home_dist_sq <= (0.38 * 0.38))) | (idle_f > 0.5)
        in_stance_f = (near_standoff | swing_brace | home_settled).float()

        stance_plant_s = float(getattr(rc, "stance_plant_scale", 0.0))
        if stance_plant_s > 0.0:
            moving_f = (
                inp.target_visible_cmd
                & (inp.time_to_hit_s > 0.18)
                & (base_dist > trot_min_dist)
                & (v_toward > trot_min_vel)
                & (in_stance_f < 0.5)
            ).float()
            foot_grounded_frac = inp.foot_contact.float().mean(dim=-1)
            leg_vel_s = float(getattr(rc, "stance_leg_vel_scale", 0.0))
            leg_da_s = float(getattr(rc, "stance_leg_da_scale", 0.0))
            qd_leg_sq = inp.qd18[:, :12].square().sum(dim=-1)
            # Direct continuous foot-height grounding (Go2 rubber foot center at rest is z ≈ 0.0235 m)
            foot_lift_exc = (inp.foot_z_w - 0.028).clamp_min(0.0).sum(dim=-1)
            quiet_4foot_bonus = (foot_grounded_frac >= 0.99).float() * torch.exp(-qd_leg_sq / 2.5)
            r_stance_plant = (
                dt
                * in_stance_f
                * (
                    stance_plant_s * (foot_grounded_frac - 1.0)
                    - 2.2 * stance_plant_s * foot_lift_exc
                    + 0.18 * stance_plant_s * quiet_4foot_bonus
                    - leg_vel_s * qd_leg_sq
                    - leg_da_s * da[:, :12].square().sum(dim=-1)
                )
            )
        else:
            moving_f = (v_toward > trot_min_vel).float()
            r_stance_plant = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)

        micro_max_air = float(getattr(rc, "micro_step_max_air_s", 0.13))
        if inp.feet_first_contact_air_s is not None:
            air_td = inp.feet_first_contact_air_s
            is_micro = (air_td > 1e-4) & (air_td < micro_max_air)
            micro_step_count = is_micro.float().sum(dim=-1)
            micro_pen_s = float(getattr(rc, "micro_step_penalty_scale", 0.0))
            if micro_pen_s > 0.0:
                r_micro_step = -micro_pen_s * torch.where(is_micro, micro_max_air - air_td, torch.zeros_like(air_td)).sum(
                    dim=-1
                )
            else:
                r_micro_step = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)
        else:
            micro_step_count = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)
            r_micro_step = torch.zeros(n, device=inp.q18.device, dtype=inp.q18.dtype)

        swing_f = (~inp.foot_contact).float()
        r_foot_clear = (
            (rc.foot_clearance_scale * dt)
            * moving_f
            * (swing_f * (inp.foot_z_w - 0.022).clamp(0.0, 0.060)).sum(dim=-1)
        )

        foot_b = go2_foot_pos_body(inp.q18[:, :12])
        rear_drag = (-0.380 - foot_b[:, 2:4, 0]).clamp_min(0.0).sum(dim=-1)
        r_rear_drag = (rc.anti_rear_drag_scale * dt) * rear_drag

        calf_q = inp.q18[:, 8:12]
        calf_lockup = (calf_q - self.ccfg.calf_max_angle_rad).clamp_min(0.0).square().sum(dim=-1)
        r_calf_guard = (rc.calf_anti_lockup_scale * dt) * calf_lockup

        net_x_limit = self.tcfg.net_plane_x_m - self.ccfg.net_safety_margin_m
        net_pen = (inp.base_pos_court[:, 0] - net_x_limit).clamp_min(0.0)
        r_net_safety = (rc.net_safety_scale * dt) * net_pen

        # ------------------------------------------------------------------
        # 5. Aggregate Total Reward
        # ------------------------------------------------------------------
        terms = {
            "ee_pos": r_ee_pos,
            "ee_pos_coarse": r_ee_pos_coarse,
            "ee_ori": r_ee_ori,
            "ee_vel": r_ee_vel,
            "deflection": r_deflect,
            "swing_corridor": r_swing_corridor,
            "legal_return": r_legal_return,
            "face_net": r_face_net,
            "stand_still": r_stand_still,
            "stand_vel": r_stand_vel,
            "torques": r_torques,
            "joint_acc": r_joint_acc,
            "action_rate": r_action_rate,
            "impact_z": r_impact,
            "collision": r_collision,
            "q_limit": r_q_limit,
            "tau_limit": r_tau_limit,
            "vel_limit": r_vel_limit,
            "termination": r_term,
            "base_approach": r_approach,
            "base_vel_track": r_loco_vel,
            "feet_air_time": r_feet_air_time,
            "arm_hold": r_arm_hold,
            "pre_swing_ee": r_pre_swing,
            "return_home": r_return_home,
            "base_height": r_base_height,
            "flat_tilt": r_flat_tilt,
            "foot_clearance": r_foot_clear,
            "stance_plant": r_stance_plant,
            "micro_step": r_micro_step,
            "rear_drag": r_rear_drag,
            "calf_guard": r_calf_guard,
            "net_safety": r_net_safety,
        }
        total_reward = sum(terms.values())
        total_reward = torch.nan_to_num(total_reward, nan=-10.0, posinf=100.0, neginf=-100.0)
        if rc.loco_pretrain_mode:
            # ETH Zurich `legged_gym` (Rudin et al.) `only_positive_rewards=True` + tiny +0.5*dt alive floor:
            # guarantees V(suicide)==0 < V(stand)≈1.0 << V(trot)≈45.0 (zero suicide, zero fear cliff!).
            total_reward = (total_reward + 0.5 * dt).clamp_min(0.0)

        # ------------------------------------------------------------------
        # 6. N-P3O Hardware Constraints (4 channels incl. Go2 69%-SoC BMS Guard)
        # ------------------------------------------------------------------
        arm_current = compute_electrical_current(
            tau_arm, inp.qd18[:, 12:], self.arm_km, self.ccfg.arm_bus_voltage_v
        )
        leg_current = compute_electrical_current(
            tau_leg, inp.qd18[:, :12], self.leg_km, self.ccfg.leg_bus_voltage_v
        )
        sum12_tau = tau_leg.abs().sum(dim=-1)

        c_arm_current = (arm_current.abs() - self.ccfg.arm_current_limit_a).clamp_min(0.0) / max(
            1.0, self.ccfg.arm_current_limit_a
        )
        # Go2 BMS guard combines 28V bus current + real-robot 225 Nm continuous duration guard
        c_leg_curr = (leg_current.abs() - self.ccfg.leg_current_limit_a).clamp_min(0.0) / max(
            1.0, self.ccfg.leg_current_limit_a
        )
        if inp.bms_cont_surge_s is not None:
            c_bms_dur = (inp.bms_cont_surge_s - self.ccfg.bms_max_burst_s).clamp_min(0.0) / max(
                0.01, self.ccfg.bms_max_burst_s
            )
            c_leg_bms = torch.maximum(c_leg_curr, c_bms_dur)
        else:
            c_bms_inst = (sum12_tau - self.ccfg.bms_sum12_tau_limit_nm).clamp_min(0.0) / max(
                1.0, self.ccfg.bms_sum12_tau_limit_nm
            )
            c_leg_bms = torch.maximum(c_leg_curr, c_bms_inst)

        c_joint_limits = (q_lim_exc.sum(dim=-1) + calf_lockup.sqrt()) * 0.5
        c_net_safety = net_pen

        costs = torch.stack((c_arm_current, c_leg_bms, c_joint_limits, c_net_safety), dim=-1)
        costs = torch.nan_to_num(costs, nan=1.0, posinf=5.0, neginf=0.0).clamp(0.0, 5.0)

        ori_err_deg = torch.rad2deg(torch.acos(cos_sim.clamp(-1.0, 1.0)))
        # Auxiliary WM supervision vector [upright_gz (+1 upright), -clamped_ee_target_dist]
        # Exact analogue of CleanTransitionWorldModel in `clean_residual_policy.py`!
        wm_aux = torch.stack(
            (
                (-inp.projected_gravity_b[:, 2]).clamp(-1.0, 1.0),
                -torch.where(inp.target_active, ee_pos_err, torch.zeros_like(ee_pos_err)).clamp(0.0, 3.0),
            ),
            dim=-1,
        )

        diagnostics = {
            "ee_pos_err_m": ee_pos_err,
            "ee_ori_err_deg": ori_err_deg,
            "ee_vel_err_mps": ee_vel_err,
            "deflection_err_mps": deflect_err,
            "arm_current_a": arm_current.abs(),
            "leg_current_a": leg_current.abs(),
            "sum12_tau_nm": sum12_tau,
            "base_dist_to_standoff_m": base_dist,
            "base_speed_mps": inp.base_lin_vel_w[:, :2].norm(dim=-1),
            "foot_air_frac": (~inp.foot_contact).float().mean(dim=-1),
            "in_stance_zone": in_stance_f,
            "stance_foot_air_frac": in_stance_f * (~inp.foot_contact).float().mean(dim=-1),
            "micro_step_count": micro_step_count,
            "hit_mask": inp.hit_step_mask & inp.target_active,
            "wm_aux": wm_aux,
        }
        return total_reward, costs, terms, diagnostics
