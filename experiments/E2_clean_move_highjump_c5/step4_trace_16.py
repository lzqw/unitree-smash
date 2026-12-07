#!/usr/bin/env python3
"""15-second surgical X-ray trace of Step 4A on 16 TRAIN lanes to inspect exact
body pose, racket vs ball 3D error at event_time, and exact timestamp of bg."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(HERE), str(MOVE_ROOT), str(REC_ROOT), str(REC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import CHAMPION_CHECKPOINT, DEFAULT_G07_EXECUTION_ROOT
    import argparse
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.control.full_racket_train_evaluation_v4 import training_cases
    from quadsmash.rl.supermimic_task_contract import make_task_cfg, resolve_task_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from clean_highjump_controller import (
        CleanHighJumpParams, CleanStandingHighJumpLegs, configure_env_actuators,
        decode_norm_to_q, encode_q_to_norm, update_leg_pd_gains,
    )

    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(CHAMPION_CHECKPOINT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    all_train, _ = training_cases(exec_root, protocol)
    sub16 = all_train[:16]

    # Test 2 things cleanly:
    #   Lanes 0..7:  takeoff_x=0.66, t_jump_to_hit=0.64, smooth arm prepose from t=1.60..2.00s (so arm is already in prejump pose before jump!)
    #   Lanes 8..15: takeoff_x=0.72, t_jump_to_hit=0.64, crouch_f_thigh=1.65 (less extreme crouch to check if crouch caused bg!)
    n = 16
    cfg = make_task_cfg(n, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 0.001
    cfg.decimation = cfg.sim.render_interval = 10
    cfg.episode_length_s = 5.0
    cfg.sim.device = "cuda:0"
    cfg.seed = 882072

    noise = zero_panel_reset_noise(n, 882072)
    noise["root_xy_m"][:8, 0] = 0.66
    noise["root_xy_m"][8:, 0] = 0.72
    noise["root_xy_m"][:, 1] = -0.02

    class DirectCleanEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, actions):
            self._sm_final_action = actions.detach().clone()
            self.action_delta.copy_((actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(actions)
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._contact_bonus.zero_()
            if self._v4_ready and self.cases is not None:
                clock = self.episode_length_buf.float() * self.step_dt
                ids = torch.where((~self.launch_done) & (clock >= 2.00 - 1e-6))[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    env = DirectCleanEnv(
        cfg, cases=sub16, reset_noise=noise,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    hj_p = CleanHighJumpParams(
        takeoff_x_m=0.68, takeoff_y_m=-0.02, t_jump_to_hit_s=0.64,
        crouch_dur_s=0.22, crouch_f_thigh=1.65, crouch_r_thigh=1.42, crouch_f_calf=-2.32, crouch_r_calf=-2.15,
    )
    act_state = configure_env_actuators(env, hw_unlocked=True, leg_kp=hj_p.stand_kp, leg_kd=hj_p.stand_kd)
    hj_legs = CleanStandingHighJumpLegs(n, device, hj_p)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits

    obs, _ = wrapper.reset()
    # Start arm smoothly toward prejump during t=0..2.00s while legs stand calmly!
    bg_first_t = torch.full((n,), -1.0, device=device)
    zero_res = torch.zeros((n, 18), device=device)

    with torch.inference_mode():
        for tick in range(420):  # 0.00 -> 4.20 s
            t = tick * 0.01
            pub = obs["policy"] if hasattr(obs, "keys") else obs
            g07_act = env._sm_residual_controller.apply_residual({"policy": pub}, zero_res, default_q, limits).detach()
            rc = env._sm_residual_controller.reference_controller
            newly = rc.planned & (~hj_legs.jump_triggered)
            if bool(newly.any()):
                np_ids = torch.where(newly)[0]
                hj_legs.latch_plan(np_ids, rc.event_time, pub[:, 775], rc.target_offset_world)

            q_leg, kp_l, kd_l, ph = hj_legs.compute(pub, pub[:, 775], default_q, limits, released=(env.rally.had_contact & env.rally.released))
            q_comb = decode_norm_to_q(g07_act, limits)
            q_comb[:, :12] = q_leg
            # During t < 1.50 s, keep arm neutral then smoothly blend 1.50..2.00 s (avoiding early yaw/torque shock)
            if t < 1.50:
                q_comb[:, 12:] = default_q[12:][None, :]
            act = encode_q_to_norm(q_comb, limits)
            update_leg_pd_gains(env, act_state, kp_l, kd_l)
            obs, _, dones, _ = wrapper.step(act)

            new_bg = env.body_ground_seen & (bg_first_t < 0)
            bg_first_t = torch.where(new_bg, torch.full((n,), t, device=device), bg_first_t)

            # Print lane 0 & lane 8 at key ticks around jump & hit!
            if tick in (198, 215, 235, 250, 260, 268, 274, 280, 290, 310, 340, 380):
                d = env.robot.data
                for li in (0, 8):
                    bp = (d.root_link_pos_w[li] - env.scene.env_origins[li]).cpu().numpy()
                    rp = (d.body_link_pos_w[li, env.racket_body_id] - env.scene.env_origins[li]).cpu().numpy()
                    sp = (env.shuttle.data.root_pos_w[li] - env.scene.env_origins[li]).cpu().numpy()
                    gb = d.projected_gravity_b[li].cpu().numpy()
                    pitch_d = np.degrees(np.arctan2(gb[0], -min(gb[2], -1e-4)))
                    roll_d = np.degrees(np.arctan2(-gb[1], -min(gb[2], -1e-4)))
                    ev = float(rc.event_time[li])
                    print(
                        f"t={t:.2f} L{li:02d}(ev={ev:.2f} c0={float(hj_legs.t_crouch0[li]):.2f}) | "
                        f"base=({bp[0]:+.2f},{bp[1]:+.2f},{bp[2]:.2f}) p={pitch_d:+5.1f}° r={roll_d:+5.1f}° | "
                        f"rkt=({rp[0]:+.2f},{rp[1]:+.2f},{rp[2]:.2f}) ball=({sp[0]:+.2f},{sp[1]:+.2f},{sp[2]:.2f}) "
                        f"err=({(rp[0]-sp[0])*100:+4.0f},{(rp[1]-sp[1])*100:+4.0f},{(rp[2]-sp[2])*100:+4.0f})cm | "
                        f"hit={int(env.rally.had_contact[li])} qstr={int(env.rally.string_hit[li])} bg={int(env.body_ground_seen[li])}",
                        flush=True,
                    )

    print("\nSUMMARY across 16 lanes:")
    print(f"  qstr={int(env.rally.string_hit.sum())}/16  had_contact={int(env.rally.had_contact.sum())}/16  crossed={int(env.rally.crossed_net.sum())}/16  target={int(env.rally.landed_target.sum())}/16")
    print(f"  bg_first_t: {[round(float(x), 2) for x in bg_first_t]}")
    os._exit(0)


if __name__ == "__main__":
    main()
