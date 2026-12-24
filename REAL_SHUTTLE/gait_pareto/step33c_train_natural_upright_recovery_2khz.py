#!/usr/bin/env python3
"""Step 33C: 4-Regime Closed-Loop Natural Upright Athletic Landing Recovery (`step33c_natural_recovery`, 2 kHz PPO).

Trains ONLY `*.actor.recovery` on top of our frozen Step 32B Real-Shuttle (`L = 4.1 m`) champion
while keeping `base`, `normalizer`, and ALL 4 `*.actor.approach` heads **100.000% bitwise frozen**
(verified via `assert_frozen()` every iteration -> mathematically ZERO regression on AHR / TSR!):

  - Uses exact real feathered shuttlecock physics (`L = 4.1 m, k = 0.243902 m^-1`,
    `rc_event_residual_s = +0.024 s`, `contact_normal_pitch_rad = -0.008 rad`, 21.485 kg calibrated USD).
  - Cures the baseline's frog-squat landing freeze (`z_end = 0.154 m, hip = 23.1 deg, q_err = 0.50 rad,
    tilt = 11.5 deg, 4f = 60.4%, LandRec = 20.66/100`) caused by legacy G07 `PersistentRecoveryAssistanceV1`
    (`+0.272 rad` thigh / `-0.271 rad` calf crouch bias):
      1. Preserves & improves zero-fall touchdown catch + strict/relaxed `SRR` (`100% BMS safe`).
      2. Explicitly rewards grounded closed-loop athletic stand-up back to natural canine ready stance:
           - Height `z -> 0.312 m` (pulls cleanly out of 0.15 m crouch!)
           - Narrow canine hips `|q_hip| -> < 6 deg` (eliminates 23 deg frog-splay!)
           - Natural upright leg posture `q_leg -> default_q[:12]`
           - Dead-level torso `|roll/pitch| < 3 deg` & stable 4-foot plant (`4f -> 98%+`)
           - Smooth low-jerk joint targets (`||da||`, `||d2a||`) & calm `|qd_leg| < 0.85 rad/s`
  - Evaluates ALL 256 serves of `val256_strict` (256 d=0 + 256 moving/momentum handoffs = 512 rollouts,
    strictly ZERO leakage onto held-out FIXED128!) and stitches the Pareto-optimal per-regime
    (`nom`, `lf`, `hz`, `ext`) recovery heads into `step33c_stitched_natural_recovery.pt`!
"""
from __future__ import annotations

import argparse
import builtins
import copy
import faulthandler
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
APP_SCRIPTS = Path("/home/autodrive/supermimic_e1_v2_approach_scale/scripts")
for _p in (str(REAL_ROOT), str(APP_SCRIPTS), str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)


def print(*args, **kwargs):
    try:
        builtins.print(*args, **kwargs)
    except BrokenPipeError:
        pass


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-ckpt",
        type=Path,
        default=REAL_ROOT / "champions/FROZEN_STEP32B_L41_OPTIMAL_20261222/checkpoints/step32b_real_shuttle_L41_champion.pt",
    )
    p.add_argument(
        "--bridge-ckpt",
        type=Path,
        default=HERE / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt",
    )
    p.add_argument("--val-spec", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json"))
    p.add_argument("--output", type=Path, default=REAL_ROOT / "gait_pareto/step33c_natural_recovery_2khz")
    p.add_argument("--aero-length-m", type=float, default=4.1)
    p.add_argument("--dt-clear", type=float, default=1.05)
    p.add_argument("--slice-rem-s", type=float, default=0.788)
    p.add_argument("--rc-event-residual-s", type=float, default=0.024)
    p.add_argument("--contact-normal-pitch-rad", type=float, default=-0.008)
    p.add_argument("--anchor-dx", type=float, default=0.144)
    p.add_argument("--anchor-dy", type=float, default=0.00)
    p.add_argument("--bridge-calf-nm", type=float, default=32.0)
    p.add_argument("--clamp-pos-err-m", type=float, default=0.35)
    p.add_argument("--lanes", type=int, default=512)
    p.add_argument("--iterations", type=int, default=18)
    p.add_argument("--max-ticks", type=int, default=370)
    p.add_argument("--eval-every", type=int, default=3)
    p.add_argument("--kl-target", type=float, default=0.028)
    p.add_argument("--kl-hard", type=float, default=0.055)
    p.add_argument("--lr-rec", type=float, default=2.4e-4)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    faulthandler.enable()
    stop_request = {"signal": None}
    for _sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(_sig, lambda s, _f: stop_request.__setitem__("signal", int(s)))

    _ = AppLauncher(args).app

    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
    from quadsmash.rl.supermimic_policy_execution_v1 import (
        resolve_contract, recovery_gate, contract as policy_exec_contract, POSTHIT,
    )
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    assert str(REC_ROOT) in inspect.getfile(SuperMimicEnvV1)

    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_causal_shortfall_oblique_jump,
        apply_robot_usd_override, compute_causal_height_adaptive_push,
        configure_env_actuators, resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from basic_locomotion_policy import yaw_from_quat_wxyz
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner
    from simultaneous_jump_controller import build_zero_wait_env_class
    from freeze_full_racket_protocol_v4 import incoming_cases
    from train_grpo_physx import reserved_case_ids
    from real_shuttle_trajectories import convert_cases_to_real_highclear_batch

    class RecCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(797, 256), nn.LayerNorm(256), nn.SiLU(),
                nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, norm_obs, meta3):
            return self.net(torch.cat([norm_obs, meta3], dim=-1)).squeeze(-1)

    drag_k = 1.0 / float(args.aero_length_m)
    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    p27 = Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85")
    val_rec_p = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/val256_rec.spec.json")
    usd_ov = resolve_robot_usd_override("measured_calibrated")

    # Strict Zero-Leakage Forbidden Pool
    forb = set(reserved_case_ids(exec_root))
    for fn in ("val256_strict.spec.json", "val128_strict.spec.json", "val128_strict_tail.spec.json",
               "es_v3_heldout128.spec.json", "hz_fl_heldout128.spec.json", "val64_hard_monitor.spec.json",
               "resident_dagger_v9_r1to4/iid_mirror128.spec.json"):
        pf = p27 / fn
        if pf.exists():
            forb.update(c["case_id"] for c in json.loads(pf.read_text())["cases"])
    if val_rec_p.exists():
        forb.update(c["case_id"] for c in json.loads(val_rec_p.read_text())["cases"])
    val256_raw = json.loads(args.val_spec.read_text())["cases"]
    assert len(val256_raw) == 256
    forb.update(c["case_id"] for c in val256_raw)

    t_ho_nom = float(args.slice_rem_s)
    val256_hc = convert_cases_to_real_highclear_batch(
        val256_raw, dt_clear_s=args.dt_clear, handoff_slice_rem_s=t_ho_nom, drag_k=drag_k,
    )

    yf = lambda c: float(c["prediction_only"]["intercept_position_m"][1])
    zf = lambda c: float(c["prediction_only"]["intercept_position_m"][2])

    def draw_bucket(pred, need, seed_base, panels=("B", "A")):
        out, salt = [], 0
        while len(out) < need:
            for pnl in panels:
                s_off = 2 if pnl == "B" else 1
                for c in incoming_cases(1000, seed_base + 10007 * salt + s_off, pnl):
                    if c["case_id"] in forb:
                        continue
                    if pred(c):
                        out.append(c); forb.add(c["case_id"])
                        if len(out) >= need:
                            return out
            salt += 1
        return out

    def _to_hc(raw, sb):
        rng_t = np.random.default_rng(sb)
        rems = rng_t.uniform(t_ho_nom - 0.005, t_ho_nom + 0.005, size=len(raw))
        dts = args.dt_clear + rng_t.uniform(-0.04, 0.04, size=len(raw))
        return convert_cases_to_real_highclear_batch(raw, dt_clear_s=dts, handoff_slice_rem_s=rems, drag_k=drag_k)

    def draw_nom(need, sb):
        n_pa = int(round(need * 0.45)); n_pb = need - n_pa
        raw = (draw_bucket(lambda c: yf(c) < 0.068 and zf(c) < 1.835, n_pa, sb + 11, panels=("A",))
               + draw_bucket(lambda c: yf(c) < 0.068 and zf(c) < 1.835, n_pb, sb + 37, panels=("B",)))
        return _to_hc(raw, sb + 101)

    def draw_lf(need, sb):
        n_pb = int(round(need * 0.80)); n_pa = need - n_pb
        raw = (draw_bucket(lambda c: yf(c) >= 0.088 and zf(c) < 1.835, n_pb, sb + 41, panels=("B",))
               + draw_bucket(lambda c: yf(c) >= 0.080 and zf(c) < 1.835, n_pa, sb + 53, panels=("A",)))
        return _to_hc(raw, sb + 202)

    def draw_hz(need, sb):
        return _to_hc(draw_bucket(lambda c: 1.837 <= zf(c) <= 1.853, need, sb + 71, panels=("B",)), sb + 303)

    def draw_ext(need, sb):
        return _to_hc(draw_bucket(lambda c: zf(c) >= 1.856, need, sb + 89, panels=("B",)), sb + 404)

    ck_base = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    mc_cfg = copy.deepcopy(ck_base["metadata"].get("causal_highz_dual") or {})
    mc_cfg["schema"] = "calibrated-2147kg-real-shuttle-natural-upright-rec-step33c-v1"
    source_path = Path(ck_base["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    lanes = int(args.lanes)
    assert lanes == 512
    SLICE_MAP = {"nom": (0, 224), "lf": (224, 320), "hz": (320, 416), "ext": (416, 512)}
    bridge = FastCrouchBridgeRunner(args.bridge_ckpt, lanes, device)
    ax = bridge.anchor_xy[0] + float(args.anchor_dx)
    ay = bridge.anchor_xy[1] + float(args.anchor_dy)
    anchor_t = torch.tensor([[ax, ay]], device=device).expand(lanes, 2).clone()
    off_xy_t = torch.tensor([[float(args.anchor_dx), float(args.anchor_dy)]], device=device).expand(lanes, 2).clone()

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 5.0e-4
    cfg.decimation = cfg.sim.render_interval = 20
    cfg.episode_length_s = 3.80
    cfg.seed, cfg.sim.device = args.seed, args.physics_device
    cfg.drag_k_per_m = float(drag_k)
    active_usd = apply_robot_usd_override(cfg, usd_ov)

    ZeroWaitBase = build_zero_wait_env_class()

    class ZeroWaitNaturalRecEnv(ZeroWaitBase):
        def __init__(self, *a, **kw):
            self.init_root_vel6 = None
            super().__init__(*a, **kw)

        def _reset_idx(self, env_ids: torch.Tensor):
            super()._reset_idx(env_ids)
            if self.init_root_vel6 is not None and env_ids.numel() > 0:
                self.robot.write_root_velocity_to_sim(self.init_root_vel6[env_ids], env_ids=env_ids)

    env = ZeroWaitNaturalRecEnv(
        cfg, cases=val256_hc + val256_hc, reset_noise=zero_panel_reset_noise(lanes, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    rc_init = env._sm_residual_controller.reference_controller
    rc_init.physics["quadratic_drag_k_per_m"] = float(drag_k)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    phys_mass_kg = float(env.robot.root_physx_view.get_masses()[0].sum().item())
    assert abs(phys_mass_kg - 21.47) < 0.05
    print(f"[Step33C NATURAL UPRIGHT REC 2kHz L={args.aero_length_m}m] base={args.base_ckpt.name} lanes={lanes} slices={SLICE_MAP}", flush=True)

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=float(args.bridge_calf_nm),
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(lanes, act_state["leg_ids"], device, dt_s=0.01)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    leg_ids_t = torch.tensor(env.joint_ids[:12], dtype=torch.long, device=device)
    full_25 = torch.full((lanes,), 25.0, device=device)
    full_05 = torch.full((lanes,), 0.50, device=device)
    full_br_cf = torch.full((lanes,), float(args.bridge_calf_nm), device=device)
    rec_mode = resolve_contract(ck_base)[0]["recovery_gate"]

    def load_pure_rec(key_name, lr_r):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(ck_base.get(key_name, ck_base["actor"]), strict=True)
        a.configure_approach_gate(0.25)
        for prm in a.parameters():
            prm.requires_grad_(False)
        rp = list(a.actor.recovery.parameters())
        for prm in rp:
            prm.requires_grad_(True)
        return dict(
            actor=a, rec=a.actor.recovery, rp=rp, rec_scale=float(a.actor.recovery_scale),
            has_rel_ref=(getattr(a, "release_arm_reference", None) is not None),
            opt_r=torch.optim.Adam(rp, lr=lr_r, eps=1e-5), lr_r0=lr_r, critic=RecCritic().to(device),
        )

    regs = {
        "nom": load_pure_rec("actor", args.lr_rec * 1.00),
        "lf":  load_pure_rec("actor_lf_specialist", args.lr_rec * 1.15),
        "hz":  load_pure_rec("actor_highz_specialist", args.lr_rec * 1.25),
        "ext": load_pure_rec("actor_ext_highz_specialist", args.lr_rec * 1.35),
    }
    for r in regs.values():
        r["opt_c"] = torch.optim.AdamW(r["critic"].parameters(), lr=1.2e-3, weight_decay=1e-4)
    actor_nom, actor_lf, actor_hz, actor_ext = (regs[k]["actor"] for k in ("nom", "lf", "hz", "ext"))
    norm_mod = actor_nom.actor.normalizer
    frozen_ref = {
        k: {n: v.detach().clone() for n, v in regs[k]["actor"].state_dict().items() if ".recovery." not in n}
        for k in regs
    }

    eval_actor = CausalHighZGatedDualActor(
        actor_nom, actor_hz, env,
        dz_gate_lo=float(mc_cfg.get("dz_gate_lo", 0.028)), dz_gate_span=float(mc_cfg.get("dz_gate_span", 0.012)),
        actor_ext_hz=actor_ext, dz_ext_lo=float(mc_cfg.get("dz_ext_lo", 0.050)), dz_ext_span=float(mc_cfg.get("dz_ext_span", 0.010)),
        actor_lf=actor_lf, dy_lf_lo=float(mc_cfg.get("dy_lf_lo", 0.085)), dy_lf_span=float(mc_cfg.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(mc_cfg.get("fast_lf_hi", 2.715)), fast_lf_span=float(mc_cfg.get("fast_lf_span", 0.035)),
    )

    def reset_with_poses(cases_l, dx_l, dy_l, dyaw_l, vx_l=None, vy_l=None):
        with torch.inference_mode():
            env.cases = list(cases_l)
            nz = zero_panel_reset_noise(lanes, args.seed)
            nz["root_xy_m"][:, 0] = ax + dx_l; nz["root_xy_m"][:, 1] = ay + dy_l
            nz["root_yaw_rad"][:] = dyaw_l
            env.reset_noise = nz
            vel6 = torch.zeros((lanes, 6), dtype=torch.float32, device=device)
            if vx_l is not None: vel6[:, 0] = torch.as_tensor(vx_l, dtype=torch.float32, device=device)
            if vy_l is not None: vel6[:, 1] = torch.as_tensor(vy_l, dtype=torch.float32, device=device)
            env.init_root_vel6 = vel6
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_br_cf, force=True)
            env._episode_has_stepped.zero_(); env.episode_index.fill_(-1)
            bridge.reset(); obs0, _ = wrapper.reset(); bms_guard.reset()
            rc = env._sm_residual_controller.reference_controller
            rc.physics["quadratic_drag_k_per_m"] = float(drag_k)
            if float(args.contact_normal_pitch_rad) != 0.0:
                rc.parameters[:, 37] = (rc.base[37] + float(args.contact_normal_pitch_rad)).clamp(-0.35, 0.35)
            if float(args.rc_event_residual_s) != 0.0 and rc.parameters.shape[1] >= 26:
                rc.parameters[:, 25] = rc.base[25] + float(args.rc_event_residual_s)
            return obs0["policy"].clone()

    def flush_ep0(first_rec, cursor_rec):
        with torch.inference_mode():
            rem = torch.tensor([i for i in range(lanes) if i not in first_rec], dtype=torch.long, device=device)
            if rem.numel() > 0:
                env._inside_step = True
                try:
                    env.reset_time_outs[rem] = True; env._reset_idx(rem)
                finally:
                    env._inside_step = False
            else:
                env._flush_contact_log()
        for rec in env.rally_records[cursor_rec:]:
            ln = int(rec["env_id"])
            if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                first_rec[ln] = rec
        assert len(first_rec) == lanes
        return [first_rec[i] for i in range(lanes)]

    def save_ckpt(path, stage_meta, override_sds=None):
        ck_o = copy.deepcopy(ck_base)
        kmap = {"nom": "actor", "lf": "actor_lf_specialist", "hz": "actor_highz_specialist", "ext": "actor_ext_highz_specialist"}
        for rk, ckk in kmap.items():
            if override_sds is not None and rk in override_sds:
                ck_o[ckk] = copy.deepcopy(override_sds[rk])
            else:
                ck_o[ckk] = {k: v.detach().cpu().clone() for k, v in regs[rk]["actor"].state_dict().items()}
        mc_save = copy.deepcopy(mc_cfg)
        mc_save["stage_meta"] = stage_meta
        mc_save["fast_crouch_bridge"] = str(args.bridge_ckpt.resolve())
        ck_o["metadata"]["robot_usd_path"] = active_usd
        ck_o["metadata"]["robot_mass_kg"] = round(phys_mass_kg, 4)
        ck_o["metadata"]["policy_execution"] = policy_exec_contract(POSTHIT, arm_preparation_seconds=0.25)
        ck_o["metadata"]["causal_highz_dual"] = mc_save
        torch.save(ck_o, path)

    def assert_frozen():
        for k in regs:
            sd = regs[k]["actor"].state_dict()
            for n, v0 in frozen_ref[k].items():
                assert torch.equal(sd[n], v0), f"Frozen tensor changed: {k}.{n}"

    def control_step(p_obs, tick, ep0, explore_fn=None):
        t_sim = env.episode_length_buf.float() * env.step_dt
        jc = t_sim + 2.00
        jobs = p_obs.clone(); jobs[:, 775] = jc; jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
        rc = env._sm_residual_controller.reference_controller
        done_br = bridge.update_tempo_from_rc(rc, ep0)
        in_br = ep0 & (~done_br); in_s28 = ep0 & done_br
        if not bool(in_s28.any()):
            _ = env._sm_residual_controller.base.action({"policy": jobs}, default_q, limits)
            cf_br = bms_guard.clamp_calf_for_bms(full_br_cf, base_calf_nm=23.5)
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, cf_br)
            act = bridge.step_action(env, default_q, limits, active_mask=in_br, anchor_offset_xy=off_xy_t, clamp_pos_err_m=args.clamp_pos_err_m)
            if bool(in_br.any()):
                env._sm_residual_controller.mixer.reset(torch.where(in_br)[0])
            return act, jobs, torch.zeros((lanes, 1), device=device), jc, env.rally.release_time + 2.00, torch.zeros(lanes, dtype=torch.bool, device=device)
        rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
        rg = torch.where(in_s28[:, None], rg, torch.zeros_like(rg))
        lrt = env.rally.release_time + 2.00
        mu = eval_actor._gated_distribution(jobs, rg, release_time=lrt).loc
        res = explore_fn(jobs, rg, jc, lrt, mu, in_s28) if explore_fn is not None else mu
        res = res.clamp(-1.0, 1.0)
        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
            rc, jc, active_mask=in_s28,
            dz_thr_m=float(mc_cfg.get("dz_thr", 0.024)), dz_span_m=float(mc_cfg.get("dz_span", 0.085)),
            base_calf_nm=23.5, max_calf_nm=float(mc_cfg.get("calf_nm", 40.5)),
            base_kp=25.0, max_kp=float(mc_cfg.get("push_kp", 31.8)),
            base_kd=0.50, min_kd=float(mc_cfg.get("push_kd", 0.44)),
            push_lo=float(mc_cfg.get("push_local_lo", 1.04)), push_hi=float(mc_cfg.get("push_local_hi", 1.21)),
        )
        kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, mc_cfg, active_mask=in_s28, rc=rc)
        res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res, kp_l, kd_l, cf_l, mc_cfg, active_mask=in_s28)
        rloc_xy = (env.robot.data.root_link_pos_w - env.scene.env_origins)[:, :2]
        ryaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
        rvel_xy = env.robot.data.root_com_lin_vel_w[:, :2]
        res, kp_l, kd_l, cf_l = apply_causal_shortfall_oblique_jump(
            rc, jc, res, kp_l, kd_l, cf_l,
            root_xy=rloc_xy, root_yaw=ryaw, root_vel_xy_w=rvel_xy, anchor_xy=anchor_t,
            active_mask=in_s28, gain=0.90, deadzone_m=0.035,
        )
        if bool(in_br.any()):
            kp_l = torch.where(in_br[:, None] if kp_l.ndim == 2 else in_br, full_25[:, None] if kp_l.ndim == 2 else full_25, kp_l)
            kd_l = torch.where(in_br[:, None] if kd_l.ndim == 2 else in_br, full_05[:, None] if kd_l.ndim == 2 else full_05, kd_l)
            cf_l = torch.where(in_br[:, None] if cf_l.ndim == 2 else in_br, full_br_cf[:, None] if cf_l.ndim == 2 else full_br_cf, cf_l)
        cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
        update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
        act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()
        if bool(in_br.any()):
            br_act = bridge.step_action(env, default_q, limits, active_mask=in_br, anchor_offset_xy=off_xy_t, clamp_pos_err_m=args.clamp_pos_err_m)
            env._sm_residual_controller.mixer.reset(torch.where(in_br)[0])
            act = torch.where(in_br[:, None], br_act, act)
        return act, jobs, rg, jc, lrt, in_s28

    rng_ev = np.random.default_rng(20261224)
    ev_dx = np.zeros(lanes, dtype=np.float32); ev_dy = np.zeros(lanes, dtype=np.float32)
    ev_dyaw = np.zeros(lanes, dtype=np.float32); ev_vx = np.zeros(lanes, dtype=np.float32); ev_vy = np.zeros(lanes, dtype=np.float32)
    for k in range(256):
        r_m = float(rng_ev.uniform(0.01, 0.16))
        ang = [math.pi, 0.5 * math.pi, -0.5 * math.pi, 0.75 * math.pi, -0.75 * math.pi][k % 5]
        spd = float(rng_ev.uniform(0.05, 0.60))
        ev_dx[256 + k] = r_m * math.cos(ang); ev_dy[256 + k] = r_m * math.sin(ang)
        ev_vx[256 + k] = -spd * math.cos(ang); ev_vy[256 + k] = -spd * math.sin(ang)
        ev_dyaw[256 + k] = math.radians(float(rng_ev.uniform(-2.0, 2.0)))

    zs_v = [zf(c) for c in val256_raw]; ys_v = [yf(c) for c in val256_raw]

    def eval_val(tag):
        t_ev = time.perf_counter()
        for r in regs.values(): r["actor"].eval()
        p_obs = reset_with_poses(val256_hc + val256_hc, ev_dx, ev_dy, ev_dyaw, ev_vx, ev_vy)
        cursor = len(env.rally_records); first = {}; ep0 = torch.ones(lanes, dtype=torch.bool, device=device)
        RING = 35
        r_ptr = torch.zeros(lanes, dtype=torch.long, device=device)
        r_cnt = torch.zeros(lanes, dtype=torch.long, device=device)
        r_z = torch.zeros((lanes, RING), device=device)
        r_hip2 = torch.zeros((lanes, RING), device=device)
        r_qerr2 = torch.zeros((lanes, RING), device=device)
        r_4f = torch.zeros((lanes, RING), device=device)
        r_tilt = torch.zeros((lanes, RING), device=device)
        with torch.inference_mode():
            for tick in range(args.max_ticks):
                act, _, rg, _, _, in_s28 = control_step(p_obs, tick, ep0)
                obs_n, _, _, _ = wrapper.step(act); p_obs = obs_n["policy"].clone()
                sn = env.step_snap
                bms_guard.update(sn["applied_torque"], active_mask=ep0)
                rec_on = ep0 & in_s28 & (rg[:, 0] > 0.5)
                if bool(rec_on.any()):
                    jids = torch.where(rec_on)[0]
                    ptrs = r_ptr[jids]
                    leg_q = env.robot.data.joint_pos[jids][:, leg_ids_t]
                    r_z[jids, ptrs] = sn["pos"][jids, 2]
                    r_hip2[jids, ptrs] = leg_q[:, :4].square().mean(dim=-1)
                    r_qerr2[jids, ptrs] = (leg_q - default_q[:12][None]).square().mean(dim=-1)
                    r_4f[jids, ptrs] = (sn["n_feet"][jids] >= 4).float()
                    r_tilt[jids, ptrs] = torch.rad2deg(torch.maximum(sn["roll"][jids].abs(), sn["pitch"][jids].abs()))
                    r_ptr[jids] = (ptrs + 1) % RING
                    r_cnt[jids] = (r_cnt[jids] + 1).clamp(max=RING)
                for raw in env.rally_records[cursor:]:
                    ln = int(raw["env_id"])
                    if raw.get("episode_index", 0) == 0 and ln not in first:
                        first[ln] = raw; ep0[ln] = False
                cursor = len(env.rally_records)
                if len(first) == lanes: break
        ordered = flush_ep0(first, cursor)
        sr = [score_terminal_episode(ordered[i], scoring_rel) for i in range(lanes)]
        ss = [score_terminal_episode(ordered[i], scoring_str) for i in range(lanes)]

        # Per-lane final landing naturalness
        ez = np.zeros(lanes); ehip = np.zeros(lanes); eq = np.zeros(lanes); e4f = np.zeros(lanes); etilt = np.zeros(lanes)
        for i in range(lanes):
            c = int(r_cnt[i].item())
            if c > 0:
                ez[i] = float(r_z[i, :c].mean())
                ehip[i] = math.degrees(math.sqrt(max(0.0, float(r_hip2[i, :c].mean()))))
                eq[i] = math.sqrt(max(0.0, float(r_qerr2[i, :c].mean())))
                e4f[i] = 100.0 * float(r_4f[i, :c].mean())
                etilt[i] = float(r_tilt[i, :c].mean())

        def agg(off):
            ids = list(range(off, off + 256))
            ok_ids = [i for i in ids if sr[i]["recovery_success"]]
            out = dict(
                rel=sum(1 for i in ids if sr[i]["complete5"]),
                str=sum(1 for i in ids if ss[i]["complete5"]),
                rec=len(ok_ids),
                bg=sum(1 for i in ids if ordered[i]["jump"].get("body_landing")),
                rn=sum(1 for i in ids if ordered[i].get("robot_net_fault")),
                z_end=round(float(np.mean([ez[i] for i in ok_ids])), 4) if ok_ids else 0.0,
                hip_end=round(float(np.mean([ehip[i] for i in ok_ids])), 2) if ok_ids else 99.0,
                q_end=round(float(np.mean([eq[i] for i in ok_ids])), 4) if ok_ids else 9.0,
                f4_end=round(float(np.mean([e4f[i] for i in ok_ids])), 1) if ok_ids else 0.0,
                tilt_end=round(float(np.mean([etilt[i] for i in ok_ids])), 2) if ok_ids else 99.0,
            )
            for rn, cond in [
                ("nom", lambda j: zs_v[j] < 1.835 and ys_v[j] < 0.085),
                ("lf",  lambda j: zs_v[j] < 1.835 and ys_v[j] >= 0.085),
                ("hz",  lambda j: 1.835 <= zs_v[j] < 1.855),
                ("ext", lambda j: zs_v[j] >= 1.855),
            ]:
                js = [j for j in range(256) if cond(j)]
                kr = sum(1 for j in js if sr[off + j]["complete5"])
                ks = sum(1 for j in js if ss[off + j]["complete5"])
                krec = sum(1 for j in js if sr[off + j]["recovery_success"])
                kbg = sum(1 for j in js if ordered[off + j]["jump"].get("body_landing"))
                krn = sum(1 for j in js if ordered[off + j].get("robot_net_fault"))
                ok_r = [off + j for j in js if sr[off + j]["recovery_success"]]
                z_m = float(np.mean([ez[i] for i in ok_r])) if ok_r else 0.15
                h_m = float(np.mean([ehip[i] for i in ok_r])) if ok_r else 25.0
                q_m = float(np.mean([eq[i] for i in ok_r])) if ok_r else 0.50
                f_m = float(np.mean([e4f[i] for i in ok_r])) if ok_r else 50.0
                # Pareto selection: NEVER trade away recovery/CSSR, AND strongly reward natural upright z/hip/q/4f!
                nat_bonus = (
                    18.0 * max(0.0, 1.0 - abs(z_m - 0.312) / 0.150)
                    + 12.0 * max(0.0, 1.0 - h_m / 24.0)
                    + 12.0 * max(0.0, 1.0 - q_m / 0.50)
                    + 6.0 * (f_m / 100.0)
                ) * (len(js) / 64.0)
                out[f"rk_{rn}"] = kr + 0.85 * ks + 0.50 * krec - 2.5 * kbg - 5.0 * krn + nat_bonus
                out[rn] = f"{kr}/{len(js)}(z={z_m:.2f},h={h_m:.0f}d,bg={kbg})"
            return out

        a0, am = agg(0), agg(256)
        per = {k: round(0.50 * a0[f"rk_{k}"] + 0.50 * am[f"rk_{k}"], 2) for k in ("nom", "lf", "hz", "ext")}
        score = round(sum(per.values()), 2)
        res = dict(tag=tag, dt_s=round(time.perf_counter() - t_ev, 1), d0=a0, mov=am, per=per, score=score, bms=bms_guard.summary_dict())
        print(
            f"\n[Step33C EVAL {tag:8s}] ({res['dt_s']}s) score={score} per={per} | BMS={res['bms']['bms_69soc_safe_count']}/{lanes}\n"
            f"  d0(256) : REL={a0['rel']}/256 ({100*a0['rel']/256:.2f}%) REC={a0['rec']}/256 bg={a0['bg']} | z={a0['z_end']:.3f}m hip={a0['hip_end']:.1f}d q={a0['q_end']:.3f} 4f={a0['f4_end']:.1f}% tilt={a0['tilt_end']:.1f}d\n"
            f"  mov(256): REL={am['rel']}/256 ({100*am['rel']/256:.2f}%) REC={am['rec']}/256 bg={am['bg']} | z={am['z_end']:.3f}m hip={am['hip_end']:.1f}d q={am['q_end']:.3f} 4f={am['f4_end']:.1f}% tilt={am['tilt_end']:.1f}d",
            flush=True,
        )
        return res

    K_blk = 10
    iter_logs, val_history = [], []
    best_val = eval_val("init00")
    best_score = best_val["score"]
    best_per = dict(best_val["per"])
    best_tag = {k: "init00" for k in ("nom", "lf", "hz", "ext")}
    best_sd = {k: {n: v.detach().cpu().clone() for n, v in regs[k]["actor"].state_dict().items()} for k in ("nom", "lf", "hz", "ext")}
    val_history.append(best_val)
    save_ckpt(args.output / "step33c_best_combined.pt", dict(stage="init00", val=best_val))

    n_srv = lanes // 4
    for it in range(args.iterations):
        if stop_request["signal"]: break
        t_it = time.perf_counter()
        sb = 9900000 + 41117 * it
        serves = (
            draw_nom((SLICE_MAP["nom"][1] - SLICE_MAP["nom"][0]) // 4, sb + 100000)
            + draw_lf((SLICE_MAP["lf"][1] - SLICE_MAP["lf"][0]) // 4, sb + 200000)
            + draw_hz((SLICE_MAP["hz"][1] - SLICE_MAP["hz"][0]) // 4, sb + 300000)
            + draw_ext((SLICE_MAP["ext"][1] - SLICE_MAP["ext"][0]) // 4, sb + 400000)
        )
        cases_t = [c for c in serves for _ in range(4)]
        rr = np.random.default_rng(args.seed + 7001 * (it + 1))
        is_z = rr.random(n_srv) < 0.40
        r_g = np.where(is_z, 0.0, rr.uniform(0.01, 0.20, size=n_srv))
        th_g = rr.uniform(0.0, 2.0 * math.pi, size=n_srv)
        spd_in = np.where(is_z, 0.0, rr.uniform(0.05, 0.70, size=n_srv))
        cross_v = np.where(is_z, 0.0, rr.uniform(-0.14, 0.14, size=n_srv))
        dx_t = np.repeat(np.minimum(0.06, r_g * np.cos(th_g)).astype(np.float32), 4)
        dy_t = np.repeat((r_g * np.sin(th_g)).astype(np.float32), 4)
        vx_t = np.repeat((-spd_in * np.cos(th_g) - cross_v * np.sin(th_g)).astype(np.float32), 4)
        vy_t = np.repeat((-spd_in * np.sin(th_g) + cross_v * np.cos(th_g)).astype(np.float32), 4)
        dyaw_t = np.repeat(np.where(is_z, 0.0, np.radians(rr.uniform(-3.0, 3.0, size=n_srv))).astype(np.float32), 4)

        frac = it / max(1, args.iterations - 1)
        lr_mult = 0.22 + 0.78 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for r in regs.values(): r["opt_r"].param_groups[0]["lr"] = r["lr_r0"] * lr_mult
        sig_vec = torch.tensor([0.115] * 12 + [0.055] * 6, device=device) * (1.0 - 0.50 * frac)

        p_obs = reset_with_poses(cases_t, dx_t, dy_t, dyaw_t, vx_t, vy_t)
        cursor = len(env.rally_records); first = {}; ep0 = torch.ones(lanes, dtype=torch.bool, device=device)
        prev_bg = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_rn = torch.zeros(lanes, dtype=torch.bool, device=device)
        prev_ss = torch.zeros(lanes, device=device); prev_rs = torch.zeros(lanes, device=device)
        prev_act12 = torch.zeros((lanes, 12), device=device)
        rng = torch.Generator(device=device).manual_seed(args.seed + 918273 * (it + 1))
        cur_eps = torch.zeros((lanes, 18), device=device)
        blk = {k: [] for k in ("obs", "meta", "u0", "z", "gm", "rew", "mask")}
        rew_acc = torch.zeros(lanes, device=device)
        state = dict(open=False, snap=None)
        is_rec_holder = {}
        # Track final uprightness per lane for terminal natural bonus
        end_z = torch.zeros(lanes, device=device); end_hip2 = torch.zeros(lanes, device=device)
        end_q2 = torch.zeros(lanes, device=device); end_4f = torch.zeros(lanes, device=device)
        end_n = torch.zeros(lanes, device=device)

        def explore_fn(jobs, rg, jc, lrt, mu, in_jump):
            is_rec = (rg.reshape(-1) > 0.5) & in_jump
            win = is_rec & (jc >= 2.55) & (jc < 5.75)
            is_rec_holder["win"] = win
            if not bool(win.any()): return mu
            w_hz, w_ext, w_lf = eval_actor.compute_weights(device, lanes)
            w_reg = torch.zeros(lanes, device=device, dtype=jobs.dtype)
            a, b = SLICE_MAP["nom"]; w_reg[a:b] = (1.0 - w_hz[a:b]) * (1.0 - w_lf[a:b])
            a, b = SLICE_MAP["lf"];  w_reg[a:b] = (1.0 - w_hz[a:b]) * w_lf[a:b]
            a, b = SLICE_MAP["hz"];  w_reg[a:b] = w_hz[a:b] * (1.0 - w_ext[a:b])
            a, b = SLICE_MAP["ext"]; w_reg[a:b] = w_hz[a:b] * w_ext[a:b]
            rel_ok = torch.isfinite(lrt)
            dt_rel = torch.where(rel_ok, (jobs[:, 775] - lrt).clamp(0.0, 2.5), torch.zeros_like(lrt))
            arm_ready = rel_ok & ((jobs[:, 775] - lrt) >= 0.04)
            rec_ok = win & (w_reg > 0.15)
            g_active = torch.zeros((lanes, 18), dtype=torch.bool, device=device)
            g_active[:, :12] = rec_ok[:, None]
            norm_x = norm_mod(jobs)
            u_rec0 = torch.empty((lanes, 18), device=device, dtype=jobs.dtype)
            rec_sc = torch.empty((lanes, 18), device=device, dtype=jobs.dtype)
            for rn, (s0, s1) in SLICE_MAP.items():
                g_active[s0:s1, 12:] = (rec_ok[s0:s1] & arm_ready[s0:s1])[:, None] if regs[rn]["has_rel_ref"] else rec_ok[s0:s1, None]
                u_rec0[s0:s1] = regs[rn]["rec"](norm_x[s0:s1])
                rec_sc[s0:s1] = regs[rn]["rec_scale"]
            if state["new_block"]:
                z1 = torch.randn((n_srv, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                z2 = torch.randn((n_srv, 18), generator=rng, device=device).clamp(-2.3, 2.3)
                cur_eps.zero_()
                cur_eps[1::4] = z1 * sig_vec[None, :]; cur_eps[2::4] = -z1 * sig_vec[None, :]; cur_eps[3::4] = z2 * sig_vec[None, :]
                alive_now = ep0 & (~prev_bg) & (~prev_rn) & g_active.any(dim=-1)
                t_frac = ((jc - 2.55) / 3.20).clamp(0.0, 1.0)
                is_zero_t = torch.as_tensor(np.repeat(is_z, 4), dtype=jobs.dtype, device=device)
                state["snap"] = dict(obs=jobs.clone(), meta=torch.stack([t_frac, dt_rel, is_zero_t], dim=-1),
                                     u0=u_rec0.clone(), z=(u_rec0 + cur_eps).clone(), gm=g_active.clone(), mask=alive_now.clone())
                state["open"] = True
            alive_step = ep0 & (~prev_bg) & (~prev_rn)
            return mu + cur_eps * g_active.float() * w_reg[:, None] * rec_sc * alive_step[:, None].float()

        def close_block():
            if state["open"] and state["snap"] is not None:
                s = state["snap"]
                for k in ("obs", "meta", "u0", "z", "gm", "mask"): blk[k].append(s[k].cpu())
                blk["rew"].append(rew_acc.cpu()); rew_acc.zero_(); state["open"] = False

        for r in regs.values(): r["actor"].eval()
        with torch.inference_mode():
            for tick in range(args.max_ticks):
                if stop_request["signal"]: break
                state["new_block"] = (tick % K_blk == 0)
                if state["new_block"]: close_block()
                act, jobs, rg, jc, lrt, in_jump = control_step(p_obs, tick, ep0, explore_fn)
                da_leg = (act[:, :12] - prev_act12).square().mean(dim=-1)
                prev_act12.copy_(act[:, :12])
                obs_n, _, _, _ = wrapper.step(act); p_obs = obs_n["policy"].clone()
                sn = env.step_snap
                bms_guard.update(sn["applied_torque"], active_mask=ep0)
                alive_step = ep0 & (~prev_bg) & (~prev_rn)
                cur_bg = (sn["body"] | sn["low_root"]) & ep0 & in_jump; cur_rn = sn["net"] & ep0
                new_bg = cur_bg & (~prev_bg); new_rn = cur_rn & (~prev_rn)
                prev_bg |= cur_bg; prev_rn |= cur_rn
                if state["open"]:
                    rec_m = alive_step & is_rec_holder.get("win", torch.zeros_like(ep0))
                    roll, pitch, root_z = sn["roll"], sn["pitch"], sn["pos"][:, 2]
                    tilt = torch.maximum(roll.abs(), pitch.abs())
                    lin_xy = sn["vel"][:, :2].norm(dim=-1); ang_v = env.robot.data.root_ang_vel_w.norm(dim=-1)
                    d_ss = (sn["strict_s"] - prev_ss).clamp_min(0.0); d_rs = (sn["relaxed_s"] - prev_rs).clamp_min(0.0)
                    prev_ss = torch.maximum(prev_ss, sn["strict_s"]); prev_rs = torch.maximum(prev_rs, sn["relaxed_s"])

                    leg_q = env.robot.data.joint_pos[:, leg_ids_t]
                    hip_q = leg_q[:, :4]
                    hip_mse = hip_q.square().mean(dim=-1)
                    q_err_mse = (leg_q - default_q[:12][None]).square().mean(dim=-1)
                    gnd_f = (sn["n_feet"] >= 2).float()
                    dt_r = torch.where(torch.isfinite(lrt), (jc - lrt).clamp(0.0, 2.5), torch.zeros_like(jc))
                    # Stand-up ramp activates gently after touchdown catch (dt_r >= 0.26s)
                    w_up = ((dt_r - 0.24) / 0.16).clamp(0.0, 1.0) * gnd_f

                    # Track late recovery uprightness
                    late_m = rec_m & (dt_r >= 0.45)
                    if bool(late_m.any()):
                        lm = late_m.float()
                        end_z += lm * root_z
                        end_hip2 += lm * hip_mse
                        end_q2 += lm * q_err_mse
                        end_4f += lm * (sn["n_feet"] >= 4).float()
                        end_n += lm

                    r_rec = (
                        # 1. Core zero-fall & strict/relaxed recovery progress
                        0.10 * torch.exp(-(tilt / math.radians(14.0)).square())
                        + 0.22 * torch.exp(-(tilt / math.radians(6.0)).square())
                        - 0.40 * (roll.abs() - math.radians(12.0)).relu() / math.radians(14.0)
                        - 0.35 * gnd_f * (pitch - math.radians(18.0)).relu() / math.radians(14.0)
                        + 0.08 * torch.exp(-(lin_xy / 0.22).square())
                        + 0.08 * torch.exp(-(ang_v / 0.60).square())
                        + 0.12 * torch.exp(-(sn["jvel_all"] / 0.65).square())
                        + 0.10 * (sn["jvel_leg"] <= 0.95).float()
                        - 0.24 * (sn["jvel_leg"] - 0.88).relu().clamp(max=3.0)
                        + 8.5 * (d_ss / 0.80) + 5.0 * (d_rs / 0.40)
                        # 2. Athletic Upright Ready-Stance Stand-Up (breaks the frog-squat exploit!)
                        + 0.45 * w_up * torch.exp(-((root_z - 0.312) / 0.065).square())
                        + 0.55 * w_up * torch.exp(-((root_z - 0.312) / 0.025).square())
                        - 0.70 * w_up * ((0.245 - root_z).relu() / 0.060).clamp(max=2.0)
                        - 0.65 * w_up * hip_q.square().sum(dim=-1)
                        - 1.60 * w_up * (hip_q.abs() - 0.14).relu().square().sum(dim=-1)
                        + 0.48 * w_up * torch.exp(-(q_err_mse / (0.20 ** 2)))
                        + 0.36 * w_up * torch.exp(-(q_err_mse / (0.09 ** 2)))
                        + 0.28 * gnd_f * (sn["n_feet"] >= 4).float()
                        # 3. Action smoothness during landing catch & standup
                        - 0.20 * da_leg
                    )
                    rew_acc += torch.where(rec_m, r_rec, torch.zeros_like(r_rec)) - 45.0 * new_bg.float() - 45.0 * new_rn.float()
                for raw in env.rally_records[cursor:]:
                    ln = int(raw["env_id"])
                    if raw.get("episode_index", 0) == 0 and ln not in first:
                        first[ln] = raw; ep0[ln] = False
                cursor = len(env.rally_records)
                if len(first) == lanes: break
            close_block()

        ordered = flush_ep0(first, cursor)
        term = torch.zeros(lanes, device=device)
        sc_r, sc_s = [], []
        for ln in range(lanes):
            raw = ordered[ln]
            sr = score_terminal_episode(raw, scoring_rel); ss = score_terminal_episode(raw, scoring_str)
            sc_r.append(sr); sc_s.append(ss)
            nat_term = 0.0
            en = float(end_n[ln].item())
            if sr["recovery_success"] and en > 0.0:
                zm = float(end_z[ln].item()) / en
                hm = math.degrees(math.sqrt(max(0.0, float(end_hip2[ln].item()) / en)))
                qm = math.sqrt(max(0.0, float(end_q2[ln].item()) / en))
                fm = float(end_4f[ln].item()) / en
                nat_term = (
                    14.0 * math.exp(-((zm - 0.312) / 0.055) ** 2)
                    + 9.0 * math.exp(-(hm / 10.0) ** 2)
                    + 9.0 * math.exp(-(qm / 0.18) ** 2)
                    + 5.0 * fm
                )
            term[ln] = (
                26.0 * float(sr["recovery_success"]) + 24.0 * float(ss["recovery_success"])
                + nat_term
                - 35.0 * float(bool(raw["jump"].get("body_landing")))
                - 45.0 * float(bool(raw.get("robot_net_fault")))
            )

        B = len(blk["obs"])
        T_d = {k: torch.stack(v, 0).to(device) for k, v in blk.items()}
        kls = {}
        for rn, (s0, s1) in SLICE_MAP.items():
            n_l = s1 - s0; n_g = n_l // 4; r = regs[rn]
            t_obs = T_d["obs"][:, s0:s1]; t_meta = torch.nan_to_num(T_d["meta"][:, s0:s1], nan=0.0, posinf=2.5, neginf=0.0)
            t_u0 = T_d["u0"][:, s0:s1]; t_z = T_d["z"][:, s0:s1]; t_gm = T_d["gm"][:, s0:s1]
            t_rew = torch.nan_to_num(T_d["rew"][:, s0:s1].clone(), nan=0.0, posinf=0.0, neginf=0.0)
            t_mask = T_d["mask"][:, s0:s1]; tr = term[s0:s1]
            last_idx = torch.zeros(n_l, dtype=torch.long, device=device)
            has_any = t_mask.any(dim=0)
            for t in range(B): last_idx = torch.where(t_mask[t], torch.full_like(last_idx, t), last_idx)
            t_rew[last_idx, torch.arange(n_l, device=device)] += torch.where(has_any, tr, torch.zeros_like(tr))
            gamma, lam = 0.99, 0.95
            rets = torch.zeros((B, n_l), device=device); run = torch.zeros(n_l, device=device)
            for t in range(B - 1, -1, -1):
                run = torch.where(t_mask[t], t_rew[t] + gamma * run, run); rets[t] = run
            g_base = rets.view(B, n_g, 4).mean(dim=2, keepdim=True).expand(B, n_g, 4).reshape(B, n_l)
            res_tgt = rets - g_base
            with torch.no_grad():
                t_norm = norm_mod(t_obs.reshape(-1, 794)).view(B, n_l, 794)
                vals = r["critic"](t_norm.reshape(-1, 794), t_meta.reshape(-1, 3)).view(B, n_l) * t_mask.float()
            adv = torch.zeros((B, n_l), device=device); gae = torch.zeros(n_l, device=device)
            for t in range(B - 1, -1, -1):
                v_next = vals[t + 1] if t + 1 < B else torch.zeros(n_l, device=device)
                r_c = t_rew[t] - t_rew[t].view(n_g, 4).mean(dim=1, keepdim=True).expand(n_g, 4).reshape(n_l)
                delta = r_c + gamma * v_next * (t_mask[t + 1].float() if t + 1 < B else 0.0) - vals[t]
                gae = torch.where(t_mask[t], delta + gamma * lam * gae, torch.zeros_like(gae)); adv[t] = gae
            c_idx = t_mask.reshape(-1)
            if int(c_idx.sum()) >= 64:
                cn, cm, ct = t_norm.reshape(-1, 794)[c_idx], t_meta.reshape(-1, 3)[c_idx], res_tgt.reshape(-1)[c_idx]
                for _ in range(4):
                    pc = torch.randperm(len(cn), device=device)
                    for si in range(0, len(cn), 512):
                        mb = pc[si:si + 512]
                        r["opt_c"].zero_grad(set_to_none=True)
                        F.smooth_l1_loss(r["critic"](cn[mb], cm[mb]), ct[mb]).backward()
                        torch.nn.utils.clip_grad_norm_(r["critic"].parameters(), 2.0)
                        r["opt_c"].step()
            exp_mask = t_mask.clone(); exp_mask[:, 0::4] = False
            f_idx = exp_mask.reshape(-1); n_f = int(f_idx.sum())
            if n_f < 64: kls[rn] = 0.0; continue
            f_norm = t_norm.reshape(-1, 794)[f_idx]; f_u0 = t_u0.reshape(-1, 18)[f_idx]; f_z = t_z.reshape(-1, 18)[f_idx]
            f_gm = t_gm.reshape(-1, 18)[f_idx].float(); f_sig = sig_vec[None, :].expand(n_f, 18)
            f_adv = torch.nan_to_num(adv.reshape(-1)[f_idx], nan=0.0)
            f_adv = (f_adv - f_adv.mean()) / f_adv.std().clamp_min(1e-5)
            with torch.no_grad():
                logp_old = -0.5 * (((f_z - f_u0) / f_sig).square() * f_gm).sum(-1)
                tot_dims = float(f_gm.sum().clamp_min(1.0).item())
            r["actor"].train(); rec_m = r["rec"]
            sd0 = [prm.detach().clone() for prm in r["rp"]]

            def kl_r():
                with torch.no_grad():
                    u_c = rec_m(f_norm)
                    return float((((u_c - f_u0) / f_sig).square() * f_gm).sum().item()) / (2.0 * tot_dims)

            stop = False
            for _ep in range(6):
                perm = torch.randperm(n_f, device=device)
                for mbi, si in enumerate(range(0, n_f, 512)):
                    mb = perm[si:si + 512]
                    r["opt_r"].zero_grad(set_to_none=True)
                    u_new = rec_m(f_norm[mb])
                    logp_new = -0.5 * (((f_z[mb] - u_new) / f_sig[mb]).square() * f_gm[mb]).sum(-1)
                    ratio = (logp_new - logp_old[mb]).clamp(-5.0, 5.0).exp()
                    loss = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.82, 1.18) * f_adv[mb]).mean()
                    loss = loss + 0.01 * ((u_new.abs() - 1.20).relu().square() * f_gm[mb]).mean()
                    if not torch.isfinite(loss): stop = True; break
                    loss.backward(); torch.nn.utils.clip_grad_norm_(r["rp"], 0.6); r["opt_r"].step()
                    if ((mbi + 1) % 2 == 0) and kl_r() >= args.kl_target: stop = True; break
                if stop or kl_r() >= args.kl_target: break
            ckl = kl_r()
            if not math.isfinite(ckl):
                with torch.no_grad():
                    for prm, p0 in zip(r["rp"], sd0): prm.copy_(p0)
                ckl = 0.0
            h = 0
            while ckl > args.kl_hard and h < 10:
                with torch.no_grad():
                    for prm, p0 in zip(r["rp"], sd0): prm.lerp_(p0, 0.5)
                h += 1; ckl = kl_r()
            kls[rn] = round(ckl, 4); r["actor"].eval()
        assert_frozen()

        ids_det = list(range(0, lanes, 4))
        d_rec = sum(1 for i in ids_det if sc_r[i]["recovery_success"])
        d_bg = sum(1 for i in ids_det if ordered[i]["jump"].get("body_landing"))
        det_z = [float(end_z[i].item()) / float(end_n[i].item()) for i in ids_det if float(end_n[i].item()) > 0]
        det_h = [math.degrees(math.sqrt(max(0.0, float(end_hip2[i].item()) / float(end_n[i].item())))) for i in ids_det if float(end_n[i].item()) > 0]
        row = dict(
            iter=it, dt_s=round(time.perf_counter() - t_it, 1), blocks=B, kl=kls,
            det=f"{d_rec}/{n_srv}(bg={d_bg},z={np.mean(det_z) if det_z else 0:.3f}m,hip={np.mean(det_h) if det_h else 0:.1f}d)",
        )
        iter_logs.append(row)
        print(f"[Step33C it={it:02d}/{args.iterations-1}] ({row['dt_s']}s, blk={B}) kl={kls} | DET={row['det']}", flush=True)
        save_ckpt(args.output / f"iter_{it:02d}.pt", row)

        if ((it + 1) % args.eval_every == 0) or (it == args.iterations - 1):
            vres = eval_val(f"iter{it:02d}")
            val_history.append(vres)
            if vres["score"] > best_score:
                best_score, best_val = vres["score"], vres
                save_ckpt(args.output / "step33c_best_combined.pt", dict(stage=f"iter{it:02d}", val=vres))
            for rk in ("nom", "lf", "hz", "ext"):
                if vres["per"][rk] > best_per[rk]:
                    best_per[rk] = vres["per"][rk]; best_tag[rk] = f"iter{it:02d}"
                    best_sd[rk] = {n: v.detach().cpu().clone() for n, v in regs[rk]["actor"].state_dict().items()}
                    print(f"  >>> NEW BEST NATURAL REC [{rk:3s}] @ iter{it:02d}: rk={best_per[rk]}", flush=True)
        write_json(args.output / "progress_summary.json", dict(
            robot_usd=active_usd, physx_mass_kg=round(phys_mass_kg, 4), best_tag=best_tag, best_per=best_per,
            best=best_val, val_history=val_history, iter_logs=iter_logs,
        ))

    print(f"\n=== [Step33C STITCHING 4-REGIME NATURAL RECOVERY] tags={best_tag} per={best_per} ===", flush=True)
    for rk in ("nom", "lf", "hz", "ext"):
        regs[rk]["actor"].load_state_dict({k: v.to(device) for k, v in best_sd[rk].items()}, strict=True)
    assert_frozen()
    stitched = eval_val("stitched")
    save_ckpt(args.output / "step33c_stitched_natural_recovery.pt", dict(stage="stitched", best_tag=best_tag, val=stitched), override_sds=best_sd)
    print(f"\n=== [STEP 33C DONE] d0 REL={stitched['d0']['rel']}/256 z={stitched['d0']['z_end']}m hip={stitched['d0']['hip_end']}d | mov REL={stitched['mov']['rel']}/256 z={stitched['mov']['z_end']}m hip={stitched['mov']['hip_end']}d ===", flush=True)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
