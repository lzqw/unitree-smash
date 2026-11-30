#!/usr/bin/env python3
"""Multi-Candidate Paired Native 1600 Hz Isaac Lab PhysX Screen on Colab L4.

Runs exact unmodified SuperMimicEnvV1 + G07 controller + score_terminal_episode
on N disjoint dev128 cases across [PPO01 baseline, cand_1, cand_2, ...] in ONE
paired PhysX rollout (identical initial states, identical serves, 1600 Hz).
Optionally captures post-release 55D real PhysX transitions for Dyna Cycle 2 WM refit!
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/content/work/recovery_repo")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("/content/data/weights/ppo01_policy.pt"))
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--dev128", type=Path, default=Path("/content/data/specs/es_v3_heldout128.spec.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-cases", type=int, default=16, help="Number of dev128 cases per policy")
    parser.add_argument("--case-offset", type=int, default=0, help="Starting offset into dev128 cases")
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--physics-device", default="cpu")
    parser.add_argument("--save-transitions", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app_launcher = AppLauncher(args)
    _ = app_launcher.app

    try:
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
        from quadsmash.rl.supermimic_task_contract import resolve_task_contract, make_task_cfg, zero_panel_reset_noise
        from quadsmash.rl.supermimic_terminal_scoring import score_terminal_episode, relaxed_scoring_protocol
        from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract, policy_forward, recovery_gate
        from quadsmash.rl.supermimic_physical_loop_loading_v1 import RECOVERY_NAMES
        from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
        from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
        from quadsmash.tasks.stand.jump_env import PROTOCOL
        from quadsmash.tasks.stand.recovery_baseline_diagnostics import RecoveryBaselineDiagnostics

        class ScreenEnv(SuperMimicEnvV1, FrozenPanelEnv):
            diagnostic = None
            def _consume_jump_frame(self, frame):
                if self.diagnostic is None or frame <= self._jump_physics_frame or frame == 0:
                    return super()._consume_jump_frame(frame)
                prev_t = self.jump_clock.clone()
                prev_r = self.contact_recovery.stable_run.clone()
                super()._consume_jump_frame(frame)
                self.diagnostic.observe(self, prev_t, prev_r)
            def _reset_idx(self, ids):
                if self.diagnostic is None:
                    return super()._reset_idx(ids)
                ev = self.diagnostic.take(self, ids)
                off = len(self.rally_records)
                super()._reset_idx(ids)
                for row in self.rally_records[off:]:
                    row["recovery_baseline_diagnostic"] = ev[row["env_id"], row["episode_index"]]

        torch.manual_seed(args.seed)
        policy_paths = [args.baseline] + list(args.candidates)
        policy_names = ["ppo01_baseline"] + [p.stem for p in args.candidates]
        ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in policy_paths]
        base_ckpt = ckpts[0]

        for name, ck in zip(policy_names[1:], ckpts[1:]):
            changed = sorted(k for k in base_ckpt["actor"] if not torch.equal(base_ckpt["actor"][k], ck["actor"][k]))
            if not set(changed).issubset(set(RECOVERY_NAMES)):
                raise ValueError(f"{name} modified forbidden parameters: {set(changed) - set(RECOVERY_NAMES)}")
            print(f"[Screen] Verified {name}: ONLY {len(changed)} RECOVERY_NAMES changed", flush=True)

        init_meta = base_ckpt["metadata"]["init_policy_checkpoint"]
        source_path = Path(init_meta["path"])
        execution_root = init_meta.get("g07_execution_root")
        source = torch.load(source_path, map_location="cpu", weights_only=False)
        contract, protocol, _, receipt = resolve_task_contract(
            source, source_path, execution_root=execution_root, root=execution_root
        )
        contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
        scoring_protocol = dict(protocol, _root=str(execution_root or ROOT), relaxed_scoring=contract["relaxed_scoring"])

        dev_cases = json.loads(args.dev128.read_text())["cases"]
        stride = max(1, len(dev_cases) // args.n_cases)
        chosen = [dev_cases[(args.case_offset + i * stride) % len(dev_cases)] for i in range(args.n_cases)]
        N = args.n_cases
        M = len(policy_paths)
        cases = chosen * M
        lanes = N * M

        cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=execution_root)
        cfg.seed, cfg.sim.device = args.seed, args.physics_device
        noise = zero_panel_reset_noise(lanes, args.seed)
        env = ScreenEnv(
            cfg, cases=cases, reset_noise=noise,
            residual_policy_checkpoint=source, g07_execution_root=execution_root,
            contact_flight_recovery=contract["contact_flight_recovery"],
            relaxed_protocol=contract["relaxed_scoring"],
            relaxed_survival_diagnostic=True,
        )
        wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
        obs, _ = wrapper.reset()
        env.diagnostic = RecoveryBaselineDiagnostics(env, PROTOCOL["recovery"])

        policy_execution, _ = resolve_contract(base_ckpt)
        actors = []
        for ck in ckpts:
            act, _ = load_ppo_initialized_actor(source_path, env.device)
            act.load_state_dict(ck["actor"], strict=True)
            act.eval()
            if policy_execution.get("arm_preparation_seconds") is not None:
                act.configure_approach_gate(policy_execution["arm_preparation_seconds"])
            actors.append(act)

        first = {}
        cursor = 0
        t0 = time.time()
        trans_records = []

        mode = policy_execution["recovery_gate"]
        rally_keys = ("had_contact", "released", "release_time", "launched", "in_play", "ground_seen", "frame_hit", "string_hit")
        print(f"[Screen] Starting {lanes}-lane ({M} policies x {N} matched dev128 cases) 1600 Hz CPU PhysX (mode={mode})...", flush=True)
        with torch.inference_mode():
            for tick in range(800):
                before = obs["policy"]
                gate = recovery_gate(env.rally, before, mode=mode)
                acts = []
                for m_idx, act in enumerate(actors):
                    sl = slice(m_idx * N, (m_idx + 1) * N)
                    sub_rally = {k: getattr(env.rally, k)[sl] for k in rally_keys if hasattr(env.rally, k)}
                    acts.append(policy_forward(act, before[sl], sub_rally, mode=mode, sample=False)[0].clamp(-1., 1.))
                action = torch.cat(acts, dim=0)

                if args.save_transitions and tick >= 240 and bool(gate.any()):
                    d = env.robot.data
                    s = env.shuttle.data
                    phys55 = torch.cat((
                        d.root_pos_w - env.scene.env_origins,
                        d.root_quat_w,
                        d.root_link_lin_vel_w,
                        d.root_ang_vel_w,
                        d.joint_pos[:, env.joint_ids],
                        d.joint_vel[:, env.joint_ids],
                        s.root_pos_w - env.scene.env_origins,
                        s.root_lin_vel_w,
                    ), dim=-1)
                    obs_before = before.cpu().clone()
                    gate_before = gate.cpu().clone()
                    landed_before = env.landed_once.cpu().clone()
                    body_before = env.body_ground_seen.cpu().clone()
                    ep_before = env.episode_index.cpu().clone()
                else:
                    phys55 = None

                obs, _, done, _ = wrapper.step(action)

                if phys55 is not None:
                    d = env.robot.data
                    s = env.shuttle.data
                    phys55_next = torch.cat((
                        d.root_pos_w - env.scene.env_origins,
                        d.root_quat_w,
                        d.root_link_lin_vel_w,
                        d.root_ang_vel_w,
                        d.joint_pos[:, env.joint_ids],
                        d.joint_vel[:, env.joint_ids],
                        s.root_pos_w - env.scene.env_origins,
                        s.root_lin_vel_w,
                    ), dim=-1)
                    trans_records.append(dict(
                        tick=tick,
                        before=phys55.cpu().to(torch.float32),
                        after=phys55_next.cpu().to(torch.float32),
                        targets=env._sm_joint_targets.cpu().to(torch.float32).clone(),
                        action_req=action.cpu().to(torch.float32).clone(),
                        contacts=env.observed_foot_contact.cpu().to(torch.float32).clone(),
                        foot_force_z=env.feet_contact.data.net_forces_w[:, :, 2].cpu().to(torch.float32).clone(),
                        obs=obs_before.to(torch.float16),
                        gate=gate_before,
                        landed=landed_before,
                        body=body_before,
                        ep_idx=ep_before,
                        done=done.bool().cpu().clone(),
                    ))

                for rec in env.rally_records[cursor:]:
                    lane = int(rec["env_id"])
                    if lane not in first and rec["episode_index"] == 0:
                        m = score_terminal_episode(rec, scoring_protocol)
                        m["strict_run_s"] = rec["contact_flight_recovery"]["recovery_s"]
                        m["strict_physical_recovery"] = bool(
                            rec["contact_flight_recovery"]["success"] and not rec["jump"]["terminated"]
                        )
                        m["robot_net_fault"] = bool(rec["robot_net_fault"])
                        m["root_low"] = bool(rec["jump"]["terminated"] and not rec["body_ground_seen"] and not rec["robot_net_fault"])
                        diag = rec.get("recovery_baseline_diagnostic", {})
                        m["first_body_link"] = diag.get("first_body_ground_link") if isinstance(diag, dict) else None
                        first[lane] = m
                cursor = len(env.rally_records)

                if tick in (0, 19) or (tick + 1) % 40 == 0 or len(first) == lanes:
                    dt = time.time() - t0
                    print(f"[Screen] tick {tick+1:03d}/800 ({dt:.1f}s, {dt/(tick+1):.2f}s/tick) finished={len(first)}/{lanes}", flush=True)
                if len(first) == lanes:
                    break

        def agg(rows):
            q = [r for r in rows if r["qualified_airborne_string_contact"]]
            links = {}
            for r in q:
                if r["body_ground_seen"]:
                    lk = str(r.get("first_body_link"))
                    links[lk] = links.get(lk, 0) + 1
            return dict(
                n=len(rows),
                qstr=len(q),
                ball=sum(bool(r["ball_side_complete_except_recovery"]) for r in rows),
                net=sum(bool(r["robot_net_fault"]) for r in rows),
                body=sum(bool(r["body_ground_seen"]) for r in q),
                root_low=sum(bool(r["root_low"]) for r in q),
                relaxed=sum(bool(r["physical_recovery_success"]) for r in q),
                strict=sum(bool(r["strict_physical_recovery"]) for r in q),
                mean_run_s=round(sum(float(r["strict_run_s"]) for r in q) / max(1, len(q)), 3),
                body_links=links,
            )

        base_rows = [first[i] for i in range(N)]
        results = {"ppo01_baseline": agg(base_rows)}
        paired_flips = {}
        for m_idx, name in enumerate(policy_names[1:], 1):
            c_rows = [first[m_idx * N + i] for i in range(N)]
            results[name] = agg(c_rows)
            paired_flips[name] = dict(
                strict_gain=[i for i in range(N) if c_rows[i]["strict_physical_recovery"] and not base_rows[i]["strict_physical_recovery"]],
                strict_loss=[i for i in range(N) if base_rows[i]["strict_physical_recovery"] and not c_rows[i]["strict_physical_recovery"]],
                relaxed_gain=[i for i in range(N) if c_rows[i]["physical_recovery_success"] and not base_rows[i]["physical_recovery_success"]],
                relaxed_loss=[i for i in range(N) if base_rows[i]["physical_recovery_success"] and not c_rows[i]["physical_recovery_success"]],
                body_fixed=[i for i in range(N) if base_rows[i]["body_ground_seen"] and not c_rows[i]["body_ground_seen"]],
                body_added=[i for i in range(N) if c_rows[i]["body_ground_seen"] and not base_rows[i]["body_ground_seen"]],
                ball_diff=[i for i in range(N) if base_rows[i]["ball_side_complete_except_recovery"] != c_rows[i]["ball_side_complete_except_recovery"]],
            )

        summary = dict(
            elapsed_s=round(time.time() - t0, 1),
            n_cases=N,
            policies=policy_names,
            results=results,
            paired_flips=paired_flips,
            case_ids=[r["case_id"] for r in base_rows],
        )
        (args.output / "screen_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if args.save_transitions and trans_records:
            torch.save(dict(records=trans_records, origins=env.scene.env_origins.cpu(), policy_names=policy_names, n_cases=N), args.output / "physx_transitions.pt")
        print("\n=== MULTI-CANDIDATE PAIRED NATIVE 1600 Hz PHYSX SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)


if __name__ == "__main__":
    main()
