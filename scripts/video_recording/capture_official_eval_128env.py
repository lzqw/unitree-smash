#!/usr/bin/env python3
"""Stage 1: Run exact official INDEPENDENT512 batch_0 evaluation (Isaac Lab 5.1)
and capture 50 Hz full-body + joint + shuttle trajectories and live relaxed-success
telemetry for Stage 2 headed Isaac Sim 6.0.1 128-env RTX rendering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SUPERMIMIC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
if str(SUPERMIMIC_ROOT) not in sys.path:
    sys.path.insert(0, str(SUPERMIMIC_ROOT))
if str(SUPERMIMIC_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(SUPERMIMIC_ROOT / "scripts"))


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def log_vram(tag: str) -> None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,power.draw",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        print(f"[STAGE1 VRAM:{tag}] {out}", flush=True)
    except Exception:
        pass


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/iter_02.pt"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/autodrive/LZQW/video/official_eval_128env_ppo_run03_iter02_20261129/eval_data"),
    )
    parser.add_argument("--independent-panel-batch", type=int, default=0, choices=range(4))
    parser.add_argument("--g07-execution-root", type=Path, default=Path("/home/autodrive/LZQW/unitree_smash"))
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--physics-device", default="cuda:0")
    parser.add_argument("--stride", type=int, default=2, help="Control tick capture stride (2 -> 50 Hz)")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    log_vram("START")

    app = AppLauncher(args, fast_shutdown=False).app
    stop_request = {"signal": None}

    def request_stop(signum, frame):
        stop_request["signal"] = signal.Signals(signum).name

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    env = None
    try:
        import numpy as np
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        from quadsmash.rl.supermimic_independent_panel import panel_batch
        from quadsmash.rl.supermimic_native_metrics import summarize_native_episodes
        from quadsmash.rl.supermimic_policy_execution_v1 import POSTHIT, policy_forward, resolve_contract
        from quadsmash.rl.supermimic_task_contract import (
            make_task_cfg,
            require_resume_contract,
            resolve_task_contract,
            validate_sweep_contract,
            zero_panel_reset_noise,
        )
        from quadsmash.rl.supermimic_terminal_scoring import (
            approach_ball_scoring_protocol,
            relaxed_scoring_protocol,
            score_terminal_episode,
        )
        from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
        from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
        from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1

        class EvaluationEnv(SuperMimicEnvV1, FrozenPanelEnv):
            """Exact official evaluation environment."""

        torch.manual_seed(args.seed)
        trained = torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=False,
            mmap=zipfile.is_zipfile(args.checkpoint),
        )
        if trained.get("algorithm") != "supermimic_v1":
            raise ValueError("Expected SuperMimic checkpoint")
        init_meta = trained["metadata"]["init_policy_checkpoint"]
        source_path = Path(init_meta["path"])
        execution_root = args.g07_execution_root or Path(init_meta["g07_execution_root"])
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != init_meta["sha256"]:
            raise ValueError("Initialization source changed")

        source = torch.load(source_path, map_location="cpu", weights_only=False)
        contract, protocol, _, receipt = resolve_task_contract(
            source, source_path, execution_root=execution_root, root=execution_root
        )
        scoring_protocol = dict(protocol, _root=str(execution_root))
        stored = trained.get("metadata", {}).get("task_contract", {})
        if "relaxed_scoring" in stored:
            contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
        if "approach_ball_scoring" in stored:
            contract = dict(contract, approach_ball_scoring=approach_ball_scoring_protocol())
        require_resume_contract(trained, contract)
        # Exact --recovery-full-tail contract
        contract.pop("approach_ball_scoring", None)
        contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
        scoring_protocol["approach_ball_scoring"] = None
        scoring_protocol["relaxed_scoring"] = contract["relaxed_scoring"]

        cases, panel_identity = panel_batch(
            args.independent_panel_batch, contract["protocol_sha256"], args.seed
        )
        lanes = len(cases)
        cfg = make_task_cfg(lanes, contract, protocol, receipt, execution_root=execution_root)
        cfg.seed = args.seed
        cfg.sim.device = args.physics_device
        validate_sweep_contract(cfg, contract, None)
        noise = zero_panel_reset_noise(lanes, args.seed)

        env = EvaluationEnv(
            cfg,
            cases=cases,
            reset_noise=noise,
            residual_policy_checkpoint=source,
            g07_execution_root=execution_root,
            contact_flight_recovery=contract["contact_flight_recovery"],
            relaxed_protocol=contract["relaxed_scoring"],
            approach_ball_protocol=None,
            relaxed_survival_diagnostic=True,
        )
        wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
        obs, _ = wrapper.reset()
        log_vram("AFTER_ENV")

        actor, _ = load_ppo_initialized_actor(source_path, env.device)
        actor.load_state_dict(trained["actor"], strict=True)
        actor.eval()
        policy_execution, _ = resolve_contract(trained)
        if policy_execution["recovery_gate"] != POSTHIT:
            raise ValueError("Expected causal contact-and-release gate")
        if policy_execution.get("arm_preparation_seconds") is not None:
            actor.configure_approach_gate(policy_execution["arm_preparation_seconds"])

        # Storage buffers
        root_pos_list = []
        root_quat_list = []
        joint_pos_list = []
        body_pos_list = []
        body_quat_list = []
        shuttle_pos_list = []
        shuttle_quat_list = []
        relaxed_mask_list = []
        contact_mask_list = []
        ball_ok_mask_list = []
        recovery_mask_list = []
        body_ground_mask_list = []
        ep0_mask_list = []
        sim_times = []
        ticks_captured = []

        latched_success = np.zeros(lanes, dtype=bool)
        latched_contact = np.zeros(lanes, dtype=bool)
        latched_ball_ok = np.zeros(lanes, dtype=bool)
        latched_recovery = np.zeros(lanes, dtype=bool)
        latched_body_ground = np.zeros(lanes, dtype=bool)

        def snapshot(tick_val: int, sim_t: float):
            origins = env.scene.env_origins
            d = env.robot.data
            s = env.shuttle.data
            root_pos_list.append((d.root_pos_w - origins).detach().cpu().numpy().astype(np.float32))
            root_quat_list.append(d.root_quat_w.detach().cpu().numpy().astype(np.float32))
            joint_pos_list.append(d.joint_pos.detach().cpu().numpy().astype(np.float32))
            body_pos_list.append((d.body_link_pos_w - origins[:, None, :]).detach().cpu().numpy().astype(np.float32))
            body_quat_list.append(d.body_link_quat_w.detach().cpu().numpy().astype(np.float32))
            shuttle_pos_list.append((s.root_pos_w - origins).detach().cpu().numpy().astype(np.float32))
            shuttle_quat_list.append(s.root_quat_w.detach().cpu().numpy().astype(np.float32))
            relaxed_mask_list.append(latched_success.copy())
            contact_mask_list.append(latched_contact.copy())
            ball_ok_mask_list.append(latched_ball_ok.copy())
            recovery_mask_list.append(latched_recovery.copy())
            body_ground_mask_list.append(latched_body_ground.copy())
            ep0_mask_list.append((env.episode_index == 0).detach().cpu().numpy().astype(bool))
            sim_times.append(round(sim_t, 4))
            ticks_captured.append(int(tick_val))

        # Capture tick 0 initial state
        snapshot(0, 0.0)

        first = {}
        cursor = 0
        start_wall = time.perf_counter()

        with torch.inference_mode():
            for tick in range(800):
                if stop_request["signal"] is not None:
                    raise InterruptedError(f"Stopped by signal {stop_request['signal']}")
                before = obs["policy"]
                action = policy_forward(
                    actor, before, env.rally, mode=policy_execution["recovery_gate"], sample=False
                )[0].clamp(-1.0, 1.0)
                if not torch.isfinite(action).all():
                    raise FloatingPointError("Nonfinite evaluation action")

                obs, _, _, _ = wrapper.step(action)

                if not torch.isfinite(obs["policy"]).all():
                    raise FloatingPointError("Nonfinite evaluation observation")

                for record in env.rally_records[cursor:]:
                    lane = int(record["env_id"])
                    if lane not in first:
                        measured = score_terminal_episode(record, scoring_protocol)
                        if measured["episode_index"] != 0:
                            raise RuntimeError("Missing first episode")
                        measured["strict_run_s"] = record["contact_flight_recovery"]["recovery_s"]
                        measured["strict_physical_recovery"] = bool(
                            record["contact_flight_recovery"]["success"] and not record["jump"]["terminated"]
                        )
                        measured["robot_net_fault"] = bool(record["robot_net_fault"])
                        first[lane] = measured
                cursor = len(env.rally_records)

                # Update episode-0 live flags
                ep0 = (env.episode_index == 0).detach().cpu().numpy()
                live_succ = (env.relaxed_success_time >= 0.0).detach().cpu().numpy() & ep0
                faulted = (env.rally.faulted() | env.body_ground_seen).detach().cpu().numpy() & ep0
                latched_success |= live_succ
                latched_success &= ~faulted

                live_contact = (
                    (env.rally.legal_initial_contact & env.rally.string_hit & env.rally.airborne_string_hit)
                    .detach()
                    .cpu()
                    .numpy()
                    & ep0
                )
                live_rec = env.rally_recovery_success.detach().cpu().numpy() & ep0
                live_ball = (
                    (
                        env.rally.complete5(torch.ones_like(env.rally_recovery_success), env.minimum_outgoing_speed)
                        & env.rally.crossed_net
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    & ep0
                )
                live_bg = env.body_ground_seen.detach().cpu().numpy() & ep0

                latched_contact |= live_contact
                latched_recovery |= live_rec
                latched_ball_ok |= live_ball
                latched_body_ground |= live_bg

                for lane_id, m in first.items():
                    latched_success[lane_id] = bool(m["complete5"])
                    latched_contact[lane_id] = bool(m["qualified_airborne_string_contact"])
                    latched_ball_ok[lane_id] = bool(m["ball_side_complete_except_recovery"])
                    latched_recovery[lane_id] = bool(m["recovery_success"])
                    latched_body_ground[lane_id] = bool(m["body_ground_seen"])

                # Capture every stride ticks up through tick 798 (avoid post-reset teleport at tick 799)
                if tick < 799 and (((tick + 1) % args.stride == 0) or tick == 798):
                    snapshot(tick + 1, (tick + 1) * 0.01)

                if (tick + 1) % 50 == 0:
                    elapsed = time.perf_counter() - start_wall
                    eta = elapsed * (800 - (tick + 1)) / (tick + 1)
                    print(
                        f"[STAGE1] tick={tick + 1}/800 t={(tick + 1)*0.01:.2f}s | "
                        f"relaxed_ok={int(latched_success.sum())}/128 "
                        f"contact={int(latched_contact.sum())} ball={int(latched_ball_ok.sum())} "
                        f"rec={int(latched_recovery.sum())} bg={int(latched_body_ground.sum())} | "
                        f"elapsed={elapsed:.1f}s ETA={eta/60:.1f}m",
                        flush=True,
                    )

        if len(first) != lanes:
            raise RuntimeError(f"Only {len(first)}/{lanes} terminal records")

        rows = [dict(first[i], source_case_index=i, case_id=cases[i]["case_id"]) for i in range(lanes)]
        native_summary = summarize_native_episodes(rows)
        ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        strict_c5 = sum(1 for r in rows if (r.get("strict_observed") or {}).get("complete5"))
        relaxed_c5 = native_summary["complete5"]

        # Verify final frame relaxed_mask matches official complete5 100%
        final_official = np.array([bool(r["complete5"]) for r in rows], dtype=bool)
        mismatch_lanes = np.flatnonzero(relaxed_mask_list[-1] != final_official).tolist()
        if mismatch_lanes:
            print(f"[STAGE1] Note: adjusting final frame mask for {len(mismatch_lanes)} tick-799 lanes: {mismatch_lanes}", flush=True)
            relaxed_mask_list[-1] = final_official.copy()

        traj_path = args.output / "rollout_128env.npz"
        np.savez_compressed(
            traj_path,
            root_pos_local=np.stack(root_pos_list, axis=0),
            root_quat_w=np.stack(root_quat_list, axis=0),
            joint_pos=np.stack(joint_pos_list, axis=0),
            body_pos_local=np.stack(body_pos_list, axis=0),
            body_quat_w=np.stack(body_quat_list, axis=0),
            shuttle_pos_local=np.stack(shuttle_pos_list, axis=0),
            shuttle_quat_w=np.stack(shuttle_quat_list, axis=0),
            relaxed_success_mask=np.stack(relaxed_mask_list, axis=0),
            contact_mask=np.stack(contact_mask_list, axis=0),
            ball_ok_mask=np.stack(ball_ok_mask_list, axis=0),
            recovery_mask=np.stack(recovery_mask_list, axis=0),
            body_ground_mask=np.stack(body_ground_mask_list, axis=0),
            ep0_mask=np.stack(ep0_mask_list, axis=0),
            sim_times=np.asarray(sim_times, dtype=np.float32),
            ticks=np.asarray(ticks_captured, dtype=np.int32),
            joint_names=np.asarray(list(env.robot.joint_names)),
            body_names=np.asarray(list(env.robot.body_names)),
        )

        metrics = dict(
            checkpoint=str(args.checkpoint),
            checkpoint_sha256=ckpt_sha,
            panel="INDEPENDENT512",
            batch=args.independent_panel_batch,
            panel_identity=panel_identity,
            seed=args.seed,
            num_envs=lanes,
            fps=100.0 / args.stride,
            frames=len(sim_times),
            elapsed_s=time.perf_counter() - start_wall,
            relaxed_complete5=relaxed_c5,
            relaxed_complete5_rate=relaxed_c5 / lanes,
            strict_complete5=strict_c5,
            strict_complete5_rate=strict_c5 / lanes,
            qualified_airborne_string_contact=native_summary["qualified_airborne_string_contact"],
            ball_side_complete_except_recovery=sum(r["ball_side_complete_except_recovery"] for r in rows),
            recovery_success=native_summary["conditional_recovery_count"],
            body_ground_seen=sum(r["body_ground_seen"] for r in rows),
            numerical_failures=sum(r["numerical_failures"] for r in rows),
            mismatch_lanes_tick798_vs_799=mismatch_lanes,
            trajectory_npz=str(traj_path),
            native_episode_metrics=native_summary,
        )
        write_json(args.output / "episodes_summary.json", rows)
        write_json(args.output / "metrics.json", metrics)
        print(
            f"[STAGE1] COMPLETE! Relaxed complete5 = {relaxed_c5}/128 ({relaxed_c5/lanes:.1%}), "
            f"Strict complete5 = {strict_c5}/128 ({strict_c5/lanes:.1%}), "
            f"numerical_failures = {metrics['numerical_failures']}, saved {traj_path}",
            flush=True,
        )
        log_vram("DONE")
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            app.close()
        except Exception:
            pass
        os._exit(0)


if __name__ == "__main__":
    main()
