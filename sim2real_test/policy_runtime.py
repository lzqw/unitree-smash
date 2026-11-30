"""Causal pretrained policy runtime for Sim-to-Real testing and deployment dry-runs.

Loads existing pretrained weights (G07 native executor + SuperMimic Recovery head +
optional Approach head composition) with zero training, executes the exact causal
recovery latch, benchmarks 100 Hz real-time inference latency, and produces
hardware-ready Go2 SDK2 + PiPER S-V1.9-0 command packets.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any
import zipfile

import numpy as np
import torch

from quadsmash.control.g07_shared_target_residual_v1 import make_g07_residual_controller
from quadsmash.rl.supermimic_policy_execution_v1 import (
    LEGACY,
    POSTHIT,
    policy_forward,
    resolve_contract,
)
from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor

from .checkpoint_registry import PolicyPreset, build_provenance_record
from .hardware_contract import RealRobotCommandPacket, build_hardware_packet


@dataclass
class LoadedPolicyBundle:
    """In-memory pretrained actor + native G07 residual source + execution contract."""

    preset: PolicyPreset
    provenance: dict[str, Any]
    source_checkpoint: dict[str, Any]
    actor: torch.nn.Module | None
    policy_execution: dict[str, Any]
    execution_provenance: str
    device: torch.device


def load_pretrained_policy_bundle(
    preset: PolicyPreset,
    device: str | torch.device = "cpu",
) -> LoadedPolicyBundle:
    """Load pretrained weights from disk (zero training) and validate contracts."""
    dev = torch.device(device)
    provenance = build_provenance_record(preset)
    source = torch.load(preset.g07_base_policy, map_location="cpu", weights_only=False)

    if preset.recovery_checkpoint is None and preset.approach_checkpoint is None:
        policy_execution, exec_prov = resolve_contract(None)
        return LoadedPolicyBundle(
            preset=preset,
            provenance=provenance,
            source_checkpoint=source,
            actor=None,
            policy_execution=policy_execution,
            execution_provenance=exec_prov,
            device=dev,
        )

    primary_path = preset.recovery_checkpoint or preset.approach_checkpoint
    assert primary_path is not None
    primary = torch.load(
        primary_path,
        map_location="cpu",
        weights_only=False,
        mmap=zipfile.is_zipfile(primary_path),
    )
    if primary.get("algorithm") != "supermimic_v1":
        raise ValueError(f"Expected algorithm='supermimic_v1' in {primary_path}, got {primary.get('algorithm')!r}")

    actor, _ = load_ppo_initialized_actor(preset.g07_base_policy, dev)
    actor.load_state_dict(primary["actor"], strict=True)
    policy_execution, exec_prov = resolve_contract(primary)

    # Optional headless composition: swap only the Approach head from a specialized Approach checkpoint.
    if preset.recovery_checkpoint is not None and preset.approach_checkpoint is not None:
        companion = torch.load(
            preset.approach_checkpoint,
            map_location="cpu",
            weights_only=False,
            mmap=zipfile.is_zipfile(preset.approach_checkpoint),
        )
        if companion.get("algorithm") != "supermimic_v1":
            raise ValueError(f"Expected algorithm='supermimic_v1' in companion {preset.approach_checkpoint}")
        comp_exec, _ = resolve_contract(companion)
        if comp_exec != policy_execution:
            raise ValueError(
                f"Execution contract mismatch between recovery ({policy_execution}) and approach ({comp_exec})"
            )
        approach_sd = {
            key.removeprefix("actor.approach."): val
            for key, val in companion["actor"].items()
            if key.startswith("actor.approach.")
        }
        if not approach_sd:
            raise ValueError(f"Companion checkpoint has no actor.approach.* weights: {preset.approach_checkpoint}")
        actor.actor.approach.load_state_dict(approach_sd, strict=True)
        exec_prov = (
            f"{exec_prov} + composed approach head ({preset.approach_checkpoint.name}) "
            f"onto recovery checkpoint ({preset.recovery_checkpoint.name})"
        )

    arm_prep = policy_execution.get("arm_preparation_seconds")
    if arm_prep is not None:
        actor.configure_approach_gate(arm_prep)

    # Sanity check: ensure every loaded tensor is finite.
    for name, tensor in actor.state_dict().items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite parameter detected in loaded actor: {name}")

    actor.eval()
    return LoadedPolicyBundle(
        preset=preset,
        provenance=provenance,
        source_checkpoint=source,
        actor=actor,
        policy_execution=policy_execution,
        execution_provenance=exec_prov,
        device=dev,
    )


class Sim2RealPolicyRuntime:
    """Standalone 100 Hz causal deployment runtime wrapping pretrained policy + G07 executor."""

    def __init__(
        self,
        bundle: LoadedPolicyBundle,
        *,
        num_envs: int = 1,
        attach_g07_executor: bool = True,
    ):
        self.bundle = bundle
        self.num_envs = int(num_envs)
        self.device = bundle.device
        self.executor = None
        if attach_g07_executor:
            self.executor = make_g07_residual_controller(
                bundle.source_checkpoint,
                self.num_envs,
                self.device,
                execution_root=bundle.preset.execution_root,
            )
            self.executor.reset()

    def reset(self, ids=None) -> None:
        if self.executor is not None:
            self.executor.reset(ids)

    @torch.inference_mode()
    def compute_residual_request(
        self,
        obs_policy: torch.Tensor,
        rally_state: Any,
    ) -> torch.Tensor:
        """Compute deterministic 18D normalized residual request in [-1, 1]."""
        if self.bundle.actor is None:
            if self.executor is None:
                raise RuntimeError("Native G07 baseline requires attach_g07_executor=True")
            return self.executor.actor(obs_policy).clamp(-1.0, 1.0)

        mode = self.bundle.policy_execution["recovery_gate"]
        request = policy_forward(
            self.bundle.actor,
            obs_policy,
            rally_state,
            mode=mode,
            sample=False,
        )[0]
        return request.clamp(-1.0, 1.0)

    @torch.inference_mode()
    def compute_joint_targets(
        self,
        obs_policy: torch.Tensor,
        rally_state: Any,
        default_joint_pos: torch.Tensor,
        joint_limits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full causal pipeline: residual request -> G07 mixer -> 18D absolute joint targets (rad)."""
        if self.executor is None:
            raise RuntimeError("G07 executor is not attached")
        residual = self.compute_residual_request(obs_policy, rally_state)
        final_action = self.executor.apply_residual(
            {"policy": obs_policy},
            residual,
            default_joint_pos,
            joint_limits,
        )
        joint_targets = joint_limits[:, 0] + 0.5 * (final_action + 1.0) * (joint_limits[:, 1] - joint_limits[:, 0])
        return residual, final_action, joint_targets

    @torch.inference_mode()
    def step_hardware_dry_run(
        self,
        tick: int,
        time_s: float,
        obs_policy_1x794: torch.Tensor,
        rally_state: dict[str, torch.Tensor],
        default_joint_pos: torch.Tensor,
        joint_limits: torch.Tensor,
        prev_target_q_18: np.ndarray | None = None,
        phase_name: str = "PREPARE",
    ) -> tuple[RealRobotCommandPacket, np.ndarray]:
        """Execute one real-time deployment step and serialize Go2 + PiPER hardware packet."""
        _, _, targets = self.compute_joint_targets(
            obs_policy_1x794,
            rally_state,
            default_joint_pos,
            joint_limits,
        )
        q18 = targets[0].detach().cpu().numpy().astype(np.float64)
        gate_on = bool((rally_state["had_contact"][0] > 0.5) and (rally_state["released"][0] > 0.5))
        packet = build_hardware_packet(
            tick=tick,
            time_s=time_s,
            target_q_18=q18,
            joint_limits_18x2=joint_limits.detach().cpu().numpy(),
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_name,
            recovery_gate_active=gate_on,
        )
        return packet, q18


@torch.inference_mode()
def benchmark_realtime_latency(
    bundle: LoadedPolicyBundle,
    *,
    warmup_iters: int = 20,
    measure_iters: int = 200,
    budget_ms: float = 10.0,
    cpu_threads: int = 1,
) -> dict[str, Any]:
    """Measure single-robot policy inference latency vs 100 Hz (10 ms) real-time budget.

    Uses single-threaded CPU execution (``cpu_threads=1``) when benchmarking on CPU to
    match real-time onboard robot deployment and avoid OpenMP thread-pool contention
    on batch-1 MLPs.
    """
    dev = bundle.device
    prev_threads = torch.get_num_threads()
    if dev.type == "cpu" and cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
    try:
        if bundle.actor is not None and hasattr(bundle.actor.actor, "normalizer"):
            obs = bundle.actor.actor.normalizer._mean.detach().to(dev).reshape(1, -1).clone()
        else:
            obs = torch.zeros((1, 794), dtype=torch.float32, device=dev)
        obs[:, 775] = 2.75  # representative post-launch clock
        rally_pre = {
            "had_contact": torch.zeros(1, dtype=torch.bool, device=dev),
            "released": torch.zeros(1, dtype=torch.bool, device=dev),
            "release_time": torch.full((1,), -1.0, dtype=torch.float32, device=dev),
        }
        rally_post = {
            "had_contact": torch.ones(1, dtype=torch.bool, device=dev),
            "released": torch.ones(1, dtype=torch.bool, device=dev),
            "release_time": torch.full((1,), 2.68, dtype=torch.float32, device=dev),
        }

        runtime = Sim2RealPolicyRuntime(bundle, num_envs=1, attach_g07_executor=False)
        for i in range(warmup_iters):
            runtime.compute_residual_request(obs, rally_post if i % 2 else rally_pre)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        latencies_ms: list[float] = []
        for i in range(measure_iters):
            t0 = time.perf_counter()
            out = runtime.compute_residual_request(obs, rally_post if i % 2 else rally_pre)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if out.shape != (1, 18) or not torch.isfinite(out).all():
                raise RuntimeError("Invalid policy output during latency benchmark")
    finally:
        if dev.type == "cpu" and cpu_threads > 0:
            torch.set_num_threads(prev_threads)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    p99 = float(np.percentile(arr, 99))
    return {
        "device": str(dev),
        "cpu_threads": int(cpu_threads) if dev.type == "cpu" else None,
        "iterations": int(measure_iters),
        "budget_ms": float(budget_ms),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": p99,
        "max_ms": float(arr.max()),
        "realtime_100hz_ready": p99 < budget_ms,
    }
