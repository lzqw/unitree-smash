"""CPU verification tests for pretrained checkpoint discovery and causal policy runtime."""
from __future__ import annotations

import torch

from sim2real_test.checkpoint_registry import (
    build_provenance_record,
    discover_pretrained_presets,
    resolve_preset,
)
from sim2real_test.policy_runtime import (
    Sim2RealPolicyRuntime,
    benchmark_realtime_latency,
    load_pretrained_policy_bundle,
)


def test_discover_pretrained_presets_and_provenance():
    presets = discover_pretrained_presets()
    assert "ppo01_full_cycle" in presets
    assert "dyna_weaktail_plus_h8d" in presets
    assert "native_g07_frozen" in presets

    preset = resolve_preset("ppo01_full_cycle")
    prov = build_provenance_record(preset)
    assert prov["training_performed"] is False
    assert len(prov["g07_base_policy"]["sha256"]) == 64
    assert len(prov["recovery_checkpoint"]["sha256"]) == 64


def test_load_ppo01_and_composed_approach_recovery_on_cpu():
    for preset_name in ("ppo01_full_cycle", "dyna_weaktail_plus_h8d"):
        preset = resolve_preset(preset_name)
        bundle = load_pretrained_policy_bundle(preset, device="cpu")
        assert bundle.actor is not None
        assert bundle.policy_execution["recovery_gate"] == "causal-contact-release-recovery-v1"

        runtime = Sim2RealPolicyRuntime(bundle, num_envs=2, attach_g07_executor=False)
        # Use in-distribution normalized mean observation so actions are unsaturated.
        obs = bundle.actor.actor.normalizer._mean.detach().reshape(1, -1).repeat(2, 1)
        obs[:, 775] = 2.75
        rally = {
            "had_contact": torch.tensor([False, True]),
            "released": torch.tensor([False, True]),
            "release_time": torch.tensor([-1.0, 2.68]),
        }
        req = runtime.compute_residual_request(obs, rally)
        assert req.shape == (2, 18)
        assert torch.isfinite(req).all()
        assert (req.abs() <= 1.0 + 1e-6).all()
        # Lane 0 (approach) and lane 1 (recovery gate ON) must emit distinct commands.
        assert not torch.allclose(req[0], req[1], atol=1e-5)


def test_cpu_realtime_100hz_latency_benchmark():
    preset = resolve_preset("ppo01_full_cycle")
    bundle = load_pretrained_policy_bundle(preset, device="cpu")
    bench = benchmark_realtime_latency(bundle, warmup_iters=5, measure_iters=40, budget_ms=10.0)
    assert bench["p99_ms"] > 0.0
    assert bench["realtime_100hz_ready"] is True


def test_full_g07_executor_and_hardware_dry_run_on_cpu():
    preset = resolve_preset("ppo01_full_cycle")
    bundle = load_pretrained_policy_bundle(preset, device="cpu")
    runtime = Sim2RealPolicyRuntime(bundle, num_envs=1, attach_g07_executor=True)

    obs = bundle.actor.actor.normalizer._mean.detach().reshape(1, -1).clone()
    obs[:, 775] = 2.75
    default_q = torch.zeros(18, dtype=torch.float32)
    limits = torch.stack((-torch.full((18,), 2.5), torch.full((18,), 2.5)), dim=-1)
    rally = {
        "had_contact": torch.tensor([True]),
        "released": torch.tensor([True]),
        "release_time": torch.tensor([2.68]),
    }
    pkt, q18 = runtime.step_hardware_dry_run(
        tick=275,
        time_s=2.75,
        obs_policy_1x794=obs,
        rally_state=rally,
        default_joint_pos=default_q,
        joint_limits=limits,
        phase_name="RECOVERY",
    )
    assert q18.shape == (18,)
    assert len(pkt.go2_q_sdk_rad) == 12
    assert len(pkt.piper_q_sdk_mdeg) == 6
    assert pkt.recovery_gate_active is True
