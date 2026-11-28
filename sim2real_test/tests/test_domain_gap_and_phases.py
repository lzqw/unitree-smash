"""Unit tests for Sim-to-Real domain-gap perturbations, delay buffers, and phase segmentation."""
from __future__ import annotations

import numpy as np
import torch

from sim2real_test.domain_gap import (
    FRAME_DIM,
    LatencyDelayBuffer,
    Sim2RealProfile,
    Sim2RealSensorPerturber,
    classify_episode_phases,
    default_sim2real_profiles,
)


def test_default_profiles_include_nominal_and_combined():
    profiles = {p.name: p for p in default_sim2real_profiles()}
    assert "nominal" in profiles
    assert "real_combined_sim2real" in profiles
    assert profiles["nominal"].is_nominal() is True
    assert profiles["real_combined_sim2real"].is_nominal() is False


def test_latency_delay_buffer_fifo_ordering():
    buf = LatencyDelayBuffer(delay_ticks=2)
    t0 = torch.tensor([[1.0]])
    t1 = torch.tensor([[2.0]])
    t2 = torch.tensor([[3.0]])
    t3 = torch.tensor([[4.0]])
    # Initial preload holds first sample for delay_ticks
    assert buf.push_and_pop(t0).item() == 1.0
    assert buf.push_and_pop(t1).item() == 1.0
    assert buf.push_and_pop(t2).item() == 1.0
    assert buf.push_and_pop(t3).item() == 2.0


def test_sensor_perturber_preserves_nominal_and_masks_unlaunched_ball():
    clean = torch.zeros((2, 794), dtype=torch.float32)
    clean[:, 6:9] = torch.tensor([0.0, 0.0, -1.0])
    # Ball not present (index 67 == 0)
    nom = Sim2RealSensorPerturber(Sim2RealProfile("nom", "n", "n"), 2, torch.device("cpu"))
    assert torch.equal(nom.perturb(clean), clean)

    noisy_prof = Sim2RealProfile(
        "noisy",
        "noisy",
        "noisy",
        imu_gravity_noise=0.05,
        ball_pos_noise_m=0.1,
        leg_joint_pos_noise_rad=0.01,
    )
    pert = Sim2RealSensorPerturber(noisy_prof, 2, torch.device("cpu"), seed=42)
    out0 = pert.perturb(clean)
    # Unlaunched ball observation must stay zero (no phantom ball noise)
    assert torch.all(out0[:, 61:64] == 0.0)
    # Gravity vector stays normalized to unit length
    assert torch.allclose(out0[:, 6:9].norm(dim=-1), torch.ones(2), atol=1e-5)

    # Next tick shifts noisy frame 0 into history slot 1 (69:138)
    out1 = pert.perturb(clean)
    assert torch.allclose(out1[:, FRAME_DIM : 2 * FRAME_DIM], out0[:, :FRAME_DIM])


def test_classify_episode_phases_full_cycle():
    t = np.linspace(0.0, 8.0, 801)
    z = np.full_like(t, 0.32)
    feet = np.full(len(t), 4, dtype=np.int64)
    r_spd = np.full_like(t, 0.2)
    hit = np.zeros(len(t), dtype=bool)
    gate = np.zeros(len(t), dtype=bool)
    body = np.zeros(len(t), dtype=bool)

    # Jump: t in [2.6, 3.0], peak Z=0.70m, hit at t=2.72s
    air_mask = (t >= 2.60) & (t <= 3.00)
    feet[air_mask] = 0
    z[air_mask] = 0.70
    r_spd[(t >= 2.65) & (t <= 2.80)] = 6.5
    hit[t >= 2.72] = True
    gate[t >= 2.73] = True

    info = classify_episode_phases(t, z, feet, r_spd, hit, gate, body)
    assert info["phase_verdicts"]["jump_up"] is True
    assert info["phase_verdicts"]["racket_swing_hit"] is True
    assert info["phase_verdicts"]["landing_no_body_contact"] is True
    assert "STABLE_RECOVERY" in info["frame_labels_en"]
    assert "AIRBORNE_SWING" in info["frame_labels_en"]
    assert "LANDING_ABSORB" in info["frame_labels_en"]
