"""Unit tests for P0-4 zero-regression gated residual `ready_pos_xy` repositioning head."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_EXP_ROOT = Path(__file__).resolve().parents[2]
if str(_EXP_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT.parent))

from eth_normal_hit.next_l41.ready_pos_residual import (
    GatedReadyPosActor,
    RESIDUAL_OBS_DIM,
    ReadyPosResidualHead,
    build_residual_obs_from_actor_obs_torch,
    compute_reposition_gate_np,
    compute_reposition_gate_torch,
)


class _DummyFrozenActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(104, 18)

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.lin(obs))


def test_reposition_gate_strictly_zero_in_active_hit_window():
    # Active ball within [-0.15 s, +1.05 s] -> gate MUST be strictly 0.0 (bit-for-bit zero hitting regression!)
    t_vals = torch.tensor([-0.15, -0.05, 0.0, 0.25, 0.50, 1.05], dtype=torch.float32)
    tv = torch.ones_like(t_vals)
    g = compute_reposition_gate_torch(tv, t_vals)
    assert torch.all(g == 0.0), f"Expected strictly 0 gate in active hit window, got {g}"
    for t in (-0.15, -0.05, 0.0, 0.25, 0.50, 1.05):
        assert compute_reposition_gate_np(True, t) == 0.0

    # Post-hit <= -0.25 s, far pre-hit >= 1.25 s, or target_valid == 0 -> gate == 1.0
    assert float(compute_reposition_gate_torch(torch.tensor([1.0]), torch.tensor([-0.30]))[0]) == 1.0
    assert float(compute_reposition_gate_torch(torch.tensor([1.0]), torch.tensor([1.40]))[0]) == 1.0
    assert float(compute_reposition_gate_torch(torch.tensor([0.0]), torch.tensor([0.10]))[0]) == 1.0
    assert compute_reposition_gate_np(False, 0.10) == 1.0


def test_zero_init_and_zero_regression_on_hitting():
    torch.manual_seed(0)
    base = _DummyFrozenActor()
    head = ReadyPosResidualHead()
    wrap = GatedReadyPosActor(base, head)

    obs = torch.randn(16, 104)
    obs[:, 102] = 0.35   # active approach
    obs[:, 103] = 1.0    # target_valid = 1
    b_xy = torch.zeros(16, 2)
    b_yaw = torch.zeros(16)
    r_xy = torch.tensor([[0.50, 0.58]] * 16)

    # Zero-init matches base identically even when gate=1
    base_out = base.act_deterministic(obs)
    out_init = wrap.act_deterministic(obs, b_xy, b_yaw, r_xy, target_valid=torch.zeros(16))
    assert torch.equal(base_out, out_init)

    # Perturb residual head weights -> STILL bit-for-bit identical during active hit window!
    with torch.no_grad():
        head.out.weight.fill_(0.5)
        head.out.bias.fill_(0.2)
    out_active = wrap.act_deterministic(obs, b_xy, b_yaw, r_xy)
    assert torch.equal(base_out, out_active), "Non-zero leak into active hit window!"

    # Outside active window (idle): leg dims change, arm dims [12:18] STILL bit-for-bit identical!
    out_idle = wrap.act_deterministic(obs, b_xy, b_yaw, r_xy, target_valid=torch.zeros(16))
    assert torch.equal(base_out[:, 12:], out_idle[:, 12:]), "Arm dims must NEVER be touched by leg residual head!"
    assert not torch.equal(base_out[:, :12], out_idle[:, :12]), "Leg dims must respond when gate=1!"


def test_body_frame_residual_obs_rotation():
    obs = torch.zeros(2, 104)
    b_xy = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    b_yaw = torch.tensor([0.0, np.pi / 2.0], dtype=torch.float32)
    r_xy = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    r_obs = build_residual_obs_from_actor_obs_torch(obs, b_xy, b_yaw, r_xy)
    assert r_obs.shape == (2, RESIDUAL_OBS_DIM)
    # In both cases, target is 1.0 m straight ahead in body frame!
    assert torch.allclose(r_obs[:, 45:47], torch.tensor([[1.0, 0.0], [1.0, 0.0]]), atol=1e-5)
    assert torch.allclose(r_obs[:, 47], torch.tensor([1.0, 1.0]), atol=1e-5)
