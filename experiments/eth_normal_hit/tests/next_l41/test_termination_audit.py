"""Offline CPU unit tests for `next_l41/termination_audit.py` (T02-v3: 22 pure-CPU cases).

Strictly isolated from Isaac Sim, GPU, and live models:
  - Runs under `CUDA_VISIBLE_DEVICES="" python -IB test_termination_audit.py --job ETH-20261215-T02-v3 --output <json>`.
  - Self-locates E (`experiments/eth_normal_hit`) from `__file__` and prepends `E.parent` to `sys.path`.
  - Preserves all 17 T02-v2 cases (incl. 48° binary64 2-ULP roundtrip, 24 exact nextafter post-wrap
    neighbors, action handoff, run binding) and adds 5 T02-v3 multi-suite / exposure / Wilson / overdue /
    last-tick-reset / strict-v3-CLI tests.
  - Exits non-zero on ANY failure (preventing GPU launch).
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any
from unittest.mock import patch

# Self-locate E and prepend E.parent so `python -IB` imports `eth_normal_hit.*` cleanly.
E_ROOT = Path(__file__).resolve().parents[2]
if E_ROOT.name != "eth_normal_hit":
    raise RuntimeError(f"Unexpected E_ROOT={E_ROOT}")
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

import numpy as np
import torch

from eth_normal_hit.next_l41 import termination_audit as audit
from eth_normal_hit.next_l41.termination_audit import (
    AuditRingBuffer,
    BIT_NAMES,
    JOB_ID_EXPECTED,
    OFFLINE_CASE_COUNT,
    OFFLINE_SCHEMA_EXPECTED,
    RING_CAPACITY,
    ShotAndEpisodeLedger,
    TerminationThresholds,
    bitmask_to_names,
    decode,
    determine_first_cause_from_prefix,
    dumps_strict_json,
    parse_strict_t02_args,
    summarize_causes,
    wilson_ci_95,
    wrap_to_pi_pure,
)

JOB_ID = JOB_ID_EXPECTED


def _quat_from_rpy_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float = 0.0) -> list[float]:
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _make_clean_snapshot(n: int = 1, dtype: torch.dtype = torch.float32) -> dict[str, Any]:
    pos = torch.tensor([[0.42, 0.0, 0.315]] * n, dtype=dtype)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n, dtype=dtype)
    vel = torch.zeros((n, 6), dtype=dtype)
    root_state = torch.cat((pos, quat, vel), dim=-1)
    q = torch.zeros((n, 18), dtype=dtype)
    g0 = torch.zeros((n, 13, 1, 3), dtype=dtype)
    g1 = torch.zeros((n, 7, 1, 3), dtype=dtype)
    g2 = torch.zeros((n, 2, 1, 3), dtype=dtype)
    ep_len = torch.full((n,), 10, dtype=torch.long)
    return {
        "root_pos_w": pos,
        "root_quat_w": quat,
        "root_state_w": root_state,
        "joint_pos": q,
        "ground_force_matrices_w": [g0, g1, g2],
        "episode_length_buf": ep_len,
    }


def _make_dummy_ring_frame(
    n: int,
    *,
    global_tick: int,
    ep_ids: list[int],
    ep_ticks: list[int],
    bitmask: list[int] | None = None,
    body_force_n: list[float] | None = None,
    sim_substep_offset: int = 0,
) -> dict[str, torch.Tensor]:
    bm = bitmask if bitmask is not None else [0] * n
    bf = body_force_n if body_force_n is not None else [0.0] * n
    return {
        "global_tick": torch.full((n,), global_tick, dtype=torch.long),
        "episode_id": torch.tensor(ep_ids, dtype=torch.long),
        "episode_tick": torch.tensor(ep_ticks, dtype=torch.long),
        "sim_substep_start": torch.full((n,), sim_substep_offset + (global_tick - 1) * 10 + 1, dtype=torch.long),
        "sim_substep_end": torch.full((n,), sim_substep_offset + global_tick * 10, dtype=torch.long),
        "action_seq": torch.full((n,), global_tick, dtype=torch.long),
        "bitmask": torch.tensor(bm, dtype=torch.long),
        "body_force_ungated": torch.tensor([v > 1.0 for v in bf], dtype=torch.bool),
        "timeout_flag": torch.zeros(n, dtype=torch.bool),
        "body_force_last_n": torch.tensor(bf, dtype=torch.float32),
        "body_force_substep_max_n": torch.tensor(bf, dtype=torch.float32),
        "body_force_impulse_ns": torch.tensor([v * 0.01 for v in bf], dtype=torch.float32),
        "body_force_exceed_substeps": torch.tensor([1 if v > 1.0 else 0 for v in bf], dtype=torch.long),
        "body_force_cont_exceed_ms": torch.tensor([1.0 if v > 1.0 else 0.0 for v in bf], dtype=torch.float32),
        "body_force_first_exceed_substep": torch.tensor([9 if v > 1.0 else -1 for v in bf], dtype=torch.long),
        "group_force_last_n": torch.zeros((n, 3), dtype=torch.float32),
        "group_force_max_n": torch.zeros((n, 3), dtype=torch.float32),
        "group_force_impulse_ns": torch.zeros((n, 3), dtype=torch.float32),
        "root_pos_w": torch.tensor([[0.42, 0.0, 0.315]] * n, dtype=torch.float32),
        "base_pos_court": torch.tensor([[0.42, 0.0, 0.315]] * n, dtype=torch.float32),
        "root_quat_w": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n, dtype=torch.float32),
        "roll_pitch_yaw_deg": torch.zeros((n, 3), dtype=torch.float32),
        "base_lin_vel_w": torch.zeros((n, 3), dtype=torch.float32),
        "base_ang_vel_w": torch.zeros((n, 3), dtype=torch.float32),
        "com_pos_w": torch.tensor([[0.42, 0.0, 0.315]] * n, dtype=torch.float32),
        "com_vel_w": torch.zeros((n, 3), dtype=torch.float32),
        "foot_contact": torch.ones((n, 4), dtype=torch.bool),
        "feet_force_last_n": torch.full((n, 4), 50.0, dtype=torch.float32),
        "feet_force_max_n": torch.full((n, 4), 50.0, dtype=torch.float32),
        "foot_z_w": torch.full((n, 4), 0.02, dtype=torch.float32),
        "q18": torch.zeros((n, 18), dtype=torch.float32),
        "qd18": torch.zeros((n, 18), dtype=torch.float32),
        "tau18": torch.zeros((n, 18), dtype=torch.float32),
        "act_raw18": torch.zeros((n, 18), dtype=torch.float32),
        "act_clipped18": torch.zeros((n, 18), dtype=torch.float32),
        "cmd_q18": torch.zeros((n, 18), dtype=torch.float32),
        "action_clip_count": torch.zeros(n, dtype=torch.long),
        "target_limit_clamp_count": torch.zeros(n, dtype=torch.long),
        "arm_current_signed_a": torch.zeros(n, dtype=torch.float32),
        "arm_current_abs_a": torch.zeros(n, dtype=torch.float32),
        "arm_current_pos_power_a": torch.zeros(n, dtype=torch.float32),
        "sum12_tau_nm": torch.full((n,), 40.0, dtype=torch.float32),
        "bms_cont_surge_s": torch.zeros(n, dtype=torch.float32),
        "slot_idx": torch.zeros(n, dtype=torch.long),
        "time_to_hit_s": torch.full((n,), 1.0, dtype=torch.float32),
        "target_pos": torch.tensor([[0.5, 0.0, 1.0]] * n, dtype=torch.float32),
        "target_zone_id": torch.ones(n, dtype=torch.long),
        "ee_pos_court": torch.tensor([[0.5, 0.0, 1.0]] * n, dtype=torch.float32),
        "hit_now": torch.zeros(n, dtype=torch.bool),
    }


def _valid_v3_argv() -> list[str]:
    return [
        "--job", JOB_ID,
        "--output-dir", str(E_ROOT / "runs/next_l41/T02" / JOB_ID),
        "--receipt", str(E_ROOT / "plan_20261215/done/ETH-20261215-T01-v1.done.json"),
        "--prior-receipt", str(E_ROOT / "plan_20261215/done/ETH-20261215-T02-v2.done.json"),
        "--manifest", str(E_ROOT / "runs/next_l41/T01/ETH-20261215-T01-v1/manifest.json"),
        "--checkpoint", str(E_ROOT / "runs/champion_physx_real_L41/champion_physx_real_L41.pt"),
        "--resolved-config", str(E_ROOT / "runs/champion_physx_real_L41/stage_r7/resolved_config.json"),
        "--reference-report", str(E_ROOT / "runs/champion_physx_real_L41/eval_1khz_final/mjx_benchmark_report.json"),
        "--backend", "isaaclab",
        "--headless",
        "--device", "cuda:0",
        "--actor", "live",
        "--num-envs", "512",
        "--physics-dt", "0.001",
        "--control-dt", "0.01",
        "--base-seed", "202699",
        "--suites", "S1", "S2", "S3",
        "--suite-ticks", "260", "260", "1310",
        "--suite-seeds", "202699", "202800", "202901",
        "--post-jump-reset-probs", "0", "1", "0.25",
    ]


def _run_case(name: str, fn) -> dict[str, Any]:
    try:
        detail = fn()
        return {"name": name, "passed": True, "detail": detail}
    except Exception as exc:
        return {"name": name, "passed": False, "error": f"{type(exc).__name__}: {exc}"}


# --- Preserved 17 T02-v2 Cases ---

def test_01_isolation_no_isaac_or_gpu() -> str:
    assert "isaaclab" not in sys.modules
    assert "omni" not in sys.modules
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
    return "no isaaclab/omni imported; CPU-only verified"


def test_02_normal_clear() -> str:
    out = decode(_make_clean_snapshot(2), TerminationThresholds())
    assert out["bitmask"].tolist() == [0, 0]
    assert out["term_union"].tolist() == [False, False]
    assert out["timeout"].tolist() == [False, False]
    assert out["reset_union"].tolist() == [False, False]
    return "all 6 bits & timeout false on normal nominal snapshot"


def test_03_six_single_causes() -> str:
    th = TerminationThresholds()
    s0 = _make_clean_snapshot(1)
    s0["ground_force_matrices_w"][0][0, 0, 0, 2] = 1.5
    assert decode(s0, th)["bitmask"].item() == 1

    s1 = _make_clean_snapshot(1)
    s1["root_pos_w"][0, 2] = 0.165
    s1["root_state_w"][0, 2] = 0.165
    assert decode(s1, th)["bitmask"].item() == 2

    s2 = _make_clean_snapshot(1)
    q2 = torch.tensor([_quat_from_rpy_wxyz(50.0, 0.0, 0.0)], dtype=torch.float32)
    s2["root_quat_w"] = q2
    s2["root_state_w"][:, 3:7] = q2
    assert decode(s2, th)["bitmask"].item() == 4

    s3 = _make_clean_snapshot(1)
    q3 = torch.tensor([_quat_from_rpy_wxyz(0.0, -50.0, 0.0)], dtype=torch.float32)
    s3["root_quat_w"] = q3
    s3["root_state_w"][:, 3:7] = q3
    assert decode(s3, th)["bitmask"].item() == 8

    s4 = _make_clean_snapshot(1)
    s4["root_state_w"][0, 10] = float("nan")
    assert decode(s4, th)["bitmask"].item() == 16

    s5 = _make_clean_snapshot(1)
    s5["joint_pos"][0, 5] = float("inf")
    assert decode(s5, th)["bitmask"].item() == 32
    return "all 6 single-cause bits (1,2,4,8,16,32) verified independently"


def _check_quaternion_boundary(axis: str, sign: int, dtype: torch.dtype) -> dict[str, Any]:
    angles = [sign * deg for deg in (47.999, 48.0, 48.001)]
    quats = [_quat_from_rpy_wxyz(deg, 0.0) if axis == "roll" else _quat_from_rpy_wxyz(0.0, deg) for deg in angles]
    snap = _make_clean_snapshot(3, dtype=dtype)
    snap["root_quat_w"][:] = torch.tensor(quats, dtype=dtype)
    snap["root_state_w"][:, 3:7] = snap["root_quat_w"]
    result = decode(snap, TerminationThresholds())
    post = result["raw_values"][axis + "_rad"]
    raw = audit.euler_xyz_from_quat_pure(snap["root_quat_w"])[0 if axis == "roll" else 1]
    limit = torch.tensor(math.radians(48.0), dtype=dtype)
    spacing = (torch.nextafter(limit, torch.full_like(limit, math.inf)) - limit).item()
    delta = post[1].abs().item() - limit.item()
    assert post[0].abs() < limit < post[2].abs()
    if dtype == torch.float64:
        w, x, y, _ = quats[1]
        before = math.atan2(2 * w * x, 1 - 2 * x * x) if axis == "roll" else math.asin(2 * w * y)
        after = (before + math.pi) % math.tau - math.pi
        assert before == raw[1].item() == sign * math.radians(48.0)
        assert post[1].item() == after and spacing == math.ulp(before)
        assert delta == 2 * spacing and abs(after) > limit.item()
        center_exceeds = True
    else:
        assert post[1].item() == sign * limit.item() and delta == 0.0
        center_exceeds = False
    expected = [False, center_exceeds, True]
    bit = 4 if axis == "roll" else 8
    assert result["bit2_roll" if bit == 4 else "bit3_pitch"].tolist() == expected
    assert result["bitmask"].tolist() == [0, bit if center_exceeds else 0, bit]
    assert result["term_union"].tolist() == result["reset_union"].tolist() == expected
    return {"axis": axis, "dtype": str(dtype), "delta_ulps": delta / spacing, "term": expected}


def test_04_exact_boundaries_and_both_sides() -> dict[str, Any]:
    th = TerminationThresholds()
    sf = _make_clean_snapshot(3, dtype=torch.float64)
    sf["ground_force_matrices_w"][0][0, 0, 0, 2] = 0.9999
    sf["ground_force_matrices_w"][0][1, 0, 0, 2] = 1.0
    sf["ground_force_matrices_w"][0][2, 0, 0, 2] = 1.0001
    assert decode(sf, th)["bit0_body_ground"].tolist() == [False, False, True]

    sz = _make_clean_snapshot(3, dtype=torch.float64)
    sz["root_pos_w"][:, 2] = torch.tensor([0.1699, 0.17, 0.1701], dtype=torch.float64)
    sz["root_state_w"][:, 2] = sz["root_pos_w"][:, 2]
    assert decode(sz, th)["bit1_low_height"].tolist() == [True, False, False]

    roundtrips = [
        _check_quaternion_boundary(axis, sign, dtype)
        for dtype in (torch.float64, torch.float32)
        for axis in ("roll", "pitch")
        for sign in (1, -1)
    ]

    st = _make_clean_snapshot(3)
    st["episode_length_buf"] = torch.tensor([1419, 1420, 1421], dtype=torch.long)
    assert decode(st, th)["timeout"].tolist() == [False, True, True]
    return {"quaternion_roundtrips": roundtrips, "force_height_timeout": "below/equal/above"}


def test_05_norm_then_sum_anti_cancellation() -> str:
    th = TerminationThresholds()
    snap = _make_clean_snapshot(2)
    snap["ground_force_matrices_w"][0][0, 0, 0, :] = torch.tensor([+0.8, 0.0, 0.0])
    snap["ground_force_matrices_w"][0][0, 1, 0, :] = torch.tensor([-0.8, 0.0, 0.0])
    snap["ground_force_matrices_w"][0][1, 0, 0, :] = torch.tensor([0.0, +0.6, 0.0])
    snap["ground_force_matrices_w"][2][1, 0, 0, :] = torch.tensor([0.0, -0.6, 0.0])
    out = decode(snap, th)
    assert out["bit0_body_ground"].tolist() == [True, True]
    assert abs(float(out["raw_values"]["body_force_n"][0]) - 1.6) < 1e-5
    assert abs(float(out["raw_values"]["body_force_n"][1]) - 1.2) < 1e-5
    return "anti-cancellation norm-then-sum counterexample passed (1.6 N & 1.2 N)"


def test_06_disabled_body_ground_gate() -> str:
    snap = _make_clean_snapshot(1)
    snap["ground_force_matrices_w"][0][0, 0, 0, 2] = 2.5
    out = decode(snap, TerminationThresholds(terminate_on_body_ground=False))
    assert out["body_force_exceeded_ungated"].item() is True
    assert out["bit0_body_ground"].item() is False and out["term_union"].item() is False
    return "terminate_on_body_ground=False verified"


def test_07_angle_wrapping_and_quat_double_cover() -> str:
    ang = torch.tensor([-3.0 * math.pi, -math.pi, 0.0, math.pi, 3.0 * math.pi], dtype=torch.float64)
    w = wrap_to_pi_pure(ang)
    for got, exp in zip(w.tolist(), [-math.pi, -math.pi, 0.0, math.pi, math.pi]):
        assert abs(got - exp) < 1e-12
    snap = _make_clean_snapshot(2, dtype=torch.float64)
    q = torch.tensor(_quat_from_rpy_wxyz(175.0, 0.0, 120.0), dtype=torch.float64)
    snap["root_quat_w"][0] = q
    snap["root_quat_w"][1] = -q
    snap["root_state_w"][:, 3:7] = snap["root_quat_w"]
    out = decode(snap, TerminationThresholds())
    assert out["bit2_roll"].tolist() == [True, True]
    assert abs(float(out["raw_values"]["roll_deg"][0]) - float(out["raw_values"]["roll_deg"][1])) < 1e-9
    return "wrap_to_pi odd multiples & quaternion double-cover verified"


def test_08_nonfinite_isolation_and_strict_json() -> str:
    snap = _make_clean_snapshot(2)
    snap["joint_vel"] = torch.zeros((2, 18), dtype=torch.float32)
    snap["joint_vel"][0, 3] = float("-inf")
    snap["root_state_w"][1, 7] = float("-inf")
    snap["joint_pos"][1, 0] = float("nan")
    out = decode(snap, TerminationThresholds())
    assert out["term_union"].tolist() == [False, True]
    assert out["bitmask"].tolist() == [0, 48]
    assert out["any_aux_nonfinite"].tolist() == [True, False]
    s = dumps_strict_json({"a": float("nan"), "b": float("inf"), "c": float("-inf"), "ok": 1.5})
    assert "NaN" not in s and "Infinity" not in s
    parsed = json.loads(s)
    assert parsed["a"] is None and parsed["b"] is None and parsed["c"] is None
    assert len(parsed["nonfinite_annotations"]) == 3
    return "non-finite aux isolation & strict JSON verified"


def test_09_simultaneous_multi_bits_and_single_event() -> str:
    snap = _make_clean_snapshot(1)
    snap["ground_force_matrices_w"][0][0, 0, 0, 2] = 5.0
    snap["root_pos_w"][0, 2] = 0.10
    snap["root_state_w"][0, 2] = 0.10
    q = torch.tensor([_quat_from_rpy_wxyz(60.0, -55.0, 0.0)], dtype=torch.float32)
    snap["root_quat_w"] = q
    snap["root_state_w"][:, 3:7] = q
    out = decode(snap, TerminationThresholds())
    bits = bitmask_to_names(int(out["bitmask"].item()))
    assert bits == ["bit0_body_ground", "bit1_low_height", "bit2_roll", "bit3_pitch"]
    fc = determine_first_cause_from_prefix(bits, [{"global_tick": 9, "active_bits": []}, {"global_tick": 10, "active_bits": bits}])
    assert fc["ordering_status"] == "TIED_SAME_CONTROL_TICK" and fc["first_cause_bits"] == bits
    return "multi-bit simultaneous termination & tie-preserving first-cause verified"


def test_10_pure_timeout_and_cooccurrence() -> str:
    snap = _make_clean_snapshot(2)
    snap["episode_length_buf"] = torch.tensor([1420, 1420], dtype=torch.long)
    snap["root_pos_w"][1, 2] = 0.12
    snap["root_state_w"][1, 2] = 0.12
    out = decode(snap, TerminationThresholds(max_episode_length=1420))
    assert out["term_union"].tolist() == [False, True]
    assert out["timeout"].tolist() == [True, True]
    assert out["reset_union"].tolist() == [True, True]
    return "pure timeout & term+timeout co-occurrence verified"


def test_11_same_tick_hit_and_term_and_shot_ledger() -> str:
    ledger = ShotAndEpisodeLedger(num_envs=2, num_slots=2, suite="S3")
    for e in range(2):
        ledger.register_episode_plan(
            e, 0, start_global_tick=0, target_times_s=[1.5, 3.5], target_active=[True, True],
            target_pos=[[0.5, 0.0, 1.0], [0.6, 0.3, 1.1]], target_zone_id=[1, 0],
            init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"},
        )
    ledger.record_triggered_shot(0, 0, 0, global_tick=150, episode_tick=150, term_now=True, trunc_now=False, analytical={"legal_return": True})
    ledger.record_reset_event(
        0, global_tick=150, term_now=True, trunc_now=False,
        event_record={"event_id": "ev1", "suite": "S3", "env_id": 0, "term_now": True, "trunc_now": False, "active_bits": ["bit0_body_ground"]},
    )
    ledger.record_triggered_shot(1, 0, 0, global_tick=155, episode_tick=155, term_now=False, trunc_now=False, analytical={"legal_return": True})
    ledger.finalize_window_end(200, per_env_final_elapsed_s=[0.5, 2.0])
    st = ledger.summarize(400)["shots_total"]
    assert st["scheduled_active_shots"] == 4 and st["raw_hit_mask_shots"] == 2 and st["same_tick_hit_and_term"] == 1
    assert st["historical_valid_shots"] == 1 and st["cancelled_untriggered_by_term"] == 1 and st["censored_window_end"] == 1
    assert st["failure_inclusive_legal_return_count"] == 1 and st["failure_inclusive_denominator"] == 3
    return "same-tick hit+term, cancelled untriggered, and window-end censoring reconciled"


def test_12_async_multi_env_reset_and_second_event() -> str:
    ring = AuditRingBuffer(num_envs=2, capacity=RING_CAPACITY)
    ledger = ShotAndEpisodeLedger(num_envs=2, num_slots=2, suite="S3")
    for e in range(2):
        ledger.register_episode_plan(
            e, 0, start_global_tick=0, target_times_s=[2.0, 4.0], target_active=[True, True],
            target_pos=[[0.5, 0.0, 1.0], [0.5, 0.0, 1.0]], target_zone_id=[1, 1],
            init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"},
        )
    for t in range(1, 11):
        ring.push(_make_dummy_ring_frame(2, global_tick=t, ep_ids=[0, 0], ep_ticks=[t, t], bitmask=[0, 2 if t == 10 else 0]))
    assert ring.export_env_prefix(1, suite="S3")["length"] == 10
    ledger.record_reset_event(
        1, global_tick=10, term_now=True, trunc_now=False,
        event_record={"event_id": "e1-1", "suite": "S3", "env_id": 1, "term_now": True, "trunc_now": False, "active_bits": ["bit1_low_height"]},
    )
    ledger.advance_episode_id(1)
    ring.reset_envs(torch.tensor([1], dtype=torch.long))
    ledger.register_episode_plan(
        1, 1, start_global_tick=10, target_times_s=[2.0, 4.0], target_active=[True, True],
        target_pos=[[0.5, 0.0, 1.0], [0.5, 0.0, 1.0]], target_zone_id=[1, 1],
        init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_post_jump"},
    )
    for t in range(11, 16):
        ring.push(_make_dummy_ring_frame(2, global_tick=t, ep_ids=[0, 1], ep_ticks=[t, t - 10], bitmask=[0, 1 if t == 15 else 0]))
    assert ring.export_env_prefix(0, suite="S3")["length"] == 15
    assert ring.export_env_prefix(1, suite="S3")["length"] == 5
    ledger.record_reset_event(
        1, global_tick=15, term_now=True, trunc_now=False,
        event_record={"event_id": "e1-2", "suite": "S3", "env_id": 1, "term_now": True, "trunc_now": False, "active_bits": ["bit0_body_ground"]},
    )
    ledger.finalize_window_end(15, per_env_final_elapsed_s=[0.15, 0.0])
    s = ledger.summarize(30)
    assert s["unique_term_envs"] == 1 and s["total_term_events"] == 2
    assert s["per_env_first_term_tick_nonzero"] == {"1": 10}
    return "async reset & 2nd event deduplication verified"


def test_13_ring_wrap_and_source_tensor_zeroing() -> str:
    ring = AuditRingBuffer(num_envs=1, capacity=RING_CAPACITY)
    live_src = _make_dummy_ring_frame(1, global_tick=1, ep_ids=[0], ep_ticks=[1], body_force_n=[3.25])
    for t in range(1, 61):
        live_src["global_tick"].fill_(t)
        live_src["episode_tick"].fill_(t)
        live_src["body_force_last_n"].fill_(float(t) * 0.1)
        ring.push(live_src)
        live_src["global_tick"].zero_()
        live_src["body_force_last_n"].zero_()
    pref = ring.export_env_prefix(0, suite="S3")
    assert pref["length"] == RING_CAPACITY and pref["wrapped"] is True and pref["left_censored"] is False
    assert pref["first_global_tick"] == 10 and pref["last_global_tick"] == 60
    assert abs(pref["frames"][-1]["body_force_last_n"] - 6.0) < 1e-5
    return "60-tick ring wrap immune to post-push tensor zeroing"


def test_14_zero_events_and_censoring() -> str:
    ledger = ShotAndEpisodeLedger(num_envs=2, num_slots=2, suite="S1")
    for e in range(2):
        ledger.register_episode_plan(
            e, 0, start_global_tick=0, target_times_s=[3.0, 5.0], target_active=[True, True],
            target_pos=[[0.5, 0.0, 1.0], [0.5, 0.0, 1.0]], target_zone_id=[1, 1],
            init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"},
        )
    ledger.finalize_window_end(260, per_env_final_elapsed_s=[2.6, 2.6])
    summ = ledger.summarize(520)
    assert summ["unique_term_envs"] == 0 and summ["total_term_events"] == 0 and summ["total_trunc_events"] == 0
    assert summ["shots_total"]["censored_window_end"] == 4 and summ["shots_total"]["overdue_untriggered"] == 0
    assert summ["shots_total"]["historical_legal_return_rate"] is None
    causes = summarize_causes([], {})
    assert causes["body_ground_only_0p5s_analysis"]["status"] == "INSUFFICIENT_EVIDENCE_ZERO_BODY_ONLY_EVENTS"
    return "zero-event accounting & null-on-zero-denom verified"


def test_15_bad_clock_and_ring_boundary_rejection() -> str:
    ring = AuditRingBuffer(num_envs=1, capacity=RING_CAPACITY)
    ring.push(_make_dummy_ring_frame(1, global_tick=1, ep_ids=[0], ep_ticks=[1]))
    ring.push(_make_dummy_ring_frame(1, global_tick=2, ep_ids=[1], ep_ticks=[1]))
    try:
        ring.export_env_prefix(0, suite="S3")
    except RuntimeError:
        return "ring export rejected mixed episode_ids cleanly"
    raise AssertionError("Ring export must reject mixed episode_ids")


def test_16_strict_post_wrap_neighbors() -> str:
    for dtype in (torch.float64, torch.float32):
        limit = torch.tensor(math.radians(48.0), dtype=dtype)
        triple = torch.stack((
            torch.nextafter(limit, torch.zeros_like(limit)),
            limit,
            torch.nextafter(limit, torch.full_like(limit, math.inf)),
        ))
        angles = torch.cat((triple, -triple))
        zeros = torch.zeros_like(angles)
        expected = [False, False, True] * 2
        for roll, pitch, bit in ((angles, zeros, 4), (zeros, angles, 8)):
            with patch.object(audit, "wrap_to_pi_pure", side_effect=(roll, pitch, zeros)):
                out = decode(_make_clean_snapshot(6, dtype), TerminationThresholds())
            assert audit.wrap_to_pi_pure is wrap_to_pi_pure
            assert out["bitmask"].tolist() == [0, 0, bit] * 2
            assert out["term_union"].tolist() == out["reset_union"].tolist() == expected
    return "24 exact post-wrap inputs: both signs, both axes, f32/f64, -1/0/+1 ULP"


def test_17_action_handoff_and_run_binding() -> str:
    sent = torch.arange(36, dtype=torch.float32).reshape(2, 18) / 36
    assert audit.action_aligned(9, 9, sent, sent.clone())
    assert not audit.action_aligned(9, 8, sent, sent)
    assert not audit.action_aligned(9, 9, sent, sent.flip(0))
    assert not audit.action_aligned(9, 9, sent, sent.double())
    assert not audit.action_aligned(9, 9, sent, None)
    out = E_ROOT / "runs/next_l41/T02" / JOB_ID
    for bad in (
        {"all_passed": True},
        {"schema": "eth-normal-hit-t02-offline-tests-v2", "job_id": "ETH-20261215-T02-v2", "run_dir": str(out), "all_passed": True, "passed_count": 17, "total_count": 17, "cases": []},
    ):
        try:
            audit.validate_offline_evidence(bad, out)
        except RuntimeError:
            continue
        raise AssertionError("Stale or bare offline evidence must be rejected")
    return "action handoff & strict v3 offline report binding verified"


# --- 5 New Pure-CPU T02-v3 Construction Tests (Cases 18..22) ---

def test_18_cross_suite_key_isolation_and_nonzero_clocks() -> str:
    l1 = ShotAndEpisodeLedger(num_envs=2, num_slots=6, suite="S1")
    l2 = ShotAndEpisodeLedger(num_envs=2, num_slots=6, suite="S2")
    l3 = ShotAndEpisodeLedger(num_envs=2, num_slots=6, suite="S3")
    for led in (l1, l2, l3):
        led.register_episode_plan(
            0, 0, start_global_tick=0, target_times_s=[1.5, 3.5, 5.5, 7.5, 9.5, 11.5],
            target_active=[True] * 6, target_pos=[[0.5, 0.0, 1.0]] * 6, target_zone_id=[1] * 6,
            init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"},
        )
    # Keys across S1/S2/S3 for same (env=0, ep=0, slot=0) MUST be completely disjoint!
    all_keys = set(l1.shots.keys()) | set(l2.shots.keys()) | set(l3.shots.keys())
    assert len(all_keys) == 18
    # Explicit suite reset never increments auto-reset/term counts
    assert l1.per_env_reset_count[0] == 0 and l2.per_env_reset_count[0] == 0
    # Ring buffer accepts non-zero starting sim_substep_offset (S2 starts at 2600, S3 at 5200)
    ring = AuditRingBuffer(num_envs=2, capacity=RING_CAPACITY)
    ring.push(_make_dummy_ring_frame(2, global_tick=1, ep_ids=[0, 0], ep_ticks=[1, 1], sim_substep_offset=5200))
    pref = ring.export_env_prefix(0, suite="S3")
    assert pref["frames"][0]["sim_substep_start"] == 5201 and pref["frames"][0]["sim_substep_end"] == 5210
    return "cross-suite key isolation, explicit reset exclusion & non-zero starting substeps verified"


def test_19_last_tick_reset_and_short_window_first_shot() -> str:
    # S1 short window (260 ticks = 2.60 s): env 0 triggers slot 0 at tick 180, slots 1..5 censored;
    # env 1 terminates on EXACT final tick 260 -> cancels slots 0..5, resets to ep 1 with slots censored!
    led = ShotAndEpisodeLedger(num_envs=2, num_slots=6, suite="S1")
    for e in range(2):
        led.register_episode_plan(
            e, 0, start_global_tick=0, target_times_s=[1.8, 3.8, 5.8, 7.8, 9.8, 11.8],
            target_active=[True] * 6, target_pos=[[0.5, 0.0, 1.0]] * 6, target_zone_id=[1] * 6,
            init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"},
        )
    led.record_triggered_shot(0, 0, 0, global_tick=180, episode_tick=180, term_now=False, trunc_now=False, analytical={"legal_return": True})
    # Env 1 terminates on exact last tick 260 (after slot 0 was already triggered at tick 180)
    led.record_triggered_shot(1, 0, 0, global_tick=180, episode_tick=180, term_now=False, trunc_now=False, analytical={"legal_return": True})
    led.record_reset_event(
        1, global_tick=260, term_now=True, trunc_now=False,
        event_record={"event_id": "s1-last", "suite": "S1", "env_id": 1, "term_now": True, "trunc_now": False, "active_bits": ["bit2_roll"]},
    )
    led.advance_episode_id(1)
    led.register_episode_plan(
        1, 1, start_global_tick=260, target_times_s=[1.5, 3.5, 5.5, 7.5, 9.5, 11.5],
        target_active=[True] * 6, target_pos=[[0.5, 0.0, 1.0]] * 6, target_zone_id=[1] * 6,
        init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"},
    )
    # Final elapsed_s: env 0 at 2.60 s, env 1 freshly reset at 0.0 s!
    led.finalize_window_end(260, per_env_final_elapsed_s=[2.60, 0.0])
    summ = led.summarize(520)
    assert summ["initial_episode_reset_free_ge1shot_envs"] == 1
    assert summ["initial_episode_reset_free_6shot_complete_envs"] == 0
    assert summ["shots_initial_episodes"]["raw_hit_mask_shots"] == 2
    assert summ["shots_initial_episodes"]["cancelled_untriggered_by_term"] == 5
    assert summ["shots_initial_episodes"]["censored_window_end"] == 5
    assert summ["shots_post_reset_episodes"]["censored_window_end"] == 6
    assert summ["shots_total"]["overdue_untriggered"] == 0
    return "last-tick reset & S1 short-window first-shot censoring reconciled"


def test_20_overdue_untriggered_not_censored() -> str:
    # Slot 0 scheduled at 1.50 s, window ends at 2.60 s WITHOUT triggering -> MUST be overdue_untriggered!
    # Slot 1 scheduled at 3.50 s -> MUST be censored_window_end!
    led = ShotAndEpisodeLedger(num_envs=1, num_slots=2, suite="S1")
    led.register_episode_plan(
        0, 0, start_global_tick=0, target_times_s=[1.50, 3.50], target_active=[True, True],
        target_pos=[[0.5, 0.0, 1.0], [0.5, 0.0, 1.0]], target_zone_id=[1, 1],
        init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"},
    )
    led.finalize_window_end(260, per_env_final_elapsed_s=[2.60])
    st = led.summarize(260)["shots_total"]
    assert st["overdue_untriggered"] == 1 and st["censored_window_end"] == 1
    assert led.shots[("S1", 0, 0, 0)]["status"] == "overdue_untriggered"
    assert led.shots[("S1", 0, 0, 1)]["status"] == "censored_window_end"
    return "overdue untriggered shot cleanly separated from window-end censoring"


def test_21_exposure_stratification_and_wilson_ci() -> str:
    w = wilson_ci_95(76, 512)
    assert abs(w["rate"] - (76.0 / 512.0)) < 1e-12
    assert 0.119 < w["low"] < 0.122 and 0.180 < w["high"] < 0.184

    led = ShotAndEpisodeLedger(num_envs=1, num_slots=3, suite="S3")
    # Slot 0 disp ~ 0.1 m (<1.0_m), Slot 1 disp = 1.5 m ([1.0,2.0)_m), Slot 2 disp = 2.2 m (>=2.0_m, reversal!)
    led.register_episode_plan(
        0, 0, start_global_tick=0, target_times_s=[1.5, 3.5, 5.5], target_active=[True, True, True],
        target_pos=[[0.52, 0.0, 1.0], [0.52, 1.50, 1.0], [0.52, -0.70, 1.0]], target_zone_id=[1, 0, 2],
        init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"},
    )
    led.record_triggered_shot(0, 0, 0, global_tick=150, episode_tick=150, term_now=False, trunc_now=False, analytical={"legal_return": True})
    led.record_triggered_shot(0, 0, 1, global_tick=350, episode_tick=350, term_now=False, trunc_now=False, analytical={"legal_return": True})
    # Terminates while exposed to slot 2 (>=2.0_m, reversal)
    ev = {
        "event_id": "e0", "suite": "S3", "env_id": 0, "term_now": True, "trunc_now": False,
        "active_bits": ["bit2_roll"], "first_cause": {"first_cause_combo": "bit2_roll"},
        "slot_idx_1based": 3, "phase_label": "reposition", "post_jump_type": "inferred_nominal",
        "step_displacement_m": 2.20, "direction_reversal": "reversal", "base_speed_mps": 1.5,
        "yaw_abs_deg": 45.0, "time_to_hit_s": 0.9, "contacting_parts_gt_1n": [],
    }
    led.record_reset_event(0, global_tick=460, term_now=True, trunc_now=False, event_record=ev)
    exp = led.exposure_table()
    assert exp["by_displacement_bucket"] == {"<1.0_m": 1, "[1.0,2.0)_m": 1, ">=2.0_m": 1}
    assert exp["by_direction_reversal"] == {"slot0_initial": 1, "continuation": 1, "reversal": 1}
    causes = summarize_causes(led.events, {}, exposure_table=exp)
    er = causes["exposure_normalized_first_term_rates"]["by_displacement_bucket"]
    assert er[">=2.0_m"]["first_term_count"] == 1 and er[">=2.0_m"]["at_risk_entered_slots"] == 1
    assert er["<1.0_m"]["first_term_count"] == 0 and er["<1.0_m"]["at_risk_entered_slots"] == 1
    return "exposure-normalized displacement/reversal stratification & Wilson 95% CI verified"


def test_22_strict_v3_cli_rejections() -> str:
    base = _valid_v3_argv()
    parsed = parse_strict_t02_args(base)
    assert parsed.job == JOB_ID and parsed.num_envs == 512 and list(parsed.suites) == ["S1", "S2", "S3"]

    def _must_reject(argv: list[str], label: str) -> None:
        buf = io.StringIO()
        try:
            with redirect_stderr(buf):
                parse_strict_t02_args(argv)
        except (ValueError, SystemExit):
            return
        raise AssertionError(f"Expected rejection for: {label}")

    # Reject 8-env default
    a8 = list(base)
    a8[a8.index("512")] = "8"
    _must_reject(a8, "num-envs=8")

    # Reject single S3 x 512
    idx_s = base.index("--suites")
    a_s3 = base[: idx_s + 1] + ["S3", "--suite-ticks", "1310", "--suite-seeds", "202901", "--post-jump-reset-probs", "0.25"]
    _must_reject(a_s3, "single S3 x 512")

    # Reject reordered suites S2 S1 S3
    a_ord = list(base)
    a_ord[idx_s + 1 : idx_s + 4] = ["S2", "S1", "S3"]
    _must_reject(a_ord, "reordered suites")

    # Reject swapped seed
    a_seed = list(base)
    a_seed[a_seed.index("202800")] = "202801"
    _must_reject(a_seed, "swapped seed")

    # Reject stale v2 job id
    a_v2 = list(base)
    a_v2[a_v2.index(JOB_ID)] = "ETH-20261215-T02-v2"
    _must_reject(a_v2, "stale v2 job id")

    # Reject duplicate flag & unknown flag
    _must_reject(base + ["--num-envs", "512"], "duplicate flag")
    _must_reject(base + ["--unknown-arg", "1"], "unknown flag")
    return "strict v3 CLI rejects 8-env, single S3, reordered suites, wrong seed, stale v2, duplicate & unknown flags"


def main() -> int:
    if not __debug__:
        raise RuntimeError("Offline assertions must be enabled")
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)

    ap = argparse.ArgumentParser(description="T02-v3 offline unit tests (pure CPU, no Isaac/GPU)", allow_abbrev=False)
    ap.add_argument("--job", required=True)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    if args.job != JOB_ID:
        raise ValueError(f"Expected --job {JOB_ID}, got {args.job!r}")
    out_path = Path(args.output)
    out_dir = out_path.parent
    if (
        out_dir.parent != E_ROOT / "runs/next_l41/T02"
        or out_path.name != "offline_tests.json"
        or not (out_dir.name == JOB_ID or re.fullmatch(rf"CPU-{re.escape(JOB_ID)}-[0-9a-f]{{16}}", out_dir.name))
    ):
        raise ValueError(f"Expected a fresh T02-v3 job or CPU verification directory, got {out_path}")
    for part in (*reversed(out_dir.parents), out_dir):
        if not stat.S_ISDIR(part.lstat().st_mode):
            raise ValueError(f"Unsafe directory: {part}")
    if os.path.lexists(out_path):
        raise FileExistsError(f"Refusing to overwrite existing offline test output: {out_path}")

    tests = [
        ("01_isolation_no_isaac_or_gpu", test_01_isolation_no_isaac_or_gpu),
        ("02_normal_clear", test_02_normal_clear),
        ("03_six_single_causes", test_03_six_single_causes),
        ("04_exact_boundaries_and_both_sides", test_04_exact_boundaries_and_both_sides),
        ("05_norm_then_sum_anti_cancellation", test_05_norm_then_sum_anti_cancellation),
        ("06_disabled_body_ground_gate", test_06_disabled_body_ground_gate),
        ("07_angle_wrapping_and_quat_double_cover", test_07_angle_wrapping_and_quat_double_cover),
        ("08_nonfinite_isolation_and_strict_json", test_08_nonfinite_isolation_and_strict_json),
        ("09_simultaneous_multi_bits_and_single_event", test_09_simultaneous_multi_bits_and_single_event),
        ("10_pure_timeout_and_cooccurrence", test_10_pure_timeout_and_cooccurrence),
        ("11_same_tick_hit_and_term_and_shot_ledger", test_11_same_tick_hit_and_term_and_shot_ledger),
        ("12_async_multi_env_reset_and_second_event", test_12_async_multi_env_reset_and_second_event),
        ("13_ring_wrap_and_source_tensor_zeroing", test_13_ring_wrap_and_source_tensor_zeroing),
        ("14_zero_events_and_censoring", test_14_zero_events_and_censoring),
        ("15_bad_clock_and_ring_boundary_rejection", test_15_bad_clock_and_ring_boundary_rejection),
        ("16_strict_post_wrap_neighbors", test_16_strict_post_wrap_neighbors),
        ("17_action_handoff_and_run_binding", test_17_action_handoff_and_run_binding),
        ("18_cross_suite_key_isolation_and_nonzero_clocks", test_18_cross_suite_key_isolation_and_nonzero_clocks),
        ("19_last_tick_reset_and_short_window_first_shot", test_19_last_tick_reset_and_short_window_first_shot),
        ("20_overdue_untriggered_not_censored", test_20_overdue_untriggered_not_censored),
        ("21_exposure_stratification_and_wilson_ci", test_21_exposure_stratification_and_wilson_ci),
        ("22_strict_v3_cli_rejections", test_22_strict_v3_cli_rejections),
    ]

    assert len(tests) == OFFLINE_CASE_COUNT
    cases = [_run_case(name, fn) for name, fn in tests]
    passed = sum(1 for c in cases if c["passed"])
    all_passed = passed == len(cases)

    payload = {
        "schema": OFFLINE_SCHEMA_EXPECTED,
        "job_id": JOB_ID,
        "run_dir": str(out_dir),
        "passed_count": passed,
        "total_count": len(cases),
        "all_passed": all_passed,
        "cases": cases,
    }
    with open(out_path, "x", encoding="utf-8") as f:
        f.write(dumps_strict_json(payload, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())

    if all_passed and out_dir.name == JOB_ID:
        audit.validate_offline_evidence(payload, out_dir)
    print(dumps_strict_json({"passed_count": passed, "total_count": len(cases), "all_passed": all_passed}))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
