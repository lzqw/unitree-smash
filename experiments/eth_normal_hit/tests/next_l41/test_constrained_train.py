"""Pure-CPU offline test suite for T06-v3 (`ETH-20261215-T06-v3`).

Preserves all 22 v1+v2 offline tests (01..22: isolation, strict CLI, locked-input negative mocks,
six-axis ordering, identity + float32 roundtrip, saturation + regen braking, infeasible refusal,
unclipped velocity + 6 rad/s reference, leg isolation + act18 feedback, episode segmentation,
synthetic cross-skill history, first/last tick clocks, pair mismatch, BMS exact 30 ms vs 31 ms,
same-tick term + censoring + corrected/old-key pairing, offline evidence binding, 96-row arm
H/parity_vectors.npz exact parity, 50-step arm bisection + 64 sign corners, outside-envelope
counterexample + v2 0.20±0.05 rad history refusal, fail-fast stub call-count zero-execution checks
on both arm & leg, v1 pre-check isolation without chaining, and dual float32/float64 PD + BMS/28V
separation) and adds 6 T06-v3 tests (23..28):
- 23: 96-row X/leg_vectors.npz exact parity (`t02__`, `v1__`, `v2__` x 32, `allow_pickle=False`).
- 24: 12-axis leg independent 50-step bisection, zero/partial/full saturation, pos/neg power,
      non-zero anchor, infeasible & out-of-domain request refusal, wrong 12-axis order, dual f32/f64 PD.
- 25: Leg post-step velocity-change counterexample (B <= 40 A at qd_pre can still exceed 42 A post-step).
- 26: Dual-arm equivalence (`baseline` vs `projected` bit-identical arm outputs on identical input),
      arm-guard-disabled refusal, cross-channel isolation on cmd_q18 & act18 feedback & post-write verify.
- 27: Regression recomputation of `G/shots.jsonl` 44 initial-episode common triggered slots
      (29/6/5/4, 6 lost fault categories, mean pos_err_m, net_clearance_m valid counts 40/40).
- 28: 12-axis leg episode-reset window segmentation (`gt42_ms`, `longest_gt42_ms`, `pre30`) and
      BMS (<=133.32 Nm under 40 A budget, 225 Nm > 30 ms) vs 28V/42A separation.

Runs under `env CUDA_VISIBLE_DEVICES=""` with `-IB`, zero Isaac/CUDA imports, and zero real
frozen-path probing.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

E_ROOT = Path(__file__).resolve().parents[2]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

from eth_normal_hit.next_l41 import arm_guard
from eth_normal_hit.next_l41 import constrained_train as ct
from eth_normal_hit.next_l41 import termination_audit as ta

JOB_ID = ct.JOB_ID_EXPECTED
OUT_EXPECTED = E_ROOT / "runs" / "next_l41" / "T06" / JOB_ID
H_DIR = E_ROOT / "runs" / "next_l41" / "T06" / "CPU-ETH-20261215-T06-v2-49f7d0b99a052deb"
G_DIR = E_ROOT / "runs" / "next_l41" / "T06" / "ETH-20261215-T06-v2"
X_DIR = E_ROOT / "runs" / "next_l41" / "T06" / "CPU-ETH-20261215-T06-v3-fd7c7d3526614c59"
PARITY_NPZ_PATH = H_DIR / "parity_vectors.npz"
PARITY_NPZ_SHA = "e69fd1cf0d093fff44cb0e692ed58254ae67ca4b22cb3cd5602f7093b74f590b"
LEG_VECTORS_PATH = X_DIR / "leg_vectors.npz"
LEG_VECTORS_SHA = "8d3363ab691661e359f51f7ad1cd84443c382033a06b38677bec9e21ae3361ef"
G_SHOTS_PATH = G_DIR / "shots.jsonl"
G_SHOTS_SHA = "a3e87f34d7bd19e6e0a702db41dfb5fbcb23d25ed5f36a536afbf1c568f9b4a1"


def _base_valid_cli() -> list[str]:
    b_dir = E_ROOT / "runs" / "next_l41" / "T05" / "CPU-ETH-20261215-T05-54095e4e9353035a"
    c_dir = E_ROOT / "runs" / "next_l41" / "T06" / "CPU-ETH-20261215-T06-e605beaabc74df65"
    return [
        "--job", JOB_ID,
        "--mode", "paired-audit",
        "--guard", "velocity-box",
        "--leg-guard", "paired-ray",
        "--leg-plan-a", "40.0",
        "--leg-hard-a", "42.0",
        "--output-dir", str(OUT_EXPECTED),
        "--receipt", str(E_ROOT / "plan_20261215/done/ETH-20261215-T02-v3.done.json"),
        "--prior-receipt", str(E_ROOT / "plan_20261215/done/ETH-20261215-T06-v1.done.json"),
        "--v2-receipt", str(E_ROOT / "plan_20261215/done/ETH-20261215-T06-v2.done.json"),
        "--manifest", str(E_ROOT / "runs/next_l41/T01/ETH-20261215-T01-v1/manifest.json"),
        "--power-report", str(b_dir / "power_audit.json"),
        "--projection-report", str(c_dir / "projection.json"),
        "--cpu-report", str(H_DIR / "counterfactual.json"),
        "--parity-vectors", str(PARITY_NPZ_PATH),
        "--leg-report", str(X_DIR / "leg_precheck.json"),
        "--leg-vectors", str(LEG_VECTORS_PATH),
        "--checkpoint", str(E_ROOT / "runs/champion_physx_real_L41/champion_physx_real_L41.pt"),
        "--resolved-config", str(E_ROOT / "runs/champion_physx_real_L41/stage_r7/resolved_config.json"),
        "--backend", "isaaclab",
        "--headless",
        "--device", "cuda:0",
        "--actor", "live",
        "--num-envs", "8",
        "--suite", "S3",
        "--ticks", "1310",
        "--base-seed", "202699",
        "--pair-seed", "203008",
        "--post-jump-reset-prob", "0.25",
        "--physics-dt", "0.001",
        "--control-dt", "0.01",
        "--arms", "baseline", "projected",
        "--plan-a", "8.0",
        "--hard-a", "8.5",
    ]


def test_01_isolation_no_isaac_or_gpu() -> str:
    forbidden_mods = ("isaaclab", "isaacsim", "omni", "pxr", "carb")
    loaded = [m for m in sys.modules if any(m == fm or m.startswith(fm + ".") for fm in forbidden_mods)]
    assert not loaded, f"Forbidden simulator modules loaded offline: {loaded}"

    for bad_path in (
        "/synthetic/EXP.1/foo.json",
        "/synthetic/EXP2/bar.pt",
        "/synthetic/EXP-paper/EXP.1/x",
        "/synthetic/runs/champion_physx_v2/y.pt",
        "/synthetic/anything/shuttle_physics_v2.json",
        "/synthetic/safe/../escape/file.txt",
    ):
        rejected = False
        try:
            ct.check_lexical_path_safe(bad_path)
        except (ValueError, PermissionError):
            rejected = True
        assert rejected, f"Failed to reject synthetic forbidden/traversal path: {bad_path}"
    return "no Isaac/GPU modules loaded; 6 synthetic forbidden/traversal paths lexically rejected"


def test_02_strict_cli_rejections() -> str:
    ok_args = ct.parse_strict_t06_args(_base_valid_cli())
    assert (
        ok_args.job == JOB_ID
        and ok_args.mode == "paired-audit"
        and ok_args.guard == "velocity-box"
        and ok_args.leg_guard == "paired-ray"
        and ok_args.pair_seed == 203008
    )

    def _expect_fail(argv: list[str], label: str) -> None:
        failed = False
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                ct.parse_strict_t06_args(argv)
            except (SystemExit, ValueError):
                failed = True
        assert failed, f"Expected CLI rejection for {label}"

    for flag, val, lbl in (
        ("--job", "ETH-20261215-T06-v1", "old_job_v1"),
        ("--job", "ETH-20261215-T06-v2", "old_job_v2"),
        ("--mode", "train", "train_mode_forbidden"),
        ("--guard", "v1", "wrong_guard"),
        ("--leg-guard", "none", "wrong_leg_guard"),
        ("--leg-plan-a", "42.0", "wrong_leg_plan_a"),
        ("--leg-hard-a", "40.0", "wrong_leg_hard_a"),
        ("--output-dir", str(E_ROOT / "runs/next_l41/T06/ETH-20261215-T06-v2"), "old_output"),
        ("--num-envs", "16", "wrong_num_envs"),
        ("--suite", "S1", "wrong_suite"),
        ("--ticks", "260", "wrong_ticks"),
        ("--pair-seed", "203006", "old_seed_203006_forbidden"),
        ("--pair-seed", "203007", "old_seed_203007_forbidden"),
        ("--plan-a", "8.5", "wrong_plan_a"),
        ("--hard-a", "9.0", "wrong_hard_a"),
    ):
        a = _base_valid_cli()
        a[a.index(flag) + 1] = val
        _expect_fail(a, lbl)

    a_rev = _base_valid_cli()
    arms_i = a_rev.index("--arms")
    a_rev[arms_i + 1 : arms_i + 3] = ["projected", "baseline"]
    _expect_fail(a_rev, "reversed_arms")

    _expect_fail(_base_valid_cli() + ["--ticks", "1310"], "duplicate_flag")
    _expect_fail([("--pair-se" if x == "--pair-seed" else x) for x in _base_valid_cli()], "abbreviated_flag")
    return "valid v3 velocity-box+paired-ray CLI accepted; 18 invalid/old-job/old-seed/train/duplicate/abbreviated cases rejected"


def test_03_locked_input_and_digest_negative_mocks() -> str:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        real_f = root / "sample.bin"
        real_f.write_bytes(b"exact-bytes-v3")
        real_sha = hashlib.sha256(b"exact-bytes-v3").hexdigest()
        info = ct.verify_regular_single_link_sha256(real_f, expected_sha256=real_sha)
        assert info["sha256"] == real_sha and info["nlink"] == 1

        failed = False
        try:
            ct.verify_regular_single_link_sha256(real_f, expected_sha256="0" * 64)
        except ValueError:
            failed = True
        assert failed, "bad_hash"

        link_f = root / "link.bin"
        os.symlink(real_f, link_f)
        bad_link = False
        try:
            ct.verify_regular_single_link_sha256(link_f, expected_sha256=real_sha)
        except (ValueError, OSError):
            bad_link = True
        assert bad_link

        hard_f = root / "hard.bin"
        os.link(real_f, hard_f)
        bad_hard = False
        try:
            ct.verify_regular_single_link_sha256(hard_f, expected_sha256=real_sha)
        except ValueError:
            bad_hard = True
        assert bad_hard
    assert len(ct.get_locked_t06_inputs(E_ROOT)) == 85
    return "85 locked input entries registered; tampered hash, symlink, and nlink=2 hardlink mocks rejected"


def test_04_six_axis_wrong_order_rejected() -> str:
    zeros = np.zeros((2, 6), dtype=np.float32)
    q_min = np.full((6,), -2.0, dtype=np.float32)
    q_max = np.full((6,), 2.0, dtype=np.float32)
    for fn in (ct.compute_projected_arm_command_checked, ct.compute_velocity_box_arm_command_checked):
        for order in (
            ("joint2", "joint1", "joint3", "joint4", "joint5", "joint6"),
            ("joint1", "joint2", "joint3", "joint4", "joint5"),
            ("joint1", "joint2", "joint3", "joint4", "joint5", "joint7"),
        ):
            rejected = False
            try:
                fn(zeros, zeros, zeros, q_min, q_max, joint_names=order)
            except ValueError:
                rejected = True
            assert rejected
    return "both v1 and v2 arm guards reject all 3 wrong six-axis joint order/length inputs"


def test_05_unconstrained_identity_and_float32_roundtrip() -> str:
    q = np.array([[0.1, -0.2, 0.3, 0.0, 0.2, -0.1]], dtype=np.float32)
    qd = np.array([[0.2, -0.1, 0.1, 0.0, 0.1, -0.2]], dtype=np.float32)
    q_min = np.full((6,), -2.5, dtype=np.float32)
    q_max = np.full((6,), 2.5, dtype=np.float32)

    q_small = (q + np.float32(0.02)).astype(np.float32)
    for fn in (ct.compute_projected_arm_command_checked, ct.compute_velocity_box_arm_command_checked):
        res_id = fn(q_small, q, qd, q_min, q_max, joint_names=arm_guard.JOINTS)
        assert np.array_equal(res_id["q_send_f32"], q_small)
        assert float(res_id["alpha"][0]) == 1.0

    rng = np.random.default_rng(20261215)
    q_batch = rng.uniform(-1.0, 1.0, size=(256, 6)).astype(np.float32)
    qd_batch = rng.uniform(-3.0, 3.0, size=(256, 6)).astype(np.float32)
    req_batch = np.clip(q_batch + rng.uniform(-1.5, 1.5, size=(256, 6)).astype(np.float32), q_min, q_max)
    r1 = ct.compute_projected_arm_command_checked(req_batch, q_batch, qd_batch, q_min, q_max, joint_names=arm_guard.JOINTS)
    r2 = ct.compute_velocity_box_arm_command_checked(req_batch, q_batch, qd_batch, q_min, q_max, joint_names=arm_guard.JOINTS)
    assert bool(r1["power_limited"].any()) and float(r1["recheck_conservative_a"].max()) <= 8.0
    assert bool(r2["active"].any()) and float(r2["B_send_f32_a"].max()) <= 8.0 and float(r2["B_send_f64_a"].max()) <= 8.0
    assert float(r2["pre_cons_f32_a"].max()) <= 8.0 and float(r2["pre_abs_f32_a"].max()) <= 8.5
    return f"v1 & v2 arm identity bit-exact; 256-row v2 max B_f32={r2['B_send_f32_a'].max():.6f} A"


def test_06_torque_saturation_and_regen_braking() -> str:
    q = np.zeros((1, 6), dtype=np.float32)
    qd = np.array([[2.5, 2.5, 2.5, -8.0, -8.0, -8.0]], dtype=np.float32)
    q_min = np.full((6,), -2.5, dtype=np.float32)
    q_max = np.full((6,), 2.5, dtype=np.float32)
    q_req = np.full((1, 6), 2.5, dtype=np.float32)

    out1 = ct.compute_projected_arm_command_checked(q_req, q, qd, q_min, q_max, joint_names=arm_guard.JOINTS)
    out2 = ct.compute_velocity_box_arm_command_checked(q_req, q, qd, q_min, q_max, joint_names=arm_guard.JOINTS)
    assert bool(out1["power_limited"][0]) and float(out1["recheck_conservative_a"][0]) <= 8.0
    assert bool(out2["active"][0]) and float(out2["B_send_f64_a"][0]) <= 8.0 and float(out2["pre_abs_f64_a"][0]) <= 8.5

    qd_regen = np.full((1, 6), -6.0, dtype=np.float32)
    raised_regen = False
    try:
        ct.compute_projected_arm_command_checked(q_req, q, qd_regen, q_min, q_max, joint_names=arm_guard.JOINTS)
    except arm_guard.Infeasible:
        raised_regen = True
    assert raised_regen, "v1 extreme pure regen refusal must be preserved"
    return "saturated mixed-regen uncredited in v1 & v2; v1 extreme pure regen refusal preserved"


def test_07_infeasible_refusal_no_fallback() -> str:
    q = np.zeros((1, 6), dtype=np.float32)
    qd = np.zeros((1, 6), dtype=np.float32)
    for fn in (ct.compute_projected_arm_command_checked, ct.compute_velocity_box_arm_command_checked):
        r_empty = False
        try:
            fn(q, q, qd, np.full((6,), 1.0, dtype=np.float32), np.full((6,), -1.0, dtype=np.float32), joint_names=arm_guard.JOINTS)
        except arm_guard.Infeasible:
            r_empty = True
        assert r_empty

        r_anchor = False
        try:
            fn(
                np.full((1, 6), 1.5, dtype=np.float32),
                np.full((1, 6), -2.5, dtype=np.float32),
                np.full((1, 6), 2.0, dtype=np.float32),
                np.full((6,), 1.0, dtype=np.float32),
                np.full((6,), 2.0, dtype=np.float32),
                joint_names=arm_guard.JOINTS,
            )
        except arm_guard.Infeasible:
            r_anchor = True
        assert r_anchor
    return "both v1 & v2 raise Infeasible on empty domain and infeasible anchor with zero fallback"


def test_08_velocity_unclipped_and_6rads_reference() -> str:
    q = np.zeros((1, 6), dtype=np.float32)
    qd = np.array([[7.5, -6.5, 4.0, 5.0, -4.5, 6.2]], dtype=np.float32)
    q_min = np.full((6,), -2.5, dtype=np.float32)
    q_max = np.full((6,), 2.5, dtype=np.float32)
    q_req = np.array([[0.5, -0.5, 0.5, 0.5, -0.5, 0.5]], dtype=np.float32)
    out2 = ct.compute_velocity_box_arm_command_checked(q_req, q, qd, q_min, q_max, joint_names=arm_guard.JOINTS)
    assert bool(out2["velocity_excess"].all())
    expected_u = np.maximum(np.abs(qd.astype(np.float64)), ct.VBOX_RAD_S)
    assert np.array_equal(out2["U"], expected_u)
    assert float(out2["U"][0, 0]) == 7.5 and float(out2["U"][0, 3]) == 8.0

    s = ct.summarize_arm_series_2d(
        out2["tau_f32"].reshape(1, 1, 6), qd.reshape(1, 1, 6),
        np.zeros((1, 1), dtype=np.int32), np.zeros((1, 1), dtype=np.int8),
        np.zeros((1, 1), dtype=bool), dt_ms=1.0, local_tick_t=np.array([1]), substep_in_tick_t=np.array([0]),
    )
    assert s["axis_summary"]["velocity_over_nominal_samples"] == [1, 1, 1, 1, 1, 1]
    assert s["axis_summary"]["velocity_over_6rads_ref_samples"] == [1, 1, 0, 0, 0, 1]
    return "real velocity unclipped in U, current, nominal SPEED, and 6.0 rad/s reference"


def test_09_guard_never_modifies_legs_and_act18_feedback() -> str:
    orig_act = np.linspace(-0.5, 0.5, 36, dtype=np.float32).reshape(2, 18)
    defq = np.zeros((18,), dtype=np.float32)
    orig_cmd = orig_act.copy()
    orig_cmd[:, :12] = defq[:12] + np.float32(0.75) * orig_act[:, :12]
    orig_cmd[:, 12:] = defq[12:] + np.float32(2.65) * orig_act[:, 12:]
    q_send = orig_cmd[:, 12:].copy()
    q_send[0, 0] = np.float32(0.10)
    q_send[0, 1] = np.float32(-0.20)

    fb_act, changed, diff = ct.compute_act18_feedback(orig_act, orig_cmd, q_send, defq, arm_scale=2.65)
    assert np.array_equal(fb_act[:, :12], orig_act[:, :12])
    assert np.array_equal(fb_act[1], orig_act[1])
    assert np.array_equal(fb_act[0, 14:], orig_act[0, 14:])
    assert bool(changed[0, 0]) and bool(changed[0, 1]) and not bool(changed[0, 2:].any()) and not bool(changed[1].any())
    assert float(np.abs(diff[1]).max()) == 0.0
    return "arm feedback keeps legs & unchanged arm axes bit-identical; changed arm axes fed back via (q_send-default)/2.65"


def test_10_episode_reset_segmentation_and_no_cross_boundary() -> str:
    ep_ids = np.array([0] * 25 + [1] * 25, dtype=np.int32)
    vals = np.array([1.0] * 5 + [10.0] * 20 + [10.0] * 20 + [1.0] * 5, dtype=np.float64)
    w = ct.compute_episode_cut_windows_1d(vals, ep_ids, threshold=8.5, dt_ms=1.0, window_ms_list=(1, 10, 30, 100))
    assert w["longest_exceed_ms"] == 20.0 and w["total_exceed_ms"] == 40.0
    assert w["window_mean_peak"]["10"] == 10.0 and w["window_mean_peak"]["30"] is None and w["window_mean_peak"]["100"] is None
    hit = np.zeros((50, 1), dtype=bool)
    hit[27, 0] = True
    pre = ct.compute_pre_hit_mask_2d(hit, ep_ids[:, None], dt_ms=1.0, pre_window_ms=30.0)
    assert not bool(pre[:25, 0].any()) and bool(pre[25, 0]) and bool(pre[26, 0]) and not bool(pre[27, 0])
    return "sliding windows, longest run, and pre30 mask strictly cut at episode resets"


def test_11_synthetic_cross_skill_history_continuity() -> str:
    q = np.zeros((1, 6), dtype=np.float32)
    qd = np.zeros((1, 6), dtype=np.float32)
    q_min = np.full((6,), -2.5, dtype=np.float32)
    q_max = np.full((6,), 2.5, dtype=np.float32)
    prev_skill_a = np.full((1, 6), 0.20, dtype=np.float32)
    req_skill_b = np.full((1, 6), 0.50, dtype=np.float32)
    out = ct.compute_projected_arm_command_checked(
        req_skill_b, q, qd, q_min, q_max, joint_names=arm_guard.JOINTS,
        previous=prev_skill_a, max_delta_rad=np.full((6,), 0.05, dtype=np.float32),
    )
    assert float(np.max(np.abs(out["q_send_f32"] - prev_skill_a))) <= 0.05 + 1e-6
    assert float(out["recheck_conservative_a"][0]) <= 8.0
    return "preserved v1 cross-skill history continuity clamps step to <= 0.05 rad without history reset"


def test_12_first_and_last_tick_substep_and_clock_misalignment() -> str:
    import torch
    a1 = torch.zeros((8, 18), dtype=torch.float32)
    a2 = torch.ones((8, 18), dtype=torch.float32)
    assert ta.action_aligned(1, 1, a1, a1.clone()) and ta.action_aligned(1310, 1310, a1, a1.clone())
    assert not ta.action_aligned(1, 2, a1, a1.clone()) and not ta.action_aligned(1, 1, a1, a2)
    return "first/last tick action handoff and step alignment verified"


def test_13_pair_initial_state_mismatch_rejection() -> str:
    base = {
        "num_envs": 2,
        "traj_ids": [[1, 2], [3, 4]],
        "target_active": [[True, True], [True, True]],
        "target_zone_id": [[0, 1], [2, 3]],
        "post_jump_types": ["inferred_nominal", "inferred_post_jump"],
        "init_plan_sha256": "abc123",
        "root_state_w": [[0.0] * 13, [0.1] * 13],
        "q18": [[0.0] * 18, [0.0] * 18],
        "qd18": [[0.0] * 18, [0.0] * 18],
        "first_obs": [[0.0] * 104, [0.0] * 104],
        "first_action": [[0.0] * 18, [0.0] * 18],
        "target_pos": [[[0.5, 0.0, 1.0]] * 2] * 2,
        "target_times_s": [[1.5, 3.5], [1.6, 3.6]],
    }
    ok = ct.verify_initial_pair_alignment(base, json.loads(json.dumps(base)), tol=1e-5)
    assert ok["aligned"] is True and ok["overall_max_abs_diff"] == 0.0
    for mut in (
        lambda d: d["first_action"][0].__setitem__(0, 2e-5),
        lambda d: d["q18"][1].__setitem__(3, float("nan")),
        lambda d: d["traj_ids"][0].__setitem__(1, 999),
    ):
        bad = json.loads(json.dumps(base))
        mut(bad)
        err = False
        try:
            ct.verify_initial_pair_alignment(base, bad, tol=1e-5)
        except RuntimeError:
            err = True
        assert err
    return "pair initial alignment passes exact match and rejects >1e-5 float, NaN, and discrete mismatch"


def test_14_bms_strictly_gt_30ms_vs_exact_30ms() -> str:
    t_len = 80
    s12 = np.full((t_len, 3), 100.0, dtype=np.float64)
    ep = np.zeros((t_len, 3), dtype=np.int32)
    s12[10:40, 0] = 230.0  # exact 30 ms
    s12[10:41, 1] = 230.0  # 31 ms (strictly > 30 ms)
    s12[20:60, 2] = 230.0
    ep[40:, 2] = 1
    zeros = np.zeros_like(s12)
    rep = ct.summarize_leg_bms_1khz(s12, zeros, zeros, ep, dt_ms=1.0)
    assert rep["per_env_bms_longest_gt225_ms"] == [30.0, 31.0, 20.0]
    assert rep["envs_bms_strictly_gt_30ms"] == 1 and rep["bms_viol_env_ids"] == [1]
    return "BMS exact 30 ms passed, 31 ms flagged as violation, reset-split 20+20 ms unmerged"


def test_15_same_tick_term_and_censoring_and_pairing() -> str:
    # Part A: New corrected analytical field names (`pos_err_m`, `ori_err_deg`, `fault_category`, `net_clearance_m`)
    base_l = ta.ShotAndEpisodeLedger(num_envs=2, num_slots=3, suite="S3")
    proj_l = ta.ShotAndEpisodeLedger(num_envs=2, num_slots=3, suite="S3")
    for led in (base_l, proj_l):
        for e in (0, 1):
            led.register_episode_plan(
                e, 0, start_global_tick=0, target_times_s=[1.5, 3.5, 5.5], target_active=[True, True, True],
                target_pos=[[0.5, 0.0, 1.0]] * 3, target_zone_id=[1, 1, 1],
                init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"},
            )
    base_l.record_triggered_shot(0, 0, 0, global_tick=150, episode_tick=150, term_now=False, trunc_now=False, analytical={"legal_return": True, "fault_category": "legal", "pos_err_m": 0.05, "ori_err_deg": 4.0, "net_clearance_m": 0.25})
    proj_l.record_triggered_shot(0, 0, 0, global_tick=150, episode_tick=150, term_now=False, trunc_now=False, analytical={"legal_return": False, "fault_category": "net_fault", "pos_err_m": 0.06, "ori_err_deg": 6.0, "net_clearance_m": -0.04})
    base_l.record_triggered_shot(0, 0, 1, global_tick=350, episode_tick=350, term_now=True, trunc_now=False, analytical={"legal_return": True, "fault_category": "legal", "pos_err_m": 0.07, "ori_err_deg": 5.0, "net_clearance_m": 0.20})
    base_l.record_reset_event(0, global_tick=350, term_now=True, trunc_now=False, event_record={"event_id": "b0", "env_id": 0, "term_now": True})
    proj_l.record_triggered_shot(0, 0, 1, global_tick=350, episode_tick=350, term_now=False, trunc_now=False, analytical={"legal_return": True, "fault_category": "legal", "pos_err_m": 0.08, "ori_err_deg": 3.0, "net_clearance_m": None})

    base_l.finalize_window_end(400, per_env_final_elapsed_s=[0.5, 4.0])
    proj_l.finalize_window_end(400, per_env_final_elapsed_s=[4.0, 4.0])

    bsum = base_l.summarize(800)["shots_total"]
    assert bsum["same_tick_hit_and_term"] == 1 and bsum["historical_valid_shots"] == 1 and bsum["overdue_untriggered"] == 2
    pc = ct.build_pair_comparison(2, 3, base_l.shots, proj_l.shots, base_l.per_env_first_term_tick, proj_l.per_env_first_term_tick, {(0, 1): 7})
    ic = pc["initial_episode_paired_counts"]
    assert ic["common_triggered_slots"] == 2 and ic["base_only_legal"] == 1 and ic["proj_only_legal"] == 1
    assert ic["base_only_legal_projected_fault_categories"] == {"net_fault": 1}
    assert abs(ic["common_mean_pos_err_m"]["baseline"] - 0.06) < 1e-12
    assert abs(ic["common_mean_pos_err_m"]["projected"] - 0.07) < 1e-12
    assert ic["common_mean_net_clearance_m"]["baseline_valid_n"] == 2
    assert ic["common_mean_net_clearance_m"]["projected_valid_n"] == 1

    # Part B: Verify legacy misnamed keys (`ee_pos_err_m`, `failure_reason`) are NOT silently backfilled
    old_b = ta.ShotAndEpisodeLedger(num_envs=1, num_slots=1, suite="S3")
    old_p = ta.ShotAndEpisodeLedger(num_envs=1, num_slots=1, suite="S3")
    for led in (old_b, old_p):
        led.register_episode_plan(0, 0, start_global_tick=0, target_times_s=[1.5], target_active=[True], target_pos=[[0.5, 0.0, 1.0]], target_zone_id=[1], init_meta={"base_xy_m": [0.42, 0.0], "post_jump_type": "inferred_nominal"})
    old_b.record_triggered_shot(0, 0, 0, global_tick=150, episode_tick=150, term_now=False, trunc_now=False, analytical={"legal_return": True, "ee_pos_err_m": 0.99, "net_clearance_m": None})
    old_p.record_triggered_shot(0, 0, 0, global_tick=150, episode_tick=150, term_now=False, trunc_now=False, analytical={"legal_return": False, "failure_reason": "legacy_fake", "ee_pos_err_m": 0.88, "net_clearance_m": None})
    pc_old = ct.build_pair_comparison(1, 1, old_b.shots, old_p.shots, old_b.per_env_first_term_tick, old_p.per_env_first_term_tick, {})
    ic_old = pc_old["initial_episode_paired_counts"]
    assert ic_old["common_mean_pos_err_m"]["baseline"] is None and ic_old["common_mean_pos_err_m"]["projected"] is None
    assert ic_old["common_mean_net_clearance_m"]["baseline_valid_n"] == 0 and ic_old["base_only_legal_projected_fault_categories"] == {"unknown": 1}
    return "same-tick hit+term excluded, overdue vs censored split, new/old analytical pairing fields verified without backfilling"


def test_16_offline_evidence_and_source_hash_binding() -> str:
    src_hashes = {"/a/constrained_train.py": "1" * 64}
    good = {
        "schema": ct.OFFLINE_SCHEMA_EXPECTED,
        "job_id": JOB_ID,
        "run_dir": str(OUT_EXPECTED),
        "all_passed": True,
        "total_count": ct.OFFLINE_CASE_COUNT,
        "passed_count": ct.OFFLINE_CASE_COUNT,
        "source_sha256": src_hashes,
        "cases": [{"name": f"{i:02d}_case", "passed": True} for i in range(1, ct.OFFLINE_CASE_COUNT + 1)],
    }
    ct.validate_offline_evidence(good, OUT_EXPECTED, src_hashes)
    for mut_k, mut_v in (("job_id", "ETH-20261215-T06-v2"), ("source_sha256", {"/a/constrained_train.py": "2" * 64}), ("passed_count", ct.OFFLINE_CASE_COUNT - 1)):
        bad = json.loads(json.dumps(good))
        bad[mut_k] = mut_v
        rejected = False
        try:
            ct.validate_offline_evidence(bad, OUT_EXPECTED, src_hashes)
        except RuntimeError:
            rejected = True
        assert rejected
    return f"offline evidence binds T06-v3 job_id, run_dir, {ct.OFFLINE_CASE_COUNT} cases, and source_sha256"


# ---------------------------------------------------------------------------
# Preserved T06-v2 Arm Velocity-Box Tests (17..22), updated for Dual-Channel Hooks
# ---------------------------------------------------------------------------

def test_17_parity_vectors_exact_match_96_rows() -> str:
    ct.verify_regular_single_link_sha256(PARITY_NPZ_PATH, expected_sha256=PARITY_NPZ_SHA)
    with np.load(PARITY_NPZ_PATH, allow_pickle=False) as z:
        q_min = z["q_min_arm_rad"]
        q_max = z["q_max_arm_rad"]
        vbox = z["vbox"]
        assert np.array_equal(vbox, ct.VBOX_RAD_S)
        max_alpha_diff = 0.0
        for arm in ("baseline", "projected"):
            req = z[f"{arm}__q_request_arm"]
            q = z[f"{arm}__q_pre_arm"]
            qd = z[f"{arm}__qd_pre_arm"]
            assert req.shape == (48, 6)
            out = ct.compute_velocity_box_arm_command_checked(
                req, q, qd, q_min, q_max, joint_names=arm_guard.JOINTS, vbox_rad_s=vbox
            )
            assert np.array_equal(out["q_send_f32"], z[f"{arm}__sent"]), f"{arm} sent mismatch"
            assert np.array_equal(out["active"], z[f"{arm}__active"]), f"{arm} active mismatch"
            assert np.array_equal(out["tau_f32"], z[f"{arm}__tau"]), f"{arm} tau mismatch"
            assert np.array_equal(out["U"], z[f"{arm}__U"]), f"{arm} U mismatch"
            adiff = float(np.max(np.abs(out["alpha"] - z[f"{arm}__alpha"])))
            assert adiff <= 1e-11, f"{arm} alpha diff {adiff} > 1e-11"
            max_alpha_diff = max(max_alpha_diff, adiff)
    return f"96/96 arm parity vectors (48+48) exact on sent/active/tau/U; max alpha diff={max_alpha_diff:.3e}"


def test_18_independent_bisection_and_64_sign_corners() -> str:
    q_min = np.array([-2.618, 0.0, -2.967, -1.745, -1.22, -2.094], dtype=np.float32)
    q_max = np.array([2.618, 3.14, 0.0, 1.745, 1.22, 2.094], dtype=np.float32)
    q_rows = np.array([
        [0.0, 1.40, -1.40, 0.0, 0.0, 0.0],
        [0.0, 0.02, -0.02, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    qd_rows = np.array([
        [-0.509, -0.301, -0.231, 0.398, 0.031, 0.363],
        [1.0, -2.0, 2.0, -1.5, 1.0, -1.0],
    ], dtype=np.float32)
    req_rows = np.array([
        [1.5, 2.5, -0.2, -1.2, -1.0, 1.5],
        [1.0, 1.5, -1.5, 1.2, -1.0, 1.0],
    ], dtype=np.float32)

    out = ct.compute_velocity_box_arm_command_checked(req_rows, q_rows, qd_rows, q_min, q_max, joint_names=arm_guard.JOINTS)
    assert bool(out["active"].all()) and bool((out["anchor"][1] != 0.0).any())

    q64, v64 = q_rows.astype(np.float64), qd_rows.astype(np.float64)
    lo_t = np.clip(80.0 * (q_min.astype(np.float64) - q64) - 4.0 * v64, -ct.ARM_EFFORT_F64, ct.ARM_EFFORT_F64)
    hi_t = np.clip(80.0 * (q_max.astype(np.float64) - q64) - 4.0 * v64, -ct.ARM_EFFORT_F64, ct.ARM_EFFORT_F64)
    req_t = np.clip(80.0 * (np.clip(req_rows.astype(np.float64), q_min.astype(np.float64), q_max.astype(np.float64)) - q64) - 4.0 * v64, -ct.ARM_EFFORT_F64, ct.ARM_EFFORT_F64)
    anc = np.clip(0.0, lo_t, hi_t)
    U = out["U"]
    max_bisect_diff = 0.0
    for r in range(2):
        lo_a, hi_a = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo_a + hi_a)
            cand = anc[r] + mid * (req_t[r] - anc[r])
            if float(ct.compute_velocity_box_bound_a(cand, U[r])) <= 7.9999:
                lo_a = mid
            else:
                hi_a = mid
        max_bisect_diff = max(max_bisect_diff, abs(lo_a - float(out["alpha"][r])))
    assert max_bisect_diff <= 1e-11

    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=6)), dtype=np.float64)
    worst_corner_a = 0.0
    for r in range(2):
        tau_r = np.broadcast_to(out["tau_f64"][r], (64, 6))
        v_corners = signs * U[r]
        _, abs_c, cons_c, _, _ = ct.compute_arm_currents_three_ways(tau_r, v_corners)
        b_r = float(out["B_send_f64_a"][r])
        assert float(cons_c.max()) <= b_r + 1e-12 and float(abs_c.max()) <= b_r + 1e-12 and b_r <= 8.0
        worst_corner_a = max(worst_corner_a, float(cons_c.max()), float(abs_c.max()))
    return f"arm 50-step bisection diff={max_bisect_diff:.3e}; 64 sign corners max={worst_corner_a:.6f} A <= 8.0 A"


def test_19_outside_envelope_counterexample_and_v2_history_refusal() -> str:
    q = np.zeros((1, 6), dtype=np.float32)
    qd = np.zeros((1, 6), dtype=np.float32)
    q_min = np.full((6,), -2.5, dtype=np.float32)
    q_max = np.full((6,), 2.5, dtype=np.float32)
    q_req = np.full((1, 6), 2.0, dtype=np.float32)
    out = ct.compute_velocity_box_arm_command_checked(q_req, q, qd, q_min, q_max, joint_names=arm_guard.JOINTS)
    assert float(out["B_send_f64_a"][0]) <= 8.0
    qd_outside = np.copysign(2.0 * out["U"], out["tau_f64"])
    _, abs_out, cons_out, _, _ = ct.compute_arm_currents_three_ways(out["tau_f64"], qd_outside)
    assert float(cons_out[0]) > 8.5 and float(abs_out[0]) > 8.5

    prev_infeas = np.full((1, 6), 0.20, dtype=np.float32)
    req_b = np.full((1, 6), 0.50, dtype=np.float32)
    delta = np.full((6,), 0.05, dtype=np.float32)
    refused = False
    try:
        ct.compute_velocity_box_arm_command_checked(
            req_b, q, qd, q_min, q_max, joint_names=arm_guard.JOINTS, previous=prev_infeas, max_delta_rad=delta
        )
    except arm_guard.Infeasible:
        refused = True
    assert refused

    prev_feas = np.full((1, 6), 0.02, dtype=np.float32)
    out_feas = ct.compute_velocity_box_arm_command_checked(
        req_b, q, qd, q_min, q_max, joint_names=arm_guard.JOINTS, previous=prev_feas, max_delta_rad=delta
    )
    assert float(np.max(np.abs(out_feas["q_send_f32"] - prev_feas))) <= 0.05 + 1e-6 and float(out_feas["B_send_f64_a"][0]) <= 8.0
    return f"arm outside-envelope counterexample hits {cons_out[0]:.2f} A; 0.20±0.05 refused; feasible history passed"


def test_20_failfast_hook_call_counts_zero_after_refusal() -> str:
    q_min_a = np.full((6,), -2.0, dtype=np.float32)
    q_max_a = np.full((6,), 2.0, dtype=np.float32)
    q_min_l = np.full((12,), -2.0, dtype=np.float32)
    q_max_l = np.full((12,), 2.0, dtype=np.float32)
    ok_qa = np.zeros((2, 6), dtype=np.float32)
    ok_reqa = np.full((2, 6), 0.1, dtype=np.float32)
    ok_qda = np.zeros((2, 6), dtype=np.float32)
    ok_ql = np.zeros((2, 12), dtype=np.float32)
    ok_reql = np.full((2, 12), 0.05, dtype=np.float32)
    ok_qdl = np.zeros((2, 12), dtype=np.float32)

    def _run_case(
        *,
        arm_refusal_s: int | None = None,
        leg_refusal_s: int | None = None,
        post_write_bad_arm_s: int | None = None,
        post_write_bad_leg_s: int | None = None,
        leg_guard_enabled: bool = True,
    ) -> dict[str, int]:
        counts = {"apply": 0, "write": 0, "sim_step": 0, "update": 0}
        q_reqa_seq = [ok_reqa.copy() for _ in range(10)]
        q_prea_seq = [ok_qa.copy() for _ in range(10)]
        qd_prea_seq = [ok_qda.copy() for _ in range(10)]
        q_reql_seq = [ok_reql.copy() for _ in range(10)]
        q_prel_seq = [ok_ql.copy() for _ in range(10)]
        qd_prel_seq = [ok_qdl.copy() for _ in range(10)]
        if arm_refusal_s is not None:
            qd_prea_seq[arm_refusal_s] = np.full((2, 6), float("nan"), dtype=np.float32)
        if leg_refusal_s is not None:
            q_reql_seq[leg_refusal_s] = np.full((2, 12), 9.9, dtype=np.float32)  # out-of-domain refusal!
        last_sent = [None, None]
        sub_counter = [0]

        def _apply(q_send_a: np.ndarray, q_send_l: np.ndarray) -> None:
            counts["apply"] += 1
            last_sent[0] = q_send_a.copy()
            last_sent[1] = q_send_l.copy()

        def _write() -> dict[str, Any]:
            s_i = sub_counter[0]
            counts["write"] += 1
            tgt_a = last_sent[0].copy()
            tgt_l = last_sent[1].copy()
            if post_write_bad_arm_s == s_i:
                tgt_a[0, 0] += np.float32(0.5)
            if post_write_bad_leg_s == s_i:
                tgt_l[0, 0] += np.float32(0.5)
            tau_a = np.clip(np.float32(80.0) * (tgt_a - q_prea_seq[s_i]) - np.float32(4.0) * qd_prea_seq[s_i], -ct.ARM_EFFORT_F32, ct.ARM_EFFORT_F32)
            tau_l = np.clip(np.float32(38.0) * (tgt_l - q_prel_seq[s_i]) - np.float32(1.25) * qd_prel_seq[s_i], -ct.LEG_EFFORT_F32, ct.LEG_EFFORT_F32)
            return {
                "sim_tgt_arm_f32": tgt_a,
                "sim_tgt_leg_f32": tgt_l,
                "vel_tgt_all18_max_abs": 0.0,
                "eff_tgt_all18_max_abs": 0.0,
                "q_write_arm_f32": q_prea_seq[s_i].copy(),
                "qd_write_arm_f32": qd_prea_seq[s_i].copy(),
                "tau_applied_arm_f32": tau_a,
                "q_write_leg_f32": q_prel_seq[s_i].copy(),
                "qd_write_leg_f32": qd_prel_seq[s_i].copy(),
                "tau_applied_leg_f32": tau_l,
            }

        def _step() -> None:
            counts["sim_step"] += 1

        def _upd() -> None:
            counts["update"] += 1
            sub_counter[0] += 1

        aborted = False
        try:
            ct.run_stub_substep_loop(
                num_substeps=10,
                arm_guard_enabled=True,
                leg_guard_enabled=leg_guard_enabled,
                q_req_arm_seq=q_reqa_seq,
                q_pre_arm_seq=q_prea_seq,
                qd_pre_arm_seq=qd_prea_seq,
                q_min_arm_f32=q_min_a,
                q_max_arm_f32=q_max_a,
                q_req_leg_seq=q_reql_seq,
                q_pre_leg_seq=q_prel_seq,
                qd_pre_leg_seq=qd_prel_seq,
                q_min_leg_f32=q_min_l,
                q_max_leg_f32=q_max_l,
                orig_apply_action=_apply,
                orig_write_data_to_sim=_write,
                orig_sim_step=_step,
                orig_scene_update=_upd,
            )
        except ct.T06AbortError:
            aborted = True
        assert aborted, "Expected T06AbortError"
        return counts

    assert _run_case(arm_refusal_s=0) == {"apply": 0, "write": 0, "sim_step": 0, "update": 0}
    assert _run_case(arm_refusal_s=4) == {"apply": 4, "write": 4, "sim_step": 4, "update": 4}
    assert _run_case(leg_refusal_s=0) == {"apply": 0, "write": 0, "sim_step": 0, "update": 0}
    assert _run_case(leg_refusal_s=5) == {"apply": 5, "write": 5, "sim_step": 5, "update": 5}
    assert _run_case(post_write_bad_arm_s=3) == {"apply": 4, "write": 4, "sim_step": 3, "update": 3}
    assert _run_case(post_write_bad_leg_s=2) == {"apply": 3, "write": 3, "sim_step": 2, "update": 2}
    return "dual-channel fail-fast verified: arm/leg substep0=(0,0,0,0), mid-tick=(4/5), post-write bad=(3/2 sim_steps)"


def test_21_v1_precheck_refusal_isolation_no_chaining() -> str:
    qa = np.zeros((1, 6), dtype=np.float32)
    q_min_a = np.full((6,), -2.5, dtype=np.float32)
    q_max_a = np.full((6,), 2.5, dtype=np.float32)
    q_req_a = np.full((1, 6), 2.5, dtype=np.float32)
    ql = np.zeros((1, 12), dtype=np.float32)
    q_min_l = np.full((12,), -2.0, dtype=np.float32)
    q_max_l = np.full((12,), 2.0, dtype=np.float32)

    qd_regen = np.full((1, 6), -6.0, dtype=np.float32)
    err_code = None
    try:
        ct.guard_pre_apply_dispatch(
            arm_name="projected", arm_guard_enabled=True, leg_guard_enabled=True, local_tick=1, substep_in_tick=0,
            q_req_arm_f32=q_req_a, q_pre_arm_f32=qa, qd_pre_arm_f32=qd_regen, q_min_arm_f32=q_min_a, q_max_arm_f32=q_max_a,
            arm_joint_names=arm_guard.JOINTS,
            q_req_leg_f32=ql, q_pre_leg_f32=ql, qd_pre_leg_f32=ql, q_min_leg_f32=q_min_l, q_max_leg_f32=q_max_l,
            leg_joint_names=ct.LEG_JOINTS_12,
        )
    except ct.T06AbortError as exc:
        err_code = exc.reason["code"]
    assert err_code == "ERR_V1_PRECHECK_REFUSED", f"Got {err_code}"

    qd_mot = np.array([[2.0, -1.0, 1.5, 2.0, -1.5, 1.0]], dtype=np.float32)
    arm_out, _ = ct.guard_pre_apply_dispatch(
        arm_name="projected", arm_guard_enabled=True, leg_guard_enabled=True, local_tick=1, substep_in_tick=0,
        q_req_arm_f32=q_req_a, q_pre_arm_f32=qa, qd_pre_arm_f32=qd_mot, q_min_arm_f32=q_min_a, q_max_arm_f32=q_max_a,
        arm_joint_names=arm_guard.JOINTS,
        q_req_leg_f32=ql, q_pre_leg_f32=ql, qd_pre_leg_f32=ql, q_min_leg_f32=q_min_l, q_max_leg_f32=q_max_l,
        leg_joint_names=ct.LEG_JOINTS_12,
    )
    direct = ct.compute_velocity_box_arm_command_checked(q_req_a, qa, qd_mot, q_min_a, q_max_a, joint_names=arm_guard.JOINTS)
    assert np.array_equal(arm_out["q_send_f32"], direct["q_send_f32"]) and np.array_equal(arm_out["alpha"], direct["alpha"])
    return "v1 pre-check aborts on refusal without chaining; normal output bit-identical to direct velocity-box"


def test_22_dual_float32_float64_pd_recheck_and_bms_28v_separation() -> str:
    qa = np.zeros((1, 6), dtype=np.float32)
    qda = np.zeros((1, 6), dtype=np.float32)
    ql = np.zeros((1, 12), dtype=np.float32)
    q_send_a = np.full((1, 6), 0.5, dtype=np.float32)
    tau_high_a = np.clip(np.float32(80.0) * q_send_a, -ct.ARM_EFFORT_F32, ct.ARM_EFFORT_F32)
    code = None
    try:
        ct.guard_post_write_verify(
            arm_name="projected", arm_guard_enabled=True, leg_guard_enabled=True, local_tick=1, substep_in_tick=0,
            sim_tgt_arm_f32=q_send_a, expected_arm_f32=q_send_a,
            sim_tgt_leg_f32=ql, expected_leg_f32=ql, orig_leg_req_f32=ql,
            vel_tgt_all18_max_abs=0.0, eff_tgt_all18_max_abs=0.0,
            q_write_arm_f32=qa, qd_write_arm_f32=qda, q_pre_arm_f32=qa, qd_pre_arm_f32=qda, tau_applied_arm_f32=tau_high_a,
            q_write_leg_f32=ql, qd_write_leg_f32=ql, q_pre_leg_f32=ql, qd_pre_leg_f32=ql, tau_applied_leg_f32=ql,
            u64_arm=ct.VBOX_RAD_S[None, :],
        )
    except ct.T06AbortError as exc:
        code = exc.reason["code"]
    assert code == "ERR_POST_WRITE_ARM_POWER_BOUND_EXCEEDED"

    s12 = np.full((50, 2), 120.0, dtype=np.float64)
    lsig = np.full((50, 2), 60.0, dtype=np.float64)
    lcons = np.full((50, 2), 65.0, dtype=np.float64)
    ep = np.zeros((50, 2), dtype=np.int32)
    leg = ct.summarize_leg_bms_1khz(s12, lsig, lcons, ep, dt_ms=1.0)
    assert leg["envs_bms_strictly_gt_30ms"] == 0 and leg["envs_leg_abs_gt42a"] == 2 and leg["leg_current_abs_gt42a_ms"] == 100.0
    return "post-write arm power bound enforced before sim.step; BMS and 28V/42A leg risks reported independently"


# ---------------------------------------------------------------------------
# New T06-v3 Leg Paired-Ray, Dual-Arm Isolation & Pairing Tests (23..28)
# ---------------------------------------------------------------------------

def test_23_leg_vectors_exact_parity_96_rows() -> str:
    ct.verify_regular_single_link_sha256(LEG_VECTORS_PATH, expected_sha256=LEG_VECTORS_SHA)
    with np.load(LEG_VECTORS_PATH, allow_pickle=False) as z:
        jnames = tuple(str(x) for x in z["leg_joint_names"].tolist())
        assert jnames == ct.LEG_JOINTS_12
        assert np.array_equal(z["effort"].astype(np.float32), ct.LEG_EFFORT_F32)
        q_min = z["q_min"]
        q_max = z["q_max"]

        max_alpha_diff = 0.0
        max_b_diff = 0.0
        total_rows = 0
        for pfx in ("t02", "v1", "v2"):
            q = z[f"{pfx}__q"]
            qd = z[f"{pfx}__qd"]
            req = z[f"{pfx}__request"]
            assert q.shape == (32, 12) and qd.shape == (32, 12) and req.shape == (32, 12)
            out = ct.compute_leg_paired_ray_command_checked(req, q, qd, q_min, q_max, joint_names=jnames)
            assert out["q_send_f32"].dtype == z[f"{pfx}__sent"].dtype
            assert out["tau_f32"].dtype == z[f"{pfx}__tau"].dtype
            assert out["active"].dtype == z[f"{pfx}__active"].dtype
            assert np.array_equal(out["q_send_f32"], z[f"{pfx}__sent"]), f"{pfx} sent mismatch"
            assert np.array_equal(out["tau_f32"], z[f"{pfx}__tau"]), f"{pfx} tau mismatch"
            assert np.array_equal(out["active"], z[f"{pfx}__active"]), f"{pfx} active mismatch"

            adiff = float(np.max(np.abs(out["alpha"] - z[f"{pfx}__alpha"])))
            b_req_d = float(np.max(np.abs(out["B_req_a"] - z[f"{pfx}__B_req"])))
            b_s32_d = float(np.max(np.abs(out["B_send_f32_a"] - z[f"{pfx}__B_send"])))
            b_s64_d = float(np.max(np.abs(out["B_send_f64_a"] - z[f"{pfx}__B_send64"])))
            assert adiff <= 1e-10, f"{pfx} alpha diff {adiff} > 1e-10"
            assert max(b_req_d, b_s32_d, b_s64_d) <= 1e-9, f"{pfx} B diff > 1e-9"
            max_alpha_diff = max(max_alpha_diff, adiff)
            max_b_diff = max(max_b_diff, b_req_d, b_s32_d, b_s64_d)
            total_rows += 32
    return f"{total_rows}/96 leg vectors exact on sent/tau/active; max alpha diff={max_alpha_diff:.3e}, max B diff={max_b_diff:.3e}"


def test_24_leg_bisection_saturation_regen_nonzero_anchor_infeasible() -> str:
    q_min = np.full((12,), -1.5, dtype=np.float32)
    q_max = np.full((12,), 1.5, dtype=np.float32)

    # Row 0: Zero saturation (identity), low load
    # Row 1: Partial saturation + positive motoring power (>40 A -> projected)
    # Row 2: Full saturation + strong negative regen braking (Nneg > 40 A -> linear e/f branch active!)
    # Row 3: Non-zero anchor (q near q_min with negative velocity so lo_tau > 0) + mixed power
    q_rows = np.array([
        [0.0] * 12,
        [0.0] * 12,
        [0.0] * 12,
        [-1.49] * 4 + [0.0] * 8,
    ], dtype=np.float32)
    qd_rows = np.array([
        [0.1] * 12,
        [3.0] * 8 + [2.0] * 4,
        [-6.0] * 8 + [-5.0] * 4,
        [-4.0] * 4 + [4.0] * 4 + [3.0] * 4,
    ], dtype=np.float32)
    req_rows = np.array([
        [0.02] * 12,
        [0.30] * 4 + [1.20] * 4 + [1.20] * 4,
        [1.40] * 12,
        [1.00] * 12,
    ], dtype=np.float32)

    out = ct.compute_leg_paired_ray_command_checked(req_rows, q_rows, qd_rows, q_min, q_max, joint_names=ct.LEG_JOINTS_12)
    assert not bool(out["active"][0]) and np.array_equal(out["q_send_f32"][0], req_rows[0])
    assert bool(out["active"][1]) and bool(out["active"][2]) and bool(out["active"][3])
    assert bool((out["anchor"][3, :4] > 0.0).all()), "Expected positive non-zero anchor on row 3 axes 0..3"
    assert float(out["B_send_f32_a"].max()) <= 40.0 and float(out["B_send_f64_a"].max()) <= 40.0
    assert float(out["pre_abs_f32_a"].max()) <= 42.0 and float(out["pre_abs_f64_a"].max()) <= 42.0

    # Independent 50-step bisection oracle on rows 1, 2, 3
    q64, v64 = q_rows.astype(np.float64), qd_rows.astype(np.float64)
    lo_t = np.clip(38.0 * (q_min.astype(np.float64) - q64) - 1.25 * v64, -ct.LEG_EFFORT_F64, ct.LEG_EFFORT_F64)
    hi_t = np.clip(38.0 * (q_max.astype(np.float64) - q64) - 1.25 * v64, -ct.LEG_EFFORT_F64, ct.LEG_EFFORT_F64)
    req_t = np.clip(38.0 * (req_rows.astype(np.float64) - q64) - 1.25 * v64, -ct.LEG_EFFORT_F64, ct.LEG_EFFORT_F64)
    anc = np.clip(0.0, lo_t, hi_t)
    max_bisect_diff = 0.0
    for r in (1, 2, 3):
        lo_a, hi_a = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo_a + hi_a)
            cand = anc[r] + mid * (req_t[r] - anc[r])
            _, _, _, b_c, _, _ = ct.compute_leg_currents_three_ways(cand, v64[r])
            if float(b_c) <= 39.9999:
                lo_a = mid
            else:
                hi_a = mid
        max_bisect_diff = max(max_bisect_diff, abs(lo_a - float(out["alpha"][r])))
    assert max_bisect_diff <= 1e-11, f"Leg bisection diff {max_bisect_diff}"

    # Wrong 12-axis joint order rejected
    bad_order = list(ct.LEG_JOINTS_12)
    bad_order[0], bad_order[1] = bad_order[1], bad_order[0]
    for err_name, fn in (
        ("wrong_order", lambda: ct.compute_leg_paired_ray_command_checked(req_rows[:1], q_rows[:1], qd_rows[:1], q_min, q_max, joint_names=tuple(bad_order))),
        ("out_of_domain_req", lambda: ct.compute_leg_paired_ray_command_checked(np.full((1, 12), 1.6, dtype=np.float32), q_rows[:1], qd_rows[:1], q_min, q_max, joint_names=ct.LEG_JOINTS_12)),
        ("empty_domain", lambda: ct.compute_leg_paired_ray_command_checked(req_rows[:1], q_rows[:1], qd_rows[:1], np.full((12,), 1.0, dtype=np.float32), np.full((12,), -1.0, dtype=np.float32), joint_names=ct.LEG_JOINTS_12)),
        ("infeasible_anchor", lambda: ct.compute_leg_paired_ray_command_checked(
            np.full((1, 12), 1.0, dtype=np.float32),
            np.full((1, 12), -2.5, dtype=np.float32),
            np.full((1, 12), 5.0, dtype=np.float32),
            np.full((12,), 0.5, dtype=np.float32),
            np.full((12,), 1.5, dtype=np.float32),
            joint_names=ct.LEG_JOINTS_12,
        )),
    ):
        rejected = False
        try:
            fn()
        except (ValueError, arm_guard.Infeasible):
            rejected = True
        assert rejected, f"Expected rejection for {err_name}"
    return f"leg 50-step bisection diff={max_bisect_diff:.3e}; zero/partial/full sat, regen, nonzero anchor, bad order/OOD/infeasible rejected"


def test_25_leg_post_step_velocity_change_counterexample() -> str:
    # Proves 40 A pre-write bound leaves 2 A experimental margin, NOT a physical guarantee if qd_post jumps!
    q_min = np.full((12,), -1.5, dtype=np.float32)
    q_max = np.full((12,), 1.5, dtype=np.float32)
    q = np.zeros((1, 12), dtype=np.float32)
    qd_pre = np.full((1, 12), 1.0, dtype=np.float32)
    req = np.full((1, 12), 1.4, dtype=np.float32)
    out = ct.compute_leg_paired_ray_command_checked(req, q, qd_pre, q_min, q_max, joint_names=ct.LEG_JOINTS_12)
    assert bool(out["active"][0]) and float(out["B_send_f64_a"][0]) <= 40.0

    # Suppose post-integration leg velocity jumps by +3.5 rad/s in torque direction -> realized > 42 A!
    qd_post = qd_pre.astype(np.float64) + np.copysign(3.5, out["tau_f64"])
    _, abs_post, cons_post, _, _, _ = ct.compute_leg_currents_three_ways(out["tau_f64"], qd_post)
    assert float(abs_post[0]) > 42.0 and float(cons_post[0]) > 42.0
    return f"leg pre-write B={out['B_send_f64_a'][0]:.4f} A <= 40 A, but post-step velocity jump gives abs={abs_post[0]:.2f} A > 42 A"


def test_26_dual_arm_equivalence_and_cross_channel_isolation() -> str:
    qa = np.array([[0.1, 1.2, -1.1, 0.2, -0.3, 0.1]], dtype=np.float32)
    qda = np.array([[2.0, -1.5, 1.0, -3.0, 2.5, -2.0]], dtype=np.float32)
    q_req_a = np.array([[1.2, 2.3, -0.2, -1.0, 0.8, 1.4]], dtype=np.float32)
    q_min_a = np.array([-2.618, 0.0, -2.967, -1.745, -1.22, -2.094], dtype=np.float32)
    q_max_a = np.array([2.618, 3.14, 0.0, 1.745, 1.22, 2.094], dtype=np.float32)

    ql = np.zeros((1, 12), dtype=np.float32)
    qdl = np.full((1, 12), 4.0, dtype=np.float32)
    q_req_l = np.full((1, 12), 1.3, dtype=np.float32)
    q_min_l = np.full((12,), -1.5, dtype=np.float32)
    q_max_l = np.full((12,), 1.5, dtype=np.float32)

    # 1. Both baseline and projected produce BIT-IDENTICAL arm outputs on identical inputs!
    arm_base, leg_base = ct.guard_pre_apply_dispatch(
        arm_name="baseline", arm_guard_enabled=True, leg_guard_enabled=False, local_tick=1, substep_in_tick=0,
        q_req_arm_f32=q_req_a, q_pre_arm_f32=qa, qd_pre_arm_f32=qda, q_min_arm_f32=q_min_a, q_max_arm_f32=q_max_a,
        arm_joint_names=arm_guard.JOINTS,
        q_req_leg_f32=q_req_l, q_pre_leg_f32=ql, qd_pre_leg_f32=qdl, q_min_leg_f32=q_min_l, q_max_leg_f32=q_max_l,
        leg_joint_names=ct.LEG_JOINTS_12,
    )
    arm_proj, leg_proj = ct.guard_pre_apply_dispatch(
        arm_name="projected", arm_guard_enabled=True, leg_guard_enabled=True, local_tick=1, substep_in_tick=0,
        q_req_arm_f32=q_req_a, q_pre_arm_f32=qa, qd_pre_arm_f32=qda, q_min_arm_f32=q_min_a, q_max_arm_f32=q_max_a,
        arm_joint_names=arm_guard.JOINTS,
        q_req_leg_f32=q_req_l, q_pre_leg_f32=ql, qd_pre_leg_f32=qdl, q_min_leg_f32=q_min_l, q_max_leg_f32=q_max_l,
        leg_joint_names=ct.LEG_JOINTS_12,
    )
    assert np.array_equal(arm_base["q_send_f32"], arm_proj["q_send_f32"])
    assert np.array_equal(arm_base["tau_f32"], arm_proj["tau_f32"])
    assert np.array_equal(arm_base["alpha"], arm_proj["alpha"])
    assert np.array_equal(leg_base["q_send_f32"], q_req_l) and not bool(leg_base["active"][0])
    assert bool(leg_proj["active"][0]) and not np.array_equal(leg_proj["q_send_f32"], q_req_l)

    # 2. Disabling arm guard is strictly forbidden in T06-v3
    code_dis = None
    try:
        ct.guard_pre_apply_dispatch(
            arm_name="baseline", arm_guard_enabled=False, leg_guard_enabled=False, local_tick=1, substep_in_tick=0,
            q_req_arm_f32=q_req_a, q_pre_arm_f32=qa, qd_pre_arm_f32=qda, q_min_arm_f32=q_min_a, q_max_arm_f32=q_max_a,
            arm_joint_names=arm_guard.JOINTS,
            q_req_leg_f32=q_req_l, q_pre_leg_f32=ql, qd_pre_leg_f32=qdl, q_min_leg_f32=q_min_l, q_max_leg_f32=q_max_l,
            leg_joint_names=ct.LEG_JOINTS_12,
        )
    except ct.T06AbortError as exc:
        code_dis = exc.reason["code"]
    assert code_dis == "ERR_ARM_GUARD_DISABLED_FORBIDDEN_IN_V3"

    # 3. Cross-channel isolation in act18 feedback (arm fb never modifies legs; leg fb never modifies arm!)
    orig_act = np.linspace(-0.4, 0.4, 18, dtype=np.float32).reshape(1, 18)
    defq = np.zeros((18,), dtype=np.float32)
    orig_cmd = np.concatenate([defq[:12] + np.float32(0.75) * orig_act[:, :12], defq[12:] + np.float32(2.65) * orig_act[:, 12:]], axis=-1)
    act_after_arm, _, _ = ct.compute_act18_feedback(orig_act, orig_cmd, arm_proj["q_send_f32"], defq)
    assert np.array_equal(act_after_arm[:, :12], orig_act[:, :12])
    act_after_both, l_chg, _ = ct.compute_act18_leg_feedback(act_after_arm, orig_cmd, leg_proj["q_send_f32"], defq)
    assert np.array_equal(act_after_both[:, 12:], act_after_arm[:, 12:]) and bool(l_chg.any())

    # 4. Post-write rejects unauthorized leg mutation on baseline AND >40 A leg power bound on projected
    code_unauth = None
    try:
        ct.guard_post_write_verify(
            arm_name="baseline", arm_guard_enabled=True, leg_guard_enabled=False, local_tick=1, substep_in_tick=0,
            sim_tgt_arm_f32=arm_base["q_send_f32"], expected_arm_f32=arm_base["q_send_f32"],
            sim_tgt_leg_f32=leg_proj["q_send_f32"], expected_leg_f32=leg_proj["q_send_f32"], orig_leg_req_f32=q_req_l,
            vel_tgt_all18_max_abs=0.0, eff_tgt_all18_max_abs=0.0,
            q_write_arm_f32=qa, qd_write_arm_f32=qda, q_pre_arm_f32=qa, qd_pre_arm_f32=qda, tau_applied_arm_f32=arm_base["tau_f32"],
            q_write_leg_f32=ql, qd_write_leg_f32=qdl, q_pre_leg_f32=ql, qd_pre_leg_f32=qdl, tau_applied_leg_f32=leg_proj["tau_f32"],
            u64_arm=arm_base["U"],
        )
    except ct.T06AbortError as exc:
        code_unauth = exc.reason["code"]
    assert code_unauth == "ERR_UNAUTHORIZED_LEG_MODIFICATION_ON_BASELINE"

    code_leg_pwr = None
    try:
        ct.guard_post_write_verify(
            arm_name="projected", arm_guard_enabled=True, leg_guard_enabled=True, local_tick=1, substep_in_tick=0,
            sim_tgt_arm_f32=arm_proj["q_send_f32"], expected_arm_f32=arm_proj["q_send_f32"],
            sim_tgt_leg_f32=q_req_l, expected_leg_f32=q_req_l, orig_leg_req_f32=q_req_l,
            vel_tgt_all18_max_abs=0.0, eff_tgt_all18_max_abs=0.0,
            q_write_arm_f32=qa, qd_write_arm_f32=qda, q_pre_arm_f32=qa, qd_pre_arm_f32=qda, tau_applied_arm_f32=arm_proj["tau_f32"],
            q_write_leg_f32=ql, qd_write_leg_f32=qdl, q_pre_leg_f32=ql, qd_pre_leg_f32=qdl, tau_applied_leg_f32=leg_base["tau_f32"],
            u64_arm=arm_proj["U"],
        )
    except ct.T06AbortError as exc:
        code_leg_pwr = exc.reason["code"]
    assert code_leg_pwr == "ERR_POST_WRITE_LEG_POWER_BOUND_EXCEEDED"
    return "baseline & projected arm outputs bit-identical; arm_guard=False refused; cross-channel isolation & post-write guards enforced"


def test_27_g_shots_recompute_44_common_slots_regression() -> str:
    ct.verify_regular_single_link_sha256(G_SHOTS_PATH, expected_sha256=G_SHOTS_SHA)
    base_shots: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    proj_shots: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    with open(G_SHOTS_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (str(r["suite"]), int(r["env_id"]), int(r["episode_id"]), int(r["slot_idx"]))
            if r["arm"] == "baseline":
                base_shots[k] = r
            elif r["arm"] == "projected":
                proj_shots[k] = r

    pc = ct.build_pair_comparison(
        8, 6, base_shots, proj_shots,
        {e: None for e in range(8)}, {e: (731 if e == 2 else None) for e in range(8)}, {},
    )
    ic = pc["initial_episode_paired_counts"]
    assert ic["common_triggered_slots"] == 44
    assert ic["both_legal"] == 29
    assert ic["base_only_legal"] == 6
    assert ic["proj_only_legal"] == 5
    assert ic["both_illegal"] == 4
    assert ic["base_only_legal_projected_fault_categories"] == {"net_fault": 4, "miss_gt_12cm": 1, "never_reached_net": 1}
    assert abs(ic["common_mean_pos_err_m"]["baseline"] - 0.054109) < 1e-5
    assert abs(ic["common_mean_pos_err_m"]["projected"] - 0.055608) < 1e-5
    assert ic["common_mean_net_clearance_m"]["baseline_valid_n"] == 40
    assert ic["common_mean_net_clearance_m"]["projected_valid_n"] == 40
    return "G/shots.jsonl 44 common ep0 slots exact: 29/6/5/4, 6 lost cats (4/1/1), pos_err 0.054109/0.055608 m, clearance n=40/40"


def test_28_leg_reset_segmentation_and_bms_42a_separation() -> str:
    t_len = 60
    tau = np.zeros((t_len, 2, 12), dtype=np.float64)
    qd = np.zeros((t_len, 2, 12), dtype=np.float64)
    ep = np.zeros((t_len, 2), dtype=np.int32)
    ep[30:, 0] = 1  # reset at t=30 on env 0!
    phase = np.zeros((t_len, 2), dtype=np.int8)
    hit = np.zeros((t_len, 2), dtype=bool)
    hit[33, 0] = True  # hit at t=33 in ep1 -> pre30 MUST NOT cross back into ep0 (<30)!

    # Inject >42 A on env 0 across t=10..45 (split into 20 ms in ep0 + 15 ms in ep1 -> longest must be 20 ms!)
    tau[10:45, 0, :] = 18.0
    qd[10:45, 0, :] = 2.0  # loss = 12*(18/1.15)^2 = 2940 W, mech = 432 W -> ~120.4 A > 42 A!

    s_leg = ct.summarize_leg_series_2d(
        tau, qd, ep, phase, hit, dt_ms=1.0,
        local_tick_t=np.arange(1, t_len + 1), substep_in_tick_t=np.zeros((t_len,), dtype=np.int32),
    )
    assert s_leg["total"]["absolute"]["total_exceed_ms"] if "total_exceed_ms" in s_leg["total"]["absolute"] else s_leg["total"]["absolute"]["gt42_ms"] == 35.0
    assert s_leg["total"]["absolute"]["longest_gt42_ms"] == 20.0
    assert s_leg["total"]["absolute"]["window_mean_peak_a"]["10"] is not None
    assert s_leg["total"]["absolute"]["window_mean_peak_a"]["100"] is None  # max segment len = 30
    assert s_leg["pre30"]["absolute"]["samples"] == 3  # only t=30,31,32 in ep1!

    # Verify theoretical 40 A budget upper bound on sum(|tau|) <= 1.15 * sqrt(12 * 28 * 40) ~ 133.32 Nm
    max_sum12_at_40a = 1.15 * np.sqrt(12.0 * 28.0 * 40.0)
    assert 133.30 < max_sum12_at_40a < 133.35
    return f"leg reset-cut longest_gt42=20 ms (total 35 ms), pre30=3 samples (no ep0 bleed), 40 A sum12 bound={max_sum12_at_40a:.2f} Nm"


TESTS: list[tuple[str, Callable[[], str]]] = [
    ("01_isolation_no_isaac_or_gpu", test_01_isolation_no_isaac_or_gpu),
    ("02_strict_cli_rejections", test_02_strict_cli_rejections),
    ("03_locked_input_and_digest_negative_mocks", test_03_locked_input_and_digest_negative_mocks),
    ("04_six_axis_wrong_order_rejected", test_04_six_axis_wrong_order_rejected),
    ("05_unconstrained_identity_and_float32_roundtrip", test_05_unconstrained_identity_and_float32_roundtrip),
    ("06_torque_saturation_and_regen_braking", test_06_torque_saturation_and_regen_braking),
    ("07_infeasible_refusal_no_fallback", test_07_infeasible_refusal_no_fallback),
    ("08_velocity_unclipped_and_6rads_reference", test_08_velocity_unclipped_and_6rads_reference),
    ("09_guard_never_modifies_legs_and_act18_feedback", test_09_guard_never_modifies_legs_and_act18_feedback),
    ("10_episode_reset_segmentation_and_no_cross_boundary", test_10_episode_reset_segmentation_and_no_cross_boundary),
    ("11_synthetic_cross_skill_history_continuity", test_11_synthetic_cross_skill_history_continuity),
    ("12_first_and_last_tick_substep_and_clock_misalignment", test_12_first_and_last_tick_substep_and_clock_misalignment),
    ("13_pair_initial_state_mismatch_rejection", test_13_pair_initial_state_mismatch_rejection),
    ("14_bms_strictly_gt_30ms_vs_exact_30ms", test_14_bms_strictly_gt_30ms_vs_exact_30ms),
    ("15_same_tick_term_and_censoring_and_pairing", test_15_same_tick_term_and_censoring_and_pairing),
    ("16_offline_evidence_and_source_hash_binding", test_16_offline_evidence_and_source_hash_binding),
    ("17_parity_vectors_exact_match_96_rows", test_17_parity_vectors_exact_match_96_rows),
    ("18_independent_bisection_and_64_sign_corners", test_18_independent_bisection_and_64_sign_corners),
    ("19_outside_envelope_counterexample_and_v2_history_refusal", test_19_outside_envelope_counterexample_and_v2_history_refusal),
    ("20_failfast_hook_call_counts_zero_after_refusal", test_20_failfast_hook_call_counts_zero_after_refusal),
    ("21_v1_precheck_refusal_isolation_no_chaining", test_21_v1_precheck_refusal_isolation_no_chaining),
    ("22_dual_float32_float64_pd_recheck_and_bms_28v_separation", test_22_dual_float32_float64_pd_recheck_and_bms_28v_separation),
    ("23_leg_vectors_exact_parity_96_rows", test_23_leg_vectors_exact_parity_96_rows),
    ("24_leg_bisection_saturation_regen_nonzero_anchor_infeasible", test_24_leg_bisection_saturation_regen_nonzero_anchor_infeasible),
    ("25_leg_post_step_velocity_change_counterexample", test_25_leg_post_step_velocity_change_counterexample),
    ("26_dual_arm_equivalence_and_cross_channel_isolation", test_26_dual_arm_equivalence_and_cross_channel_isolation),
    ("27_g_shots_recompute_44_common_slots_regression", test_27_g_shots_recompute_44_common_slots_regression),
    ("28_leg_reset_segmentation_and_bms_42a_separation", test_28_leg_reset_segmentation_and_bms_42a_separation),
]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="T06-v3 pure-CPU offline test runner", allow_abbrev=False)
    p.add_argument("--job", required=True)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)

    if args.job != JOB_ID:
        raise ValueError(f"Only --job {JOB_ID} is accepted")
    out_path = Path(args.output)
    expected_out_file = OUT_EXPECTED / "offline_tests.json"
    if out_path != expected_out_file:
        raise ValueError(f"--output must be exact {expected_out_file}")
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite {out_path}")

    src_sha_path = OUT_EXPECTED / "source.sha256"
    ct.verify_regular_single_link_sha256(src_sha_path)
    src_hashes = ct.parse_source_sha256_file(src_sha_path)
    for fpath_str, fhash in src_hashes.items():
        ct.verify_regular_single_link_sha256(Path(fpath_str), expected_sha256=fhash)

    case_results: list[dict[str, Any]] = []
    passed = 0
    for name, fn in TESTS:
        try:
            detail = fn()
            case_results.append({"name": name, "passed": True, "detail": detail})
            passed += 1
        except Exception as exc:
            case_results.append({"name": name, "passed": False, "error": f"{type(exc).__name__}: {exc}"})

    all_passed = passed == len(TESTS)
    report = {
        "schema": ct.OFFLINE_SCHEMA_EXPECTED,
        "job_id": JOB_ID,
        "run_dir": str(OUT_EXPECTED),
        "total_count": len(TESTS),
        "passed_count": passed,
        "all_passed": all_passed,
        "source_sha256": src_hashes,
        "cases": case_results,
    }
    with open(out_path, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    print(f"T06-v3 offline tests: {passed}/{len(TESTS)} passed (all_passed={all_passed})")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
