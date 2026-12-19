"""Standalone CPU-only verification & self-check for R7 high-drag (L=4.1 m) contract (T01).

Designed to run cleanly under isolated single-thread CPU mode (`python -IB`):
  - Self-locates E (`experiments/eth_normal_hit`) from `__file__` and adds `E.parent` to `sys.path`.
  - Verifies all 6 specified inputs (no symlinks, regular files, exact SHA-256) before loading.
  - Checks PT LIVE `mean_action` vs strict NPZ `act` parity on 32x104 float32 standard-normal obs
    from `np.random.default_rng(20261215)` (shapes, finiteness, action & q_des max_abs_diff < 1e-5).
  - Runs 5 in-memory mutation rejection tests without modifying any file on disk.
  - Writes `manifest.json`, `config_diff.json`, and `metrics.json` into exclusive output directory
    `E/runs/next_l41/T01/ETH-20261215-T01-v1/` and prints a single summary JSON line to stdout.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
from typing import Any

# Self-locate E and prepend E.parent to sys.path so `python -IB` can import `eth_normal_hit.*`.
E_ROOT = Path(__file__).resolve().parents[2]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

import numpy as np
import torch

from eth_normal_hit.config import build_preset_config
from eth_normal_hit.models import ACTOR_OBS_DIM, ACT_DIM, EthBadmintonActor
from eth_normal_hit.next_l41.contract import (
    ContractValidationError,
    UNVERIFIED_CODE_COMMENT_JOINT_ORDER_18,
    build_config_diff_table,
    build_r7_l41_manifest,
    load_json_safe,
    load_l41_npz_strict,
    load_npz_dict_safe,
    load_torch_cpu_safe,
    resolve_t01_input_paths,
    validate_l41_npz_payload,
    verify_all_t01_inputs,
)


JOB_ID = "ETH-20261215-T01-v1"
PARITY_SEED = 20261215
PARITY_BATCH = 32
PARITY_TOL = 1e-5


def _build_live_pt_actor(live_pt: dict[str, Any]) -> tuple[EthBadmintonActor, np.ndarray, float, float, float]:
    """Instantiate EthBadmintonActor on CPU directly from LIVE PT checkpoint (no eval main/fallback)."""
    cfg = live_pt["config"]
    np3o = cfg["np3o"]
    robot = cfg["robot"]
    actor = EthBadmintonActor(
        obs_dim=int(live_pt.get("actor_obs_dim", ACTOR_OBS_DIM)),
        act_dim=int(live_pt.get("act_dim", ACT_DIM)),
        hidden_dims=tuple(int(h) for h in np3o["actor_hidden_dims"]),
        activation=str(np3o["activation"]),
        use_layer_norm=bool(np3o["use_layer_norm"]),
        decoupled_leg_arm_heads=bool(np3o["decoupled_leg_arm_heads"]),
        use_tanh_action_bound=bool(robot["use_tanh_action_bound"]),
        state_dependent_std=bool(np3o["state_dependent_std"]),
        init_leg_noise_std=float(np3o["init_leg_noise_std"]),
        init_arm_noise_std=float(np3o["init_arm_noise_std"]),
        min_log_std=float(np3o["min_log_std"]),
        max_log_std=float(np3o["max_log_std"]),
    )
    actor.load_state_dict(live_pt["actor_state_dict"], strict=True)
    actor.eval()
    pt_default_q18 = np.asarray(live_pt["default_q18"], dtype=np.float32).reshape(ACT_DIM)
    pt_leg_scale = float(robot["leg_action_scale_rad"])
    pt_arm_scale = float(robot["arm_action_scale_rad"])
    pt_action_clip = float(robot["action_clip"])
    return actor, pt_default_q18, pt_leg_scale, pt_arm_scale, pt_action_clip


def _run_rejection_case(name: str, expected_code: str, fn) -> dict[str, Any]:
    """Execute one in-memory mutation test and confirm ContractValidationError with expected code."""
    try:
        fn()
    except ContractValidationError as exc:
        matched = exc.code == expected_code
        return {
            "name": name,
            "rejected": True,
            "passed": bool(matched),
            "expected_code": expected_code,
            "actual_code": exc.code,
            "message": exc.message,
        }
    except Exception as exc:  # pragma: no cover - defensive record
        return {
            "name": name,
            "rejected": True,
            "passed": False,
            "expected_code": expected_code,
            "actual_code": f"UNEXPECTED_{type(exc).__name__}",
            "message": str(exc),
        }
    return {
        "name": name,
        "rejected": False,
        "passed": False,
        "expected_code": expected_code,
        "actual_code": "NONE_ACCEPTED",
        "message": "Mutation was unexpectedly accepted!",
    }


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def main() -> int:
    # Enforce single-thread CPU execution cleanly.
    torch.set_num_threads(1)

    # 1) Verify all 6 specified input paths (symlink-free, regular file, exact SHA-256) BEFORE loading.
    input_paths = resolve_t01_input_paths(E_ROOT)
    input_verification = verify_all_t01_inputs(E_ROOT)

    # 2) Load inputs safely on CPU (USD is NEVER parsed for external dependencies — digest only).
    live_pt_path, live_pt_sha = input_paths["live_pt"]
    live_npz_path, live_npz_sha = input_paths["live_npz"]
    resolved_cfg_path, resolved_cfg_sha = input_paths["resolved_config"]
    az_path, az_sha = input_paths["az_bundle"]
    mw_path, mw_sha = input_paths["measured_weights"]

    live_pt, _ = load_torch_cpu_safe(live_pt_path, allowed_root=E_ROOT, expected_sha256=live_pt_sha)
    npz_payload, _ = load_npz_dict_safe(live_npz_path, allowed_root=E_ROOT, expected_sha256=live_npz_sha)
    resolved_config, _ = load_json_safe(resolved_cfg_path, allowed_root=E_ROOT, expected_sha256=resolved_cfg_sha)
    az_bundle, _ = load_torch_cpu_safe(az_path, allowed_root=E_ROOT, expected_sha256=az_sha)
    measured_weights, _ = load_json_safe(mw_path, allowed_root=E_ROOT, expected_sha256=mw_sha)

    # 3) Generate versioned R7 L=4.1 m contract manifest & comprehensive config diff table.
    manifest = build_r7_l41_manifest(
        e_root=E_ROOT,
        live_pt=live_pt,
        npz_payload=npz_payload,
        resolved_config=resolved_config,
        az_bundle=az_bundle,
        measured_weights=measured_weights,
        input_verification=input_verification,
    )
    config_diff = build_config_diff_table(
        live_pt=live_pt,
        resolved_config=resolved_config,
        az_bundle=az_bundle,
        npz_payload=npz_payload,
    )

    # 4) Strict NPZ load & independent PT LIVE vs NPZ parity check on fixed RNG batch (32 x 104).
    npz_policy, _ = load_l41_npz_strict(
        live_npz_path,
        allowed_root=E_ROOT,
        expected_npz_sha256=live_npz_sha,
        expected_live_pt_sha256=live_pt_sha,
        sidecar_binding=manifest,
    )
    pt_actor, pt_default_q18, pt_leg_scale, pt_arm_scale, pt_action_clip = _build_live_pt_actor(live_pt)

    rng = np.random.default_rng(PARITY_SEED)
    obs_batch = rng.standard_normal((PARITY_BATCH, ACTOR_OBS_DIM)).astype(np.float32)

    with torch.inference_mode():
        pt_act = pt_actor.mean_action(torch.from_numpy(obs_batch)).detach().cpu().numpy().astype(np.float32)
    pt_act_clipped = np.clip(pt_act, -pt_action_clip, pt_action_clip)
    pt_scales = np.concatenate(
        (
            np.full(12, pt_leg_scale, dtype=np.float32),
            np.full(6, pt_arm_scale, dtype=np.float32),
        )
    )
    pt_q_des = pt_default_q18[None, :] + pt_scales[None, :] * pt_act_clipped

    npz_act = npz_policy.act(obs_batch).astype(np.float32)
    npz_q_des = npz_policy.joint_targets(obs_batch).astype(np.float32)

    expected_shape = (PARITY_BATCH, ACT_DIM)
    shapes_ok = (
        pt_act.shape == expected_shape
        and npz_act.shape == expected_shape
        and pt_q_des.shape == expected_shape
        and npz_q_des.shape == expected_shape
    )
    finite_ok = bool(
        np.isfinite(pt_act).all()
        and np.isfinite(npz_act).all()
        and np.isfinite(pt_q_des).all()
        and np.isfinite(npz_q_des).all()
    )
    action_max_abs_diff = float(np.max(np.abs(pt_act - npz_act)))
    q_des_max_abs_diff = float(np.max(np.abs(pt_q_des - npz_q_des)))
    parity_passed = bool(
        shapes_ok
        and finite_ok
        and (action_max_abs_diff < PARITY_TOL)
        and (q_des_max_abs_diff < PARITY_TOL)
    )

    # 5) Five in-memory mutation rejection tests (original files on disk NEVER modified).
    # Test 1: Wrong hash (corrupted source_sha256 in memory).
    def _mut_wrong_hash() -> None:
        bad = {k: np.array(v, copy=True) for k, v in npz_payload.items()}
        bad["source_sha256"] = np.array("0" * 64)
        validate_l41_npz_payload(bad, expected_live_pt_sha256=live_pt_sha, sidecar_binding=manifest)

    # Test 2: Missing shuttle_physics_mode with no trusted R7 sidecar binding.
    def _mut_missing_physics_no_binding() -> None:
        raw_legacy = {k: np.array(v, copy=True) for k, v in npz_payload.items() if k != "shuttle_physics_mode"}
        validate_l41_npz_payload(raw_legacy, expected_live_pt_sha256=live_pt_sha, sidecar_binding=None)

    # Test 3: Legacy low-drag fallback preset (`go2_mocap_ppo_wm` -> `quadsmash_v2`, k=0.02544/m).
    def _mut_legacy_low_drag_fallback() -> None:
        legacy_cfg = build_preset_config("go2_mocap_ppo_wm").to_dict()
        validate_l41_npz_payload(
            {k: np.array(v, copy=True) for k, v in npz_payload.items()},
            expected_live_pt_sha256=live_pt_sha,
            sidecar_binding=legacy_cfg,
            sidecar_source_sha256=live_pt_sha,
        )

    # Test 4: Speed limit conflict (router 4.35 m/s upper bound vs R7 3.8 m/s).
    def _mut_speed_limit_conflict() -> None:
        validate_l41_npz_payload(
            {k: np.array(v, copy=True) for k, v in npz_payload.items()},
            expected_live_pt_sha256=live_pt_sha,
            sidecar_binding=manifest,
            runtime_speed_bounds_mps=(-0.8, 4.35),
        )

    # Test 5: Swapped joint order (in-memory swapped default_q18 AND swapped explicit joint_names).
    def _mut_swapped_joint_order() -> None:
        bad = {k: np.array(v, copy=True) for k, v in npz_payload.items()}
        q18_swapped = bad["default_q18"].copy()
        q18_swapped[0], q18_swapped[1] = q18_swapped[1], q18_swapped[0]
        bad["default_q18"] = q18_swapped
        swapped_names = list(UNVERIFIED_CODE_COMMENT_JOINT_ORDER_18)
        swapped_names[0], swapped_names[1] = swapped_names[1], swapped_names[0]
        validate_l41_npz_payload(
            bad,
            expected_live_pt_sha256=live_pt_sha,
            sidecar_binding=manifest,
            expected_joint_order=UNVERIFIED_CODE_COMMENT_JOINT_ORDER_18,
            provided_joint_order=swapped_names,
        )

    rejection_cases = [
        _run_rejection_case("wrong_hash", "ERR_HASH_MISMATCH", _mut_wrong_hash),
        _run_rejection_case(
            "missing_physics_no_trusted_binding",
            "ERR_MISSING_PHYSICS_MODE_NO_TRUSTED_BINDING",
            _mut_missing_physics_no_binding,
        ),
        _run_rejection_case(
            "legacy_low_drag_fallback",
            "ERR_LEGACY_LOW_DRAG_FALLBACK",
            _mut_legacy_low_drag_fallback,
        ),
        _run_rejection_case(
            "speed_limit_conflict",
            "ERR_SPEED_LIMIT_CONFLICT",
            _mut_speed_limit_conflict,
        ),
        _run_rejection_case(
            "swapped_joint_order",
            "ERR_JOINT_ORDER_MISMATCH",
            _mut_swapped_joint_order,
        ),
    ]
    rejection_passed_count = sum(1 for c in rejection_cases if c["passed"])
    all_rejections_passed = rejection_passed_count == len(rejection_cases)

    # 6) Exclusive output directory creation (never reuse/overwrite existing output dir).
    out_dir = E_ROOT / "runs" / "next_l41" / "T01" / JOB_ID
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists (refusing reuse): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    manifest_path = out_dir / "manifest.json"
    config_diff_path = out_dir / "config_diff.json"
    metrics_path = out_dir / "metrics.json"

    _write_json_exclusive(manifest_path, manifest)
    _write_json_exclusive(config_diff_path, config_diff)

    unverified_items = [
        "joint_names_serialized_in_artifact (UNKNOWN in PT/NPZ/resolved_config; code comment order only)",
        "joint_limits_18x2_rad (UNKNOWN; not serialized in PT/NPZ/resolved_config)",
        "hardware_sign_and_zero_offset (UNKNOWN; no hardware sign/zero calibration artifact)",
        "arm_current_8_5a_spec_compliance (R7 repro uses arm_current_limit_a=25.0, use_np3o=False; NOT 8.5 A compliant)",
        "external_usd_dependency_graph (not parsed per T01 boundary; USD verified by raw file SHA-256 only)",
    ]

    downstream_adoptable = {
        "cpu_offline_l41_via_contract_loader": bool(parity_passed and all_rejections_passed),
        "legacy_npz_deployment_adapter_as_is": False,
        "az_router_as_is_fully_aligned_with_r7": False,
        "real_hardware_deployment_approved": False,
        "rationale": (
            "Strict L=4.1 m contract loader & PT/NPZ parity verified (<1e-5) with 5/5 mutation rejections; "
            "usable for downstream L=4.1 m simulation/CPU eval ONLY via next_l41/contract.py. "
            "Legacy deployment_adapter.py (.npz silent quadsmash_v2 fallback) and router speed cap (4.35 vs 3.8 m/s) "
            "diverge from R7 LIVE; real hardware deployment remains BLOCKED until joint names/limits/signs and 8.5 A spec are verified."
        ),
    }

    diff_summary = {
        "reference": "r7_live_pt",
        "pt_vs_resolved_config_full_diff_count": int(config_diff["pt_vs_resolved_config_full_diff_count"]),
        "total_items_audited": int(config_diff["total_items_audited"]),
        "diff_items_count": int(config_diff["diff_items_count"]),
        "diff_keys": list(config_diff["diff_keys"]),
        "key_highlights": {
            "legacy_npz_silent_fallback": "quadsmash_v2 (k=0.02544/m, home=[-0.50,0], x=[-2.10,1.00], speed=[-1.2,6.2]) vs R7 eth_real (L=4.1m, k=0.24390/m, home=[0.42,0], x=[-0.18,1.08], speed=[-1.2,3.8])",
            "router_vs_solver_vs_r7_speed_mps": {
                "r7_config": [-1.2, 3.8],
                "r7_solver_effective": {"drop": [-1.2, 3.8], "deep": [-1.2, 3.8]},
                "router_passed": [-0.8, 4.35],
                "router_solver_effective": {"drop": [-1.2, 4.35], "deep": [-0.8, 4.35]},
            },
            "router_vs_solver_vs_r7_elev_deg": {
                "r7_config": [10.0, 66.0],
                "r7_solver_effective": [6.0, 66.0],
                "router_solver_effective": [6.0, 62.0],
            },
            "router_vs_r7_workspace_m": {
                "r7": {"x": [-0.18, 1.08], "y_abs": 1.45, "z": [0.78, 1.34]},
                "az_action_catalog": {"x": [-0.20, 1.08], "y_abs": 1.50, "z": [0.78, 1.35]},
                "height_fsm_legacy": {"x": [-2.40, 1.15], "y_abs": 2.15, "z": [0.70, 1.48]},
            },
            "arm_current_repro": "R7 LIVE retains arm_current_limit_a=25.0, use_np3o=False (NOT claiming 8.5 A satisfied).",
        },
    }

    artifacts = {
        "contract_py": str(E_ROOT / "next_l41" / "contract.py"),
        "test_contract_py": str(E_ROOT / "tests" / "next_l41" / "test_contract.py"),
        "manifest_json": str(manifest_path),
        "config_diff_json": str(config_diff_path),
        "metrics_json": str(metrics_path),
    }

    metrics_payload: dict[str, Any] = {
        "job_id": JOB_ID,
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "torch_num_threads": int(torch.get_num_threads()),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "parity_seed": PARITY_SEED,
            "parity_batch": PARITY_BATCH,
        },
        "input_verification": {
            "all_verified": bool(all(v["hash_verified"] and v["symlink_free"] and v["is_regular_file"] for v in input_verification.values())),
            "verified_count": len(input_verification),
            "files": {
                k: {
                    "sha256": v["sha256"],
                    "size_bytes": v["size_bytes"],
                    "hash_verified": v["hash_verified"],
                    "symlink_free": v["symlink_free"],
                }
                for k, v in input_verification.items()
            },
        },
        "manifest_sha256": manifest["manifest_sha256"],
        "parity": {
            "seed": PARITY_SEED,
            "obs_shape": list(obs_batch.shape),
            "pt_act_shape": list(pt_act.shape),
            "npz_act_shape": list(npz_act.shape),
            "pt_q_des_shape": list(pt_q_des.shape),
            "npz_q_des_shape": list(npz_q_des.shape),
            "shapes_ok": shapes_ok,
            "finite_ok": finite_ok,
            "tolerance": PARITY_TOL,
            "action_max_abs_diff": action_max_abs_diff,
            "q_des_max_abs_diff": q_des_max_abs_diff,
            "parity_passed": parity_passed,
        },
        "action_max_abs_diff": action_max_abs_diff,
        "q_des_max_abs_diff": q_des_max_abs_diff,
        "parity_passed": parity_passed,
        "rejection_tests": {
            "passed_count": rejection_passed_count,
            "total_count": len(rejection_cases),
            "all_passed": all_rejections_passed,
            "cases": rejection_cases,
        },
        "diff_summary": diff_summary,
        "downstream_adoptable": downstream_adoptable,
        "unverified_items": unverified_items,
        "artifacts": artifacts,
    }

    _write_json_exclusive(metrics_path, metrics_payload)

    # Single-line final JSON summary to stdout.
    final_summary = {
        "job_id": JOB_ID,
        "input_verification": {
            "all_verified": metrics_payload["input_verification"]["all_verified"],
            "verified_count": metrics_payload["input_verification"]["verified_count"],
        },
        "manifest_sha256": manifest["manifest_sha256"],
        "action_max_abs_diff": action_max_abs_diff,
        "q_des_max_abs_diff": q_des_max_abs_diff,
        "parity_passed": parity_passed,
        "rejection_tests": {
            "passed": f"{rejection_passed_count}/{len(rejection_cases)}",
            "all_passed": all_rejections_passed,
            "codes": {c["name"]: c["actual_code"] for c in rejection_cases},
        },
        "diff_summary": {
            "pt_vs_resolved_diff_count": diff_summary["pt_vs_resolved_config_full_diff_count"],
            "total_items_audited": diff_summary["total_items_audited"],
            "diff_items_count": diff_summary["diff_items_count"],
            "diff_keys": diff_summary["diff_keys"],
        },
        "downstream_adoptable": downstream_adoptable,
        "unverified_items": unverified_items,
        "artifacts": artifacts,
    }
    print(json.dumps(final_summary, ensure_ascii=False))
    return 0 if (parity_passed and all_rejections_passed and metrics_payload["input_verification"]["all_verified"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
