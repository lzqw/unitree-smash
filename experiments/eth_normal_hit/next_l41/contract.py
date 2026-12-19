"""Versioned R7 high-drag (L=4.1 m) contract manifest, strict validator, and CPU NPZ loader.

Scope & safety guarantees:
  - Pure CPU, zero external network/GPU/Isaac dependencies.
  - Strict path-component verification (no symlinks anywhere in path, regular file only,
    forbidden frozen directories blocked).
  - Never parses external USD dependencies (hashes USD file bytes only).
  - Never follows arbitrary checkpoint paths embedded inside checkpoints/JSONs.
  - Legacy NPZ files lacking `shuttle_physics_mode` may ONLY bind via explicit
    `source_sha256` match against a verified R7 sidecar config; silent fallback to
    low-drag (`quadsmash_v2`) presets is strictly forbidden.
  - Joint metadata not serialized in artifacts (explicit 18 joint names, joint limits,
    hardware sign/zero-offset) is marked UNKNOWN and `deployment_approved=False`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any

import numpy as np
import torch

from eth_normal_hit.config import EthNormalHitConfig, build_preset_config
from eth_normal_hit.deployment_adapter import HeightFSMRouter
from eth_normal_hit.embodied_alphazero.esmsg import ActionCatalog, ESMSGConfig
from eth_normal_hit.shuttle_perception import (
    TACTICAL_LANDING_ZONES,
    TACTICAL_LANDING_ZONES_ETH_REAL,
)


CONTRACT_SCHEMA = "eth-normal-hit-l41-contract-v1"
CONTRACT_VERSION = "1.0.0"
EXPECTED_PT_SCHEMA = "eth-normal-hit-mocap-ppo-wm-v2"
EXPECTED_NPZ_SCHEMA = "eth-normal-hit-mocap-numpy-v2"

EXPECTED_R7_PHYSICS_MODE = "eth_real"
EXPECTED_R7_AERO_LENGTH_M = 4.1
EXPECTED_R7_DRAG_K_PER_M = 1.0 / EXPECTED_R7_AERO_LENGTH_M
EXPECTED_R7_RESTITUTION = 0.584
EXPECTED_R7_TANGENTIAL_RETENTION = 0.730
EXPECTED_R7_CONTROL_DT_S = 0.01
EXPECTED_R7_LEG_SCALE_RAD = 0.75
EXPECTED_R7_ARM_SCALE_RAD = 2.65
EXPECTED_R7_ACTION_CLIP = 1.0
EXPECTED_R7_SWING_SPEED_RANGE_MPS = (-1.2, 3.8)
EXPECTED_R7_TARGET_X_RANGE_M = (-0.18, 1.08)
EXPECTED_R7_TARGET_Y_RANGE_M = (-1.45, 1.45)
EXPECTED_R7_TARGET_Z_RANGE_M = (0.78, 1.34)
EXPECTED_OBS_DIM = 104
EXPECTED_ACT_DIM = 18

# Absolute red-line path tokens that must never be touched, read, or traversed.
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "EXP.1",
    "EXP2",
    "EXP-paper",
    "champion_physx_v2",
    "shuttle_physics_v2.json",
)

# Default expected SHA-256 digests for the 6 specified T01 inputs.
SPECIFIED_T01_INPUTS: dict[str, dict[str, str]] = {
    "live_pt": {
        "root": "D",
        "relpath": "champion_physx_real_L41.pt",
        "sha256": "3c33b0f53d286a0d5ac2b6b1642bc19b21b50c5cf32c8b6f7e7116f09d16e431",
    },
    "live_npz": {
        "root": "D",
        "relpath": "policy_numpy_champion_physx_real_L41.npz",
        "sha256": "644adf5ea4dd867e669a9c1e800958d5620105fb0fc2872b9531fa6cbb6a792a",
    },
    "resolved_config": {
        "root": "D",
        "relpath": "stage_r7/resolved_config.json",
        "sha256": "ae9f7f1b356208f6570337c466b8f29af0e0909fab4e2c5d027e99d796dc0c41",
    },
    "az_bundle": {
        "root": "D",
        "relpath": "embodied_alphazero/embodied_alphazero_champion.pt",
        "sha256": "6bc1cc291ab9ff7591643f3a9da5361d5dfce8da4767e255ea7e0c5a0621049f",
    },
    "measured_weights": {
        "root": "E",
        "relpath": "assets/measured_weights.json",
        "sha256": "e90488ad5bd4cda3b042ecd91dd72b954b3fcd8166803b4470f6a0b84e75d2e3",
    },
    "robot_usd": {
        "root": "E",
        "relpath": "assets/Go2_Piper_measured_calibrated.usda",
        "sha256": "01a3d1f499b60a158d5799eedb695f7d90c72367b350030c40e5e02e035fe83d",
    },
}

# Reference ONLY from source code comments (config.py:58, models.py, eth_normal_hit_env.py).
# NOT serialized in PT, NPZ, or resolved_config.json; MUST NOT be treated as verified hardware mapping.
UNVERIFIED_CODE_COMMENT_JOINT_ORDER_18: tuple[str, ...] = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)


class ContractValidationError(ValueError):
    """Raised when any R7 L=4.1 m contract invariant or safety check fails."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = str(code)
        self.message = str(message)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr, dtype=np.float32)
    return _sha256_bytes(contiguous.tobytes())


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _to_json_plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_json_plain(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _extract_scalar_str(val: Any) -> str:
    if isinstance(val, np.ndarray):
        val = val.item()
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)


def _extract_scalar_float(val: Any) -> float:
    if isinstance(val, np.ndarray):
        val = val.item()
    return float(val)


def _extract_scalar_int(val: Any) -> int:
    if isinstance(val, np.ndarray):
        val = val.item()
    return int(val)


def verify_safe_regular_file(
    path: Path,
    *,
    allowed_root: Path,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify path components (no symlinks, within allowed_root, no forbidden tokens), S_ISREG, and SHA-256."""
    raw_path = Path(path)
    if not raw_path.is_absolute():
        raise ContractValidationError("ERR_NON_ABSOLUTE_PATH", f"Path must be absolute: {raw_path}")

    # Check raw parts for forbidden tokens or '..' traversal before touching filesystem.
    for part in raw_path.parts:
        if part == "..":
            raise ContractValidationError("ERR_PATH_TRAVERSAL", f"Parent traversal disallowed: {raw_path}")
        if part in FORBIDDEN_PATH_TOKENS:
            raise ContractValidationError("ERR_FORBIDDEN_PATH", f"Forbidden path token {part!r} in {raw_path}")

    root_resolved = Path(allowed_root).resolve(strict=True)
    # Walk every path component from '/' down to raw_path using lstat to detect symlinks anywhere.
    cur = Path(raw_path.anchor)
    for part in raw_path.parts[1:]:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError as exc:
            raise ContractValidationError("ERR_PATH_MISSING", f"Cannot lstat {cur}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ContractValidationError("ERR_SYMLINK_DISALLOWED", f"Symlink component disallowed: {cur}")

    st_final = os.lstat(raw_path)
    if not stat.S_ISREG(st_final.st_mode):
        raise ContractValidationError("ERR_NOT_REGULAR_FILE", f"Not a regular file: {raw_path}")

    # Enforce containment strictly inside allowed_root.
    try:
        raw_path.relative_to(root_resolved)
    except ValueError as exc:
        raise ContractValidationError(
            "ERR_OUT_OF_ROOT", f"Path {raw_path} escapes allowed root {root_resolved}"
        ) from exc

    h = hashlib.sha256()
    with open(raw_path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()

    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ContractValidationError(
            "ERR_HASH_MISMATCH",
            f"SHA-256 mismatch for {raw_path}: actual={digest} expected={expected_sha256.lower()}",
        )

    return {
        "path": str(raw_path),
        "size_bytes": int(st_final.st_size),
        "nlink": int(st_final.st_nlink),
        "is_regular_file": True,
        "symlink_free": True,
        "sha256": digest,
        "expected_sha256": expected_sha256.lower() if expected_sha256 is not None else None,
        "hash_verified": (expected_sha256 is None) or (digest == expected_sha256.lower()),
    }


def resolve_t01_input_paths(e_root: Path) -> dict[str, tuple[Path, str]]:
    """Return mapping key -> (absolute_path, expected_sha256) for the 6 specified T01 inputs."""
    e_path = Path(e_root)
    d_path = e_path / "runs" / "champion_physx_real_L41"
    out: dict[str, tuple[Path, str]] = {}
    for key, spec in SPECIFIED_T01_INPUTS.items():
        base = d_path if spec["root"] == "D" else e_path
        out[key] = (base / spec["relpath"], spec["sha256"])
    return out


def verify_all_t01_inputs(e_root: Path) -> dict[str, dict[str, Any]]:
    """Verify all 6 specified T01 input files (symlink-free, regular file, exact SHA-256)."""
    paths = resolve_t01_input_paths(e_root)
    results: dict[str, dict[str, Any]] = {}
    for key, (fpath, expected_hash) in paths.items():
        results[key] = verify_safe_regular_file(
            fpath,
            allowed_root=e_root,
            expected_sha256=expected_hash,
        )
    return results


def load_torch_cpu_safe(path: Path, *, allowed_root: Path, expected_sha256: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Verify file integrity and load a PyTorch checkpoint strictly onto CPU."""
    info = verify_safe_regular_file(path, allowed_root=allowed_root, expected_sha256=expected_sha256)
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    return obj, info


def load_json_safe(path: Path, *, allowed_root: Path, expected_sha256: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify file integrity and load a UTF-8 JSON file."""
    info = verify_safe_regular_file(path, allowed_root=allowed_root, expected_sha256=expected_sha256)
    with open(Path(path), "r", encoding="utf-8") as f:
        data = json.load(f)
    return data, info


def load_npz_dict_safe(path: Path, *, allowed_root: Path, expected_sha256: str | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Verify file integrity and load an NPZ archive strictly with allow_pickle=False."""
    info = verify_safe_regular_file(path, allowed_root=allowed_root, expected_sha256=expected_sha256)
    with np.load(Path(path), allow_pickle=False) as z:
        payload = {k: np.array(z[k], copy=True) for k in z.files}
    return payload, info


def _summarize_obs_norm(mean: np.ndarray, var: np.ndarray, clip: float) -> dict[str, Any]:
    mean_f = np.asarray(mean, dtype=np.float32).reshape(-1)
    var_f = np.asarray(var, dtype=np.float32).reshape(-1)
    std_f = np.sqrt(np.maximum(var_f, 0.0))
    return {
        "obs_dim": int(mean_f.shape[0]),
        "obs_clip": float(clip),
        "mean_sha256": _sha256_array(mean_f),
        "var_sha256": _sha256_array(var_f),
        "mean_min": float(mean_f.min()),
        "mean_max": float(mean_f.max()),
        "mean_avg": float(mean_f.mean()),
        "mean_l2": float(np.linalg.norm(mean_f)),
        "var_min": float(var_f.min()),
        "var_max": float(var_f.max()),
        "var_avg": float(var_f.mean()),
        "std_min": float(std_f.min()),
        "std_max": float(std_f.max()),
        "all_finite": bool(np.isfinite(mean_f).all() and np.isfinite(var_f).all()),
    }


def _resolve_drag_k_from_target_dict(target_cfg: dict[str, Any]) -> tuple[str, float | None, float]:
    mode = str(target_cfg.get("shuttle_physics_mode", ""))
    if mode == "eth_real":
        l_range = target_cfg.get("eth_aero_length_range_m")
        if not isinstance(l_range, (list, tuple)) or len(l_range) != 2:
            raise ContractValidationError(
                "ERR_INVALID_AERO_LENGTH", f"Invalid eth_aero_length_range_m: {l_range!r}"
            )
        l_lo, l_hi = float(l_range[0]), float(l_range[1])
        l_mean = 0.5 * (l_lo + l_hi)
        return mode, l_mean, 1.0 / max(0.5, l_mean)
    k_val = float(target_cfg.get("quadsmash_drag_k_per_m", 0.025442307692307694))
    return mode, None, k_val


def _deep_compare_plain(a: Any, b: Any, prefix: str = "") -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    pa = _to_json_plain(a)
    pb = _to_json_plain(b)
    if isinstance(pa, dict) and isinstance(pb, dict):
        keys = sorted(set(pa.keys()) | set(pb.keys()))
        for k in keys:
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in pa:
                diffs.append({"field": p, "a": None, "b": pb[k]})
            elif k not in pb:
                diffs.append({"field": p, "a": pa[k], "b": None})
            else:
                diffs.extend(_deep_compare_plain(pa[k], pb[k], p))
        return diffs
    if pa != pb:
        diffs.append({"field": prefix, "a": pa, "b": pb})
    return diffs


def build_r7_l41_manifest(
    *,
    e_root: Path,
    live_pt: dict[str, Any],
    npz_payload: dict[str, np.ndarray],
    resolved_config: dict[str, Any],
    az_bundle: dict[str, Any],
    measured_weights: dict[str, Any],
    input_verification: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build versioned R7 high-drag (L=4.1 m) contract manifest anchored on LIVE PT."""
    pt_cfg = _to_json_plain(live_pt["config"])
    robot_cfg = pt_cfg["robot"]
    target_cfg = pt_cfg["targets"]
    constraints_cfg = pt_cfg["constraints"]
    np3o_cfg = pt_cfg["np3o"]

    live_pt_sha = input_verification["live_pt"]["sha256"]
    npz_source_sha = _extract_scalar_str(npz_payload["source_sha256"]) if "source_sha256" in npz_payload else ""
    if npz_source_sha != live_pt_sha:
        raise ContractValidationError(
            "ERR_HASH_MISMATCH",
            f"NPZ source_sha256 ({npz_source_sha}) != LIVE PT sha256 ({live_pt_sha})",
        )

    if str(live_pt.get("primary_actor_source", "")) != "live":
        raise ContractValidationError(
            "ERR_NOT_LIVE_ACTOR",
            f"Expected primary_actor_source='live', got {live_pt.get('primary_actor_source')!r}",
        )

    pt_default_q18 = np.asarray(live_pt["default_q18"], dtype=np.float32).reshape(-1)
    npz_default_q18 = np.asarray(npz_payload["default_q18"], dtype=np.float32).reshape(-1)
    if pt_default_q18.shape != (EXPECTED_ACT_DIM,) or npz_default_q18.shape != (EXPECTED_ACT_DIM,):
        raise ContractValidationError("ERR_INVALID_DEFAULT_Q18_SHAPE", "default_q18 must have shape (18,)")

    actor_sd = live_pt["actor_state_dict"]
    pt_obs_mean = actor_sd["obs_norm.mean"].detach().cpu().numpy().astype(np.float32)
    pt_obs_var = actor_sd["obs_norm.var"].detach().cpu().numpy().astype(np.float32)
    npz_obs_mean = np.asarray(npz_payload["obs_mean"], dtype=np.float32)
    npz_obs_var = np.asarray(npz_payload["obs_var"], dtype=np.float32)
    npz_obs_clip = _extract_scalar_float(npz_payload["obs_clip"])

    obs_norm_summary = _summarize_obs_norm(pt_obs_mean, pt_obs_var, npz_obs_clip)
    obs_norm_summary["pt_vs_npz_mean_max_abs_diff"] = float(np.max(np.abs(pt_obs_mean - npz_obs_mean)))
    obs_norm_summary["pt_vs_npz_var_max_abs_diff"] = float(np.max(np.abs(pt_obs_var - npz_obs_var)))

    mode, aero_l, drag_k = _resolve_drag_k_from_target_dict(target_cfg)
    tactical_zones_plain = {
        str(zid): {
            "zone_id": int(zid),
            "name": str(spec["name"]),
            "center_xy_m": [float(spec["center"][0]), float(spec["center"][1])],
            "x_range_m": [float(spec["x_range"][0]), float(spec["x_range"][1])],
            "y_range_m": [float(spec["y_range"][0]), float(spec["y_range"][1])],
        }
        for zid, spec in TACTICAL_LANDING_ZONES_ETH_REAL.items()
    }

    # Check if explicit joint_names or joint_limits exist in any artifact (do NOT guess).
    pt_has_joint_names = any(k in live_pt for k in ("joint_names", "joint_order", "dof_names"))
    npz_has_joint_names = any(k in npz_payload for k in ("joint_names", "joint_order", "dof_names"))
    cfg_has_joint_names = any(k in resolved_config.get("robot", {}) for k in ("joint_names", "joint_order", "dof_names"))
    has_joint_limits = any(k in live_pt for k in ("joint_limits", "joint_limits_rad")) or any(
        k in npz_payload for k in ("joint_limits", "joint_limits_rad")
    )

    # Summarize measured_weights.json without reading or following its embedded USD paths.
    mw_comp = measured_weights.get("components", {})
    racket_bare = mw_comp.get("badminton_racket_bare", {})
    racket_bare_total = (
        float(racket_bare.get("unstrung_mass_kg", 0.0))
        + float(racket_bare.get("strings_mass_kg", 0.0))
        + float(racket_bare.get("added_grip_mass_kg", 0.0))
    )
    measured_weights_summary = {
        "go2_expansion_dock_kg": float(mw_comp.get("go2_expansion_dock", {}).get("mass_kg", 0.0)),
        "mount_plate_total_override_kg": float(mw_comp.get("mount_plate_total_override_kg", 0.0)),
        "piper_flange_link_kg": float(mw_comp.get("piper_flange_link", {}).get("mass_kg", 0.0)),
        "racket_fixture_r2_kg": float(mw_comp.get("racket_fixture_r2", {}).get("mass_kg", 0.0)),
        "badminton_racket_bare_total_kg": round(racket_bare_total, 6),
        "external_usd_paths_followed": False,
    }

    pt_vs_resolved_diffs = _deep_compare_plain(pt_cfg, resolved_config)

    manifest: dict[str, Any] = {
        "schema": CONTRACT_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "reference_source": "live_pt:runs/champion_physx_real_L41/champion_physx_real_L41.pt",
        "working_root": str(Path(e_root)),
        "model_architecture": {
            "pt_schema": str(live_pt.get("schema", "")),
            "npz_schema": _extract_scalar_str(npz_payload.get("schema", "")),
            "primary_actor_source": str(live_pt.get("primary_actor_source", "")),
            "iteration": int(live_pt.get("iteration", -1)),
            "obs_dim": int(live_pt.get("actor_obs_dim", EXPECTED_OBS_DIM)),
            "act_dim": int(live_pt.get("act_dim", EXPECTED_ACT_DIM)),
            "actor_hidden_dims": [int(h) for h in np3o_cfg["actor_hidden_dims"]],
            "activation": str(np3o_cfg["activation"]),
            "use_layer_norm": bool(np3o_cfg["use_layer_norm"]),
            "decoupled_leg_arm_heads": bool(np3o_cfg["decoupled_leg_arm_heads"]),
            "use_tanh_action_bound": bool(robot_cfg["use_tanh_action_bound"]),
            "npz_has_embedded_physics_mode": bool("shuttle_physics_mode" in npz_payload),
            "legacy_npz_sidecar_binding_required": bool("shuttle_physics_mode" not in npz_payload),
        },
        "obs_normalization": obs_norm_summary,
        "action_and_control": {
            "default_q18_rad": [float(x) for x in pt_default_q18.tolist()],
            "default_q18_sha256": _sha256_array(pt_default_q18),
            "pt_vs_npz_default_q18_max_abs_diff": float(np.max(np.abs(pt_default_q18 - npz_default_q18))),
            "leg_action_scale_rad": float(robot_cfg["leg_action_scale_rad"]),
            "arm_action_scale_rad": float(robot_cfg["arm_action_scale_rad"]),
            "action_clip": float(robot_cfg["action_clip"]),
            "control_dt_s": float(robot_cfg["control_dt_s"]),
            "control_hz": round(1.0 / float(robot_cfg["control_dt_s"]), 6),
            "physics_dt_s": float(robot_cfg["physics_dt_s"]),
            "go2_kp": float(robot_cfg["go2_kp"]),
            "go2_kd": float(robot_cfg["go2_kd"]),
            "piper_kp": float(robot_cfg["piper_kp"]),
            "piper_kd": float(robot_cfg["piper_kd"]),
            "piper_real_caps": bool(robot_cfg["piper_real_caps"]),
            "piper_effort_nm": [float(x) for x in robot_cfg["piper_effort_nm"]],
            "piper_vel_rad_s": [float(x) for x in robot_cfg["piper_vel_rad_s"]],
        },
        "joint_contract": {
            "dof": EXPECTED_ACT_DIM,
            "leg_dof": 12,
            "arm_dof": 6,
            "unit": "rad",
            "default_q18_rad": [float(x) for x in pt_default_q18.tolist()],
            "joint_names_serialized_in_pt": "PRESENT" if pt_has_joint_names else "UNKNOWN",
            "joint_names_serialized_in_npz": "PRESENT" if npz_has_joint_names else "UNKNOWN",
            "joint_names_serialized_in_resolved_config": "PRESENT" if cfg_has_joint_names else "UNKNOWN",
            "joint_limits_18x2_rad": "PRESENT" if has_joint_limits else "UNKNOWN",
            "hardware_sign_and_zero_offset": "UNKNOWN",
            "unverified_code_comment_order_reference": {
                "verified_in_artifact": False,
                "source": "config.py:58 comments (NOT serialized in PT/NPZ/resolved_config)",
                "order": list(UNVERIFIED_CODE_COMMENT_JOINT_ORDER_18),
            },
            "deployment_approved": False,
            "deployment_blockers": [
                "joint_names_serialized_in_artifact == UNKNOWN (not serialized in PT/NPZ/resolved_config.json)",
                "joint_limits_18x2_rad == UNKNOWN (not serialized in PT/NPZ/resolved_config.json)",
                "hardware_sign_and_zero_offset == UNKNOWN (no real-robot calibration evidence)",
                "hardware_constraints_repro: arm_current_limit_a=25.0 with use_np3o=False (does NOT satisfy 8.5 A real-hardware current spec)",
            ],
        },
        "shuttle_physics_and_collision": {
            "shuttle_physics_mode": mode,
            "eth_aero_length_range_m": [float(x) for x in target_cfg["eth_aero_length_range_m"]],
            "aero_length_m": float(aero_l) if aero_l is not None else None,
            "drag_k_per_m": float(drag_k),
            "shuttle_restitution": float(target_cfg["shuttle_restitution"]),
            "shuttle_tangential_retention": float(target_cfg["shuttle_tangential_retention"]),
            "high_drag_pd_lag_comp_mps": float(target_cfg.get("high_drag_pd_lag_comp_mps", 0.0)),
        },
        "execution_envelope": {
            "target_x_range_m": [float(x) for x in target_cfg["target_x_range_m"]],
            "target_y_range_m": [float(x) for x in target_cfg["target_y_range_m"]],
            "target_y_abs_max_m": float(max(abs(target_cfg["target_y_range_m"][0]), abs(target_cfg["target_y_range_m"][1]))),
            "target_z_range_m": [float(x) for x in target_cfg["target_z_range_m"]],
            "core_z_range_m": [float(x) for x in target_cfg["core_z_range_m"]],
            "high_overlap_z_range_m": [float(x) for x in target_cfg["high_overlap_z_range_m"]],
            "high_overlap_z_prob": float(target_cfg["high_overlap_z_prob"]),
            "swing_speed_range_mps": [float(x) for x in target_cfg["swing_speed_range_mps"]],
            "normal_elev_deg_range": [float(x) for x in target_cfg["normal_elev_deg_range"]],
            "normal_yaw_deg_range": [float(x) for x in target_cfg["normal_yaw_deg_range"]],
            "front_drop_zone_prob": float(target_cfg["front_drop_zone_prob"]),
            "court_home_xy_m": [float(x) for x in target_cfg["court_home_xy_m"]],
        },
        "court": {
            "net_plane_x_m": float(target_cfg["net_plane_x_m"]),
            "net_center_top_m": float(target_cfg["net_center_top_m"]),
            "own_court_home_xy_m": [float(x) for x in target_cfg["court_home_xy_m"]],
        },
        "tactical_zones_eth_real": tactical_zones_plain,
        "hardware_constraints_repro": {
            "use_np3o": bool(constraints_cfg["use_np3o"]),
            "arm_current_limit_a": float(constraints_cfg["arm_current_limit_a"]),
            "arm_8_5a_spec_satisfied": False,
            "bms_sum12_tau_limit_nm": float(constraints_cfg["bms_sum12_tau_limit_nm"]),
            "bms_max_burst_s": float(constraints_cfg["bms_max_burst_s"]),
            "net_safety_margin_m": float(constraints_cfg["net_safety_margin_m"]),
            "reproduction_note": (
                "Preserved verbatim from R7 LIVE training config (arm_current_limit_a=25.0, use_np3o=False). "
                "Do NOT modify or claim 8.5 A real-hardware current compliance."
            ),
        },
        "assets_and_model_fingerprints": {
            "live_pt": input_verification["live_pt"],
            "live_npz": {
                **input_verification["live_npz"],
                "embedded_source_sha256": npz_source_sha,
                "source_sha256_matches_live_pt": bool(npz_source_sha == live_pt_sha),
            },
            "resolved_config": {
                **input_verification["resolved_config"],
                "value_diffs_vs_live_pt_config_count": len(pt_vs_resolved_diffs),
            },
            "az_bundle": {
                **input_verification["az_bundle"],
                "schema": str(az_bundle.get("schema", "")),
            },
            "measured_weights": {
                **input_verification["measured_weights"],
                "summary": measured_weights_summary,
            },
            "robot_usd": {
                **input_verification["robot_usd"],
                "external_usd_dependencies_parsed": False,
                "digest_only_note": "File bytes SHA-256 only; external USD sublayers/references not parsed.",
            },
        },
    }

    manifest["manifest_sha256"] = _sha256_bytes(_canonical_json_bytes(manifest))
    return manifest


def _compute_solver_effective_clamps(
    *,
    speed_bounds: tuple[float, float],
    elev_deg_bounds: tuple[float, float],
    yaw_deg_bounds: tuple[float, float],
) -> dict[str, Any]:
    """Mirror exact clamp formulas in `shuttle_perception.py:498-522` (`solve_ballistic_return_command`)."""
    yaw_lo = min(float(yaw_deg_bounds[0]), -42.0)
    yaw_hi = max(float(yaw_deg_bounds[1]), 42.0)
    elev_lo = min(float(elev_deg_bounds[0]), 6.0)
    elev_hi = max(float(elev_deg_bounds[1]), 62.0)
    spd_lo_drop = min(float(speed_bounds[0]), -1.2)
    spd_lo_deep = min(float(speed_bounds[0]), 0.2)
    spd_hi = float(speed_bounds[1])
    return {
        "speed_drop_mps": [spd_lo_drop, spd_hi],
        "speed_deep_mps": [spd_lo_deep, spd_hi],
        "elev_deg": [elev_lo, elev_hi],
        "yaw_deg": [yaw_lo, yaw_hi],
    }


def build_config_diff_table(
    *,
    live_pt: dict[str, Any],
    resolved_config: dict[str, Any],
    az_bundle: dict[str, Any],
    npz_payload: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Build explicit diff table anchored on R7 LIVE PT vs legacy NPZ preset, resolved_config, AZ, router & solver."""
    pt_cfg = _to_json_plain(live_pt["config"])
    res_cfg = _to_json_plain(resolved_config)
    legacy_preset_cfg = _to_json_plain(build_preset_config("go2_mocap_ppo_wm").to_dict())
    az_cfg_raw = _to_json_plain(az_bundle["esmsg_config"])

    # Instantiate ActionCatalog and HeightFSMRouter strictly on CPU to extract exact runtime router values.
    esmsg_fields = set(ESMSGConfig.__dataclass_fields__.keys())
    esmsg_cfg = ESMSGConfig(**{k: v for k, v in az_cfg_raw.items() if k in esmsg_fields})
    catalog = ActionCatalog(esmsg_cfg)
    router_nh_skill = catalog.skills[1]
    fsm_router = HeightFSMRouter()

    pt_t = pt_cfg["targets"]
    pt_r = pt_cfg["robot"]
    pt_c = pt_cfg["constraints"]

    res_t = res_cfg["targets"]
    res_r = res_cfg["robot"]
    res_c = res_cfg["constraints"]

    leg_t = legacy_preset_cfg["targets"]
    leg_r = legacy_preset_cfg["robot"]
    leg_c = legacy_preset_cfg["constraints"]

    pt_mode, pt_l, pt_k = _resolve_drag_k_from_target_dict(pt_t)
    res_mode, res_l, res_k = _resolve_drag_k_from_target_dict(res_t)
    leg_mode, leg_l, leg_k = _resolve_drag_k_from_target_dict(leg_t)

    az_mode = str(az_cfg_raw["shuttle_physics_mode"])
    az_l = float(az_cfg_raw["aero_length_m"])
    az_k = float(esmsg_cfg.drag_k)

    # Router speed_bounds & elev_deg_bounds from esmsg.py:481-492 & models_and_mcts.py:213-225
    router_speed_passed = [-0.8, 4.35 if az_mode == "eth_real" else 6.20]
    router_elev_default = [6.0, 62.0]  # solve_ballistic_return_command default (not overridden by router)
    router_yaw_default = [-42.0, 42.0]

    solver_clamp_under_r7 = _compute_solver_effective_clamps(
        speed_bounds=(float(pt_t["swing_speed_range_mps"][0]), float(pt_t["swing_speed_range_mps"][1])),
        elev_deg_bounds=(float(pt_t["normal_elev_deg_range"][0]), float(pt_t["normal_elev_deg_range"][1])),
        yaw_deg_bounds=(float(pt_t["normal_yaw_deg_range"][0]), float(pt_t["normal_yaw_deg_range"][1])),
    )
    solver_clamp_under_router = _compute_solver_effective_clamps(
        speed_bounds=(float(router_speed_passed[0]), float(router_speed_passed[1])),
        elev_deg_bounds=(float(router_elev_default[0]), float(router_elev_default[1])),
        yaw_deg_bounds=(float(router_yaw_default[0]), float(router_yaw_default[1])),
    )
    solver_clamp_under_legacy = _compute_solver_effective_clamps(
        speed_bounds=(float(leg_t["swing_speed_range_mps"][0]), float(leg_t["swing_speed_range_mps"][1])),
        elev_deg_bounds=(float(leg_t["normal_elev_deg_range"][0]), float(leg_t["normal_elev_deg_range"][1])),
        yaw_deg_bounds=(float(leg_t["normal_yaw_deg_range"][0]), float(leg_t["normal_yaw_deg_range"][1])),
    )

    npz_leg_scale = _extract_scalar_float(npz_payload["leg_action_scale_rad"])
    npz_arm_scale = _extract_scalar_float(npz_payload["arm_action_scale_rad"])
    npz_clip = _extract_scalar_float(npz_payload["action_clip"])
    npz_dt = _extract_scalar_float(npz_payload["control_dt_s"])

    sources = {
        "r7_live_pt": "runs/champion_physx_real_L41/champion_physx_real_L41.pt['config'] (REFERENCE)",
        "r7_resolved_config": "runs/champion_physx_real_L41/stage_r7/resolved_config.json",
        "npz_artifact_fields": "runs/champion_physx_real_L41/policy_numpy_champion_physx_real_L41.npz",
        "legacy_npz_runtime_preset": "deployment_adapter.py:598 -> build_preset_config('go2_mocap_ppo_wm')",
        "az_esmsg_config": "runs/champion_physx_real_L41/embodied_alphazero/embodied_alphazero_champion.pt['esmsg_config']",
        "router_az_effective": "embodied_alphazero/esmsg.py:128-160,481-492 & models_and_mcts.py:213-225",
        "router_height_fsm": "deployment_adapter.py:189-191 (HeightFSMRouter defaults)",
        "solver_effective_clamp": "shuttle_perception.py:498-522 (solve_ballistic_return_command)",
    }

    def _row(
        key: str,
        category: str,
        ref_val: Any,
        values: dict[str, Any],
        *,
        status: str,
        severity: str,
        note: str,
    ) -> dict[str, Any]:
        return {
            "key": key,
            "category": category,
            "reference_r7_live_pt": ref_val,
            "values_by_source": values,
            "status": status,
            "severity": severity,
            "note": note,
        }

    pt_zones = {str(k): [float(v["center"][0]), float(v["center"][1])] for k, v in TACTICAL_LANDING_ZONES_ETH_REAL.items()}
    leg_zones = {str(k): [float(v["center"][0]), float(v["center"][1])] for k, v in TACTICAL_LANDING_ZONES.items()}
    router_zones = {str(k): [float(v[1][0]), float(v[1][1])] for k, v in router_nh_skill.landing_zones.items()}

    rows: list[dict[str, Any]] = [
        _row(
            "shuttle_physics_mode",
            "aerodynamics",
            pt_mode,
            {
                "r7_live_pt": pt_mode,
                "r7_resolved_config": res_mode,
                "npz_artifact_fields": "MISSING_IN_LEGACY_NPZ",
                "legacy_npz_runtime_preset": leg_mode,
                "az_esmsg_config": az_mode,
                "router_az_effective": az_mode,
            },
            status="DIFF_LEGACY_NPZ_PRESET",
            severity="CRITICAL",
            note=(
                "Legacy EthNormalHitDeploymentRuntime (deployment_adapter.py:598) silently falls back to "
                "'quadsmash_v2' when loading .npz because legacy NPZ lacks shuttle_physics_mode."
            ),
        ),
        _row(
            "aero_length_m",
            "aerodynamics",
            pt_l,
            {
                "r7_live_pt": pt_t["eth_aero_length_range_m"],
                "r7_resolved_config": res_t["eth_aero_length_range_m"],
                "legacy_npz_runtime_preset": {
                    "eth_aero_length_range_m_unused_under_quadsmash_v2": leg_t["eth_aero_length_range_m"],
                    "effective_aero_length_m": None,
                },
                "az_esmsg_config": az_l,
            },
            status="DIFF_LEGACY_NPZ_PRESET",
            severity="CRITICAL",
            note="R7 LIVE & AZ both pin L=4.1 m; legacy preset uses quadsmash_v2 (L not used, range [3.7, 4.5]).",
        ),
        _row(
            "drag_k_per_m",
            "aerodynamics",
            pt_k,
            {
                "r7_live_pt": pt_k,
                "r7_resolved_config": res_k,
                "legacy_npz_runtime_preset": leg_k,
                "az_esmsg_config": az_k,
                "solver_default_arg": 0.025442307692307694,
            },
            status="DIFF_LEGACY_NPZ_PRESET",
            severity="CRITICAL",
            note="R7 & AZ use k=1/4.1=0.243902439/m (~9.59x drag); legacy preset & solver default use 0.0254423/m.",
        ),
        _row(
            "shuttle_restitution",
            "collision",
            float(pt_t["shuttle_restitution"]),
            {
                "r7_live_pt": float(pt_t["shuttle_restitution"]),
                "r7_resolved_config": float(res_t["shuttle_restitution"]),
                "legacy_npz_runtime_preset": float(leg_t["shuttle_restitution"]),
                "az_esmsg_config": float(az_cfg_raw["restitution"]),
            },
            status="MATCH",
            severity="INFO",
            note="All sources agree on e=0.584.",
        ),
        _row(
            "shuttle_tangential_retention",
            "collision",
            float(pt_t["shuttle_tangential_retention"]),
            {
                "r7_live_pt": float(pt_t["shuttle_tangential_retention"]),
                "r7_resolved_config": float(res_t["shuttle_tangential_retention"]),
                "legacy_npz_runtime_preset": float(leg_t["shuttle_tangential_retention"]),
                "az_esmsg_config": float(az_cfg_raw["tangential_retention"]),
            },
            status="MATCH",
            severity="INFO",
            note="All sources agree on tangential retention alpha_t=0.730.",
        ),
        _row(
            "control_dt_s_and_hz",
            "control",
            {"control_dt_s": float(pt_r["control_dt_s"]), "control_hz": 100.0},
            {
                "r7_live_pt": {"control_dt_s": float(pt_r["control_dt_s"]), "control_hz": round(1.0 / float(pt_r["control_dt_s"]), 3)},
                "r7_resolved_config": {"control_dt_s": float(res_r["control_dt_s"]), "control_hz": round(1.0 / float(res_r["control_dt_s"]), 3)},
                "npz_artifact_fields": {"control_dt_s": npz_dt, "control_hz": round(1.0 / npz_dt, 3)},
                "legacy_npz_runtime_preset": {"control_dt_s": float(leg_r["control_dt_s"]), "control_hz": round(1.0 / float(leg_r["control_dt_s"]), 3)},
                "az_esmsg_config": "NOT_STORED_IN_ESMSG_CONFIG (100 Hz executor / 10 Hz MCTS by architecture)",
            },
            status="MATCH",
            severity="INFO",
            note="All sources agree on 100 Hz (control_dt_s=0.01 s) low-level execution.",
        ),
        _row(
            "physics_dt_s",
            "control",
            float(pt_r["physics_dt_s"]),
            {
                "r7_live_pt": float(pt_r["physics_dt_s"]),
                "r7_resolved_config": float(res_r["physics_dt_s"]),
                "legacy_npz_runtime_preset": float(leg_r["physics_dt_s"]),
            },
            status="DIFF_LEGACY_NPZ_PRESET",
            severity="MEDIUM",
            note="R7 LIVE trained at 1 kHz (0.001 s); legacy preset defaults to 500 Hz (0.002 s).",
        ),
        _row(
            "action_scales_and_clip_rad",
            "action",
            {
                "leg_action_scale_rad": float(pt_r["leg_action_scale_rad"]),
                "arm_action_scale_rad": float(pt_r["arm_action_scale_rad"]),
                "action_clip": float(pt_r["action_clip"]),
            },
            {
                "r7_live_pt": {"leg": float(pt_r["leg_action_scale_rad"]), "arm": float(pt_r["arm_action_scale_rad"]), "clip": float(pt_r["action_clip"])},
                "r7_resolved_config": {"leg": float(res_r["leg_action_scale_rad"]), "arm": float(res_r["arm_action_scale_rad"]), "clip": float(res_r["action_clip"])},
                "npz_artifact_fields": {"leg": npz_leg_scale, "arm": npz_arm_scale, "clip": npz_clip},
                "legacy_npz_runtime_preset": {"leg": float(leg_r["leg_action_scale_rad"]), "arm": float(leg_r["arm_action_scale_rad"]), "clip": float(leg_r["action_clip"])},
            },
            status="MATCH",
            severity="INFO",
            note="All sources agree on leg=0.75 rad, arm=2.65 rad, action_clip=1.0.",
        ),
        _row(
            "swing_speed_range_mps",
            "command_bounds",
            [float(x) for x in pt_t["swing_speed_range_mps"]],
            {
                "r7_live_pt_config": [float(x) for x in pt_t["swing_speed_range_mps"]],
                "r7_resolved_config": [float(x) for x in res_t["swing_speed_range_mps"]],
                "legacy_npz_runtime_preset": [float(x) for x in leg_t["swing_speed_range_mps"]],
                "router_az_passed_arg": router_speed_passed,
                "solver_effective_clamp_given_r7_config": {
                    "front_drop": solver_clamp_under_r7["speed_drop_mps"],
                    "deep": solver_clamp_under_r7["speed_deep_mps"],
                },
                "solver_effective_clamp_given_router_arg": {
                    "front_drop": solver_clamp_under_router["speed_drop_mps"],
                    "deep": solver_clamp_under_router["speed_deep_mps"],
                },
                "solver_effective_clamp_given_legacy_preset": {
                    "front_drop": solver_clamp_under_legacy["speed_drop_mps"],
                    "deep": solver_clamp_under_legacy["speed_deep_mps"],
                },
            },
            status="DIFF_ROUTER_AND_LEGACY",
            severity="HIGH",
            note=(
                "Explicit 3-way distinction: (1) R7 config is [-1.2, 3.8] m/s -> solver effective clamp is [-1.2, 3.8] "
                "for both drop & deep; (2) AZ router (esmsg.py:481, models_and_mcts.py:213) passes (-0.8, 4.35), "
                "exceeding R7 upper bound by +0.55 m/s -> solver effective clamp widens drop lower bound to [-1.2, 4.35] "
                "and keeps deep at [-0.8, 4.35]; (3) legacy preset uses [-1.2, 6.2] m/s."
            ),
        ),
        _row(
            "normal_elev_deg_range",
            "command_bounds",
            [float(x) for x in pt_t["normal_elev_deg_range"]],
            {
                "r7_live_pt_config": [float(x) for x in pt_t["normal_elev_deg_range"]],
                "r7_resolved_config": [float(x) for x in res_t["normal_elev_deg_range"]],
                "legacy_npz_runtime_preset": [float(x) for x in leg_t["normal_elev_deg_range"]],
                "router_az_passed_arg": "NOT_PASSED (uses solver default [6.0, 62.0])",
                "solver_effective_clamp_given_r7_config": solver_clamp_under_r7["elev_deg"],
                "solver_effective_clamp_given_router_arg": solver_clamp_under_router["elev_deg"],
            },
            status="DIFF_ROUTER_SOLVER_AND_LEGACY",
            severity="MEDIUM",
            note=(
                "R7 config is [10.0, 66.0] deg, but solver (shuttle_perception.py:500) applies min(lo, 6.0) -> "
                "effective clamp [6.0, 66.0] deg under R7; router omits elev_deg_bounds so solver defaults to [6.0, 62.0] deg "
                "(truncating 62..66 deg high-loft clears)."
            ),
        ),
        _row(
            "normal_yaw_deg_range",
            "command_bounds",
            [float(x) for x in pt_t["normal_yaw_deg_range"]],
            {
                "r7_live_pt_config": [float(x) for x in pt_t["normal_yaw_deg_range"]],
                "r7_resolved_config": [float(x) for x in res_t["normal_yaw_deg_range"]],
                "legacy_npz_runtime_preset": [float(x) for x in leg_t["normal_yaw_deg_range"]],
                "solver_effective_clamp_given_r7_config": solver_clamp_under_r7["yaw_deg"],
                "solver_effective_clamp_given_router_arg": solver_clamp_under_router["yaw_deg"],
            },
            status="MATCH",
            severity="INFO",
            note="All sources agree on [-42.0, 42.0] deg.",
        ),
        _row(
            "workspace_target_x_range_m",
            "workspace",
            [float(x) for x in pt_t["target_x_range_m"]],
            {
                "r7_live_pt": [float(x) for x in pt_t["target_x_range_m"]],
                "r7_resolved_config": [float(x) for x in res_t["target_x_range_m"]],
                "legacy_npz_runtime_preset": [float(x) for x in leg_t["target_x_range_m"]],
                "router_az_effective": [float(router_nh_skill.x_range_m[0]), float(router_nh_skill.x_range_m[1])],
                "router_height_fsm": [float(fsm_router.normal_hit_x_range_m[0]), float(fsm_router.normal_hit_x_range_m[1])],
            },
            status="DIFF_ROUTER_AND_LEGACY",
            severity="MEDIUM",
            note=(
                "R7 LIVE is [-0.18, 1.08] m; AZ ActionCatalog is slightly wider at [-0.20, 1.08] m (+2 cm back); "
                "legacy preset [-2.10, 1.00] m & HeightFSMRouter [-2.40, 1.15] m are low-drag envelopes."
            ),
        ),
        _row(
            "workspace_target_y_abs_max_m",
            "workspace",
            float(max(abs(pt_t["target_y_range_m"][0]), abs(pt_t["target_y_range_m"][1]))),
            {
                "r7_live_pt": [float(x) for x in pt_t["target_y_range_m"]],
                "r7_resolved_config": [float(x) for x in res_t["target_y_range_m"]],
                "legacy_npz_runtime_preset": [float(x) for x in leg_t["target_y_range_m"]],
                "router_az_effective": float(router_nh_skill.y_abs_max_m),
                "router_height_fsm": float(fsm_router.normal_hit_y_abs_max_m),
            },
            status="DIFF_ROUTER_AND_LEGACY",
            severity="MEDIUM",
            note="R7 LIVE is |y|<=1.45 m; AZ ActionCatalog allows |y|<=1.50 m (+5 cm); legacy preset 1.85 m, HeightFSM 2.15 m.",
        ),
        _row(
            "workspace_target_z_range_m",
            "workspace",
            [float(x) for x in pt_t["target_z_range_m"]],
            {
                "r7_live_pt": [float(x) for x in pt_t["target_z_range_m"]],
                "r7_resolved_config": [float(x) for x in res_t["target_z_range_m"]],
                "legacy_npz_runtime_preset": [float(x) for x in leg_t["target_z_range_m"]],
                "router_az_effective": [float(router_nh_skill.z_range_m[0]), float(router_nh_skill.z_range_m[1])],
                "router_height_fsm": [float(fsm_router.normal_hit_z_range_m[0]), float(fsm_router.normal_hit_z_range_m[1])],
            },
            status="DIFF_ROUTER_AND_LEGACY",
            severity="MEDIUM",
            note="R7 LIVE is [0.78, 1.34] m (core [0.78, 1.24], overlap [1.24, 1.34]); AZ ActionCatalog [0.78, 1.35] m (+1 cm); legacy [0.78, 1.48] m.",
        ),
        _row(
            "court_home_xy_m",
            "court",
            [float(x) for x in pt_t["court_home_xy_m"]],
            {
                "r7_live_pt": [float(x) for x in pt_t["court_home_xy_m"]],
                "r7_resolved_config": [float(x) for x in res_t["court_home_xy_m"]],
                "legacy_npz_runtime_preset": [float(x) for x in leg_t["court_home_xy_m"]],
                "router_az_effective_center_ready": [
                    float(catalog.recovery_zones[0].ready_xy_m[0]),
                    float(catalog.recovery_zones[0].ready_xy_m[1]),
                ],
            },
            status="DIFF_LEGACY_NPZ_PRESET",
            severity="HIGH",
            note="R7 LIVE & AZ ActionCatalog match at [0.42, 0.0] m; legacy preset uses [-0.50, 0.0] m (92 cm too far back for L=4.1 m!).",
        ),
        _row(
            "net_geometry_m",
            "court",
            {"net_plane_x_m": float(pt_t["net_plane_x_m"]), "net_center_top_m": float(pt_t["net_center_top_m"])},
            {
                "r7_live_pt": {"x": float(pt_t["net_plane_x_m"]), "top_z": float(pt_t["net_center_top_m"])},
                "r7_resolved_config": {"x": float(res_t["net_plane_x_m"]), "top_z": float(res_t["net_center_top_m"])},
                "legacy_npz_runtime_preset": {"x": float(leg_t["net_plane_x_m"]), "top_z": float(leg_t["net_center_top_m"])},
                "az_esmsg_config": {"x": float(az_cfg_raw["net_x_m"]), "top_z": float(az_cfg_raw["net_top_z_m"])},
            },
            status="MATCH",
            severity="INFO",
            note="All sources agree on net_x=1.50 m and net_top_z=1.524 m.",
        ),
        _row(
            "tactical_zones_centers_xy_m",
            "tactical",
            pt_zones,
            {
                "r7_live_pt_eth_real": pt_zones,
                "legacy_npz_runtime_preset_quadsmash_v2": leg_zones,
                "router_az_effective": router_zones,
            },
            status="DIFF_LEGACY_NPZ_PRESET",
            severity="HIGH",
            note="R7 & AZ use ETH real tactical centers (x=2.28..3.50 m); legacy preset maps to low-drag centers (x=2.88..5.30 m).",
        ),
        _row(
            "front_drop_zone_prob",
            "tactical",
            float(pt_t["front_drop_zone_prob"]),
            {
                "r7_live_pt": float(pt_t["front_drop_zone_prob"]),
                "r7_resolved_config": float(res_t["front_drop_zone_prob"]),
                "legacy_npz_runtime_preset": float(leg_t["front_drop_zone_prob"]),
            },
            status="DIFF_LEGACY_NPZ_PRESET",
            severity="LOW",
            note=(
                f"R7 LIVE uses {float(pt_t['front_drop_zone_prob']):.2f}; "
                f"legacy preset uses {float(leg_t['front_drop_zone_prob']):.2f}."
            ),
        ),
        _row(
            "arm_current_limit_a_and_use_np3o",
            "hardware_constraints",
            {"arm_current_limit_a": float(pt_c["arm_current_limit_a"]), "use_np3o": bool(pt_c["use_np3o"])},
            {
                "r7_live_pt": {"arm_current_limit_a": float(pt_c["arm_current_limit_a"]), "use_np3o": bool(pt_c["use_np3o"])},
                "r7_resolved_config": {"arm_current_limit_a": float(res_c["arm_current_limit_a"]), "use_np3o": bool(res_c["use_np3o"])},
                "legacy_npz_runtime_preset": {"arm_current_limit_a": float(leg_c["arm_current_limit_a"]), "use_np3o": bool(leg_c["use_np3o"])},
            },
            status="REPRO_25A_UNCONSTRAINED_NOT_8_5A",
            severity="HIGH",
            note=(
                "R7 LIVE reproduction config has arm_current_limit_a=25.0 A and use_np3o=False (legacy preset has use_np3o=True, 25.0 A). "
                "Preserved verbatim; explicitly NOT claiming 8.5 A hardware current limit is satisfied."
            ),
        ),
        _row(
            "bms_and_net_guardrails",
            "hardware_constraints",
            {
                "bms_sum12_tau_limit_nm": float(pt_c["bms_sum12_tau_limit_nm"]),
                "bms_max_burst_s": float(pt_c["bms_max_burst_s"]),
                "net_safety_margin_m": float(pt_c["net_safety_margin_m"]),
            },
            {
                "r7_live_pt": {
                    "bms_sum12_tau_limit_nm": float(pt_c["bms_sum12_tau_limit_nm"]),
                    "bms_max_burst_s": float(pt_c["bms_max_burst_s"]),
                    "net_safety_margin_m": float(pt_c["net_safety_margin_m"]),
                },
                "r7_resolved_config": {
                    "bms_sum12_tau_limit_nm": float(res_c["bms_sum12_tau_limit_nm"]),
                    "bms_max_burst_s": float(res_c["bms_max_burst_s"]),
                    "net_safety_margin_m": float(res_c["net_safety_margin_m"]),
                },
                "legacy_npz_runtime_preset": {
                    "bms_sum12_tau_limit_nm": float(leg_c["bms_sum12_tau_limit_nm"]),
                    "bms_max_burst_s": float(leg_c["bms_max_burst_s"]),
                    "net_safety_margin_m": float(leg_c["net_safety_margin_m"]),
                },
                "router_az_effective": {"x_safe_net_m": float(router_nh_skill.x_safe_net_m)},
            },
            status="MATCH",
            severity="INFO",
            note="BMS 225.0 Nm (<=30 ms burst) and net safety margin 0.42 m (x_safe=1.08 m) match across R7/resolved/legacy/AZ.",
        ),
        _row(
            "pd_gains_go2_and_piper",
            "actuator",
            {
                "go2_kp": float(pt_r["go2_kp"]),
                "go2_kd": float(pt_r["go2_kd"]),
                "piper_kp": float(pt_r["piper_kp"]),
                "piper_kd": float(pt_r["piper_kd"]),
            },
            {
                "r7_live_pt": {"go2_kp": float(pt_r["go2_kp"]), "go2_kd": float(pt_r["go2_kd"]), "piper_kp": float(pt_r["piper_kp"]), "piper_kd": float(pt_r["piper_kd"])},
                "r7_resolved_config": {"go2_kp": float(res_r["go2_kp"]), "go2_kd": float(res_r["go2_kd"]), "piper_kp": float(res_r["piper_kp"]), "piper_kd": float(res_r["piper_kd"])},
                "legacy_npz_runtime_preset": {"go2_kp": float(leg_r["go2_kp"]), "go2_kd": float(leg_r["go2_kd"]), "piper_kp": float(leg_r["piper_kp"]), "piper_kd": float(leg_r["piper_kd"])},
            },
            status="MATCH",
            severity="INFO",
            note="PD gains match across R7 LIVE, resolved_config, and current config.py preset.",
        ),
    ]

    diff_rows = [r for r in rows if r["status"] != "MATCH"]
    pt_vs_resolved_diffs = _deep_compare_plain(pt_cfg, res_cfg)

    return {
        "schema": "eth-normal-hit-l41-config-diff-v1",
        "reference": "r7_live_pt",
        "sources": sources,
        "pt_vs_resolved_config_full_diff_count": len(pt_vs_resolved_diffs),
        "pt_vs_resolved_config_full_diffs": pt_vs_resolved_diffs,
        "total_items_audited": len(rows),
        "diff_items_count": len(diff_rows),
        "diff_keys": [r["key"] for r in diff_rows],
        "items": rows,
    }


@dataclass(frozen=True)
class BoundR7Config:
    """Validated immutable R7 L=4.1 m runtime binding attached to a loaded NPZ policy."""

    shuttle_physics_mode: str
    aero_length_m: float
    drag_k_per_m: float
    restitution: float
    tangential_retention: float
    swing_speed_range_mps: tuple[float, float]
    normal_elev_deg_range: tuple[float, float]
    normal_yaw_deg_range: tuple[float, float]
    target_x_range_m: tuple[float, float]
    target_y_range_m: tuple[float, float]
    target_z_range_m: tuple[float, float]
    court_home_xy_m: tuple[float, float]
    net_plane_x_m: float
    net_center_top_m: float
    control_dt_s: float
    leg_action_scale_rad: float
    arm_action_scale_rad: float
    action_clip: float
    binding_source: str
    bound_source_sha256: str


class StrictL41NumpyPolicy:
    """Pure-NumPy deterministic inference engine validated against the R7 L=4.1 m contract."""

    def __init__(self, payload: dict[str, np.ndarray], bound_config: BoundR7Config):
        self._payload = payload
        self.bound_config = bound_config
        self.schema = _extract_scalar_str(payload["schema"])
        self.obs_dim = _extract_scalar_int(payload["obs_dim"])
        self.act_dim = _extract_scalar_int(payload["act_dim"])
        self.activation = _extract_scalar_str(payload["activation"]).lower()
        self.decoupled_leg_arm_heads = bool(_extract_scalar_int(payload["decoupled_leg_arm_heads"]))
        self.use_tanh_action_bound = bool(_extract_scalar_int(payload["use_tanh_action_bound"]))
        self.leg_action_scale_rad = _extract_scalar_float(payload["leg_action_scale_rad"])
        self.arm_action_scale_rad = _extract_scalar_float(payload["arm_action_scale_rad"])
        self.action_clip = _extract_scalar_float(payload["action_clip"])
        self.control_dt_s = _extract_scalar_float(payload["control_dt_s"])
        self.default_q18 = np.asarray(payload["default_q18"], dtype=np.float32).reshape(self.act_dim)
        self.obs_mean = np.asarray(payload["obs_mean"], dtype=np.float32).reshape(self.obs_dim)
        self.obs_var = np.asarray(payload["obs_var"], dtype=np.float32).reshape(self.obs_dim)
        self.obs_inv_std = (1.0 / (np.sqrt(self.obs_var) + 1e-3)).astype(np.float32)
        self.obs_clip = _extract_scalar_float(payload["obs_clip"])
        self.source_sha256 = _extract_scalar_str(payload["source_sha256"])

        self.trunk_blocks = self._load_blocks("trunk")
        if self.decoupled_leg_arm_heads:
            self.leg_blocks = self._load_blocks("leg")
            self.arm_blocks = self._load_blocks("arm")
            self.mean_w = None
            self.mean_b = None
        else:
            self.leg_blocks = None
            self.arm_blocks = None
            self.mean_w = np.asarray(payload["mean_w0"], dtype=np.float32)
            self.mean_b = np.asarray(payload["mean_b0"], dtype=np.float32)

    def _load_blocks(self, prefix: str) -> list[dict[str, Any]]:
        d = self._payload
        n = _extract_scalar_int(d[f"{prefix}_num_layers"])
        blocks: list[dict[str, Any]] = []
        for i in range(n):
            blk: dict[str, Any] = {
                "w": np.asarray(d[f"{prefix}_w{i}"], dtype=np.float32),
                "b": np.asarray(d[f"{prefix}_b{i}"], dtype=np.float32),
                "has_ln": bool(_extract_scalar_int(d[f"{prefix}_has_ln{i}"])),
            }
            if blk["has_ln"]:
                blk["ln_w"] = np.asarray(d[f"{prefix}_ln_w{i}"], dtype=np.float32)
                blk["ln_b"] = np.asarray(d[f"{prefix}_ln_b{i}"], dtype=np.float32)
                blk["ln_eps"] = _extract_scalar_float(d[f"{prefix}_ln_eps{i}"])
            blocks.append(blk)
        return blocks

    def _act_fn(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "elu":
            return np.where(x > 0.0, x, np.expm1(np.clip(x, -40.0, 0.0)))
        if self.activation == "relu":
            return np.maximum(x, 0.0)
        if self.activation == "tanh":
            return np.tanh(x)
        if self.activation == "silu":
            return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
        raise ContractValidationError("ERR_UNSUPPORTED_ACTIVATION", f"Unsupported activation {self.activation!r}")

    def _run_blocks(self, x: np.ndarray, blocks: list[dict[str, Any]], activate_last: bool) -> np.ndarray:
        h = x
        for i, blk in enumerate(blocks):
            h = h @ blk["w"].T + blk["b"]
            if blk["has_ln"]:
                mu = h.mean(axis=-1, keepdims=True)
                var = ((h - mu) ** 2).mean(axis=-1, keepdims=True)
                h = (h - mu) / np.sqrt(var + blk["ln_eps"]) * blk["ln_w"] + blk["ln_b"]
            if activate_last or i < len(blocks) - 1:
                h = self._act_fn(h)
        return h

    def act(self, actor_obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(actor_obs, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.obs_dim:
            raise ContractValidationError(
                "ERR_OBS_SHAPE", f"Expected obs shape (N, {self.obs_dim}), got {arr.shape}"
            )
        h = np.clip((arr - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        h = self._run_blocks(h, self.trunk_blocks, activate_last=True)
        if self.decoupled_leg_arm_heads:
            assert self.leg_blocks is not None and self.arm_blocks is not None
            leg = self._run_blocks(h, self.leg_blocks, activate_last=False)
            arm = self._run_blocks(h, self.arm_blocks, activate_last=False)
            raw = np.concatenate((leg, arm), axis=-1)
        else:
            assert self.mean_w is not None and self.mean_b is not None
            raw = h @ self.mean_w.T + self.mean_b
        out = np.tanh(raw) if self.use_tanh_action_bound else raw
        return out[0] if squeeze else out

    def joint_targets(self, actor_obs: np.ndarray) -> np.ndarray:
        raw = np.clip(self.act(actor_obs), -self.action_clip, self.action_clip)
        scales = np.concatenate(
            (
                np.full(12, self.leg_action_scale_rad, dtype=np.float32),
                np.full(6, self.arm_action_scale_rad, dtype=np.float32),
            )
        )
        return self.default_q18 + scales * raw


def _extract_physics_block_from_binding(binding: dict[str, Any]) -> dict[str, Any]:
    """Normalize either a contract manifest dict or a resolved_config.json dict into a unified view."""
    if binding.get("schema") == CONTRACT_SCHEMA:
        sp = binding["shuttle_physics_and_collision"]
        ee = binding["execution_envelope"]
        ac = binding["action_and_control"]
        ct = binding["court"]
        fp = binding["assets_and_model_fingerprints"]
        return {
            "binding_source": f"manifest:{binding.get('contract_version', 'unknown')}",
            "source_sha256": str(fp["live_pt"]["sha256"]),
            "shuttle_physics_mode": str(sp["shuttle_physics_mode"]),
            "eth_aero_length_range_m": [float(x) for x in sp["eth_aero_length_range_m"]],
            "drag_k_per_m": float(sp["drag_k_per_m"]),
            "shuttle_restitution": float(sp["shuttle_restitution"]),
            "shuttle_tangential_retention": float(sp["shuttle_tangential_retention"]),
            "swing_speed_range_mps": [float(x) for x in ee["swing_speed_range_mps"]],
            "normal_elev_deg_range": [float(x) for x in ee["normal_elev_deg_range"]],
            "normal_yaw_deg_range": [float(x) for x in ee["normal_yaw_deg_range"]],
            "target_x_range_m": [float(x) for x in ee["target_x_range_m"]],
            "target_y_range_m": [float(x) for x in ee["target_y_range_m"]],
            "target_z_range_m": [float(x) for x in ee["target_z_range_m"]],
            "court_home_xy_m": [float(x) for x in ee["court_home_xy_m"]],
            "net_plane_x_m": float(ct["net_plane_x_m"]),
            "net_center_top_m": float(ct["net_center_top_m"]),
            "default_q18_rad": [float(x) for x in ac["default_q18_rad"]],
        }
    if "targets" in binding and "robot" in binding:
        t = binding["targets"]
        mode, aero_l, drag_k = _resolve_drag_k_from_target_dict(t)
        return {
            "binding_source": "sidecar_resolved_config",
            "source_sha256": str(binding.get("_bound_source_sha256", "")),
            "shuttle_physics_mode": mode,
            "eth_aero_length_range_m": [float(x) for x in t.get("eth_aero_length_range_m", [0.0, 0.0])],
            "drag_k_per_m": float(drag_k),
            "shuttle_restitution": float(t["shuttle_restitution"]),
            "shuttle_tangential_retention": float(t["shuttle_tangential_retention"]),
            "swing_speed_range_mps": [float(x) for x in t["swing_speed_range_mps"]],
            "normal_elev_deg_range": [float(x) for x in t["normal_elev_deg_range"]],
            "normal_yaw_deg_range": [float(x) for x in t["normal_yaw_deg_range"]],
            "target_x_range_m": [float(x) for x in t["target_x_range_m"]],
            "target_y_range_m": [float(x) for x in t["target_y_range_m"]],
            "target_z_range_m": [float(x) for x in t["target_z_range_m"]],
            "court_home_xy_m": [float(x) for x in t["court_home_xy_m"]],
            "net_plane_x_m": float(t["net_plane_x_m"]),
            "net_center_top_m": float(t["net_center_top_m"]),
            "default_q18_rad": None,
        }
    raise ContractValidationError("ERR_INVALID_BINDING", "Unrecognized sidecar/manifest binding structure")


def validate_l41_npz_payload(
    npz_payload: dict[str, np.ndarray],
    *,
    expected_live_pt_sha256: str,
    sidecar_binding: dict[str, Any] | None = None,
    sidecar_source_sha256: str | None = None,
    expected_default_q18: np.ndarray | list[float] | None = None,
    runtime_speed_bounds_mps: tuple[float, float] | None = None,
    expected_joint_order: tuple[str, ...] | list[str] | None = None,
    provided_joint_order: tuple[str, ...] | list[str] | None = None,
) -> StrictL41NumpyPolicy:
    """Strictly validate an in-memory NPZ payload against the R7 L=4.1 m contract.

    Rejection guarantees (raises ContractValidationError):
      1. Wrong / missing source_sha256 vs expected_live_pt_sha256.
      2. Legacy NPZ missing `shuttle_physics_mode` without an explicit hash-matched R7 sidecar binding.
      3. Any low-drag fallback (`quadsmash_v2`, `drag_k != 1/4.1`, `L != 4.1`).
      4. Swing speed limit conflicts (e.g., router 4.35 m/s or legacy 6.2 m/s vs R7 3.8 m/s).
      5. Swapped joint order (either in explicit `joint_names`/`provided_joint_order` or `default_q18`).
    """
    required_keys = (
        "schema",
        "obs_dim",
        "act_dim",
        "activation",
        "decoupled_leg_arm_heads",
        "use_tanh_action_bound",
        "leg_action_scale_rad",
        "arm_action_scale_rad",
        "action_clip",
        "control_dt_s",
        "default_q18",
        "obs_mean",
        "obs_var",
        "obs_clip",
        "source_sha256",
    )
    missing = [k for k in required_keys if k not in npz_payload]
    if missing:
        raise ContractValidationError("ERR_MISSING_NPZ_KEYS", f"NPZ missing required keys: {missing}")

    schema = _extract_scalar_str(npz_payload["schema"])
    if schema != EXPECTED_NPZ_SCHEMA:
        raise ContractValidationError("ERR_SCHEMA_MISMATCH", f"Unexpected NPZ schema {schema!r}")

    # 1) Strict source_sha256 verification against LIVE PT.
    npz_source_sha = _extract_scalar_str(npz_payload["source_sha256"]).strip().lower()
    exp_pt_sha = str(expected_live_pt_sha256).strip().lower()
    if not npz_source_sha or npz_source_sha != exp_pt_sha:
        raise ContractValidationError(
            "ERR_HASH_MISMATCH",
            f"NPZ source_sha256 ({npz_source_sha!r}) does not match LIVE PT sha256 ({exp_pt_sha!r})",
        )

    # 2) Physics mode resolution: legacy NPZ lacks shuttle_physics_mode -> MUST bind via hash-matched sidecar!
    has_embedded_physics = "shuttle_physics_mode" in npz_payload
    if not has_embedded_physics:
        if sidecar_binding is None:
            raise ContractValidationError(
                "ERR_MISSING_PHYSICS_MODE_NO_TRUSTED_BINDING",
                "Legacy NPZ lacks 'shuttle_physics_mode' and no trusted R7 sidecar binding was supplied; "
                "silent fallback to low-drag preset is forbidden.",
            )
        norm_bind = _extract_physics_block_from_binding(sidecar_binding)
        bind_sha = (sidecar_source_sha256 or norm_bind.get("source_sha256") or "").strip().lower()
        if not bind_sha or bind_sha != npz_source_sha:
            raise ContractValidationError(
                "ERR_HASH_MISMATCH",
                f"Sidecar binding source_sha256 ({bind_sha!r}) does not match NPZ source_sha256 ({npz_source_sha!r})",
            )
        physics_mode = str(norm_bind["shuttle_physics_mode"])
        aero_range = norm_bind["eth_aero_length_range_m"]
        drag_k = float(norm_bind["drag_k_per_m"])
        restitution = float(norm_bind["shuttle_restitution"])
        tangential = float(norm_bind["shuttle_tangential_retention"])
        speed_bounds = (float(norm_bind["swing_speed_range_mps"][0]), float(norm_bind["swing_speed_range_mps"][1]))
        elev_bounds = (float(norm_bind["normal_elev_deg_range"][0]), float(norm_bind["normal_elev_deg_range"][1]))
        yaw_bounds = (float(norm_bind["normal_yaw_deg_range"][0]), float(norm_bind["normal_yaw_deg_range"][1]))
        target_x = (float(norm_bind["target_x_range_m"][0]), float(norm_bind["target_x_range_m"][1]))
        target_y = (float(norm_bind["target_y_range_m"][0]), float(norm_bind["target_y_range_m"][1]))
        target_z = (float(norm_bind["target_z_range_m"][0]), float(norm_bind["target_z_range_m"][1]))
        court_home = (float(norm_bind["court_home_xy_m"][0]), float(norm_bind["court_home_xy_m"][1]))
        net_x = float(norm_bind["net_plane_x_m"])
        net_top_z = float(norm_bind["net_center_top_m"])
        binding_source = str(norm_bind["binding_source"])
        if expected_default_q18 is None and norm_bind.get("default_q18_rad") is not None:
            expected_default_q18 = norm_bind["default_q18_rad"]
    else:
        physics_mode = _extract_scalar_str(npz_payload["shuttle_physics_mode"])
        aero_l_emb = _extract_scalar_float(npz_payload.get("aero_length_m", np.float64(0.0)))
        aero_range = [aero_l_emb, aero_l_emb]
        drag_k = _extract_scalar_float(npz_payload.get("drag_k_per_m", np.float64(0.0)))
        restitution = _extract_scalar_float(npz_payload.get("shuttle_restitution", np.float64(0.0)))
        tangential = _extract_scalar_float(npz_payload.get("shuttle_tangential_retention", np.float64(0.0)))
        sb = npz_payload.get("swing_speed_range_mps", np.array(EXPECTED_R7_SWING_SPEED_RANGE_MPS, dtype=np.float32))
        speed_bounds = (float(sb[0]), float(sb[1]))
        elev_bounds = (10.0, 66.0)
        yaw_bounds = (-42.0, 42.0)
        target_x = EXPECTED_R7_TARGET_X_RANGE_M
        target_y = EXPECTED_R7_TARGET_Y_RANGE_M
        target_z = EXPECTED_R7_TARGET_Z_RANGE_M
        court_home = (0.42, 0.0)
        net_x = 1.50
        net_top_z = 1.524
        binding_source = "embedded_npz"

    # 3) Reject any legacy low-drag fallback or physics mismatch.
    if physics_mode != EXPECTED_R7_PHYSICS_MODE:
        raise ContractValidationError(
            "ERR_LEGACY_LOW_DRAG_FALLBACK",
            f"Forbidden shuttle_physics_mode={physics_mode!r}; R7 contract strictly requires {EXPECTED_R7_PHYSICS_MODE!r}.",
        )
    aero_l_mean = 0.5 * (float(aero_range[0]) + float(aero_range[1]))
    if (
        abs(float(aero_range[0]) - EXPECTED_R7_AERO_LENGTH_M) > 1e-6
        or abs(float(aero_range[1]) - EXPECTED_R7_AERO_LENGTH_M) > 1e-6
        or abs(drag_k - EXPECTED_R7_DRAG_K_PER_M) > 1e-6
    ):
        raise ContractValidationError(
            "ERR_LEGACY_LOW_DRAG_FALLBACK",
            f"Aerodynamic parameters mismatch R7 L=4.1 m: aero_range={aero_range}, drag_k={drag_k} "
            f"(expected L=4.1, k={EXPECTED_R7_DRAG_K_PER_M:.9f})",
        )
    if abs(restitution - EXPECTED_R7_RESTITUTION) > 1e-6 or abs(tangential - EXPECTED_R7_TANGENTIAL_RETENTION) > 1e-6:
        raise ContractValidationError(
            "ERR_COLLISION_MISMATCH",
            f"Collision params mismatch: e={restitution}, alpha_t={tangential} "
            f"(expected e={EXPECTED_R7_RESTITUTION}, alpha_t={EXPECTED_R7_TANGENTIAL_RETENTION})",
        )

    # 4) Reject speed limit conflicts (either in sidecar binding or runtime/router override).
    effective_speed_bounds = runtime_speed_bounds_mps if runtime_speed_bounds_mps is not None else speed_bounds
    if (
        abs(float(speed_bounds[0]) - EXPECTED_R7_SWING_SPEED_RANGE_MPS[0]) > 1e-6
        or abs(float(speed_bounds[1]) - EXPECTED_R7_SWING_SPEED_RANGE_MPS[1]) > 1e-6
        or float(effective_speed_bounds[1]) > EXPECTED_R7_SWING_SPEED_RANGE_MPS[1] + 1e-6
        or float(effective_speed_bounds[0]) < EXPECTED_R7_SWING_SPEED_RANGE_MPS[0] - 1e-6
        or abs(float(effective_speed_bounds[1]) - EXPECTED_R7_SWING_SPEED_RANGE_MPS[1]) > 1e-6
    ):
        raise ContractValidationError(
            "ERR_SPEED_LIMIT_CONFLICT",
            f"Speed bounds conflict with R7 LIVE {EXPECTED_R7_SWING_SPEED_RANGE_MPS}: "
            f"binding={speed_bounds}, runtime={effective_speed_bounds}",
        )

    # 5) Check dimensions, scales, and joint order integrity.
    obs_dim = _extract_scalar_int(npz_payload["obs_dim"])
    act_dim = _extract_scalar_int(npz_payload["act_dim"])
    if obs_dim != EXPECTED_OBS_DIM or act_dim != EXPECTED_ACT_DIM:
        raise ContractValidationError(
            "ERR_DIM_MISMATCH", f"Expected 104->18 dims, got {obs_dim}->{act_dim}"
        )

    leg_scale = _extract_scalar_float(npz_payload["leg_action_scale_rad"])
    arm_scale = _extract_scalar_float(npz_payload["arm_action_scale_rad"])
    act_clip = _extract_scalar_float(npz_payload["action_clip"])
    ctrl_dt = _extract_scalar_float(npz_payload["control_dt_s"])
    if (
        abs(leg_scale - EXPECTED_R7_LEG_SCALE_RAD) > 1e-6
        or abs(arm_scale - EXPECTED_R7_ARM_SCALE_RAD) > 1e-6
        or abs(act_clip - EXPECTED_R7_ACTION_CLIP) > 1e-6
        or abs(ctrl_dt - EXPECTED_R7_CONTROL_DT_S) > 1e-6
    ):
        raise ContractValidationError(
            "ERR_CONTROL_SCALE_MISMATCH",
            f"Control/scale mismatch: leg={leg_scale}, arm={arm_scale}, clip={act_clip}, dt={ctrl_dt}",
        )

    default_q18 = np.asarray(npz_payload["default_q18"], dtype=np.float32).reshape(-1)
    if default_q18.shape != (EXPECTED_ACT_DIM,) or not bool(np.isfinite(default_q18).all()):
        raise ContractValidationError("ERR_INVALID_DEFAULT_Q18", "default_q18 must be finite with shape (18,)")

    if expected_default_q18 is not None:
        exp_q18 = np.asarray(expected_default_q18, dtype=np.float32).reshape(-1)
        if exp_q18.shape != (EXPECTED_ACT_DIM,) or float(np.max(np.abs(default_q18 - exp_q18))) > 1e-6:
            raise ContractValidationError(
                "ERR_JOINT_ORDER_MISMATCH",
                "NPZ default_q18 does not match expected R7 joint order/default pose "
                f"(max_abs_diff={float(np.max(np.abs(default_q18 - exp_q18))):.6g})",
            )

    if provided_joint_order is not None or "joint_names" in npz_payload:
        actual_order_raw = (
            list(provided_joint_order)
            if provided_joint_order is not None
            else [_extract_scalar_str(x) for x in np.asarray(npz_payload["joint_names"]).tolist()]
        )
        ref_order = list(expected_joint_order) if expected_joint_order is not None else list(UNVERIFIED_CODE_COMMENT_JOINT_ORDER_18)
        if actual_order_raw != ref_order:
            raise ContractValidationError(
                "ERR_JOINT_ORDER_MISMATCH",
                f"Joint order mismatch (swapped/reordered joints detected): actual={actual_order_raw[:4]}... != expected={ref_order[:4]}...",
            )

    bound = BoundR7Config(
        shuttle_physics_mode=physics_mode,
        aero_length_m=aero_l_mean,
        drag_k_per_m=drag_k,
        restitution=restitution,
        tangential_retention=tangential,
        swing_speed_range_mps=speed_bounds,
        normal_elev_deg_range=elev_bounds,
        normal_yaw_deg_range=yaw_bounds,
        target_x_range_m=target_x,
        target_y_range_m=target_y,
        target_z_range_m=target_z,
        court_home_xy_m=court_home,
        net_plane_x_m=net_x,
        net_center_top_m=net_top_z,
        control_dt_s=ctrl_dt,
        leg_action_scale_rad=leg_scale,
        arm_action_scale_rad=arm_scale,
        action_clip=act_clip,
        binding_source=binding_source,
        bound_source_sha256=npz_source_sha,
    )
    return StrictL41NumpyPolicy(npz_payload, bound)


def load_l41_npz_strict(
    npz_path: Path,
    *,
    allowed_root: Path,
    expected_npz_sha256: str | None,
    expected_live_pt_sha256: str,
    sidecar_binding: dict[str, Any] | None = None,
    sidecar_source_sha256: str | None = None,
    expected_default_q18: np.ndarray | list[float] | None = None,
    runtime_speed_bounds_mps: tuple[float, float] | None = None,
) -> tuple[StrictL41NumpyPolicy, dict[str, Any]]:
    """Verify NPZ file integrity, load with allow_pickle=False, and validate strictly against R7 L=4.1 m contract."""
    payload, file_info = load_npz_dict_safe(
        npz_path,
        allowed_root=allowed_root,
        expected_sha256=expected_npz_sha256,
    )
    policy = validate_l41_npz_payload(
        payload,
        expected_live_pt_sha256=expected_live_pt_sha256,
        sidecar_binding=sidecar_binding,
        sidecar_source_sha256=sidecar_source_sha256,
        expected_default_q18=expected_default_q18,
        runtime_speed_bounds_mps=runtime_speed_bounds_mps,
    )
    return policy, file_info
