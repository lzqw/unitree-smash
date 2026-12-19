"""S1/S2/S3 termination, auto-reset & pre-reset evidence auditor for R7 LIVE (T02-v3).

Design guarantees:
  - Pure audit functions (`decode`, `AuditRingBuffer`, `ShotAndEpisodeLedger`,
    `summarize_causes`, `wilson_ci_95`, `sanitize_strict_json`, `action_aligned`,
    `validate_offline_evidence`) have ZERO Isaac Sim, GPU, or model import side effects
    so offline unit tests run cleanly under `CUDA_VISIBLE_DEVICES=""` and `python -IB`.
  - Native 6-bit termination predicate (`decode`, `euler_xyz_from_quat_pure`,
    `wrap_to_pi_pure`) is preserved verbatim without epsilon or threshold changes.
  - Strict CLI & input verification: accepts ONLY the approved T02-v3 3-suite 512-env
    parameter set (S1: 260 ticks seed 202699 p=0, S2: 260 ticks seed 202800 p=1,
    S3: 1310 ticks seed 202901 p=0.25), rejects v2/8-env/single-suite/reordered/stale
    args, checks all locked inputs (no symlinks, regular files, exact SHA-256) at startup
    and exit, and installs an in-process forbidden-path audit guard.
  - Non-perturbing instance-bound hooks capture 1 kHz substep sensor data right after
    each `scene.update(dt)`, pre-reset `_get_dones` & `_reset_idx` snapshots, 512x51
    GPU ring buffers (never crossing episode/suite boundaries), S3 pre-reset 6-axis arm
    `(tau, qd)` arrays for T05, and full suite-scoped shot/slot reconciliation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from typing import Any

# Self-locate E (`experiments/eth_normal_hit`) and add E.parent to sys.path under `-I`.
E_ROOT = Path(__file__).resolve().parents[1]
if E_ROOT.name != "eth_normal_hit":
    raise RuntimeError(f"Unexpected working root E_ROOT={E_ROOT}")
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

import numpy as np
import torch


JOB_ID_EXPECTED = "ETH-20261215-T02-v3"
OFFLINE_SCHEMA_EXPECTED = "eth-normal-hit-t02-offline-tests-v3"
OFFLINE_CASE_COUNT = 22
MANIFEST_SHA256_EXPECTED = "c06614185d5d0aa711af8fbd0ff2cc8d96a83667c31d911f63f097e0368c21e5"
RING_HISTORY_TICKS = 50
RING_CAPACITY = RING_HISTORY_TICKS + 1  # 50 prior ticks + current tick

# Court & analytical rebound constants matching eval_mjx_benchmark.py:45-51,236-299
NET_X_M = 1.50
NET_TOP_Z_M = 1.524
OPP_COURT_X_MAX_M = 8.20
OPP_COURT_Y_HALF_M = 2.59
STRINGBED_RADIUS_M = 0.12

EXPECTED_JOINTS_18: tuple[str, ...] = (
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
EXPECTED_FEET_4: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "EXP.1",
    "EXP2",
    "EXP-paper",
    "champion_physx_v2",
    "shuttle_physics_v2.json",
)

BIT_NAMES: tuple[str, ...] = (
    "bit0_body_ground",
    "bit1_low_height",
    "bit2_roll",
    "bit3_pitch",
    "bit4_root_nonfinite",
    "bit5_joint_nonfinite",
)

PHASE_TO_CODE: dict[str, int] = {
    "pre_hit": 0,
    "swing": 1,
    "recovery": 2,
    "reposition": 3,
    "post_all_slots": 4,
}


def get_locked_t02_inputs(e_root: Path = E_ROOT) -> dict[str, tuple[Path, str]]:
    """Return all 12 original locked T02 inputs + 3 T02-v3 prerequisite/reference inputs."""
    e = Path(e_root)
    r = e.parents[1]
    d = e / "runs" / "champion_physx_real_L41"
    p = e / "plan_20261215"
    n = e / "next_l41"
    q = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
    return {
        "t01_done": (
            p / "done" / "ETH-20261215-T01-v1.done.json",
            "1f715e706a17216a6b1d9ff3b6be90994a31b337aad05faac0f54bb7d47f6491",
        ),
        "t02_v2_done": (
            p / "done" / "ETH-20261215-T02-v2.done.json",
            "29022f0e465bfd261e74075c18e2dda933889c1b554ae8ccb350e971c068af4e",
        ),
        "t02_v2_result": (
            e / "runs" / "next_l41" / "T02" / "ETH-20261215-T02-v2" / "result.json",
            "d25e258048263464b26ae068acf7f13a750edd5fedee12f1897e0a778c33ed8a",
        ),
        "reference_report": (
            d / "eval_1khz_final" / "mjx_benchmark_report.json",
            "ff1fafe850865025414ca61a72c4c18b7ab8654d9c45bafc24aa1d45a3b200fb",
        ),
        "t01_manifest": (
            e / "runs" / "next_l41" / "T01" / "ETH-20261215-T01-v1" / "manifest.json",
            "4169c0bd6b1467462a7c8048493ec354c81de77f754e84b9284a205d914edddc",
        ),
        "contract_py": (
            n / "contract.py",
            "f90b47debc96edce590895415e670859dedb65c93adb9eb97595f248a8fb66fa",
        ),
        "live_pt": (
            d / "champion_physx_real_L41.pt",
            "3c33b0f53d286a0d5ac2b6b1642bc19b21b50c5cf32c8b6f7e7116f09d16e431",
        ),
        "resolved_config": (
            d / "stage_r7" / "resolved_config.json",
            "ae9f7f1b356208f6570337c466b8f29af0e0909fab4e2c5d027e99d796dc0c41",
        ),
        "eth_normal_hit_env_py": (
            e / "eth_normal_hit_env.py",
            "9acdd7bbb01d48f26926460703e0a1c652b27f241b0a7d7476bb6a102e847cc6",
        ),
        "eval_mjx_benchmark_py": (
            e / "eval_mjx_benchmark.py",
            "078f84132331daff7d56f1959c1645cf0320b0775d373767fa46229124c678b2",
        ),
        "measured_weights_json": (
            e / "assets" / "measured_weights.json",
            "e90488ad5bd4cda3b042ecd91dd72b954b3fcd8166803b4470f6a0b84e75d2e3",
        ),
        "usd_overlay": (
            e / "assets" / "Go2_Piper_measured_calibrated.usda",
            "01a3d1f499b60a158d5799eedb695f7d90c72367b350030c40e5e02e035fe83d",
        ),
        "usd_base": (
            r / "Go2_Piper_v2_Isaac" / "with_dock" / "measured" / "Go2_Piper_measured.usdc",
            "cca44221a66023d1c666bc6b8c59091a431b42feee53f324bfef9e61ce1b0d38",
        ),
        "reset_v4_json": (
            r / "unitree_smash" / "configs" / "full_racket_reset_v4.json",
            "0d5246e0b39daabd0c0cb15f5259c7c61df455ccb191835932cc83f4886df25b",
        ),
        "evaluation_protocol_v2_json": (
            q / "configs" / "evaluation_protocol_v2.json",
            "421497aa51eecac023c70b200e8a75ecafff01527dcf215665d5d96c1e8266a8",
        ),
    }


def _check_lexical_safe(path: Path) -> None:
    if not path.is_absolute():
        raise ValueError(f"Path must be absolute: {path}")
    for part in path.parts:
        if part == "..":
            raise ValueError(f"Parent traversal disallowed: {path}")
        if part in FORBIDDEN_PATH_TOKENS:
            raise PermissionError(f"Forbidden path token {part!r} in {path}")


def verify_regular_file_sha256(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """Lexically guard, lstat every path component (no symlinks), verify S_ISREG, and hash."""
    p = Path(path)
    _check_lexical_safe(p)
    cur = Path(p.anchor)
    for part in p.parts[1:]:
        cur = cur / part
        st = os.lstat(cur)
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Symlink component disallowed: {cur}")
    st_final = os.lstat(p)
    if not stat.S_ISREG(st_final.st_mode):
        raise ValueError(f"Not a regular file: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {p}: actual={digest} expected={expected_sha256.lower()}")
    return {
        "path": str(p),
        "size_bytes": int(st_final.st_size),
        "sha256": digest,
        "hash_verified": (expected_sha256 is None) or (digest == expected_sha256.lower()),
    }


def verify_all_locked_t02_inputs(e_root: Path = E_ROOT) -> dict[str, dict[str, Any]]:
    locked = get_locked_t02_inputs(e_root)
    return {k: verify_regular_file_sha256(p, exp) for k, (p, exp) in locked.items()}


_AUDIT_HOOK_INSTALLED = False


def install_forbidden_path_audit_hook() -> None:
    """Install belt-and-suspenders in-process path guard blocking forbidden frozen paths."""
    global _AUDIT_HOOK_INSTALLED
    if _AUDIT_HOOK_INSTALLED:
        return
    watch_events = {
        "open",
        "os.listdir",
        "os.scandir",
        "os.stat",
        "os.lstat",
        "os.remove",
        "os.unlink",
        "os.rename",
        "os.mkdir",
        "shutil.rmtree",
    }

    def _hook(event: str, args: tuple[Any, ...]) -> None:
        if event not in watch_events:
            return
        for item in args[:2]:
            if isinstance(item, (str, bytes, os.PathLike)):
                try:
                    s = os.fsdecode(item)
                except Exception:
                    continue
                parts = Path(s).parts
                for tok in FORBIDDEN_PATH_TOKENS:
                    if tok in parts or (tok == "shuttle_physics_v2.json" and s.endswith(tok)):
                        raise PermissionError(f"[PATH_GUARD] Blocked forbidden access ({event}): {s}")

    sys.addaudithook(_hook)
    _AUDIT_HOOK_INSTALLED = True


# ---------------------------------------------------------------------------
# Strict JSON sanitization (RFC 8259: NO NaN/Infinity literals!)
# ---------------------------------------------------------------------------

def sanitize_strict_json(
    obj: Any,
    *,
    path_prefix: str = "",
    nonfinite_out: list[dict[str, Any]] | None = None,
) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): sanitize_strict_json(
                v,
                path_prefix=f"{path_prefix}.{k}" if path_prefix else str(k),
                nonfinite_out=nonfinite_out,
            )
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [
            sanitize_strict_json(
                v,
                path_prefix=f"{path_prefix}[{i}]",
                nonfinite_out=nonfinite_out,
            )
            for i, v in enumerate(obj)
        ]
    if isinstance(obj, np.ndarray):
        return sanitize_strict_json(obj.tolist(), path_prefix=path_prefix, nonfinite_out=nonfinite_out)
    if torch.is_tensor(obj):
        return sanitize_strict_json(obj.detach().cpu().tolist(), path_prefix=path_prefix, nonfinite_out=nonfinite_out)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            nf_type = "nan" if math.isnan(fv) else ("+inf" if fv > 0 else "-inf")
            if nonfinite_out is not None:
                nonfinite_out.append({"field": path_prefix, "type": nf_type})
            return None
        return fv
    if isinstance(obj, Path):
        return str(obj)
    return obj


def dumps_strict_json(obj: Any, *, indent: int | None = None) -> str:
    nonfinite: list[dict[str, Any]] = []
    clean = sanitize_strict_json(obj, nonfinite_out=nonfinite)
    if isinstance(clean, dict) and nonfinite and "nonfinite_annotations" not in clean:
        clean["nonfinite_annotations"] = nonfinite
    return json.dumps(clean, ensure_ascii=False, allow_nan=False, indent=indent)


# ---------------------------------------------------------------------------
# Pure PyTorch quaternion/Euler math matching isaaclab.utils.math bit-for-bit
# ---------------------------------------------------------------------------

def wrap_to_pi_pure(angles: torch.Tensor) -> torch.Tensor:
    """Bit-identical pure-PyTorch replica of `isaaclab.utils.math.wrap_to_pi`."""
    wrapped = (angles + torch.pi) % (2.0 * torch.pi)
    return torch.where((wrapped == 0) & (angles > 0), torch.pi, wrapped - torch.pi)


def _copysign_scalar_pure(mag: float, other: torch.Tensor) -> torch.Tensor:
    mag_t = torch.full_like(other, float(mag))
    return torch.copysign(mag_t, other)


def euler_xyz_from_quat_pure(quat_wxyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-identical pure-PyTorch replica of `isaaclab.utils.math.euler_xyz_from_quat(quat, False)`."""
    q_w, q_x, q_y, q_z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    sin_roll = 2.0 * (q_w * q_x + q_y * q_z)
    cos_roll = 1.0 - 2.0 * (q_x * q_x + q_y * q_y)
    roll = torch.atan2(sin_roll, cos_roll)

    sin_pitch = 2.0 * (q_w * q_y - q_z * q_x)
    pitch = torch.where(
        torch.abs(sin_pitch) >= 1.0,
        _copysign_scalar_pure(torch.pi / 2.0, sin_pitch),
        torch.asin(sin_pitch.clamp(-1.0, 1.0)),
    )

    sin_yaw = 2.0 * (q_w * q_z + q_x * q_y)
    cos_yaw = 1.0 - 2.0 * (q_y * q_y + q_z * q_z)
    yaw = torch.atan2(sin_yaw, cos_yaw)
    return roll, pitch, yaw


# ---------------------------------------------------------------------------
# Pure `decode(snapshot, thresholds)` matching eth_normal_hit_env.py:887-905
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TerminationThresholds:
    body_ground_force_n: float = 1.0
    terminate_on_body_ground: bool = True
    min_base_height_m: float = 0.17
    max_roll_deg: float = 48.0
    max_pitch_deg: float = 48.0
    max_episode_length: int = 1420


def decode(snapshot: dict[str, Any], thresholds: TerminationThresholds | dict[str, Any]) -> dict[str, Any]:
    """Independently decode all 6 native termination bits + ungated force + timeout on original dtype."""
    th = TerminationThresholds(**thresholds) if isinstance(thresholds, dict) else thresholds

    root_pos_w: torch.Tensor = snapshot["root_pos_w"]
    root_quat_w: torch.Tensor = snapshot["root_quat_w"]
    root_state_w: torch.Tensor = snapshot["root_state_w"]
    joint_pos: torch.Tensor = snapshot["joint_pos"]
    force_mats: list[torch.Tensor] | tuple[torch.Tensor, ...] = snapshot["ground_force_matrices_w"]
    ep_len_buf: torch.Tensor = snapshot["episode_length_buf"]

    n = int(root_pos_w.shape[0])
    dev = root_pos_w.device
    dtype = root_pos_w.dtype

    group_forces: list[torch.Tensor] = []
    part_forces: list[torch.Tensor] = []
    for fm in force_mats:
        part_norm_sum = fm.norm(dim=-1).sum(dim=-1)  # (N, B_g)
        part_forces.append(part_norm_sum)
        group_forces.append(part_norm_sum.sum(dim=-1))  # (N,)

    if group_forces:
        body_force = group_forces[0]
        for gf in group_forces[1:]:
            body_force = body_force + gf
    else:
        body_force = torch.zeros(n, device=dev, dtype=dtype)

    roll_raw, pitch_raw, yaw_raw = euler_xyz_from_quat_pure(root_quat_w)
    roll = wrap_to_pi_pure(roll_raw)
    pitch = wrap_to_pi_pure(pitch_raw)
    yaw = wrap_to_pi_pure(yaw_raw)

    body_force_exceeded_ungated = body_force > float(th.body_ground_force_n)
    bit0 = body_force_exceeded_ungated if bool(th.terminate_on_body_ground) else torch.zeros(n, dtype=torch.bool, device=dev)
    bit1 = root_pos_w[:, 2] < float(th.min_base_height_m)
    bit2 = roll.abs() > math.radians(float(th.max_roll_deg))
    bit3 = pitch.abs() > math.radians(float(th.max_pitch_deg))
    bit4 = ~torch.isfinite(root_state_w).all(dim=-1)
    bit5 = ~torch.isfinite(joint_pos).all(dim=-1)

    bits_6 = torch.stack((bit0, bit1, bit2, bit3, bit4, bit5), dim=-1)
    bitmask_u8 = (
        bit0.to(torch.int64) * 1
        + bit1.to(torch.int64) * 2
        + bit2.to(torch.int64) * 4
        + bit3.to(torch.int64) * 8
        + bit4.to(torch.int64) * 16
        + bit5.to(torch.int64) * 32
    )
    term_union = bit0 | bit1 | bit2 | bit3 | bit4 | bit5
    timeout = ep_len_buf >= int(th.max_episode_length)
    reset_union = term_union | timeout

    aux_nonfinite: dict[str, torch.Tensor] = {}
    for key in ("joint_vel", "applied_torque", "actions", "feet_net_forces_w"):
        if key in snapshot and snapshot[key] is not None:
            t = snapshot[key]
            aux_nonfinite[key] = ~torch.isfinite(t.reshape(n, -1)).all(dim=-1)
    ground_force_nonfinite = torch.zeros(n, dtype=torch.bool, device=dev)
    for fm in force_mats:
        ground_force_nonfinite |= ~torch.isfinite(fm.reshape(n, -1)).all(dim=-1)
    aux_nonfinite["ground_forces"] = ground_force_nonfinite
    any_aux_nonfinite = torch.zeros(n, dtype=torch.bool, device=dev)
    for v in aux_nonfinite.values():
        any_aux_nonfinite |= v

    return {
        "bits_6": bits_6,
        "bitmask": bitmask_u8,
        "bit0_body_ground": bit0,
        "bit1_low_height": bit1,
        "bit2_roll": bit2,
        "bit3_pitch": bit3,
        "bit4_root_nonfinite": bit4,
        "bit5_joint_nonfinite": bit5,
        "body_force_exceeded_ungated": body_force_exceeded_ungated,
        "term_union": term_union,
        "timeout": timeout,
        "reset_union": reset_union,
        "raw_values": {
            "body_force_n": body_force,
            "group_forces_n": group_forces,
            "part_forces_n": part_forces,
            "root_z_m": root_pos_w[:, 2],
            "roll_rad": roll,
            "pitch_rad": pitch,
            "yaw_rad": yaw,
            "roll_deg": torch.rad2deg(roll),
            "pitch_deg": torch.rad2deg(pitch),
            "yaw_deg": torch.rad2deg(yaw),
            "episode_length": ep_len_buf,
        },
        "aux_nonfinite": aux_nonfinite,
        "any_aux_nonfinite": any_aux_nonfinite,
        "thresholds": {
            "body_ground_force_n": float(th.body_ground_force_n),
            "terminate_on_body_ground": bool(th.terminate_on_body_ground),
            "min_base_height_m": float(th.min_base_height_m),
            "max_roll_deg": float(th.max_roll_deg),
            "max_pitch_deg": float(th.max_pitch_deg),
            "max_episode_length": int(th.max_episode_length),
        },
    }


def bitmask_to_names(mask: int) -> list[str]:
    return [name for i, name in enumerate(BIT_NAMES) if (int(mask) & (1 << i)) != 0]


def wilson_ci_95(k: int, n: int) -> dict[str, Any]:
    """Exact 95% Wilson score confidence interval (z=1.959963984540054)."""
    if n <= 0:
        return {"k": int(k), "n": int(n), "rate": None, "low": None, "high": None, "pct": None, "low_pct": None, "high_pct": None}
    z = 1.959963984540054
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return {
        "k": int(k),
        "n": int(n),
        "rate": p,
        "low": lo,
        "high": hi,
        "pct": round(100.0 * p, 4),
        "low_pct": round(100.0 * lo, 4),
        "high_pct": round(100.0 * hi, 4),
    }


# ---------------------------------------------------------------------------
# Pure GPU/CPU Ring Buffer (50 prior control ticks + current tick = 51 slots)
# ---------------------------------------------------------------------------

class AuditRingBuffer:
    """Pre-allocated per-env circular buffer storing 50 prior ticks + current tick without crossing resets."""

    def __init__(
        self,
        num_envs: int,
        *,
        capacity: int = RING_CAPACITY,
        num_ground_parts: int = 0,
        device: str | torch.device = "cpu",
    ):
        self.num_envs = int(num_envs)
        self.capacity = int(capacity)
        self.num_ground_parts = int(num_ground_parts)
        self.device = torch.device(device)

        n, c, dev = self.num_envs, self.capacity, self.device
        self.write_ptr = torch.zeros(n, dtype=torch.long, device=dev)
        self.valid_len = torch.zeros(n, dtype=torch.long, device=dev)
        self.total_pushed = torch.zeros(n, dtype=torch.long, device=dev)

        self.global_tick = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.episode_id = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.episode_tick = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.sim_substep_start = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.sim_substep_end = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.action_seq = torch.zeros((n, c), dtype=torch.long, device=dev)

        self.bitmask = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.body_force_ungated = torch.zeros((n, c), dtype=torch.bool, device=dev)
        self.timeout_flag = torch.zeros((n, c), dtype=torch.bool, device=dev)
        self.body_force_last_n = torch.zeros((n, c), dtype=torch.float32, device=dev)
        self.body_force_substep_max_n = torch.zeros((n, c), dtype=torch.float32, device=dev)
        self.body_force_impulse_ns = torch.zeros((n, c), dtype=torch.float32, device=dev)
        self.body_force_exceed_substeps = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.body_force_cont_exceed_ms = torch.zeros((n, c), dtype=torch.float32, device=dev)
        self.body_force_first_exceed_substep = torch.full((n, c), -1, dtype=torch.long, device=dev)
        self.group_force_last_n = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.group_force_max_n = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.group_force_impulse_ns = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        if self.num_ground_parts > 0:
            self.part_force_max_n = torch.zeros((n, c, self.num_ground_parts), dtype=torch.float32, device=dev)
            self.part_force_last_n = torch.zeros((n, c, self.num_ground_parts), dtype=torch.float32, device=dev)
            self.part_force_peak_vec_w = torch.zeros((n, c, self.num_ground_parts, 3), dtype=torch.float32, device=dev)
        else:
            self.part_force_max_n = None
            self.part_force_last_n = None
            self.part_force_peak_vec_w = None

        self.root_pos_w = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.base_pos_court = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.root_quat_w = torch.zeros((n, c, 4), dtype=torch.float32, device=dev)
        self.roll_pitch_yaw_deg = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.base_lin_vel_w = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.base_ang_vel_w = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.com_pos_w = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.com_vel_w = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.foot_contact = torch.zeros((n, c, 4), dtype=torch.bool, device=dev)
        self.feet_force_last_n = torch.zeros((n, c, 4), dtype=torch.float32, device=dev)
        self.feet_force_max_n = torch.zeros((n, c, 4), dtype=torch.float32, device=dev)
        self.foot_z_w = torch.zeros((n, c, 4), dtype=torch.float32, device=dev)

        self.q18 = torch.zeros((n, c, 18), dtype=torch.float32, device=dev)
        self.qd18 = torch.zeros((n, c, 18), dtype=torch.float32, device=dev)
        self.tau18 = torch.zeros((n, c, 18), dtype=torch.float32, device=dev)
        self.act_raw18 = torch.zeros((n, c, 18), dtype=torch.float32, device=dev)
        self.act_clipped18 = torch.zeros((n, c, 18), dtype=torch.float32, device=dev)
        self.cmd_q18 = torch.zeros((n, c, 18), dtype=torch.float32, device=dev)
        self.action_clip_count = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.target_limit_clamp_count = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.arm_current_signed_a = torch.zeros((n, c), dtype=torch.float32, device=dev)
        self.arm_current_abs_a = torch.zeros((n, c), dtype=torch.float32, device=dev)
        self.arm_current_pos_power_a = torch.zeros((n, c), dtype=torch.float32, device=dev)
        self.sum12_tau_nm = torch.zeros((n, c), dtype=torch.float32, device=dev)
        self.bms_cont_surge_s = torch.zeros((n, c), dtype=torch.float32, device=dev)

        self.slot_idx = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.time_to_hit_s = torch.zeros((n, c), dtype=torch.float32, device=dev)
        self.target_pos = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.target_zone_id = torch.zeros((n, c), dtype=torch.long, device=dev)
        self.ee_pos_court = torch.zeros((n, c, 3), dtype=torch.float32, device=dev)
        self.hit_now = torch.zeros((n, c), dtype=torch.bool, device=dev)

    def reset_all(self) -> None:
        self.write_ptr.zero_()
        self.valid_len.zero_()
        self.total_pushed.zero_()

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self.write_ptr[env_ids] = 0
        self.valid_len[env_ids] = 0
        self.total_pushed[env_ids] = 0

    def push(self, frame: dict[str, torch.Tensor]) -> None:
        rows = torch.arange(self.num_envs, device=self.device)
        idx = self.write_ptr
        for attr in (
            "global_tick",
            "episode_id",
            "episode_tick",
            "sim_substep_start",
            "sim_substep_end",
            "action_seq",
            "bitmask",
            "body_force_ungated",
            "timeout_flag",
            "body_force_last_n",
            "body_force_substep_max_n",
            "body_force_impulse_ns",
            "body_force_exceed_substeps",
            "body_force_cont_exceed_ms",
            "body_force_first_exceed_substep",
            "group_force_last_n",
            "group_force_max_n",
            "group_force_impulse_ns",
            "root_pos_w",
            "base_pos_court",
            "root_quat_w",
            "roll_pitch_yaw_deg",
            "base_lin_vel_w",
            "base_ang_vel_w",
            "com_pos_w",
            "com_vel_w",
            "foot_contact",
            "feet_force_last_n",
            "feet_force_max_n",
            "foot_z_w",
            "q18",
            "qd18",
            "tau18",
            "act_raw18",
            "act_clipped18",
            "cmd_q18",
            "action_clip_count",
            "target_limit_clamp_count",
            "arm_current_signed_a",
            "arm_current_abs_a",
            "arm_current_pos_power_a",
            "sum12_tau_nm",
            "bms_cont_surge_s",
            "slot_idx",
            "time_to_hit_s",
            "target_pos",
            "target_zone_id",
            "ee_pos_court",
            "hit_now",
        ):
            if attr in frame and frame[attr] is not None:
                getattr(self, attr)[rows, idx] = frame[attr].detach()
        if self.num_ground_parts > 0:
            for attr in ("part_force_max_n", "part_force_last_n", "part_force_peak_vec_w"):
                if attr in frame and frame[attr] is not None:
                    getattr(self, attr)[rows, idx] = frame[attr].detach()

        self.write_ptr = (self.write_ptr + 1) % self.capacity
        self.valid_len = (self.valid_len + 1).clamp_max(self.capacity)
        self.total_pushed = self.total_pushed + 1

    def export_env_prefix(
        self,
        env_id: int,
        *,
        suite: str = "S3",
        part_names: list[str] | None = None,
    ) -> dict[str, Any]:
        e = int(env_id)
        length = int(self.valid_len[e].item())
        pushed = int(self.total_pushed[e].item())
        ptr = int(self.write_ptr[e].item())
        if length == 0:
            return {
                "suite": suite,
                "env_id": e,
                "length": 0,
                "capacity": self.capacity,
                "left_censored": True,
                "wrapped": False,
                "frames": [],
            }
        start = (ptr - length) % self.capacity
        order = [(start + k) % self.capacity for k in range(length)]
        idx_t = torch.tensor(order, dtype=torch.long, device=self.device)

        def _get(attr: str) -> list[Any]:
            return getattr(self, attr)[e, idx_t].detach().cpu().tolist()

        g_ticks = _get("global_tick")
        ep_ids = _get("episode_id")
        ep_ticks = _get("episode_tick")
        sub_s = _get("sim_substep_start")
        sub_e = _get("sim_substep_end")
        act_seq = _get("action_seq")
        bmask = _get("bitmask")
        bf_ung = _get("body_force_ungated")
        t_out = _get("timeout_flag")
        bf_last = _get("body_force_last_n")
        bf_max = _get("body_force_substep_max_n")
        bf_imp = _get("body_force_impulse_ns")
        bf_exc = _get("body_force_exceed_substeps")
        bf_cont = _get("body_force_cont_exceed_ms")
        bf_first = _get("body_force_first_exceed_substep")
        gf_last = _get("group_force_last_n")
        gf_max = _get("group_force_max_n")
        gf_imp = _get("group_force_impulse_ns")
        r_pos = _get("root_pos_w")
        b_pos = _get("base_pos_court")
        r_quat = _get("root_quat_w")
        rpy = _get("roll_pitch_yaw_deg")
        blv = _get("base_lin_vel_w")
        bav = _get("base_ang_vel_w")
        c_pos = _get("com_pos_w")
        c_vel = _get("com_vel_w")
        fc = _get("foot_contact")
        ff_last = _get("feet_force_last_n")
        ff_max = _get("feet_force_max_n")
        fz = _get("foot_z_w")
        q18 = _get("q18")
        qd18 = _get("qd18")
        tau18 = _get("tau18")
        araw = _get("act_raw18")
        aclip = _get("act_clipped18")
        cmdq = _get("cmd_q18")
        ac_cnt = _get("action_clip_count")
        tl_cnt = _get("target_limit_clamp_count")
        i_sig = _get("arm_current_signed_a")
        i_abs = _get("arm_current_abs_a")
        i_pos = _get("arm_current_pos_power_a")
        s12 = _get("sum12_tau_nm")
        bms_s = _get("bms_cont_surge_s")
        s_idx = _get("slot_idx")
        tth = _get("time_to_hit_s")
        tpos = _get("target_pos")
        tzid = _get("target_zone_id")
        eep = _get("ee_pos_court")
        hnow = _get("hit_now")

        pf_max = _get("part_force_max_n") if self.part_force_max_n is not None else None
        pf_last = _get("part_force_last_n") if self.part_force_last_n is not None else None
        pf_vec = _get("part_force_peak_vec_w") if self.part_force_peak_vec_w is not None else None

        if len(set(ep_ids)) != 1:
            raise RuntimeError(f"Ring buffer crossed episode boundary for env {e}: episode_ids={set(ep_ids)}")

        frames: list[dict[str, Any]] = []
        for i in range(length):
            top_parts = []
            if pf_max is not None and part_names is not None:
                for p_i, f_val in enumerate(pf_max[i]):
                    if f_val > 0.05:
                        top_parts.append(
                            {
                                "part": part_names[p_i],
                                "max_n": f_val,
                                "last_n": pf_last[i][p_i] if pf_last is not None else None,
                                "peak_vec_w_n": pf_vec[i][p_i] if pf_vec is not None else None,
                            }
                        )
            frames.append(
                {
                    "suite": suite,
                    "local_tick": g_ticks[i],
                    "global_tick": g_ticks[i],
                    "episode_id": ep_ids[i],
                    "episode_tick": ep_ticks[i],
                    "sim_substep_start": sub_s[i],
                    "sim_substep_end": sub_e[i],
                    "action_seq": act_seq[i],
                    "bitmask": bmask[i],
                    "active_bits": bitmask_to_names(bmask[i]),
                    "body_force_ungated": bf_ung[i],
                    "timeout": t_out[i],
                    "body_force_last_n": bf_last[i],
                    "body_force_substep_max_n": bf_max[i],
                    "body_force_impulse_ns": bf_imp[i],
                    "body_force_exceed_substeps": bf_exc[i],
                    "body_force_cont_exceed_ms": bf_cont[i],
                    "body_force_first_exceed_substep": bf_first[i],
                    "group_force_last_n": {"body": gf_last[i][0], "arm": gf_last[i][1], "tool": gf_last[i][2]},
                    "group_force_max_n": {"body": gf_max[i][0], "arm": gf_max[i][1], "tool": gf_max[i][2]},
                    "group_force_impulse_ns": {"body": gf_imp[i][0], "arm": gf_imp[i][1], "tool": gf_imp[i][2]},
                    "contacting_parts_gt_0p05n": top_parts,
                    "root_pos_w": r_pos[i],
                    "base_pos_court": b_pos[i],
                    "root_quat_w": r_quat[i],
                    "roll_pitch_yaw_deg": rpy[i],
                    "base_lin_vel_w": blv[i],
                    "base_ang_vel_w": bav[i],
                    "com_pos_w": c_pos[i],
                    "com_vel_w": c_vel[i],
                    "foot_contact": fc[i],
                    "feet_force_last_n": ff_last[i],
                    "feet_force_max_n": ff_max[i],
                    "foot_z_w": fz[i],
                    "q18": q18[i],
                    "qd18": qd18[i],
                    "tau18": tau18[i],
                    "act_raw18": araw[i],
                    "act_clipped18": aclip[i],
                    "cmd_q18": cmdq[i],
                    "action_clip_count": ac_cnt[i],
                    "target_limit_clamp_count": tl_cnt[i],
                    "arm_current_signed_a": i_sig[i],
                    "arm_current_abs_a": i_abs[i],
                    "arm_current_pos_power_a": i_pos[i],
                    "sum12_tau_nm": s12[i],
                    "bms_cont_surge_s": bms_s[i],
                    "slot_idx": s_idx[i],
                    "time_to_hit_s": tth[i],
                    "target_pos": tpos[i],
                    "target_zone_id": tzid[i],
                    "ee_pos_court": eep[i],
                    "hit_now": hnow[i],
                }
            )

        return {
            "suite": suite,
            "env_id": e,
            "episode_id": ep_ids[-1],
            "length": length,
            "capacity": self.capacity,
            "total_pushed_in_episode": pushed,
            "left_censored": bool(length < self.capacity),
            "wrapped": bool(pushed > self.capacity),
            "first_global_tick": g_ticks[0],
            "last_global_tick": g_ticks[-1],
            "frames": frames,
        }


# ---------------------------------------------------------------------------
# Pure Shot / Episode Ledger & Analytical Return Evaluator
# ---------------------------------------------------------------------------

def simulate_shuttle_return_flight_pure(
    p0: np.ndarray,
    v0: np.ndarray,
    *,
    drag_k: float,
    dt: float = 0.005,
    max_t: float = 3.5,
) -> dict[str, Any]:
    px, py, pz = float(p0[0]), float(p0[1]), float(p0[2])
    vx, vy, vz = float(v0[0]), float(v0[1]), float(v0[2])
    if not all(math.isfinite(x) for x in (px, py, pz, vx, vy, vz, drag_k)):
        return {
            "cleared_net": False,
            "net_clearance_m": None,
            "in_bounds": False,
            "legal_flight": False,
            "land_xy": [None, None],
            "flight_time_s": 0.0,
        }
    g = 9.81
    k = float(drag_k)
    net_z = None
    t = 0.0
    n_steps = int(round(max_t / dt))
    for _ in range(n_steps):
        ppx, ppy, ppz = px, py, pz
        s1 = math.sqrt(vx * vx + vy * vy + vz * vz)
        ax1, ay1, az1 = -k * s1 * vx, -k * s1 * vy, -g - k * s1 * vz

        vx2, vy2, vz2 = vx + 0.5 * dt * ax1, vy + 0.5 * dt * ay1, vz + 0.5 * dt * az1
        s2 = math.sqrt(vx2 * vx2 + vy2 * vy2 + vz2 * vz2)
        ax2, ay2, az2 = -k * s2 * vx2, -k * s2 * vy2, -g - k * s2 * vz2

        vx3, vy3, vz3 = vx + 0.5 * dt * ax2, vy + 0.5 * dt * ay2, vz + 0.5 * dt * az2
        s3 = math.sqrt(vx3 * vx3 + vy3 * vy3 + vz3 * vz3)
        ax3, ay3, az3 = -k * s3 * vx3, -k * s3 * vy3, -g - k * s3 * vz3

        vx4, vy4, vz4 = vx + dt * ax3, vy + dt * ay3, vz + dt * az3
        s4 = math.sqrt(vx4 * vx4 + vy4 * vy4 + vz4 * vz4)
        ax4, ay4, az4 = -k * s4 * vx4, -k * s4 * vy4, -g - k * s4 * vz4

        px += (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
        py += (dt / 6.0) * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4)
        pz += (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
        vx += (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vy += (dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)
        vz += (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        t += dt

        if net_z is None and ppx <= NET_X_M < px:
            frac = (NET_X_M - ppx) / max(1e-8, px - ppx)
            net_z = ppz + frac * (pz - ppz)
        if pz <= 0.0:
            frac = ppz / max(1e-8, ppz - pz)
            land_x = ppx + frac * (px - ppx)
            land_y = ppy + frac * (py - ppy)
            net_clear = None if net_z is None else (net_z - NET_TOP_Z_M)
            cleared = (net_clear is not None) and (net_clear > 0.0)
            in_bounds = (NET_X_M < land_x <= OPP_COURT_X_MAX_M) and (abs(land_y) <= OPP_COURT_Y_HALF_M)
            return {
                "cleared_net": bool(cleared),
                "net_clearance_m": net_clear,
                "in_bounds": bool(in_bounds),
                "legal_flight": bool(cleared and in_bounds),
                "land_xy": [land_x, land_y],
                "flight_time_s": t,
            }
    return {
        "cleared_net": False,
        "net_clearance_m": None if net_z is None else (net_z - NET_TOP_Z_M),
        "in_bounds": False,
        "legal_flight": False,
        "land_xy": [px, py],
        "flight_time_s": t,
    }


def evaluate_analytical_return_pure(
    *,
    ee_pos_court: np.ndarray,
    ee_normal_court: np.ndarray,
    ee_vel_court: np.ndarray,
    target_pos_court: np.ndarray,
    target_normal_court: np.ndarray,
    incoming_vel_court: np.ndarray,
    drag_k: float,
    restitution: float = 0.584,
    tangential_retention: float = 0.730,
) -> dict[str, Any]:
    pos_err = float(np.linalg.norm(ee_pos_court - target_pos_court))
    ee_n = ee_normal_court / max(1e-8, float(np.linalg.norm(ee_normal_court)))
    tgt_n = target_normal_court / max(1e-8, float(np.linalg.norm(target_normal_court)))
    if float(np.dot(ee_n, tgt_n)) < 0.0:
        ee_n = -ee_n
    ori_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(ee_n, tgt_n))))))
    v_rel = incoming_vel_court - ee_vel_court
    v_rel_n = float(np.dot(v_rel, ee_n)) * ee_n
    v_out = ee_vel_court + float(tangential_retention) * v_rel - (float(tangential_retention) + float(restitution)) * v_rel_n

    contact_ok = bool(math.isfinite(pos_err) and pos_err <= STRINGBED_RADIUS_M)
    if contact_ok:
        fl = simulate_shuttle_return_flight_pure(target_pos_court, v_out, drag_k=drag_k)
    else:
        fl = {
            "cleared_net": False,
            "net_clearance_m": None,
            "in_bounds": False,
            "legal_flight": False,
            "land_xy": [None, None],
            "flight_time_s": 0.0,
        }
    legal_ret = bool(contact_ok and fl["legal_flight"])
    if legal_ret:
        fault_cat = "legal_return"
    elif not contact_ok:
        fault_cat = "miss_gt_12cm"
    elif fl["net_clearance_m"] is None:
        fault_cat = "never_reached_net"
    elif fl["net_clearance_m"] <= 0.0:
        fault_cat = "net_fault"
    else:
        lx, ly = fl["land_xy"]
        reasons = []
        if lx is not None and lx > OPP_COURT_X_MAX_M:
            reasons.append("out_long")
        if ly is not None and abs(ly) > OPP_COURT_Y_HALF_M:
            reasons.append("out_wide")
        fault_cat = "+".join(reasons) if reasons else "short_in_own_court"
    return {
        "pos_err_m": pos_err,
        "ori_err_deg": ori_err_deg,
        "contact_ok_12cm": contact_ok,
        "v_out_court": v_out.tolist(),
        "legal_return": legal_ret,
        "fault_category": fault_cat,
        **fl,
    }


def classify_phase(
    *,
    time_to_hit_s: float,
    hit_now: bool,
    target_active: bool,
    slot_idx: int,
    prev_slot_hit_fired: bool,
    base_speed_mps: float,
) -> str:
    if not target_active:
        return "post_all_slots"
    if hit_now or (-0.05 <= time_to_hit_s <= 0.12):
        return "swing"
    if 0.12 < time_to_hit_s <= 0.60:
        return "pre_hit"
    if time_to_hit_s < -0.05:
        return "recovery"
    if slot_idx > 0 and prev_slot_hit_fired and time_to_hit_s > 1.25:
        return "recovery"
    if base_speed_mps > 0.35:
        return "reposition"
    return "pre_hit"


def classify_phase_codes_vec(
    *,
    time_to_hit_s: torch.Tensor,
    hit_now: torch.Tensor,
    target_active: torch.Tensor,
    slot_idx: torch.Tensor,
    prev_slot_hit_fired: torch.Tensor,
    base_speed_mps: torch.Tensor,
) -> torch.Tensor:
    """Vectorized GPU/CPU replica of `classify_phase` returning int8 codes matching PHASE_TO_CODE."""
    codes = torch.zeros_like(slot_idx, dtype=torch.int8)  # 0 = pre_hit
    is_reposition = base_speed_mps > 0.35
    codes = torch.where(is_reposition, torch.full_like(codes, 3), codes)
    is_rec_late = (slot_idx > 0) & prev_slot_hit_fired & (time_to_hit_s > 1.25)
    codes = torch.where(is_rec_late, torch.full_like(codes, 2), codes)
    is_rec_neg = time_to_hit_s < -0.05
    codes = torch.where(is_rec_neg, torch.full_like(codes, 2), codes)
    is_pre = (time_to_hit_s > 0.12) & (time_to_hit_s <= 0.60)
    codes = torch.where(is_pre, torch.full_like(codes, 0), codes)
    is_swing = hit_now | ((time_to_hit_s >= -0.05) & (time_to_hit_s <= 0.12))
    codes = torch.where(is_swing, torch.full_like(codes, 1), codes)
    codes = torch.where(~target_active, torch.full_like(codes, 4), codes)
    return codes


def displacement_bucket(disp_m: float | None) -> str:
    if disp_m is None or not math.isfinite(disp_m):
        return "unknown"
    if disp_m < 1.0:
        return "<1.0_m"
    if disp_m < 2.0:
        return "[1.0,2.0)_m"
    return ">=2.0_m"


class ShotAndEpisodeLedger:
    """Suite-scoped ledger reconciling (suite, env_id, episode_id, slot_idx) and term/trunc events."""

    def __init__(self, num_envs: int, num_slots: int = 6, *, suite: str = "S3"):
        self.num_envs = int(num_envs)
        self.num_slots = int(num_slots)
        self.suite = str(suite)
        self.episode_id = [0 for _ in range(self.num_envs)]
        self.episode_meta: dict[tuple[str, int, int], dict[str, Any]] = {}
        self.shots: dict[tuple[str, int, int, int], dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.per_env_first_term_tick: dict[int, int | None] = {e: None for e in range(self.num_envs)}
        self.per_env_term_count: dict[int, int] = {e: 0 for e in range(self.num_envs)}
        self.per_env_trunc_count: dict[int, int] = {e: 0 for e in range(self.num_envs)}
        self.per_env_both_count: dict[int, int] = {e: 0 for e in range(self.num_envs)}
        self.per_env_reset_count: dict[int, int] = {e: 0 for e in range(self.num_envs)}

    def register_episode_plan(
        self,
        env_id: int,
        ep_id: int,
        *,
        start_global_tick: int,
        target_times_s: list[float],
        target_active: list[bool],
        target_pos: list[list[float]],
        target_zone_id: list[int],
        init_meta: dict[str, Any],
        traj_ids: list[int] | None = None,
    ) -> None:
        key = (self.suite, int(env_id), int(ep_id))
        if key in self.episode_meta:
            raise RuntimeError(f"Duplicate episode registration: {key}")
        self.episode_meta[key] = {
            "suite": self.suite,
            "env_id": int(env_id),
            "episode_id": int(ep_id),
            "is_initial_episode": bool(ep_id == 0),
            "start_local_tick": int(start_global_tick),
            "end_local_tick": None,
            "end_reason": None,
            "init_meta": init_meta,
            "active_slot_count": int(sum(1 for a in target_active if a)),
        }
        prev_xy = [float(init_meta.get("base_xy_m", [0.42, 0.0])[0]), float(init_meta.get("base_xy_m", [0.42, 0.0])[1])]
        prev_vec: tuple[float, float] | None = None
        for slot in range(len(target_times_s)):
            if not target_active[slot]:
                continue
            s_key = (self.suite, int(env_id), int(ep_id), int(slot))
            if s_key in self.shots:
                raise RuntimeError(f"Duplicate shot registration: {s_key}")
            tx, ty = float(target_pos[slot][0]), float(target_pos[slot][1])
            dx, dy = tx - prev_xy[0], ty - prev_xy[1]
            step_disp = math.hypot(dx, dy)
            if prev_vec is None:
                dir_rev = "slot0_initial"
            else:
                dot = prev_vec[0] * dx + prev_vec[1] * dy
                dir_rev = "reversal" if dot < 0.0 else "continuation"
            prev_vec = (dx, dy)
            prev_xy = [tx, ty]
            self.shots[s_key] = {
                "suite": self.suite,
                "env_id": int(env_id),
                "episode_id": int(ep_id),
                "slot_idx": int(slot),
                "is_initial_episode": bool(ep_id == 0),
                "traj_id": int(traj_ids[slot]) if traj_ids is not None else None,
                "scheduled_time_s": float(target_times_s[slot]),
                "target_pos": [float(x) for x in target_pos[slot]],
                "target_zone_id": int(target_zone_id[slot]),
                "step_displacement_m": float(step_disp),
                "displacement_bucket": displacement_bucket(step_disp),
                "direction_reversal": dir_rev,
                "post_jump_type": str(init_meta.get("post_jump_type", "unknown")),
                "entered_at_risk": bool(slot == 0),
                "status": "scheduled",
                "trigger_local_tick": None,
                "trigger_episode_tick": None,
                "same_tick_term": False,
                "same_tick_trunc": False,
                "historical_valid": False,
                "analytical": None,
                "cancel_local_tick": None,
                "cancel_reason": None,
            }

    def mark_slot_entered(self, env_id: int, ep_id: int, slot_idx: int) -> None:
        s_key = (self.suite, int(env_id), int(ep_id), int(slot_idx))
        rec = self.shots.get(s_key)
        if rec is not None:
            rec["entered_at_risk"] = True

    def record_triggered_shot(
        self,
        env_id: int,
        ep_id: int,
        slot_idx: int,
        *,
        global_tick: int,
        episode_tick: int,
        term_now: bool,
        trunc_now: bool,
        analytical: dict[str, Any] | None,
    ) -> None:
        s_key = (self.suite, int(env_id), int(ep_id), int(slot_idx))
        if s_key not in self.shots:
            raise RuntimeError(f"Triggered unregistered shot {s_key}")
        rec = self.shots[s_key]
        if rec["status"] != "scheduled":
            raise RuntimeError(f"Shot {s_key} triggered twice (prev status={rec['status']})")
        rec["entered_at_risk"] = True
        rec["trigger_local_tick"] = int(global_tick)
        rec["trigger_episode_tick"] = int(episode_tick)
        rec["same_tick_term"] = bool(term_now)
        rec["same_tick_trunc"] = bool(trunc_now)
        rec["historical_valid"] = bool(not term_now)
        rec["analytical"] = analytical
        if term_now and trunc_now:
            rec["status"] = "triggered_with_term_and_trunc"
        elif term_now:
            rec["status"] = "triggered_with_term"
        elif trunc_now:
            rec["status"] = "triggered_with_trunc"
        else:
            rec["status"] = "triggered_clean"
        # Next slot becomes at-risk immediately on advance if no reset
        if (not term_now) and (not trunc_now) and (slot_idx + 1 < self.num_slots):
            self.mark_slot_entered(env_id, ep_id, slot_idx + 1)

    def record_reset_event(
        self,
        env_id: int,
        *,
        global_tick: int,
        term_now: bool,
        trunc_now: bool,
        event_record: dict[str, Any],
    ) -> None:
        e = int(env_id)
        ep_id = self.episode_id[e]
        ep_key = (self.suite, e, ep_id)
        if ep_key in self.episode_meta:
            self.episode_meta[ep_key]["end_local_tick"] = int(global_tick)
            if term_now and trunc_now:
                self.episode_meta[ep_key]["end_reason"] = "term_and_trunc"
            elif term_now:
                self.episode_meta[ep_key]["end_reason"] = "term"
            elif trunc_now:
                self.episode_meta[ep_key]["end_reason"] = "trunc"

        if term_now:
            self.per_env_term_count[e] += 1
            if self.per_env_first_term_tick[e] is None:
                self.per_env_first_term_tick[e] = int(global_tick)
        if trunc_now:
            self.per_env_trunc_count[e] += 1
        if term_now and trunc_now:
            self.per_env_both_count[e] += 1
        self.per_env_reset_count[e] += 1

        cancel_reason = "term_and_trunc" if (term_now and trunc_now) else ("term" if term_now else "trunc")
        cancel_status = (
            "cancelled_by_term_and_trunc"
            if (term_now and trunc_now)
            else ("cancelled_by_term" if term_now else "cancelled_by_trunc")
        )
        cancelled_slots: list[int] = []
        for slot in range(self.num_slots):
            s_key = (self.suite, e, ep_id, slot)
            if s_key in self.shots and self.shots[s_key]["status"] == "scheduled":
                self.shots[s_key]["status"] = cancel_status
                self.shots[s_key]["cancel_local_tick"] = int(global_tick)
                self.shots[s_key]["cancel_reason"] = cancel_reason
                cancelled_slots.append(slot)

        event_record["cancelled_untriggered_slots"] = cancelled_slots
        self.events.append(event_record)

    def advance_episode_id(self, env_id: int) -> int:
        e = int(env_id)
        self.episode_id[e] += 1
        return self.episode_id[e]

    def finalize_window_end(
        self,
        last_local_tick: int,
        per_env_final_elapsed_s: list[float] | None = None,
    ) -> None:
        """Distinguish truly unarrived window-end shots (`censored_window_end`) from overdue untriggered shots."""
        for (suite, e, ep_id, slot), rec in self.shots.items():
            if rec["status"] != "scheduled":
                continue
            if per_env_final_elapsed_s is not None and ep_id == self.episode_id[e]:
                final_el_f32 = np.float32(per_env_final_elapsed_s[e])
                sched_f32 = np.float32(rec["scheduled_time_s"])
                if float(sched_f32 - final_el_f32) <= 0.0:
                    rec["status"] = "overdue_untriggered"
                else:
                    rec["status"] = "censored_window_end"
            else:
                rec["status"] = "censored_window_end"
        for ep in self.episode_meta.values():
            if ep["end_reason"] is None:
                ep["end_local_tick"] = int(last_local_tick)
                ep["end_reason"] = "window_end_censored"

    def _summarize_shot_subset(self, subset: list[dict[str, Any]]) -> dict[str, Any]:
        scheduled = len(subset)
        triggered = [s for s in subset if s["status"].startswith("triggered_")]
        raw_hit = len(triggered)
        same_tick_term = sum(1 for s in triggered if s["same_tick_term"])
        same_tick_trunc = sum(1 for s in triggered if s["same_tick_trunc"])
        hist_valid_list = [s for s in triggered if s["historical_valid"]]
        hist_valid = len(hist_valid_list)
        cancelled_term = sum(1 for s in subset if s["status"] in ("cancelled_by_term", "cancelled_by_term_and_trunc"))
        cancelled_trunc = sum(1 for s in subset if s["status"] in ("cancelled_by_trunc", "cancelled_by_term_and_trunc"))
        cancelled_union = sum(
            1
            for s in subset
            if s["status"] in ("cancelled_by_term", "cancelled_by_trunc", "cancelled_by_term_and_trunc")
        )
        censored = sum(1 for s in subset if s["status"] == "censored_window_end")
        overdue = sum(1 for s in subset if s["status"] == "overdue_untriggered")

        if scheduled != raw_hit + cancelled_union + censored + overdue:
            raise RuntimeError(
                f"Shot ledger mismatch ({self.suite}): scheduled={scheduled} != raw_hit({raw_hit}) + "
                f"cancelled({cancelled_union}) + censored({censored}) + overdue({overdue})"
            )

        hist_legal = sum(
            1
            for s in hist_valid_list
            if isinstance(s.get("analytical"), dict) and bool(s["analytical"].get("legal_return"))
        )
        same_tick_legal_and_term = sum(
            1
            for s in triggered
            if s["same_tick_term"] and isinstance(s.get("analytical"), dict) and bool(s["analytical"].get("legal_return"))
        )
        fi_num = sum(
            1
            for s in triggered
            if (not s["same_tick_term"])
            and (not s["same_tick_trunc"])
            and isinstance(s.get("analytical"), dict)
            and bool(s["analytical"].get("legal_return"))
        )
        fi_den = raw_hit + cancelled_union

        return {
            "scheduled_active_shots": scheduled,
            "raw_hit_mask_shots": raw_hit,
            "same_tick_hit_and_term": same_tick_term,
            "same_tick_hit_and_trunc": same_tick_trunc,
            "same_tick_legal_and_term_overlap": same_tick_legal_and_term,
            "historical_valid_shots": hist_valid,
            "cancelled_untriggered_by_term": cancelled_term,
            "cancelled_untriggered_by_trunc": cancelled_trunc,
            "cancelled_untriggered_union": cancelled_union,
            "censored_window_end": censored,
            "overdue_untriggered": overdue,
            "historical_legal_return_count": hist_legal,
            "historical_legal_return_rate": (hist_legal / hist_valid) if hist_valid > 0 else None,
            "failure_inclusive_legal_return_count": fi_num,
            "failure_inclusive_denominator": fi_den,
            "failure_inclusive_legal_return_rate": (fi_num / fi_den) if fi_den > 0 else None,
        }

    def exposure_table(self) -> dict[str, Any]:
        """Count at-risk entered slots stratified by displacement, direction reversal, slot, and post-jump type."""
        by_disp = Counter()
        by_rev = Counter()
        by_slot = Counter()
        by_pj = Counter()
        for s in self.shots.values():
            if s.get("entered_at_risk"):
                by_disp[s["displacement_bucket"]] += 1
                by_rev[s["direction_reversal"]] += 1
                by_slot[str(s["slot_idx"] + 1)] += 1
                by_pj[s["post_jump_type"]] += 1
        return {
            "total_at_risk_entered_slots": sum(by_disp.values()),
            "by_displacement_bucket": dict(by_disp),
            "by_direction_reversal": dict(by_rev),
            "by_slot_1based": dict(by_slot),
            "by_post_jump_type": dict(by_pj),
        }

    def summarize(self, total_env_control_ticks: int) -> dict[str, Any]:
        all_shots = list(self.shots.values())
        init_shots = [s for s in all_shots if s["is_initial_episode"]]
        post_shots = [s for s in all_shots if not s["is_initial_episode"]]

        unique_term_envs = sum(1 for e in range(self.num_envs) if self.per_env_term_count[e] > 0)
        total_term_events = sum(self.per_env_term_count.values())
        total_trunc_events = sum(self.per_env_trunc_count.values())
        total_both_events = sum(self.per_env_both_count.values())
        total_reset_union = sum(self.per_env_reset_count.values())

        init_6_complete = 0
        init_ge1_complete = 0
        for e in range(self.num_envs):
            ep0 = self.episode_meta.get((self.suite, e, 0))
            if ep0 is None:
                continue
            if ep0["end_reason"] == "window_end_censored":
                ep0_clean_hits = sum(1 for s in init_shots if s["env_id"] == e and s["status"] == "triggered_clean")
                if ep0_clean_hits >= 1:
                    init_ge1_complete += 1
                if ep0_clean_hits >= self.num_slots:
                    init_6_complete += 1

        total_shot_summary = self._summarize_shot_subset(all_shots)
        raw_hits_total = total_shot_summary["raw_hit_mask_shots"]
        first_term_ticks = {str(e): t for e, t in self.per_env_first_term_tick.items() if t is not None}

        return {
            "suite": self.suite,
            "unique_term_envs": unique_term_envs,
            "num_envs": self.num_envs,
            "unique_term_env_rate": unique_term_envs / max(1, self.num_envs),
            "unique_term_env_wilson_95": wilson_ci_95(unique_term_envs, self.num_envs),
            "total_term_events": total_term_events,
            "term_events_per_1000_env_ticks": (
                1000.0 * total_term_events / total_env_control_ticks if total_env_control_ticks > 0 else None
            ),
            "term_events_per_1000_triggered_shots": (
                1000.0 * total_term_events / raw_hits_total if raw_hits_total > 0 else None
            ),
            "total_trunc_events": total_trunc_events,
            "term_and_trunc_intersection_events": total_both_events,
            "reset_union_events": total_reset_union,
            "first_term_tick_earliest": min(first_term_ticks.values()) if first_term_ticks else None,
            "per_env_first_term_tick_nonzero": first_term_ticks,
            "initial_episode_reset_free_6shot_complete_envs": init_6_complete,
            "initial_episode_reset_free_ge1shot_envs": init_ge1_complete,
            "exposure_at_risk_slots": self.exposure_table(),
            "shots_initial_episodes": self._summarize_shot_subset(init_shots),
            "shots_post_reset_episodes": self._summarize_shot_subset(post_shots),
            "shots_total": total_shot_summary,
        }


# ---------------------------------------------------------------------------
# First-Cause, Co-Cause, Exposure-Normalized Stratification & 0.5 s Analysis
# ---------------------------------------------------------------------------

def determine_first_cause_from_prefix(
    event_bits: list[str],
    prefix_frames: list[dict[str, Any]],
) -> dict[str, Any]:
    if not event_bits:
        return {"first_cause_bits": [], "first_cause_combo": "NONE", "earliest_tick": None, "ordering_status": "NO_TERM_BITS"}
    if not prefix_frames:
        return {"first_cause_bits": list(event_bits), "first_cause_combo": "UNKNOWN", "earliest_tick": None, "ordering_status": "UNKNOWN_NO_PREFIX"}

    bit_first_time: dict[str, tuple[int, int]] = {}
    for bname in event_bits:
        earliest_tick = prefix_frames[-1]["global_tick"]
        earliest_sub = 9
        for fr in reversed(prefix_frames):
            if bname in fr.get("active_bits", []):
                earliest_tick = fr["global_tick"]
                if bname == "bit0_body_ground" and fr.get("body_force_first_exceed_substep", -1) >= 0:
                    earliest_sub = int(fr["body_force_first_exceed_substep"])
                else:
                    earliest_sub = 9
            else:
                break
        bit_first_time[bname] = (int(earliest_tick), int(earliest_sub))

    earliest_ctrl_tick = min(t for t, _ in bit_first_time.values())
    tied_bits = sorted(b for b, (t, _) in bit_first_time.items() if t == earliest_ctrl_tick)
    return {
        "first_cause_bits": tied_bits,
        "first_cause_combo": "+".join(tied_bits),
        "earliest_control_tick": int(earliest_ctrl_tick),
        "per_bit_earliest_control_tick": {b: int(t) for b, (t, _) in bit_first_time.items()},
        "ordering_status": "TIED_SAME_CONTROL_TICK" if len(tied_bits) > 1 else "SINGLE_EARLIEST_CONTROL_TICK",
    }


def analyze_body_contact_only_0p5s(prefix_frames: list[dict[str, Any]]) -> dict[str, Any]:
    if not prefix_frames:
        return {"evidence_status": "INSUFFICIENT_NO_PREFIX"}
    total_exceed_substeps = sum(int(fr.get("body_force_exceed_substeps", 0)) for fr in prefix_frames)
    max_cont_exceed_ms = max(float(fr.get("body_force_cont_exceed_ms", 0.0)) for fr in prefix_frames)
    max_force_n = max(float(fr.get("body_force_substep_max_n", 0.0)) for fr in prefix_frames)
    total_impulse_ns = sum(float(fr.get("body_force_impulse_ns", 0.0)) for fr in prefix_frames)
    max_abs_roll_deg = max(abs(float(fr["roll_pitch_yaw_deg"][0])) for fr in prefix_frames)
    max_abs_pitch_deg = max(abs(float(fr["roll_pitch_yaw_deg"][1])) for fr in prefix_frames)
    min_root_z_m = min(float(fr["root_pos_w"][2]) for fr in prefix_frames)
    min_support_feet = min(sum(1 for c in fr["foot_contact"] if c) for fr in prefix_frames)
    vxs = [float(fr["base_lin_vel_w"][0]) for fr in prefix_frames]
    vys = [float(fr["base_lin_vel_w"][1]) for fr in prefix_frames]
    vx_reversals = sum(1 for a, b in zip(vxs[:-1], vxs[1:]) if a * b < -0.01)
    vy_reversals = sum(1 for a, b in zip(vys[:-1], vys[1:]) if a * b < -0.01)

    sustained_or_attitude = (
        total_exceed_substeps > 3
        or max_cont_exceed_ms > 3.0
        or max_abs_roll_deg > 35.0
        or max_abs_pitch_deg > 35.0
        or min_root_z_m < 0.21
    )
    return {
        "window_ticks": len(prefix_frames),
        "total_exceed_substeps_1khz": total_exceed_substeps,
        "max_continuous_exceed_ms": max_cont_exceed_ms,
        "peak_ground_force_n": max_force_n,
        "total_ground_impulse_ns": total_impulse_ns,
        "max_abs_roll_deg": max_abs_roll_deg,
        "max_abs_pitch_deg": max_abs_pitch_deg,
        "min_root_z_m": min_root_z_m,
        "min_support_feet": min_support_feet,
        "vx_sign_reversals": vx_reversals,
        "vy_sign_reversals": vy_reversals,
        "single_spike_hypothesis_refuted": bool(sustained_or_attitude),
    }


def summarize_causes(
    events: list[dict[str, Any]],
    prefixes_by_event_id: dict[str, dict[str, Any]],
    stable_control_samples: list[dict[str, Any]] | None = None,
    exposure_table: dict[str, Any] | None = None,
) -> dict[str, Any]:
    term_events = [ev for ev in events if ev.get("term_now")]
    first_term_by_env: dict[tuple[str, int], dict[str, Any]] = {}
    for ev in term_events:
        k = (str(ev.get("suite", "S3")), int(ev["env_id"]))
        if k not in first_term_by_env:
            first_term_by_env[k] = ev
    first_term_events = list(first_term_by_env.values())

    def _agg(ev_list: list[dict[str, Any]]) -> dict[str, Any]:
        first_combo = Counter()
        co_cause_bit = Counter()
        exact_combo = Counter()
        contact_parts = Counter()
        by_slot = Counter()
        by_phase = Counter()
        by_post_jump = Counter()
        by_speed_bucket = Counter()
        by_yaw_bucket = Counter()
        by_disp_bucket = Counter()
        by_rev = Counter()
        by_tth_bucket = Counter()
        for ev in ev_list:
            fc = ev.get("first_cause", {}).get("first_cause_combo", "UNKNOWN")
            first_combo[fc] += 1
            bits = sorted(ev.get("active_bits", []))
            exact_combo["+".join(bits) if bits else "NONE"] += 1
            for b in bits:
                co_cause_bit[b] += 1
            for part_name in ev.get("contacting_parts_gt_1n", []):
                contact_parts[part_name] += 1
            by_slot[str(ev.get("slot_idx_1based", "unknown"))] += 1
            by_phase[str(ev.get("phase_label", "unknown"))] += 1
            by_post_jump[str(ev.get("post_jump_type", "unknown"))] += 1
            by_disp_bucket[displacement_bucket(ev.get("step_displacement_m"))] += 1
            by_rev[str(ev.get("direction_reversal", "unknown"))] += 1
            spd = ev.get("base_speed_mps")
            if spd is None:
                by_speed_bucket["unknown"] += 1
            elif spd < 0.35:
                by_speed_bucket["<0.35_mps"] += 1
            elif spd < 1.0:
                by_speed_bucket["0.35_1.0_mps"] += 1
            else:
                by_speed_bucket[">=1.0_mps"] += 1
            yaw = ev.get("yaw_abs_deg")
            if yaw is None:
                by_yaw_bucket["unknown"] += 1
            elif yaw < 15.0:
                by_yaw_bucket["<15_deg"] += 1
            elif yaw < 30.0:
                by_yaw_bucket["15_30_deg"] += 1
            else:
                by_yaw_bucket[">=30_deg"] += 1
            tth = ev.get("time_to_hit_s")
            if tth is None:
                by_tth_bucket["unknown"] += 1
            elif tth < 0.0:
                by_tth_bucket["<0_s_post_hit"] += 1
            elif tth < 0.3:
                by_tth_bucket["0_0.3_s"] += 1
            elif tth < 0.8:
                by_tth_bucket["0.3_0.8_s"] += 1
            else:
                by_tth_bucket[">=0.8_s"] += 1
        return {
            "count": len(ev_list),
            "first_cause_combination_table": dict(first_combo),
            "exact_simultaneous_bit_combination_table": dict(exact_combo),
            "multi_label_co_cause_table": dict(co_cause_bit),
            "contacting_ground_parts_table": dict(contact_parts),
            "buckets": {
                "by_slot_1based": dict(by_slot),
                "by_phase": dict(by_phase),
                "by_post_jump_type": dict(by_post_jump),
                "by_base_speed": dict(by_speed_bucket),
                "by_yaw_abs_deg": dict(by_yaw_bucket),
                "by_target_displacement_m": dict(by_disp_bucket),
                "by_direction_reversal": dict(by_rev),
                "by_time_to_hit_s": dict(by_tth_bucket),
            },
        }

    first_agg = _agg(first_term_events)
    all_agg = _agg(term_events)

    # Exposure-rate normalization for falsifiable displacement/reversal hypothesis!
    exposure_rates: dict[str, Any] = {}
    if exposure_table:
        for dim_exp, dim_ev in (
            ("by_displacement_bucket", "by_target_displacement_m"),
            ("by_direction_reversal", "by_direction_reversal"),
            ("by_slot_1based", "by_slot_1based"),
            ("by_post_jump_type", "by_post_jump_type"),
        ):
            exp_map = exposure_table.get(dim_exp, {})
            ev_map = first_agg["buckets"].get(dim_ev, {})
            keys = sorted(set(exp_map.keys()) | set(ev_map.keys()))
            exposure_rates[dim_exp] = {
                k: {
                    "first_term_count": int(ev_map.get(k, 0)),
                    "at_risk_entered_slots": int(exp_map.get(k, 0)),
                    "rate": (float(ev_map.get(k, 0)) / float(exp_map[k])) if exp_map.get(k, 0) > 0 else None,
                    "wilson_95": wilson_ci_95(int(ev_map.get(k, 0)), int(exp_map.get(k, 0))),
                }
                for k in keys
            }

    body_only_analyses = []
    for ev in term_events:
        if ev.get("active_bits") == ["bit0_body_ground"]:
            pref = prefixes_by_event_id.get(ev["event_id"], {}).get("frames", [])
            body_only_analyses.append(
                {
                    "event_id": ev["event_id"],
                    "env_id": ev["env_id"],
                    "local_tick": ev.get("local_tick", ev.get("global_tick")),
                    "analysis": analyze_body_contact_only_0p5s(pref),
                }
            )

    paired_note = "INSUFFICIENT_EVIDENCE_ZERO_EVENTS"
    paired_comparisons: list[dict[str, Any]] = []
    if term_events and stable_control_samples:
        for ev in term_events[:32]:
            ev_disp_b = displacement_bucket(ev.get("step_displacement_m"))
            matches = [
                sc
                for sc in stable_control_samples
                if sc.get("slot_idx_1based") == ev.get("slot_idx_1based")
                and sc.get("post_jump_type") == ev.get("post_jump_type")
                and sc.get("displacement_bucket") == ev_disp_b
            ]
            if not matches:
                matches = [
                    sc
                    for sc in stable_control_samples
                    if sc.get("slot_idx_1based") == ev.get("slot_idx_1based")
                    and sc.get("post_jump_type") == ev.get("post_jump_type")
                ]
            if matches:
                paired_comparisons.append(
                    {
                        "event_id": ev["event_id"],
                        "event_slot_1based": ev.get("slot_idx_1based"),
                        "event_post_jump_type": ev.get("post_jump_type"),
                        "event_displacement_bucket": ev_disp_b,
                        "event_roll_deg": ev.get("raw_values", {}).get("roll_deg"),
                        "event_pitch_deg": ev.get("raw_values", {}).get("pitch_deg"),
                        "event_body_force_n": ev.get("raw_values", {}).get("body_force_n"),
                        "matched_stable_controls_count": len(matches),
                        "stable_control_sample": matches[0],
                    }
                )
        paired_note = "PAIRED_BY_SLOT_POSTJUMP_DISP" if paired_comparisons else "INSUFFICIENT_NO_MATCHED_STABLE_CONTROL"
    elif term_events:
        paired_note = "INSUFFICIENT_NO_STABLE_CONTROLS_COLLECTED"

    return {
        "schema": "eth-normal-hit-t02-causes-v2",
        "disclaimer": (
            "Triggering bits record the native termination predicate satisfied at the sampled tick, "
            "NOT inferred root biomechanical instability causes. Stratification yields correlational evidence only."
        ),
        "total_events_including_trunc": len(events),
        "total_term_events": len(term_events),
        "first_term_per_env": first_agg,
        "all_term_events": all_agg,
        "exposure_normalized_first_term_rates": exposure_rates,
        "body_ground_only_0p5s_analysis": {
            "count": len(body_only_analyses),
            "status": "ANALYZED" if body_only_analyses else "INSUFFICIENT_EVIDENCE_ZERO_BODY_ONLY_EVENTS",
            "events": body_only_analyses[:32],
        },
        "paired_stable_comparison": {
            "status": paired_note,
            "pairs": paired_comparisons,
        },
    }


# ---------------------------------------------------------------------------
# Strict CLI parser (T02-v3 3-suite 512-env only; rejects v2/8-env/single-suite)
# ---------------------------------------------------------------------------

def _reject_duplicate_cli_flags(argv: list[str]) -> None:
    seen: set[str] = set()
    for tok in argv:
        if tok.startswith("--"):
            flag = tok.split("=", 1)[0]
            if flag in seen:
                raise ValueError(f"Duplicate CLI flag rejected: {flag}")
            seen.add(flag)


def parse_strict_t02_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    _reject_duplicate_cli_flags(raw)

    p = argparse.ArgumentParser(
        description="T02-v3 S1->S2->S3 512-env termination & auto-reset auditor (strict CLI)",
        allow_abbrev=False,
    )
    p.add_argument("--job", required=True)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--receipt", required=True, type=Path)
    p.add_argument("--prior-receipt", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--resolved-config", required=True, type=Path)
    p.add_argument("--reference-report", required=True, type=Path)
    p.add_argument("--backend", required=True, choices=("isaaclab",))
    p.add_argument("--headless", action="store_true", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--actor", required=True, choices=("live",))
    p.add_argument("--num-envs", required=True, type=int)
    p.add_argument("--physics-dt", required=True, type=float)
    p.add_argument("--control-dt", required=True, type=float)
    p.add_argument("--base-seed", required=True, type=int)
    p.add_argument("--suites", nargs="+", required=True)
    p.add_argument("--suite-ticks", nargs="+", type=int, required=True)
    p.add_argument("--suite-seeds", nargs="+", type=int, required=True)
    p.add_argument("--post-jump-reset-probs", nargs="+", type=float, required=True)
    args = p.parse_args(raw)

    expected_out = E_ROOT / "runs" / "next_l41" / "T02" / JOB_ID_EXPECTED
    checks = [
        (args.job == JOB_ID_EXPECTED, f"job must be {JOB_ID_EXPECTED}"),
        (args.output_dir == expected_out, f"output-dir must be {expected_out}"),
        (args.device == "cuda:0", "device must be cuda:0"),
        (args.num_envs == 512, "num-envs must be 512 (T02-v3 full extension batch only)"),
        (args.physics_dt == 0.001, "physics-dt must be 0.001"),
        (args.control_dt == 0.01, "control-dt must be 0.01"),
        (args.base_seed == 202699, "base-seed must be 202699"),
        (list(args.suites) == ["S1", "S2", "S3"], "suites must be exact ['S1', 'S2', 'S3'] in order"),
        (list(args.suite_ticks) == [260, 260, 1310], "suite-ticks must be [260, 260, 1310]"),
        (list(args.suite_seeds) == [202699, 202800, 202901], "suite-seeds must be [202699, 202800, 202901]"),
        (list(args.post_jump_reset_probs) == [0.0, 1.0, 0.25], "post-jump-reset-probs must be [0.0, 1.0, 0.25]"),
    ]
    for ok, msg in checks:
        if not ok:
            raise ValueError(f"Rejected non-approved T02-v3 CLI argument: {msg}")
    return args


def validate_offline_evidence(report: dict[str, Any], out_dir: Path) -> None:
    """Only accept the complete v3 offline test run in this job's own freshly created directory."""
    cases = report.get("cases")
    if not (
        out_dir == E_ROOT / "runs" / "next_l41" / "T02" / JOB_ID_EXPECTED
        and report.get("schema") == OFFLINE_SCHEMA_EXPECTED
        and report.get("job_id") == JOB_ID_EXPECTED
        and report.get("run_dir") == str(out_dir)
        and report.get("all_passed") is True
        and report.get("total_count") == report.get("passed_count") == OFFLINE_CASE_COUNT
        and isinstance(cases, list)
        and len(cases) == OFFLINE_CASE_COUNT
        and all(
            isinstance(c, dict) and c.get("passed") is True and str(c.get("name")).startswith(f"{i:02d}_")
            for i, c in enumerate(cases, start=1)
        )
    ):
        raise RuntimeError("Offline tests missing, stale, incomplete or failed for " + JOB_ID_EXPECTED)


def action_aligned(step: int, action_seq: int, issued: torch.Tensor, received: torch.Tensor | None) -> bool:
    return (
        step == action_seq
        and received is not None
        and issued.dtype == received.dtype
        and issued.device == received.device
        and torch.equal(issued, received)
    )


def _write_exclusive_text(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {path}")
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def _compute_arm_currents(
    tau_arm: torch.Tensor,
    qd_arm: torch.Tensor,
    km: torch.Tensor,
    v_bus: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    km_b = km.to(device=tau_arm.device, dtype=tau_arm.dtype).unsqueeze(0)
    p_res = (tau_arm / km_b.clamp_min(1e-3)).square().sum(dim=-1)
    p_mech_signed = (tau_arm * qd_arm).sum(dim=-1)
    p_mech_pos = (tau_arm * qd_arm).clamp_min(0.0).sum(dim=-1)
    v = max(1.0, float(v_bus))
    i_signed = (p_res + p_mech_signed) / v
    i_abs = i_signed.abs()
    i_pos_power = (p_res + p_mech_pos) / v
    return i_signed, i_abs, i_pos_power


def build_historical_comparison(
    ref_report: dict[str, Any],
    suite_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare measured S1/S2/S3 against `results[0]` (R7 LIVE primary) in `mjx_benchmark_report.json`."""
    first = ref_report["results"][0]
    if first.get("candidate") != "champion_physx_real_L41/champion_physx_real_L41[primary]":
        raise RuntimeError(f"Unexpected first candidate in reference report: {first.get('candidate')}")

    suite_map = {
        "S1": ("suite1_full_court", 1, 249, 367),
        "S2": ("suite2_post_jump_handover", 2, 235, 358),
        "S3": ("suite3_multi_rally_13s", 76, 2045, 2995),
    }
    comp: dict[str, Any] = {}
    for sname, (rkey, ref_fall_n, ref_legal_n, ref_shots_n) in suite_map.items():
        ref_blk = first[rkey]
        meas = suite_summaries[sname]
        m_fall_n = int(meas["unique_term_envs"])
        m_n = int(meas["num_envs"])
        m_fall_pct = 100.0 * m_fall_n / max(1, m_n)
        ref_fall_pct = float(ref_blk["fall_rate_pct"])
        st = meas["shots_total"]
        m_hist_legal = int(st["historical_legal_return_count"])
        m_hist_den = int(st["historical_valid_shots"])
        m_hist_pct = (100.0 * m_hist_legal / m_hist_den) if m_hist_den > 0 else None
        m_fi_legal = int(st["failure_inclusive_legal_return_count"])
        m_fi_den = int(st["failure_inclusive_denominator"])
        m_fi_pct = (100.0 * m_fi_legal / m_fi_den) if m_fi_den > 0 else None
        comp[sname] = {
            "reference_candidate": first["candidate"],
            "reference_fall_rate_pct": ref_fall_pct,
            "reference_fall_envs_inferred": f"{ref_fall_n}/512",
            "measured_unique_term_envs": f"{m_fall_n}/{m_n}",
            "measured_unique_term_rate_pct": round(m_fall_pct, 4),
            "delta_envs_vs_ref": m_fall_n - ref_fall_n,
            "delta_rate_pp_vs_ref": round(m_fall_pct - ref_fall_pct, 4),
            "measured_wilson_95": wilson_ci_95(m_fall_n, m_n),
            "reference_historical_shots": ref_shots_n,
            "reference_historical_legal_inferred": ref_legal_n,
            "reference_historical_legal_pct": float(ref_blk["legal_return_pct"]),
            "measured_historical_valid_shots": m_hist_den,
            "measured_historical_legal_count": m_hist_legal,
            "measured_historical_legal_pct": round(m_hist_pct, 4) if m_hist_pct is not None else None,
            "delta_historical_legal_pp": (
                round(m_hist_pct - float(ref_blk["legal_return_pct"]), 4) if m_hist_pct is not None else None
            ),
            "measured_failure_inclusive_legal_count": m_fi_legal,
            "measured_failure_inclusive_denominator": m_fi_den,
            "measured_failure_inclusive_legal_pct": round(m_fi_pct, 4) if m_fi_pct is not None else None,
            "reference_max_arm_current_a": float(ref_blk["max_arm_current_a"]),
            "reference_peak_sum12_tau_nm": float(ref_blk["peak_sum12_tau_nm"]),
        }

    s3_rate_pct = comp["S3"]["measured_unique_term_rate_pct"]
    return {
        "schema": "eth-normal-hit-t02-historical-comparison-v1",
        "disclaimer": (
            "Summary-level reconciliation against historical eval_1khz_final/mjx_benchmark_report.json (results[0]). "
            "Historical report has no per-tick S3 evidence; matching counts indicate summary alignment only, not "
            "bit-exact trajectory reproduction."
        ),
        "suites": comp,
        "s3_stage_targets": {
            "phase1_target_le_5pct": {"threshold_pct": 5.0, "measured_pct": s3_rate_pct, "met": bool(s3_rate_pct <= 5.0)},
            "phase2_target_le_2pct": {"threshold_pct": 2.0, "measured_pct": s3_rate_pct, "met": bool(s3_rate_pct <= 2.0)},
            "deployment_approved": False,
        },
    }


# ---------------------------------------------------------------------------
# Live Isaac Lab 1 kHz 512-Env S1 -> S2 -> S3 Audit Execution
# ---------------------------------------------------------------------------

def run_live_s123_audit(args: argparse.Namespace) -> int:
    t_wall_start = time.perf_counter()
    install_forbidden_path_audit_hook()

    # 1) Verify all locked inputs BEFORE touching Isaac or models.
    inputs_before = verify_all_locked_t02_inputs(E_ROOT)
    locked = get_locked_t02_inputs(E_ROOT)

    for cli_p, key in (
        (args.receipt, "t01_done"),
        (args.prior_receipt, "t02_v2_done"),
        (args.manifest, "t01_manifest"),
        (args.checkpoint, "live_pt"),
        (args.resolved_config, "resolved_config"),
        (args.reference_report, "reference_report"),
    ):
        if Path(cli_p) != locked[key][0]:
            raise ValueError(f"CLI path for {key} ({cli_p}) != locked path ({locked[key][0]})")

    # Verify T01 & T02-v2 receipts
    t01_receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    if t01_receipt.get("status") != "DONE" or t01_receipt.get("exit_code") != 0:
        raise RuntimeError(f"T01 receipt not DONE/0: {t01_receipt.get('status')}/{t01_receipt.get('exit_code')}")
    t02v2_receipt = json.loads(args.prior_receipt.read_text(encoding="utf-8"))
    t02v2_result = json.loads(locked["t02_v2_result"][0].read_text(encoding="utf-8"))
    if (
        t02v2_receipt.get("status") != "DONE"
        or t02v2_receipt.get("exit_code") != 0
        or t02v2_receipt.get("last_json") != t02v2_result
        or t02v2_receipt.get("metrics", {}).get("process_stopped") is not True
        or t02v2_receipt.get("metrics", {}).get("safety_conflict") is not False
    ):
        raise RuntimeError("Prior T02-v2 receipt verification failed")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_no_hash = dict(manifest)
    declared_msha = manifest_no_hash.pop("manifest_sha256", None)
    recomputed_msha = hashlib.sha256(
        json.dumps(manifest_no_hash, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if declared_msha != recomputed_msha or recomputed_msha != MANIFEST_SHA256_EXPECTED:
        raise RuntimeError(f"Manifest SHA mismatch: declared={declared_msha} recomputed={recomputed_msha}")

    from eth_normal_hit.next_l41 import contract

    t01_6 = contract.verify_all_t01_inputs(E_ROOT)
    if not all(v["hash_verified"] for v in t01_6.values()):
        raise RuntimeError("contract.verify_all_t01_inputs failed")

    # Verify OUT & offline_tests.json
    out_dir = Path(args.output_dir)
    _check_lexical_safe(out_dir)
    if not out_dir.is_dir():
        raise RuntimeError(f"Output directory does not exist: {out_dir}")
    offline_path = out_dir / "offline_tests.json"
    verify_regular_file_sha256(offline_path)
    offline_res = json.loads(offline_path.read_text(encoding="utf-8"))
    validate_offline_evidence(offline_res, out_dir)

    term_events_path = out_dir / "term_events.jsonl"
    if verify_regular_file_sha256(term_events_path)["size_bytes"] != 0:
        raise RuntimeError("term_events.jsonl must be pre-created empty")

    usd_overlay_txt = locked["usd_overlay"][0].read_text(encoding="utf-8", errors="replace")
    if str(locked["usd_base"][0]) not in usd_overlay_txt:
        raise RuntimeError("USD overlay does not reference locked Go2_Piper_measured.usdc")

    ref_report = json.loads(args.reference_report.read_text(encoding="utf-8"))

    # 2) Unpack PT safely on CPU via contract.load_torch_cpu_safe.
    ckpt, _ = contract.load_torch_cpu_safe(
        args.checkpoint,
        allowed_root=E_ROOT,
        expected_sha256=locked["live_pt"][1],
    )
    if str(ckpt.get("primary_actor_source", "")) != "live" or int(ckpt.get("iteration", -1)) != 80:
        raise RuntimeError(f"Unexpected checkpoint metadata: {ckpt.get('primary_actor_source')}/{ckpt.get('iteration')}")

    from eth_normal_hit.config import EthNormalHitConfig, resolve_robot_usd_path
    from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, EthBadmintonActor
    from eth_normal_hit.shuttle_perception import quat_rotate, resolve_shuttle_drag_k

    base_cfg = EthNormalHitConfig.from_dict(ckpt["config"])
    if base_cfg.targets.shuttle_physics_mode != "eth_real":
        raise RuntimeError(f"Expected eth_real, got {base_cfg.targets.shuttle_physics_mode}")
    drag_k = resolve_shuttle_drag_k(base_cfg.targets)
    if abs(drag_k - (1.0 / 4.1)) > 1e-6:
        raise RuntimeError(f"Unexpected drag_k={drag_k}")
    if base_cfg.constraints.arm_current_limit_a != 25.0 or base_cfg.constraints.use_np3o is not False:
        raise RuntimeError("Unexpected hardware constraint repro values in PT config")

    # Prepare eval_cfg matching eval_mjx_benchmark.py:473-495 exact construction sequence.
    eval_cfg = EthNormalHitConfig.from_dict(base_cfg.to_dict())
    eval_cfg.robot_usd_path = "measured_calibrated"
    if resolve_robot_usd_path(eval_cfg) != locked["usd_overlay"][0]:
        raise RuntimeError("Resolved USD path mismatch")

    eval_cfg.np3o.num_envs = int(args.num_envs)
    eval_cfg.np3o.seed = int(args.base_seed)
    eval_cfg.robot.physics_dt_s = float(args.physics_dt)
    eval_cfg.robot.control_dt_s = float(args.control_dt)
    eval_cfg.physics_device = str(args.device)
    eval_cfg.domain_rand.enabled = False
    eval_cfg.obs_noise.enabled = False
    eval_cfg.mocap.add_mocap_noise = False
    eval_cfg.curriculum.enabled = False
    eval_cfg.curriculum.initial_difficulty = 1.0
    eval_cfg.targets.standing_env_ratio = 0.0
    eval_cfg.targets.no_target_slot_prob = 0.0
    eval_cfg.targets.post_jump_reset_prob = 0.0

    # 3) Launch ONE headless AppLauncher, build ONE 512-env EthNormalHitEnv, load ONE LIVE actor.
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
    os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
    from isaaclab.app import AppLauncher

    _app = AppLauncher({"headless": True}).app

    from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env

    # Match eval_mjx_benchmark.py order: build env first, then load actor onto cuda:0!
    env = create_eth_normal_hit_env(eval_cfg)
    env.eval_deterministic_mocap = True
    env.eval_manual_target_override = False

    actor = EthBadmintonActor(
        obs_dim=int(ckpt.get("actor_obs_dim", ACTOR_OBS_DIM)),
        act_dim=int(ckpt.get("act_dim", ACT_DIM)),
        hidden_dims=base_cfg.np3o.actor_hidden_dims,
        activation=base_cfg.np3o.activation,
        use_layer_norm=base_cfg.np3o.use_layer_norm,
        decoupled_leg_arm_heads=base_cfg.np3o.decoupled_leg_arm_heads,
        use_tanh_action_bound=base_cfg.robot.use_tanh_action_bound,
        state_dependent_std=base_cfg.np3o.state_dependent_std,
        init_leg_noise_std=base_cfg.np3o.init_leg_noise_std,
        init_arm_noise_std=base_cfg.np3o.init_arm_noise_std,
        min_log_std=base_cfg.np3o.min_log_std,
        max_log_std=base_cfg.np3o.max_log_std,
    ).to(args.device)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    actor.eval()

    # 4) Post-build independent verification of joint order, feet, sensors, scales & limits.
    j_ids_chk, j_names_chk = env.robot.find_joints(list(EXPECTED_JOINTS_18), preserve_order=True)
    if tuple(j_names_chk) != EXPECTED_JOINTS_18 or list(j_ids_chk) != list(env.joint_ids):
        raise RuntimeError(f"Joint order verification failed: {j_names_chk}")
    if tuple(env.foot_names_ordered) != EXPECTED_FEET_4:
        raise RuntimeError(f"Foot order verification failed: {env.foot_names_ordered}")
    pt_default_q18 = np.asarray(ckpt["default_q18"], dtype=np.float32).reshape(18)
    env_default_q18 = env.default_q18.detach().cpu().numpy().astype(np.float32)
    default_q18_diff = float(np.max(np.abs(pt_default_q18 - env_default_q18)))
    if default_q18_diff > 1e-5:
        raise RuntimeError(f"default_q18 mismatch: {default_q18_diff}")

    sensor_group_names = ("body_ground_contact", "arm_ground_contact", "tool_ground_contact")
    part_names: list[str] = []
    sensor_meta: dict[str, Any] = {}
    for gname, s in zip(sensor_group_names, env.ground_sensors):
        bnames = list(s.body_names)
        sensor_meta[gname] = {
            "body_names": bnames,
            "num_bodies": len(bnames),
            "filter_prim_paths_expr": list(s.cfg.filter_prim_paths_expr),
            "force_threshold": float(s.cfg.force_threshold),
            "history_length": int(s.cfg.history_length),
        }
        for bn in bnames:
            part_names.append(f"{gname}:{bn}")

    env_meta = {
        "num_envs": int(env.num_envs),
        "max_episode_length": int(env.max_episode_length),
        "episode_length_s": float(env.cfg.episode_length_s),
        "physics_dt_s": float(env.physics_dt),
        "control_dt_s": float(env.step_dt),
        "decimation": int(env.cfg.decimation),
        "env_spacing_m": float(env.cfg.scene.env_spacing),
        "joint_names_18": list(j_names_chk),
        "default_q18_rad": env_default_q18.tolist(),
        "pt_vs_env_default_q18_max_abs_diff": default_q18_diff,
        "joint_limits_18x2_rad": env.limits18.detach().cpu().tolist(),
        "leg_action_scale_rad": float(env.eth_cfg.robot.leg_action_scale_rad),
        "arm_action_scale_rad": float(env.eth_cfg.robot.arm_action_scale_rad),
        "action_clip": float(env.eth_cfg.robot.action_clip),
        "foot_names_ordered": list(env.foot_names_ordered),
        "sensor_foot_perm": env.sensor_foot_perm.detach().cpu().tolist(),
        "ground_sensors": sensor_meta,
        "ground_friction_source": "coupled_env.py:131 RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8), DR disabled",
        "racket_body_id": int(env.racket_body_id),
        "use_delay_any": bool(env.use_delay.any().item()),
        "arm_current_limit_a_config": float(env.eth_cfg.constraints.arm_current_limit_a),
        "use_np3o_config": bool(env.eth_cfg.constraints.use_np3o),
        "enforce_arm_slew_rate_config": bool(env.eth_cfg.robot.enforce_arm_slew_rate),
    }

    thresholds = TerminationThresholds(
        body_ground_force_n=1.0,
        terminate_on_body_ground=bool(env.eth_cfg.terminate_on_body_ground),
        min_base_height_m=float(env.eth_cfg.min_base_height_m),
        max_roll_deg=float(env.eth_cfg.max_roll_deg),
        max_pitch_deg=float(env.eth_cfg.max_pitch_deg),
        max_episode_length=int(env.max_episode_length),
    )

    n = int(env.num_envs)
    dev = env.device
    num_parts = len(part_names)
    ring = AuditRingBuffer(n, capacity=RING_CAPACITY, num_ground_parts=num_parts, device=dev)

    # Pre-allocated 1 kHz substep accumulators on GPU.
    sub_state: dict[str, Any] = {
        "active": False,
        "substep_count": 0,
        "sim_substep_start": 0,
        "last_sim_step_counter": -1,
        "substep_dt_ok": True,
        "body_force_max": torch.zeros(n, device=dev),
        "body_force_last": torch.zeros(n, device=dev),
        "body_force_impulse": torch.zeros(n, device=dev),
        "body_force_exceed_cnt": torch.zeros(n, dtype=torch.long, device=dev),
        "body_force_cur_run_ms": torch.zeros(n, device=dev),
        "body_force_max_run_ms": torch.zeros(n, device=dev),
        "body_force_first_exceed": torch.full((n,), -1, dtype=torch.long, device=dev),
        "group_force_max": torch.zeros((n, 3), device=dev),
        "group_force_last": torch.zeros((n, 3), device=dev),
        "group_force_impulse": torch.zeros((n, 3), device=dev),
        "part_force_max": torch.zeros((n, num_parts), device=dev),
        "part_force_last": torch.zeros((n, num_parts), device=dev),
        "part_force_peak_vec": torch.zeros((n, num_parts, 3), device=dev),
        "feet_force_max": torch.zeros((n, 4), device=dev),
        "feet_force_last": torch.zeros((n, 4), device=dev),
    }

    # Per-suite electrical/BMS trackers (strictly cut at episode reset, NEVER crossing resets/envs!)
    elec_state: dict[str, torch.Tensor] = {
        "arm_gt_8p5_abs_cur_s": torch.zeros(n, device=dev),
        "arm_gt_8p5_abs_max_s": torch.zeros(n, device=dev),
        "arm_gt_8p5_abs_ever": torch.zeros(n, dtype=torch.bool, device=dev),
        "arm_gt_8p5_pos_cur_s": torch.zeros(n, device=dev),
        "arm_gt_8p5_pos_max_s": torch.zeros(n, device=dev),
        "arm_gt_8p5_pos_ever": torch.zeros(n, dtype=torch.bool, device=dev),
        "arm_peak_abs_a": torch.zeros(n, device=dev),
        "arm_peak_pos_a": torch.zeros(n, device=dev),
        "bms_max_surge_s": torch.zeros(n, device=dev),
        "bms_viol_ever": torch.zeros(n, dtype=torch.bool, device=dev),
        "sum12_peak_nm": torch.zeros(n, device=dev),
    }

    def _reset_elec_suite() -> None:
        for t in elec_state.values():
            t.zero_()

    # Pre-allocated CPU arrays for S3 pre-reset 6-axis arm `(tau, qd)` export (~32.2 MB float32 + keys)
    s3_ticks = 1310
    s3_tau_arm = np.zeros((s3_ticks, n, 6), dtype=np.float32)
    s3_qd_arm = np.zeros((s3_ticks, n, 6), dtype=np.float32)
    s3_ep_id = np.zeros((s3_ticks, n), dtype=np.int32)
    s3_ep_tick = np.zeros((s3_ticks, n), dtype=np.int32)
    s3_slot_idx = np.zeros((s3_ticks, n), dtype=np.int8)
    s3_phase_code = np.zeros((s3_ticks, n), dtype=np.int8)
    s3_term_mask = np.zeros((s3_ticks, n), dtype=np.bool_)
    s3_trunc_mask = np.zeros((s3_ticks, n), dtype=np.bool_)
    s3_hit_mask = np.zeros((s3_ticks, n), dtype=np.bool_)
    s3_sim_substep_end = np.zeros((s3_ticks,), dtype=np.int64)
    s3_global_common_step = np.zeros((s3_ticks,), dtype=np.int64)

    arm_km_t = torch.tensor(env.eth_cfg.constraints.arm_motor_constants_nm_per_a, dtype=torch.float32, device=dev)
    arm_vbus = float(env.eth_cfg.constraints.arm_bus_voltage_v)
    restitution = float(env.eth_cfg.targets.shuttle_restitution)
    tangential_retention = float(env.eth_cfg.targets.shuttle_tangential_retention)
    bms_burst_lim = float(env.eth_cfg.constraints.bms_max_burst_s)

    # Active suite mutable state container (swapped cleanly per suite S1 -> S2 -> S3).
    ctx: dict[str, Any] = {
        "suite": "",
        "ledger": None,
        "local_tick": 0,
        "in_explicit_suite_reset": False,
        "action_seq": 0,
        "raw_actions": None,
        "clipped_actions": None,
        "action_clip_count": None,
        "target_limit_clamp_count": None,
        "cmd_q18": None,
        "pre_dones": None,
        "decoded": None,
        "native_term": None,
        "native_trunc": None,
        "native_body_contact": None,
        "post_rewards_diag": None,
        "post_rewards_bms_s": None,
        "reset_ids_seen": [],
        "reset_called_in_tick": False,
        "safety_error": None,
        "bitmap_diff_count": 0,
        "clock_diff_count": 0,
        "action_diff_count": 0,
        "generation_diff_count": 0,
        "reset_id_diff_count": 0,
        "stable_controls": [],
        "init_summary": {},
        "event_counter": 0,
    }

    exported_prefixes: dict[str, dict[str, Any]] = {}
    ticks_path = out_dir / "ticks.jsonl"
    shots_path = out_dir / "shots.jsonl"
    if ticks_path.exists() or shots_path.exists():
        raise FileExistsError("Refusing to overwrite existing ticks.jsonl or shots.jsonl")

    term_events_fh = open(term_events_path, "a", encoding="utf-8")
    ticks_fh = open(ticks_path, "x", encoding="utf-8")
    shots_fh = open(shots_path, "x", encoding="utf-8")

    # 5) Attach instance-bound hooks ONCE for the entire S1->S2->S3 run.
    orig_scene_update = env.scene.update
    orig_pre_physics_step = env._pre_physics_step
    orig_get_dones = env._get_dones
    orig_get_rewards = env._get_rewards
    orig_reset_idx = env._reset_idx

    def _reset_substep_accum() -> None:
        sub_state["substep_count"] = 0
        sub_state["sim_substep_start"] = int(env._sim_step_counter) + 1
        sub_state["substep_dt_ok"] = True
        sub_state["body_force_max"].zero_()
        sub_state["body_force_last"].zero_()
        sub_state["body_force_impulse"].zero_()
        sub_state["body_force_exceed_cnt"].zero_()
        sub_state["body_force_cur_run_ms"].zero_()
        sub_state["body_force_max_run_ms"].zero_()
        sub_state["body_force_first_exceed"].fill_(-1)
        sub_state["group_force_max"].zero_()
        sub_state["group_force_last"].zero_()
        sub_state["group_force_impulse"].zero_()
        sub_state["part_force_max"].zero_()
        sub_state["part_force_last"].zero_()
        sub_state["part_force_peak_vec"].zero_()
        sub_state["feet_force_max"].zero_()
        sub_state["feet_force_last"].zero_()

    def hooked_scene_update(dt: float) -> None:
        orig_scene_update(dt)
        if not sub_state["active"]:
            return
        sub_idx = int(sub_state["substep_count"])
        cur_counter = int(env._sim_step_counter)
        if abs(float(dt) - float(args.physics_dt)) > 1e-9:
            sub_state["substep_dt_ok"] = False
        if sub_state["last_sim_step_counter"] >= 0 and cur_counter != sub_state["last_sim_step_counter"] + 1:
            sub_state["substep_dt_ok"] = False
        sub_state["last_sim_step_counter"] = cur_counter

        gf_list: list[torch.Tensor] = []
        p_norms_all: list[torch.Tensor] = []
        p_vecs_all: list[torch.Tensor] = []
        for s in env.ground_sensors:
            fm = s.data.force_matrix_w
            p_norm = fm.norm(dim=-1).sum(dim=-1)
            p_vec = fm.sum(dim=2)
            gf_list.append(p_norm.sum(dim=-1))
            p_norms_all.append(p_norm)
            p_vecs_all.append(p_vec)

        g_stack = torch.stack(gf_list, dim=-1)
        tot_f = g_stack.sum(dim=-1)
        p_norm_cat = torch.cat(p_norms_all, dim=-1)
        p_vec_cat = torch.cat(p_vecs_all, dim=1)

        sub_state["body_force_last"].copy_(tot_f)
        torch.maximum(sub_state["body_force_max"], tot_f, out=sub_state["body_force_max"])
        sub_state["body_force_impulse"] += tot_f * float(dt)
        exc = tot_f > float(thresholds.body_ground_force_n)
        sub_state["body_force_exceed_cnt"] += exc.long()
        sub_state["body_force_cur_run_ms"] = torch.where(
            exc, sub_state["body_force_cur_run_ms"] + float(dt) * 1000.0, torch.zeros_like(sub_state["body_force_cur_run_ms"])
        )
        torch.maximum(sub_state["body_force_max_run_ms"], sub_state["body_force_cur_run_ms"], out=sub_state["body_force_max_run_ms"])
        first_hit = exc & (sub_state["body_force_first_exceed"] < 0)
        sub_state["body_force_first_exceed"] = torch.where(
            first_hit, torch.full_like(sub_state["body_force_first_exceed"], sub_idx), sub_state["body_force_first_exceed"]
        )

        sub_state["group_force_last"].copy_(g_stack)
        torch.maximum(sub_state["group_force_max"], g_stack, out=sub_state["group_force_max"])
        sub_state["group_force_impulse"] += g_stack * float(dt)

        is_new_part_peak = p_norm_cat > sub_state["part_force_max"]
        sub_state["part_force_last"].copy_(p_norm_cat)
        sub_state["part_force_max"] = torch.where(is_new_part_peak, p_norm_cat, sub_state["part_force_max"])
        sub_state["part_force_peak_vec"] = torch.where(
            is_new_part_peak.unsqueeze(-1), p_vec_cat, sub_state["part_force_peak_vec"]
        )

        ff = env.feet_contact.data.net_forces_w.norm(dim=-1)[:, env.sensor_foot_perm]
        sub_state["feet_force_last"].copy_(ff)
        torch.maximum(sub_state["feet_force_max"], ff, out=sub_state["feet_force_max"])

        sub_state["substep_count"] = sub_idx + 1

    def hooked_pre_physics_step(actions_18: torch.Tensor) -> None:
        ctx["action_seq"] += 1
        ctx["raw_actions"] = actions_18.detach().clone()
        clip_lim = float(env.eth_cfg.robot.action_clip)
        ctx["clipped_actions"] = actions_18.detach().clamp(-clip_lim, clip_lim)
        ctx["action_clip_count"] = (actions_18.detach().abs() > clip_lim).sum(dim=-1).long()
        _reset_substep_accum()
        sub_state["active"] = True
        orig_pre_physics_step(actions_18)
        exec_act = ctx["clipped_actions"]
        leg_tgt = env.default_q18[:12].unsqueeze(0) + float(env.eth_cfg.robot.leg_action_scale_rad) * exec_act[:, :12]
        arm_tgt = env.default_q18[12:].unsqueeze(0) + float(env.eth_cfg.robot.arm_action_scale_rad) * exec_act[:, 12:]
        full_unclamped = torch.cat((leg_tgt, arm_tgt), dim=-1)
        ctx["target_limit_clamp_count"] = (
            (full_unclamped < env.limits18[:, 0]) | (full_unclamped > env.limits18[:, 1])
        ).sum(dim=-1).long()
        ctx["cmd_q18"] = env.cmd_q18.detach().clone()

    def hooked_get_dones() -> tuple[torch.Tensor, torch.Tensor]:
        sub_state["active"] = False
        d = env.robot.data
        elapsed = env.episode_length_buf.float() * env.step_dt
        sched_pre = env.scheduler.current_state(elapsed)

        f_mats = [s.data.force_matrix_w.detach().clone() for s in env.ground_sensors]
        q18_now = d.joint_pos[:, env.joint_ids].detach().clone()
        qd18_now = d.joint_vel[:, env.joint_ids].detach().clone()
        tau18_now = d.applied_torque[:, env.joint_ids].detach().clone()
        root_pos_w = d.root_pos_w.detach().clone()
        root_quat_w = d.root_quat_w.detach().clone()
        root_state_w = d.root_state_w.detach().clone()
        joint_pos_all = d.joint_pos.detach().clone()
        ep_len_buf = env.episode_length_buf.detach().clone()

        snapshot = {
            "root_pos_w": root_pos_w,
            "root_quat_w": root_quat_w,
            "root_state_w": root_state_w,
            "joint_pos": joint_pos_all,
            "ground_force_matrices_w": f_mats,
            "episode_length_buf": ep_len_buf,
            "joint_vel": d.joint_vel.detach().clone(),
            "applied_torque": d.applied_torque.detach().clone(),
            "actions": ctx["raw_actions"],
            "feet_net_forces_w": env.feet_contact.data.net_forces_w.detach().clone(),
        }
        dec = decode(snapshot, thresholds)

        native_term, native_trunc = orig_get_dones()
        native_term_c = native_term.detach().clone()
        native_trunc_c = native_trunc.detach().clone()
        native_bc_c = env.body_contact_now.detach().clone()

        term_mismatch = native_term_c != dec["term_union"]
        trunc_mismatch = native_trunc_c != dec["timeout"]
        bc_mismatch = native_bc_c != dec["body_force_exceeded_ungated"]
        if bool(term_mismatch.any() or trunc_mismatch.any() or bc_mismatch.any()):
            ctx["bitmap_diff_count"] += int((term_mismatch | trunc_mismatch | bc_mismatch).sum().item())
            ctx["safety_error"] = {
                "code": "ERR_BITMAP_PARITY_MISMATCH",
                "suite": ctx["suite"],
                "local_tick": int(ctx["local_tick"]),
                "term_mismatch_envs": torch.where(term_mismatch)[0].cpu().tolist(),
                "trunc_mismatch_envs": torch.where(trunc_mismatch)[0].cpu().tolist(),
                "body_contact_mismatch_envs": torch.where(bc_mismatch)[0].cpu().tolist(),
            }

        if bool(dec["any_aux_nonfinite"].any()) or bool(dec["bit4_root_nonfinite"].any()) or bool(dec["bit5_joint_nonfinite"].any()):
            nf_envs = torch.where(dec["any_aux_nonfinite"] | dec["bit4_root_nonfinite"] | dec["bit5_joint_nonfinite"])[0].cpu().tolist()
            ctx["safety_error"] = {
                "code": "ERR_NONFINITE_STATE_OR_TENSOR",
                "suite": ctx["suite"],
                "local_tick": int(ctx["local_tick"]),
                "envs": nf_envs,
            }

        base_pos_court = root_pos_w - env.scene.env_origins
        base_quat = d.root_link_quat_w.detach().clone()
        omega_w = d.root_com_ang_vel_w.detach().clone()
        base_vel_w = d.root_com_lin_vel_w.detach().clone() - torch.linalg.cross(
            omega_w, quat_rotate(base_quat, d.body_com_pos_b[:, 0].detach().clone())
        )
        com_pos_w = (env.mass_weights[:, :, None] * d.body_com_pos_w.detach().clone()).sum(dim=1)
        com_vel_w = (env.mass_weights[:, :, None] * d.body_com_lin_vel_w.detach().clone()).sum(dim=1)
        ee_pos_court = d.body_link_pos_w[:, env.racket_body_id].detach().clone() - env.scene.env_origins
        ee_quat = d.body_link_quat_w[:, env.racket_body_id].detach().clone()
        ee_normal_court = quat_rotate(ee_quat, env.racket_normal_local.expand(n, -1))
        ee_vel_court = d.body_link_lin_vel_w[:, env.racket_body_id].detach().clone()
        foot_z_w = d.body_pos_w[:, env.foot_ids_ordered, 2].detach().clone()

        i_sig, i_abs, i_pos = _compute_arm_currents(tau18_now[:, 12:], qd18_now[:, 12:], arm_km_t, arm_vbus)
        sum12_now = tau18_now[:, :12].abs().sum(dim=-1)

        ctx["decoded"] = dec
        ctx["native_term"] = native_term_c
        ctx["native_trunc"] = native_trunc_c
        ctx["native_body_contact"] = native_bc_c
        ctx["pre_dones"] = {
            "episode_length_buf": ep_len_buf,
            "slot_idx": env.scheduler.slot_idx.detach().clone(),
            "traj_ids": env.scheduler.traj_ids.detach().clone(),
            "target_times": env.scheduler.target_times.detach().clone(),
            "target_active": env.scheduler.target_active.detach().clone(),
            "hit_fired": env.scheduler.hit_fired.detach().clone(),
            "target_pos_all": env.scheduler.target_pos.detach().clone(),
            "target_normal_all": env.scheduler.target_normal.detach().clone(),
            "target_vel_all": env.scheduler.target_vel.detach().clone(),
            "incoming_vel_all": env.scheduler.incoming_vel.detach().clone(),
            "target_zone_id_all": env.scheduler.target_zone_id.detach().clone(),
            "target_aim_xy_all": env.scheduler.target_aim_xy.detach().clone(),
            "sched_cur": {k: v.detach().clone() for k, v in sched_pre.items()},
            "root_pos_w": root_pos_w,
            "base_pos_court": base_pos_court,
            "root_quat_w": root_quat_w,
            "base_lin_vel_w": base_vel_w,
            "base_ang_vel_w": omega_w,
            "com_pos_w": com_pos_w,
            "com_vel_w": com_vel_w,
            "ee_pos_court": ee_pos_court,
            "ee_normal_court": ee_normal_court,
            "ee_vel_court": ee_vel_court,
            "foot_z_w": foot_z_w,
            "observed_foot_contact": env.observed_foot_contact.detach().clone(),
            "q18": q18_now,
            "qd18": qd18_now,
            "tau18": tau18_now,
            "arm_current_signed_a": i_sig,
            "arm_current_abs_a": i_abs,
            "arm_current_pos_power_a": i_pos,
            "sum12_tau_nm": sum12_now,
        }
        return native_term, native_trunc

    def _push_current_tick_to_ring(bms_cont_surge_s: torch.Tensor) -> None:
        pre = ctx["pre_dones"]
        dec = ctx["decoded"]
        ledger: ShotAndEpisodeLedger = ctx["ledger"]
        ep_ids_t = torch.tensor(ledger.episode_id, dtype=torch.long, device=dev)
        lt_t = torch.full((n,), int(ctx["local_tick"]), dtype=torch.long, device=dev)
        sub_s_t = torch.full((n,), int(sub_state["sim_substep_start"]), dtype=torch.long, device=dev)
        sub_e_t = torch.full((n,), int(env._sim_step_counter), dtype=torch.long, device=dev)
        aseq_t = torch.full((n,), int(ctx["action_seq"]), dtype=torch.long, device=dev)
        rpy_deg = torch.stack(
            (dec["raw_values"]["roll_deg"], dec["raw_values"]["pitch_deg"], dec["raw_values"]["yaw_deg"]), dim=-1
        )
        rows = torch.arange(n, device=dev)
        s_idx = pre["slot_idx"]
        t_zone = pre["target_zone_id_all"][rows, s_idx]

        ring.push(
            {
                "global_tick": lt_t,
                "episode_id": ep_ids_t,
                "episode_tick": pre["episode_length_buf"],
                "sim_substep_start": sub_s_t,
                "sim_substep_end": sub_e_t,
                "action_seq": aseq_t,
                "bitmask": dec["bitmask"],
                "body_force_ungated": dec["body_force_exceeded_ungated"],
                "timeout_flag": dec["timeout"],
                "body_force_last_n": dec["raw_values"]["body_force_n"],
                "body_force_substep_max_n": sub_state["body_force_max"],
                "body_force_impulse_ns": sub_state["body_force_impulse"],
                "body_force_exceed_substeps": sub_state["body_force_exceed_cnt"],
                "body_force_cont_exceed_ms": sub_state["body_force_max_run_ms"],
                "body_force_first_exceed_substep": sub_state["body_force_first_exceed"],
                "group_force_last_n": sub_state["group_force_last"],
                "group_force_max_n": sub_state["group_force_max"],
                "group_force_impulse_ns": sub_state["group_force_impulse"],
                "part_force_max_n": sub_state["part_force_max"],
                "part_force_last_n": sub_state["part_force_last"],
                "part_force_peak_vec_w": sub_state["part_force_peak_vec"],
                "root_pos_w": pre["root_pos_w"],
                "base_pos_court": pre["base_pos_court"],
                "root_quat_w": pre["root_quat_w"],
                "roll_pitch_yaw_deg": rpy_deg,
                "base_lin_vel_w": pre["base_lin_vel_w"],
                "base_ang_vel_w": pre["base_ang_vel_w"],
                "com_pos_w": pre["com_pos_w"],
                "com_vel_w": pre["com_vel_w"],
                "foot_contact": pre["observed_foot_contact"],
                "feet_force_last_n": sub_state["feet_force_last"],
                "feet_force_max_n": sub_state["feet_force_max"],
                "foot_z_w": pre["foot_z_w"],
                "q18": pre["q18"],
                "qd18": pre["qd18"],
                "tau18": pre["tau18"],
                "act_raw18": ctx["raw_actions"],
                "act_clipped18": ctx["clipped_actions"],
                "cmd_q18": ctx["cmd_q18"],
                "action_clip_count": ctx["action_clip_count"],
                "target_limit_clamp_count": ctx["target_limit_clamp_count"],
                "arm_current_signed_a": pre["arm_current_signed_a"],
                "arm_current_abs_a": pre["arm_current_abs_a"],
                "arm_current_pos_power_a": pre["arm_current_pos_power_a"],
                "sum12_tau_nm": pre["sum12_tau_nm"],
                "bms_cont_surge_s": bms_cont_surge_s,
                "slot_idx": s_idx,
                "time_to_hit_s": pre["sched_cur"]["time_to_hit"],
                "target_pos": pre["sched_cur"]["target_pos"],
                "target_zone_id": t_zone,
                "ee_pos_court": pre["ee_pos_court"],
                "hit_now": pre["sched_cur"]["hit_now"],
            }
        )

    def hooked_get_rewards() -> torch.Tensor:
        rew = orig_get_rewards()
        diag_c = {k: v.detach().clone() for k, v in env.last_diagnostics.items()}
        bms_c = env.bms_monitor.cont_surge_s.detach().clone()
        ctx["post_rewards_diag"] = diag_c
        ctx["post_rewards_bms_s"] = bms_c

        # Update per-env electrical/BMS continuous duration trackers BEFORE _reset_idx cuts them!
        pre = ctx["pre_dones"]
        dt_c = float(args.control_dt)
        gt85_abs = pre["arm_current_abs_a"] > 8.5
        gt85_pos = pre["arm_current_pos_power_a"] > 8.5
        elec_state["arm_gt_8p5_abs_cur_s"] = torch.where(
            gt85_abs, elec_state["arm_gt_8p5_abs_cur_s"] + dt_c, torch.zeros_like(elec_state["arm_gt_8p5_abs_cur_s"])
        )
        torch.maximum(elec_state["arm_gt_8p5_abs_max_s"], elec_state["arm_gt_8p5_abs_cur_s"], out=elec_state["arm_gt_8p5_abs_max_s"])
        elec_state["arm_gt_8p5_abs_ever"] |= gt85_abs

        elec_state["arm_gt_8p5_pos_cur_s"] = torch.where(
            gt85_pos, elec_state["arm_gt_8p5_pos_cur_s"] + dt_c, torch.zeros_like(elec_state["arm_gt_8p5_pos_cur_s"])
        )
        torch.maximum(elec_state["arm_gt_8p5_pos_max_s"], elec_state["arm_gt_8p5_pos_cur_s"], out=elec_state["arm_gt_8p5_pos_max_s"])
        elec_state["arm_gt_8p5_pos_ever"] |= gt85_pos

        torch.maximum(elec_state["arm_peak_abs_a"], pre["arm_current_abs_a"], out=elec_state["arm_peak_abs_a"])
        torch.maximum(elec_state["arm_peak_pos_a"], pre["arm_current_pos_power_a"], out=elec_state["arm_peak_pos_a"])
        torch.maximum(elec_state["bms_max_surge_s"], bms_c, out=elec_state["bms_max_surge_s"])
        elec_state["bms_viol_ever"] |= bms_c > bms_burst_lim
        torch.maximum(elec_state["sum12_peak_nm"], pre["sum12_tau_nm"], out=elec_state["sum12_peak_nm"])

        # Push complete current tick to GPU ring BEFORE _reset_idx!
        _push_current_tick_to_ring(bms_c)

        # Record S3 pre-reset 6-axis arm `(tau, qd)` & keys for T05!
        if ctx["suite"] == "S3":
            t_idx = int(ctx["local_tick"]) - 1
            ledger_s3: ShotAndEpisodeLedger = ctx["ledger"]
            s3_tau_arm[t_idx] = pre["tau18"][:, 12:].detach().cpu().numpy()
            s3_qd_arm[t_idx] = pre["qd18"][:, 12:].detach().cpu().numpy()
            s3_ep_id[t_idx] = np.asarray(ledger_s3.episode_id, dtype=np.int32)
            s3_ep_tick[t_idx] = pre["episode_length_buf"].detach().cpu().numpy().astype(np.int32)
            s_idx_t = pre["slot_idx"]
            s3_slot_idx[t_idx] = s_idx_t.detach().cpu().numpy().astype(np.int8)
            rows = torch.arange(n, device=dev)
            prev_slot_idx = (s_idx_t - 1).clamp_min(0)
            prev_fired = pre["hit_fired"][rows, prev_slot_idx] & (s_idx_t > 0)
            b_spd_t = pre["base_lin_vel_w"][:, :2].norm(dim=-1)
            pcodes = classify_phase_codes_vec(
                time_to_hit_s=pre["sched_cur"]["time_to_hit"],
                hit_now=pre["sched_cur"]["hit_now"],
                target_active=pre["sched_cur"]["target_active"],
                slot_idx=s_idx_t,
                prev_slot_hit_fired=prev_fired,
                base_speed_mps=b_spd_t,
            )
            s3_phase_code[t_idx] = pcodes.detach().cpu().numpy()
            s3_term_mask[t_idx] = ctx["native_term"].detach().cpu().numpy()
            s3_trunc_mask[t_idx] = ctx["native_trunc"].detach().cpu().numpy()
            s3_hit_mask[t_idx] = diag_c["hit_mask"].detach().cpu().numpy()
            s3_sim_substep_end[t_idx] = int(env._sim_step_counter)
            s3_global_common_step[t_idx] = int(env.common_step_counter)

        # Record ALL raw triggered shots BEFORE _reset_idx wipes scheduler!
        ledger: ShotAndEpisodeLedger = ctx["ledger"]
        hit_mask_raw = diag_c["hit_mask"]
        if bool(hit_mask_raw.any()):
            h_ids = torch.where(hit_mask_raw)[0].cpu().tolist()
            for e in h_ids:
                ep_id = ledger.episode_id[e]
                s_idx = int(pre["slot_idx"][e].item())
                ep_tick = int(pre["episode_length_buf"][e].item())
                t_now = bool(ctx["native_term"][e].item())
                tr_now = bool(ctx["native_trunc"][e].item())
                anal = evaluate_analytical_return_pure(
                    ee_pos_court=pre["ee_pos_court"][e].cpu().numpy(),
                    ee_normal_court=pre["ee_normal_court"][e].cpu().numpy(),
                    ee_vel_court=pre["ee_vel_court"][e].cpu().numpy(),
                    target_pos_court=pre["target_pos_all"][e, s_idx].cpu().numpy(),
                    target_normal_court=pre["target_normal_all"][e, s_idx].cpu().numpy(),
                    incoming_vel_court=pre["incoming_vel_all"][e, s_idx].cpu().numpy(),
                    drag_k=drag_k,
                    restitution=restitution,
                    tangential_retention=tangential_retention,
                )
                ledger.record_triggered_shot(
                    e,
                    ep_id,
                    s_idx,
                    global_tick=int(ctx["local_tick"]),
                    episode_tick=ep_tick,
                    term_now=t_now,
                    trunc_now=tr_now,
                    analytical=anal,
                )
                if (not t_now) and (not tr_now) and len(ctx["stable_controls"]) < 256:
                    ep_meta = ledger.episode_meta.get((ctx["suite"], e, ep_id), {})
                    shot_rec = ledger.shots.get((ctx["suite"], e, ep_id, s_idx), {})
                    dec = ctx["decoded"]
                    ctx["stable_controls"].append(
                        {
                            "suite": ctx["suite"],
                            "env_id": e,
                            "episode_id": ep_id,
                            "local_tick": int(ctx["local_tick"]),
                            "slot_idx_1based": s_idx + 1,
                            "post_jump_type": ep_meta.get("init_meta", {}).get("post_jump_type", "unknown"),
                            "displacement_bucket": shot_rec.get("displacement_bucket", "unknown"),
                            "roll_deg": float(dec["raw_values"]["roll_deg"][e].item()),
                            "pitch_deg": float(dec["raw_values"]["pitch_deg"][e].item()),
                            "root_z_m": float(dec["raw_values"]["root_z_m"][e].item()),
                            "body_force_n": float(dec["raw_values"]["body_force_n"][e].item()),
                            "base_speed_mps": float(pre["base_lin_vel_w"][e, :2].norm().item()),
                            "legal_return": anal["legal_return"],
                        }
                    )
        return rew

    def _capture_post_reset_episode_init(env_ids_list: list[int], start_tick: int) -> None:
        ledger: ShotAndEpisodeLedger = ctx["ledger"]
        d = env.robot.data
        roll_r, pitch_r, yaw_r = euler_xyz_from_quat_pure(d.root_quat_w)
        roll_deg = torch.rad2deg(wrap_to_pi_pure(roll_r)).detach().cpu().numpy()
        pitch_deg = torch.rad2deg(wrap_to_pi_pure(pitch_r)).detach().cpu().numpy()
        yaw_deg = torch.rad2deg(wrap_to_pi_pure(yaw_r)).detach().cpu().numpy()
        base_pos_court = (d.root_pos_w - env.scene.env_origins).detach().cpu().numpy()
        root_z = d.root_pos_w[:, 2].detach().cpu().numpy()
        v_xy = d.root_com_lin_vel_w[:, :2].norm(dim=-1).detach().cpu().numpy()
        qd_max = d.joint_vel[:, env.joint_ids].abs().max(dim=-1).values.detach().cpu().numpy()

        t_times_all = env.scheduler.target_times.detach().cpu().numpy()
        t_act_all = env.scheduler.target_active.detach().cpu().numpy()
        t_pos_all = env.scheduler.target_pos.detach().cpu().numpy()
        t_zid_all = env.scheduler.target_zone_id.detach().cpu().numpy()
        t_tid_all = env.scheduler.traj_ids.detach().cpu().numpy()

        pj_inferred_cnt = 0
        for e in env_ids_list:
            ep_id = ledger.episode_id[e]
            tilt_mag = math.hypot(float(roll_deg[e]), float(pitch_deg[e]))
            vxy_val = float(v_xy[e])
            qd_val = float(qd_max[e])
            pj_inferred = bool((tilt_mag >= 4.5) or (vxy_val >= 0.08) or (qd_val > 1e-4))
            if pj_inferred:
                pj_inferred_cnt += 1
            pj_type = "inferred_post_jump" if pj_inferred else "inferred_nominal"
            init_meta = {
                "base_xy_m": [float(base_pos_court[e, 0]), float(base_pos_court[e, 1])],
                "root_z_m": float(root_z[e]),
                "roll_deg": float(roll_deg[e]),
                "pitch_deg": float(pitch_deg[e]),
                "yaw_deg": float(yaw_deg[e]),
                "tilt_mag_deg": tilt_mag,
                "init_v_xy_mps": vxy_val,
                "init_qd_abs_max_rad_s": qd_val,
                "post_jump_type": pj_type,
                "post_jump_label_source": "inferred_from_post_reset_state_local_pj_mask_unexposed",
            }
            ledger.register_episode_plan(
                e,
                ep_id,
                start_global_tick=start_tick,
                target_times_s=t_times_all[e].tolist(),
                target_active=[bool(x) for x in t_act_all[e].tolist()],
                target_pos=t_pos_all[e].tolist(),
                target_zone_id=[int(x) for x in t_zid_all[e].tolist()],
                traj_ids=[int(x) for x in t_tid_all[e].tolist()],
                init_meta=init_meta,
            )

        if start_tick == 0:
            # Store compact RNG & initial-state digest (all 512 envs) without bloating result.json!
            rng_digest = hashlib.sha256(
                np.ascontiguousarray(t_times_all, dtype=np.float32).tobytes()
                + np.ascontiguousarray(t_tid_all, dtype=np.int64).tobytes()
                + np.ascontiguousarray(base_pos_court, dtype=np.float32).tobytes()
            ).hexdigest()
            ctx["init_summary"] = {
                "suite": ctx["suite"],
                "num_envs": len(env_ids_list),
                "inferred_post_jump_envs": pj_inferred_cnt,
                "inferred_nominal_envs": len(env_ids_list) - pj_inferred_cnt,
                "init_plan_and_pose_sha256": rng_digest,
                "sample_env0_target_times_s": t_times_all[0].tolist(),
                "sample_env0_traj_ids": [int(x) for x in t_tid_all[0].tolist()],
            }

    def hooked_reset_idx(env_ids: torch.Tensor) -> None:
        ids_list = [int(x) for x in env_ids.detach().cpu().tolist()]
        if ctx["in_explicit_suite_reset"]:
            orig_reset_idx(env_ids)
            _capture_post_reset_episode_init(ids_list, start_tick=0)
            return

        if ctx["reset_called_in_tick"]:
            ctx["safety_error"] = {
                "code": "ERR_DOUBLE_RESET_IN_SINGLE_TICK",
                "suite": ctx["suite"],
                "local_tick": int(ctx["local_tick"]),
                "env_ids": ids_list,
            }
        ctx["reset_called_in_tick"] = True
        ctx["reset_ids_seen"] = list(ids_list)

        expected_reset_ids = torch.where(ctx["native_term"] | ctx["native_trunc"])[0].cpu().tolist()
        if len(ids_list) != len(set(ids_list)) or sorted(ids_list) != sorted(expected_reset_ids):
            ctx["reset_id_diff_count"] += 1
            ctx["safety_error"] = {
                "code": "ERR_RESET_ENV_IDS_MISMATCH",
                "suite": ctx["suite"],
                "local_tick": int(ctx["local_tick"]),
                "actual_env_ids": ids_list,
                "expected_reset_union_ids": expected_reset_ids,
            }

        ledger: ShotAndEpisodeLedger = ctx["ledger"]
        pre = ctx["pre_dones"]
        dec = ctx["decoded"]
        diag_c = ctx["post_rewards_diag"]
        bms_c = ctx["post_rewards_bms_s"]

        for e in ids_list:
            ctx["event_counter"] += 1
            ep_id = ledger.episode_id[e]
            suite = ctx["suite"]
            ev_id = f"{args.job}-{suite}-E{ctx['event_counter']:04d}-env{e}-ep{ep_id}-t{int(ctx['local_tick'])}"
            t_now = bool(ctx["native_term"][e].item())
            tr_now = bool(ctx["native_trunc"][e].item())
            bmask = int(dec["bitmask"][e].item())
            active_bits = bitmask_to_names(bmask)

            prefix_obj = ring.export_env_prefix(e, suite=suite, part_names=part_names)
            exported_prefixes[ev_id] = prefix_obj
            first_cause = determine_first_cause_from_prefix(active_bits, prefix_obj["frames"])

            s_idx = int(pre["slot_idx"][e].item())
            ep_tick = int(pre["episode_length_buf"][e].item())
            tth = float(pre["sched_cur"]["time_to_hit"][e].item())
            h_now = bool(pre["sched_cur"]["hit_now"][e].item())
            t_act = bool(pre["sched_cur"]["target_active"][e].item())
            prev_hit = bool(pre["hit_fired"][e, s_idx - 1].item()) if s_idx > 0 else False
            b_spd = float(pre["base_lin_vel_w"][e, :2].norm().item())
            phase_lbl = classify_phase(
                time_to_hit_s=tth,
                hit_now=h_now,
                target_active=t_act,
                slot_idx=s_idx,
                prev_slot_hit_fired=prev_hit,
                base_speed_mps=b_spd,
            )

            ep_meta = ledger.episode_meta.get((suite, e, ep_id), {})
            shot_meta = ledger.shots.get((suite, e, ep_id, s_idx), {})
            p_last = sub_state["part_force_last"][e].detach().cpu().tolist()
            p_max = sub_state["part_force_max"][e].detach().cpu().tolist()
            parts_gt_1n = [part_names[i] for i, v in enumerate(p_last) if v > 1.0]
            parts_substep_gt_1n = [part_names[i] for i, v in enumerate(p_max) if v > 1.0]

            ev_record = {
                "event_id": ev_id,
                "run_id": args.job,
                "suite": suite,
                "env_id": e,
                "old_episode_id": ep_id,
                "new_episode_id": ep_id + 1,
                "local_tick": int(ctx["local_tick"]),
                "global_common_step": int(env.common_step_counter),
                "episode_tick": ep_tick,
                "sim_substep_end": int(env._sim_step_counter),
                "action_seq": int(ctx["action_seq"]),
                "term_now": t_now,
                "trunc_now": tr_now,
                "reset_env_ids_this_tick": list(ids_list),
                "bitmask": bmask,
                "active_bits": active_bits,
                "body_force_exceeded_ungated": bool(dec["body_force_exceeded_ungated"][e].item()),
                "first_cause": first_cause,
                "raw_values": {
                    "body_force_n": float(dec["raw_values"]["body_force_n"][e].item()),
                    "body_force_substep_max_n": float(sub_state["body_force_max"][e].item()),
                    "body_force_impulse_ns": float(sub_state["body_force_impulse"][e].item()),
                    "group_forces_last_n": {
                        "body": float(dec["raw_values"]["group_forces_n"][0][e].item()),
                        "arm": float(dec["raw_values"]["group_forces_n"][1][e].item()),
                        "tool": float(dec["raw_values"]["group_forces_n"][2][e].item()),
                    },
                    "root_z_m": float(dec["raw_values"]["root_z_m"][e].item()),
                    "roll_deg": float(dec["raw_values"]["roll_deg"][e].item()),
                    "pitch_deg": float(dec["raw_values"]["pitch_deg"][e].item()),
                    "yaw_deg": float(dec["raw_values"]["yaw_deg"][e].item()),
                    "episode_length": ep_tick,
                },
                "thresholds": dec["thresholds"],
                "contacting_parts_gt_1n": parts_gt_1n,
                "contacting_parts_substep_max_gt_1n": parts_substep_gt_1n,
                "slot_idx": s_idx,
                "slot_idx_1based": s_idx + 1,
                "time_to_hit_s": tth,
                "same_tick_hit_mask": bool(diag_c["hit_mask"][e].item()),
                "phase_label": phase_lbl,
                "post_jump_type": ep_meta.get("init_meta", {}).get("post_jump_type", "unknown"),
                "base_speed_mps": b_spd,
                "yaw_abs_deg": abs(float(dec["raw_values"]["yaw_deg"][e].item())),
                "step_displacement_m": shot_meta.get("step_displacement_m"),
                "displacement_bucket": shot_meta.get("displacement_bucket", "unknown"),
                "direction_reversal": shot_meta.get("direction_reversal", "unknown"),
                "bms_sum12_tau_nm": float(pre["sum12_tau_nm"][e].item()),
                "bms_cont_surge_s": float(bms_c[e].item()),
                "arm_current_signed_a": float(pre["arm_current_signed_a"][e].item()),
                "arm_current_abs_a": float(pre["arm_current_abs_a"][e].item()),
                "arm_current_pos_power_a": float(pre["arm_current_pos_power_a"][e].item()),
                "prefix_ref": {
                    "file": "event_prefixes.json",
                    "event_id": ev_id,
                    "length_ticks": prefix_obj["length"],
                    "left_censored": prefix_obj["left_censored"],
                },
            }
            ledger.record_reset_event(
                e,
                global_tick=int(ctx["local_tick"]),
                term_now=t_now,
                trunc_now=tr_now,
                event_record=ev_record,
            )
            term_events_fh.write(dumps_strict_json(ev_record) + "\n")
        term_events_fh.flush()

        # Call original _reset_idx ONCE, advance episode_id, clear ring & cut electrical duration ONLY for reset envs!
        orig_reset_idx(env_ids)
        for e in ids_list:
            ledger.advance_episode_id(e)
        ring.reset_envs(env_ids)
        elec_state["arm_gt_8p5_abs_cur_s"][env_ids] = 0.0
        elec_state["arm_gt_8p5_pos_cur_s"][env_ids] = 0.0
        _capture_post_reset_episode_init(ids_list, start_tick=int(ctx["local_tick"]))

    env.scene.update = hooked_scene_update
    env._pre_physics_step = hooked_pre_physics_step
    env._get_dones = hooked_get_dones
    env._get_rewards = hooked_get_rewards
    env._reset_idx = hooked_reset_idx

    # 6) Execute S1 -> S2 -> S3 sequentially on the single 512-env instance!
    suite_summaries: dict[str, dict[str, Any]] = {}
    suite_causes: dict[str, dict[str, Any]] = {}
    suite_clocks: dict[str, dict[str, Any]] = {}
    suite_electrical: dict[str, dict[str, Any]] = {}
    suite_init_summaries: dict[str, dict[str, Any]] = {}
    all_event_ids: list[str] = []

    expected_start_common = 0
    expected_start_sim = 0
    total_completed_ticks = 0
    aborted_reason: dict[str, Any] | None = None

    for sname, s_ticks, s_seed, s_pj_prob in zip(
        args.suites, args.suite_ticks, args.suite_seeds, args.post_jump_reset_probs
    ):
        if aborted_reason is not None:
            break

        # Verify continuity of cumulative simulator counters across suites (DirectRLEnv.reset does NOT clear them!).
        start_common = int(env.common_step_counter)
        start_sim = int(env._sim_step_counter)
        if start_common != expected_start_common or start_sim != expected_start_sim:
            ctx["clock_diff_count"] += 1
            aborted_reason = {
                "code": "ERR_SUITE_BOUNDARY_CLOCK_DISCONTINUITY",
                "suite": sname,
                "start_common": start_common,
                "expected_start_common": expected_start_common,
                "start_sim": start_sim,
                "expected_start_sim": expected_start_sim,
            }
            break

        # Fresh per-suite ledger, ring, action_seq, electrical trackers!
        ledger = ShotAndEpisodeLedger(n, num_slots=int(env.eth_cfg.targets.num_targets_per_episode), suite=sname)
        ring.reset_all()
        _reset_elec_suite()
        ctx["suite"] = sname
        ctx["ledger"] = ledger
        ctx["local_tick"] = 0
        ctx["action_seq"] = 0
        ctx["stable_controls"] = []
        ctx["init_summary"] = {}

        # Exact eval_mjx_benchmark.py suite start sequence (NO extra step/forward/seed arg!)
        torch.manual_seed(int(s_seed))
        np.random.seed(int(s_seed))
        env.eth_cfg.targets.post_jump_reset_prob = float(s_pj_prob)

        ctx["in_explicit_suite_reset"] = True
        obs_dict, _ = env.reset()
        ctx["in_explicit_suite_reset"] = False
        obs = obs_dict["policy"]

        prev_sim_counter = start_sim
        prev_common_step = start_common
        suite_completed_ticks = 0
        t_suite_start = time.perf_counter()

        with torch.no_grad():
            for step in range(1, int(s_ticks) + 1):
                ctx["local_tick"] = step
                ctx["reset_called_in_tick"] = False
                ctx["reset_ids_seen"] = []
                ctx["safety_error"] = None

                act = actor.mean_action(obs)
                if act.shape != (n, ACT_DIM) or not bool(torch.isfinite(act).all().item()):
                    aborted_reason = {"code": "ERR_NONFINITE_OR_BAD_ACTION", "suite": sname, "local_tick": step}
                    break

                issued = act.detach().clone()
                obs_dict, _rew, term_ret, trunc_ret, _extras = env.step(act)
                obs = obs_dict["policy"]

                if not action_aligned(step, ctx["action_seq"], issued, ctx["raw_actions"]):
                    ctx["action_diff_count"] += 1
                    aborted_reason = {
                        "code": "ERR_ACTION_HANDOFF",
                        "suite": sname,
                        "local_tick": step,
                        "action_seq": int(ctx["action_seq"]),
                    }
                    break

                cur_sim_counter = int(env._sim_step_counter)
                cur_common_step = int(env.common_step_counter)
                if (
                    cur_sim_counter != prev_sim_counter + int(env.cfg.decimation)
                    or cur_common_step != prev_common_step + 1
                    or int(sub_state["substep_count"]) != int(env.cfg.decimation)
                    or not bool(sub_state["substep_dt_ok"])
                ):
                    ctx["clock_diff_count"] += 1
                    aborted_reason = {
                        "code": "ERR_CLOCK_OR_SUBSTEP_MISMATCH",
                        "suite": sname,
                        "local_tick": step,
                        "sim_counter_delta": cur_sim_counter - prev_sim_counter,
                        "substep_count": int(sub_state["substep_count"]),
                        "common_step_delta": cur_common_step - prev_common_step,
                        "substep_dt_ok": bool(sub_state["substep_dt_ok"]),
                    }
                    break
                prev_sim_counter = cur_sim_counter
                prev_common_step = cur_common_step

                if not bool((term_ret == ctx["native_term"]).all().item()) or not bool(
                    (trunc_ret == ctx["native_trunc"]).all().item()
                ):
                    ctx["bitmap_diff_count"] += 1
                    aborted_reason = {"code": "ERR_STEP_RETURN_TERM_TRUNC_MISMATCH", "suite": sname, "local_tick": step}
                    break

                reset_mask = term_ret | trunc_ret
                expected_reset = torch.where(reset_mask)[0].cpu().tolist()
                if sorted(ctx["reset_ids_seen"]) != sorted(expected_reset):
                    ctx["reset_id_diff_count"] += 1
                    aborted_reason = {
                        "code": "ERR_RESET_TRIGGER_MISMATCH",
                        "suite": sname,
                        "local_tick": step,
                        "seen": ctx["reset_ids_seen"],
                        "expected": expected_reset,
                    }
                    break

                # Vectorized episode_length_buf post-reset check (fast for 512 envs!)
                pre_ep_len_t = ctx["pre_dones"]["episode_length_buf"]
                ep_len_ok = torch.where(
                    reset_mask,
                    env.episode_length_buf == 0,
                    env.episode_length_buf == pre_ep_len_t,
                )
                if not bool(ep_len_ok.all().item()):
                    ctx["generation_diff_count"] += 1
                    bad_envs = torch.where(~ep_len_ok)[0].cpu().tolist()
                    aborted_reason = {
                        "code": "ERR_POST_RESET_EP_LEN_MISMATCH",
                        "suite": sname,
                        "local_tick": step,
                        "bad_envs": bad_envs[:16],
                    }
                    break

                if ctx["safety_error"] is not None:
                    aborted_reason = ctx["safety_error"]
                    break

                # Stream compact per-tick summary line to ticks.jsonl
                dec = ctx["decoded"]
                diag_c = ctx["post_rewards_diag"]
                hit_raw = diag_c["hit_mask"]
                bms_now = ctx["post_rewards_bms_s"]
                bm_vals = dec["bitmask"]
                nz_bm = bm_vals[bm_vals > 0].detach().cpu().tolist()
                bm_counts = dict(Counter(str(x) for x in nz_bm))
                tick_row = {
                    "suite": sname,
                    "local_tick": step,
                    "global_common_step": cur_common_step,
                    "sim_substep_end": cur_sim_counter,
                    "action_seq": int(ctx["action_seq"]),
                    "term_env_ids": torch.where(term_ret)[0].cpu().tolist(),
                    "trunc_env_ids": torch.where(trunc_ret)[0].cpu().tolist(),
                    "reset_env_ids": expected_reset,
                    "hit_raw_env_ids": torch.where(hit_raw)[0].cpu().tolist(),
                    "hit_and_term_env_ids": torch.where(hit_raw & term_ret)[0].cpu().tolist(),
                    "nonzero_bitmask_counts": bm_counts,
                    "action_max_abs": float(act.abs().max().item()),
                    "max_ground_force_substep_n": float(sub_state["body_force_max"].max().item()),
                    "max_sum12_tau_nm": float(ctx["pre_dones"]["sum12_tau_nm"].max().item()),
                    "max_arm_current_abs_a": float(ctx["pre_dones"]["arm_current_abs_a"].max().item()),
                    "max_arm_current_pos_power_a": float(ctx["pre_dones"]["arm_current_pos_power_a"].max().item()),
                    "envs_arm_gt_8p5a_abs": int((ctx["pre_dones"]["arm_current_abs_a"] > 8.5).sum().item()),
                    "envs_arm_gt_8p5a_pos": int((ctx["pre_dones"]["arm_current_pos_power_a"] > 8.5).sum().item()),
                    "envs_bms_gt_30ms": int((bms_now > bms_burst_lim).sum().item()),
                }
                ticks_fh.write(dumps_strict_json(tick_row) + "\n")

                suite_completed_ticks = step
                total_completed_ticks += 1

        # Finalize suite ledger (distinguish window-end censored vs overdue untriggered!)
        final_elapsed_s = (env.episode_length_buf.float() * env.step_dt).detach().cpu().tolist()
        ledger.finalize_window_end(suite_completed_ticks, per_env_final_elapsed_s=final_elapsed_s)

        # Stream this suite's shots to shots.jsonl
        ordered_shots = sorted(ledger.shots.values(), key=lambda x: (x["env_id"], x["episode_id"], x["slot_idx"]))
        for srec in ordered_shots:
            shots_fh.write(dumps_strict_json(srec) + "\n")
        shots_fh.flush()
        ticks_fh.flush()

        s_env_ticks = suite_completed_ticks * n
        s_summary = ledger.summarize(s_env_ticks)
        s_causes = summarize_causes(
            ledger.events,
            exported_prefixes,
            ctx["stable_controls"],
            exposure_table=s_summary["exposure_at_risk_slots"],
        )
        suite_summaries[sname] = s_summary
        suite_causes[sname] = s_causes
        suite_init_summaries[sname] = ctx["init_summary"]
        all_event_ids.extend(ev["event_id"] for ev in ledger.events)

        suite_clocks[sname] = {
            "seed": int(s_seed),
            "post_jump_reset_prob": float(s_pj_prob),
            "target_ticks": int(s_ticks),
            "completed_ticks": suite_completed_ticks,
            "env_control_ticks": s_env_ticks,
            "env_substeps": s_env_ticks * int(env.cfg.decimation),
            "start_common_step": start_common,
            "end_common_step": int(env.common_step_counter),
            "start_sim_substep": start_sim,
            "end_sim_substep": int(env._sim_step_counter),
            "wall_time_s": round(time.perf_counter() - t_suite_start, 3),
        }
        suite_electrical[sname] = {
            "arm_current_abs_peak_a": float(elec_state["arm_peak_abs_a"].max().item()),
            "arm_current_pos_power_peak_a": float(elec_state["arm_peak_pos_a"].max().item()),
            "envs_arm_gt_8p5a_abs": int(elec_state["arm_gt_8p5_abs_ever"].sum().item()),
            "max_per_episode_arm_gt_8p5a_abs_s": float(elec_state["arm_gt_8p5_abs_max_s"].max().item()),
            "envs_arm_gt_8p5a_pos_power": int(elec_state["arm_gt_8p5_pos_ever"].sum().item()),
            "max_per_episode_arm_gt_8p5a_pos_power_s": float(elec_state["arm_gt_8p5_pos_max_s"].max().item()),
            "sum12_tau_peak_nm": float(elec_state["sum12_peak_nm"].max().item()),
            "max_per_episode_bms_gt_225nm_s": float(elec_state["bms_max_surge_s"].max().item()),
            "envs_bms_gt_225nm_over_30ms": int(elec_state["bms_viol_ever"].sum().item()),
            "note": "Model electrical current estimate (R7 config 25 A, use_np3o=False); durations strictly cut at episode reset.",
        }

        expected_start_common = start_common + int(s_ticks)
        expected_start_sim = start_sim + int(s_ticks) * int(env.cfg.decimation)

    # Flush & fsync streaming jsonl files
    for fh in (term_events_fh, ticks_fh, shots_fh):
        fh.flush()
        os.fsync(fh.fileno())
        fh.close()

    # 7) Export S3 6-axis `(tau, qd)` numeric arrays for T05, event_prefixes.json, causes.json, historical_comparison.json!
    s3_arm_path = out_dir / "s3_arm_tau_qd.npz"
    if s3_arm_path.exists():
        raise FileExistsError(f"Refusing to overwrite {s3_arm_path}")
    with open(s3_arm_path, "xb") as s3_fh:
        np.savez(
            s3_fh,
            tau_arm_nm=s3_tau_arm,
            qd_arm_rad_s=s3_qd_arm,
            episode_id=s3_ep_id,
            episode_tick=s3_ep_tick,
            slot_idx=s3_slot_idx,
            phase_code=s3_phase_code,
            term_mask=s3_term_mask,
            trunc_mask=s3_trunc_mask,
            hit_mask_raw=s3_hit_mask,
            sim_substep_end=s3_sim_substep_end,
            global_common_step=s3_global_common_step,
            arm_joint_names=np.array(list(EXPECTED_JOINTS_18[12:]), dtype="<U16"),
            phase_code_names=np.array(
                [k for k, _ in sorted(PHASE_TO_CODE.items(), key=lambda kv: kv[1])],
                dtype="<U32",
            ),
            arm_motor_constants_nm_per_a=np.asarray(env.eth_cfg.constraints.arm_motor_constants_nm_per_a, dtype=np.float32),
            arm_bus_voltage_v=np.float32(arm_vbus),
        )
        s3_fh.flush()
        os.fsync(s3_fh.fileno())

    prefixes_path = out_dir / "event_prefixes.json"
    _write_exclusive_text(
        prefixes_path,
        dumps_strict_json(
            {
                "schema": "eth-normal-hit-t02-event-prefixes-v2",
                "job_id": args.job,
                "ring_capacity_ticks": RING_CAPACITY,
                "substep_sampling_hz": 1000.0,
                "event_count": len(exported_prefixes),
                "events": exported_prefixes,
            },
            indent=2,
        )
        + "\n",
    )

    causes_path = out_dir / "causes.json"
    _write_exclusive_text(
        causes_path,
        dumps_strict_json(
            {
                "schema": "eth-normal-hit-t02-causes-multisuite-v1",
                "job_id": args.job,
                "suites": suite_causes,
            },
            indent=2,
        )
        + "\n",
    )

    hist_comp_path = out_dir / "historical_comparison.json"
    hist_comp = build_historical_comparison(ref_report, suite_summaries) if set(suite_summaries) == {"S1", "S2", "S3"} else {"status": "INCOMPLETE_SUITES"}
    _write_exclusive_text(hist_comp_path, dumps_strict_json(hist_comp, indent=2) + "\n")

    # 8) Re-verify ALL locked inputs unchanged at exit!
    inputs_after = verify_all_locked_t02_inputs(E_ROOT)
    inputs_unchanged = all(inputs_before[k]["sha256"] == inputs_after[k]["sha256"] for k in inputs_before)

    total_env_control_ticks = total_completed_ticks * n
    total_env_substeps = total_env_control_ticks * int(env.cfg.decimation)
    all_reconciled_zero = (
        ctx["clock_diff_count"] == 0
        and ctx["action_diff_count"] == 0
        and ctx["bitmap_diff_count"] == 0
        and ctx["generation_diff_count"] == 0
        and ctx["reset_id_diff_count"] == 0
    )
    completed_full = (
        aborted_reason is None
        and total_completed_ticks == 1830
        and total_env_control_ticks == 936960
        and total_env_substeps == 9369600
        and set(suite_summaries.keys()) == {"S1", "S2", "S3"}
        and all_reconciled_zero
        and inputs_unchanged
    )

    artifact_paths = {
        "source_sha256": str(out_dir / "source.sha256"),
        "offline_tests_json": str(offline_path),
        "term_events_jsonl": str(term_events_path),
        "ticks_jsonl": str(ticks_path),
        "shots_jsonl": str(shots_path),
        "causes_json": str(causes_path),
        "event_prefixes_json": str(prefixes_path),
        "s3_arm_tau_qd_npz": str(s3_arm_path),
        "historical_comparison_json": str(hist_comp_path),
        "result_json": str(out_dir / "result.json"),
    }
    artifact_sha256 = {
        k: verify_regular_file_sha256(Path(v))["sha256"]
        for k, v in artifact_paths.items()
        if k != "result_json" and Path(v).is_file()
    }

    wall_s = time.perf_counter() - t_wall_start
    result_payload = {
        "job_id": args.job,
        "status": "PASS" if completed_full else "ABORTED",
        "aborted_reason": aborted_reason,
        "wall_time_s": round(wall_s, 3),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "counts": {
            "num_envs": n,
            "total_vector_ticks": total_completed_ticks,
            "target_vector_ticks": 1830,
            "total_env_control_ticks": total_env_control_ticks,
            "total_env_substeps": total_env_substeps,
            "reconciliation_diffs": {
                "clock_diff": int(ctx["clock_diff_count"]),
                "action_diff": int(ctx["action_diff_count"]),
                "bitmap_diff": int(ctx["bitmap_diff_count"]),
                "generation_diff": int(ctx["generation_diff_count"]),
                "reset_id_diff": int(ctx["reset_id_diff_count"]),
            },
        },
        "suite_clocks": suite_clocks,
        "suite_summaries": suite_summaries,
        "suite_electrical": suite_electrical,
        "suite_init_summaries": suite_init_summaries,
        "causes_overview": {
            s: {
                "first_term_first_cause_combos": suite_causes[s]["first_term_per_env"]["first_cause_combination_table"],
                "all_term_first_cause_combos": suite_causes[s]["all_term_events"]["first_cause_combination_table"],
                "all_term_co_causes": suite_causes[s]["all_term_events"]["multi_label_co_cause_table"],
                "contacting_parts": suite_causes[s]["all_term_events"]["contacting_ground_parts_table"],
                "exposure_by_displacement": suite_causes[s]["exposure_normalized_first_term_rates"].get("by_displacement_bucket", {}),
                "body_ground_only_status": suite_causes[s]["body_ground_only_0p5s_analysis"]["status"],
            }
            for s in suite_causes
        },
        "historical_comparison": hist_comp,
        "event_count_total": len(all_event_ids),
        "event_ids_sample": all_event_ids[:32],
        "env_verification": env_meta,
        "sampling_gaps": [
            "local pj_mask inside eth_normal_hit_env.py:_reset_idx is unexposed -> labeled as inferred_from_post_reset_state",
            "bits 1..5 decoded at 100 Hz control-tick end matching native _get_dones; bit0 ground forces additionally sampled at 1 kHz after every scene.update(0.001)",
            "arm_current is simulated electrical estimate (R7 config 25.0 A, use_np3o=False); 8.5 A & real-hardware calibration unverified",
            "1 kHz analytical return flight only (NOT 16 kHz stringbed closed loop)",
        ],
        "inputs_verified_before_and_after": inputs_unchanged,
        "input_sha256": {k: inputs_after[k]["sha256"] for k in inputs_after},
        "manifest_sha256": recomputed_msha,
        "artifact_paths": artifact_paths,
        "artifact_sha256": artifact_sha256,
        "offline_tests_summary": {
            "passed_count": offline_res.get("passed_count"),
            "total_count": offline_res.get("total_count"),
            "all_passed": offline_res.get("all_passed"),
        },
    }

    result_path = out_dir / "result.json"
    _write_exclusive_text(result_path, dumps_strict_json(result_payload) + "\n")
    dir_fd = os.open(out_dir, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)

    exit_code = 0 if completed_full else 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


def main(argv: list[str] | None = None) -> int:
    args = parse_strict_t02_args(argv)
    return run_live_s123_audit(args)


if __name__ == "__main__":
    raise SystemExit(main())
