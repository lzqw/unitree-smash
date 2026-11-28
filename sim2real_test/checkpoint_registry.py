"""Pretrained checkpoint discovery, provenance checks, and policy bundles (no training)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_EXECUTION_ROOT = Path("/home/autodrive/LZQW/unitree_smash")
DEFAULT_EXPERIMENTS_ROOT = Path("/home/autodrive/LZQW/experiments")
DEFAULT_G07_BASE_POLICY = (
    DEFAULT_EXECUTION_ROOT
    / "reports/G07_full_racket_v5/frozen_v2_smooth_approach16_env5120_01/policy.pt"
)


@dataclass(frozen=True)
class PolicyPreset:
    """Declarative bundle of existing pretrained weights for full-cycle evaluation."""

    name: str
    description: str
    g07_base_policy: Path
    execution_root: Path
    recovery_checkpoint: Path | None
    approach_checkpoint: Path | None
    recovery_gate: str = "causal-contact-release-recovery-v1"
    expected_panel: str = "research_fixed128"

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for key in ("g07_base_policy", "execution_root", "recovery_checkpoint", "approach_checkpoint"):
            if raw[key] is not None:
                raw[key] = str(raw[key])
        return raw


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest streaming in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def discover_pretrained_presets(
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT,
    execution_root: Path = DEFAULT_EXECUTION_ROOT,
) -> dict[str, PolicyPreset]:
    """Discover verified pretrained full-cycle policy presets from existing folders.

    Zero training is performed. Only checkpoints that exist on disk are returned.
    """
    g07_base = execution_root / "reports/G07_full_racket_v5/frozen_v2_smooth_approach16_env5120_01/policy.pt"
    ppo01_recovery = experiments_root / "E1_v2_recovery_scale/ppo01_final/train_01/policy.pt"
    dyna_weaktail_mod = (
        experiments_root
        / "E1_v2_recovery_scale/dyna_r13_weak_tail_cycle01/block_01/retention_01/moderate.pt"
    )
    h8d_approach = experiments_root / "E1_v2_approach_scale/P27_push85/h8d_pureret_rw55.pt"
    v14a_approach = experiments_root / "E1_v2_approach_scale/P27_push85/optimal_v14a_steepfast_pad110_2d_025.pt"

    candidates = [
        PolicyPreset(
            name="ppo01_full_cycle",
            description=(
                "Best verified full-cycle SuperMimic checkpoint on research_fixed128 "
                "(25/128 complete5, 10 strict physical recoveries up to 4.26s, "
                "max COM rise ~0.28m, smash speed 5.9-7.2 m/s)."
            ),
            g07_base_policy=g07_base,
            execution_root=execution_root,
            recovery_checkpoint=ppo01_recovery,
            approach_checkpoint=None,
            expected_panel="research_fixed128",
        ),
        PolicyPreset(
            name="dyna_weaktail_mod",
            description=(
                "Dyna-R13 weak-tail retention moderate Recovery policy (self-contained "
                "Approach + Recovery, 4.28s strict recovery on B-991102-004, arm torque 21.2 Nm)."
            ),
            g07_base_policy=g07_base,
            execution_root=execution_root,
            recovery_checkpoint=dyna_weaktail_mod,
            approach_checkpoint=None,
            expected_panel="val64_strict",
        ),
        PolicyPreset(
            name="dyna_weaktail_plus_h8d",
            description=(
                "Composed SuperMimic pair: h8d_pureret_rw55 Approach head (high hit rate) "
                "+ Dyna-R13 weak-tail moderate Recovery head (20/64 relaxed, 6/64 strict on val64)."
            ),
            g07_base_policy=g07_base,
            execution_root=execution_root,
            recovery_checkpoint=dyna_weaktail_mod,
            approach_checkpoint=h8d_approach,
            expected_panel="val64_strict",
        ),
        PolicyPreset(
            name="v14a_plus_ppo01_recovery",
            description=(
                "Composed SuperMimic pair: optimal_v14a Approach head (108/128 ball-side success) "
                "+ ppo01_final Recovery head."
            ),
            g07_base_policy=g07_base,
            execution_root=execution_root,
            recovery_checkpoint=ppo01_recovery,
            approach_checkpoint=v14a_approach,
            expected_panel="research_fixed128",
        ),
        PolicyPreset(
            name="native_g07_frozen",
            description="Frozen native G07 shared-target residual baseline (no SuperMimic updates).",
            g07_base_policy=g07_base,
            execution_root=execution_root,
            recovery_checkpoint=None,
            approach_checkpoint=None,
            recovery_gate="exported-phase-recovery-v1",
            expected_panel="train128",
        ),
    ]

    available: dict[str, PolicyPreset] = {}
    for preset in candidates:
        if not preset.g07_base_policy.is_file():
            continue
        if preset.recovery_checkpoint is not None and not preset.recovery_checkpoint.is_file():
            continue
        if preset.approach_checkpoint is not None and not preset.approach_checkpoint.is_file():
            continue
        available[preset.name] = preset
    return available


def resolve_preset(
    preset_name: str = "ppo01_full_cycle",
    *,
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT,
    execution_root: Path = DEFAULT_EXECUTION_ROOT,
    g07_base_override: Path | None = None,
    recovery_override: Path | None = None,
    approach_override: Path | None = None,
) -> PolicyPreset:
    """Resolve a named preset or explicit override paths and validate files exist."""
    if recovery_override is not None or approach_override is not None or g07_base_override is not None:
        base = (g07_base_override or (execution_root / "reports/G07_full_racket_v5/frozen_v2_smooth_approach16_env5120_01/policy.pt")).resolve()
        rec = recovery_override.resolve() if recovery_override is not None else None
        app = approach_override.resolve() if approach_override is not None else None
        for label, path in (("g07_base_policy", base), ("recovery_checkpoint", rec), ("approach_checkpoint", app)):
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"Missing {label}: {path}")
        return PolicyPreset(
            name=f"custom_{preset_name}",
            description="Explicit user-supplied pretrained weight combination.",
            g07_base_policy=base,
            execution_root=execution_root.resolve(),
            recovery_checkpoint=rec,
            approach_checkpoint=app,
        )
    presets = discover_pretrained_presets(experiments_root=experiments_root, execution_root=execution_root)
    if preset_name not in presets:
        raise KeyError(f"Preset {preset_name!r} unavailable. Available: {sorted(presets)}")
    return presets[preset_name]


def build_provenance_record(preset: PolicyPreset) -> dict[str, Any]:
    """Compute SHA-256 provenance manifest for all weights in a preset."""
    record: dict[str, Any] = {
        "preset_name": preset.name,
        "description": preset.description,
        "training_performed": False,
        "execution_root": str(preset.execution_root),
        "g07_base_policy": {
            "path": str(preset.g07_base_policy),
            "sha256": sha256_file(preset.g07_base_policy),
            "bytes": preset.g07_base_policy.stat().st_size,
        },
        "recovery_checkpoint": None,
        "approach_checkpoint": None,
    }
    if preset.recovery_checkpoint is not None:
        record["recovery_checkpoint"] = {
            "path": str(preset.recovery_checkpoint),
            "sha256": sha256_file(preset.recovery_checkpoint),
            "bytes": preset.recovery_checkpoint.stat().st_size,
        }
    if preset.approach_checkpoint is not None:
        record["approach_checkpoint"] = {
            "path": str(preset.approach_checkpoint),
            "sha256": sha256_file(preset.approach_checkpoint),
            "bytes": preset.approach_checkpoint.stat().st_size,
        }
    return record


def select_verified_cases(
    panel_name: str,
    *,
    protocol_sha256: str,
    seed: int = 882072,
    execution_root: Path = DEFAULT_EXECUTION_ROOT,
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT,
    case_ids: list[str] | None = None,
    max_cases: int = 8,
) -> list[dict[str, Any]]:
    """Select deterministic smash test cases from existing frozen panels.

    Supports:
    - ``research_fixed128``: curated high-margin strict complete5 cases from
      ``quadsmash.rl.supermimic_independent_panel.fixed128_cases``
    - ``val64_strict``: curated cases from ``val256_strict.spec.json``
    - ``train128``: cases from frozen TRAIN128 (including TRAIN17 ``A-720401-017``)
    """
    if panel_name == "research_fixed128":
        from quadsmash.rl.supermimic_independent_panel import fixed128_cases

        all_cases, _ = fixed128_cases(protocol_sha256, seed)
        default_preferred = [
            "B-97124802-006",  # 4.26s strict recovery, 0.269m rise, 5.98 m/s
            "A-97124801-025",  # 4.04s strict recovery, 0.275m rise, 5.90 m/s
            "A-97124801-049",  # 3.34s strict recovery, 0.281m rise, 5.95 m/s
            "B-97124802-059",  # 2.83s strict recovery, 7.17 m/s, 19.6 Nm arm
            "A-97124801-044",  # 2.18s strict recovery, 6.68 m/s
            "A-97124801-029",  # 1.76s strict recovery, 0.279m rise
            "A-97124801-036",  # 1.45s strict recovery, 0.282m rise
            "A-97124801-034",  # 1.44s strict recovery, 6.10 m/s, 23.4 Nm arm
        ]
    elif panel_name == "val64_strict":
        spec = experiments_root / "E1_v2_approach_scale/P27_push85/val256_strict.spec.json"
        all_cases = json.loads(spec.read_text())["cases"]
        default_preferred = [
            "B-991102-004",  # 4.28s strict recovery, 6.41 m/s, 21.2 Nm arm
            "A-991101-031",  # 1.45s strict recovery, 6.36 m/s
            "A-991101-023",  # 1.22s strict recovery, 6.37 m/s
            "A-991101-009",  # 1.04s strict recovery, 6.46 m/s
            "B-991102-009",  # 1.04s strict recovery, 6.80 m/s, 24.0 Nm arm
            "A-991101-011",  # 0.96s strict recovery, 4.97 m/s
            "A-991101-006",
            "B-991102-010",
        ]
    elif panel_name == "train128":
        suite = execution_root / "reports/G07_full_racket_v4/protocol_frozen01/training_cases.json"
        all_cases = json.loads(suite.read_text())["cases"]
        default_preferred = ["A-720401-017"] + [c["case_id"] for c in all_cases[:7]]
    else:
        raise ValueError(f"Unknown panel_name: {panel_name!r}")

    by_id = {row["case_id"]: row for row in all_cases}
    chosen_ids = case_ids if case_ids else default_preferred
    selected: list[dict[str, Any]] = []
    for cid in chosen_ids:
        if cid in by_id:
            selected.append(by_id[cid])
    if not selected:
        raise ValueError(f"None of requested case_ids {chosen_ids} found in panel {panel_name}")
    return selected[:max_cases]
