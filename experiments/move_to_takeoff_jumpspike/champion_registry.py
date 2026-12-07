"""Champion jump-spike policy registry and bitwise frozen-weight guard.

Locks the highest verified end-to-end (Complete5) jump-spike + recovery policy
(V33d BacklineGuard: 406/512 = 79.30% relaxed / 356/512 = 69.53% strict on
INDEPENDENT512; 98/128 = 76.56% relaxed / 86/128 = 67.19% strict on FIXED128,
0 robot net faults on FIXED128) and cryptographically enforces that Approach,
Recovery, Base, Normalizer, and log_std parameters remain 100% bitwise frozen.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


DEFAULT_RECOVERY_REPO = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
DEFAULT_G07_EXECUTION_ROOT = Path("/home/autodrive/LZQW/unitree_smash")

# Highest verified end-to-end Complete5 champion across FIXED128 + INDEPENDENT512 (640 episodes).
CHAMPION_CHECKPOINT = Path(
    "/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/"
    "v33d_joint_complete5_final/final_joint_complete5_optimal.pt"
)
CHAMPION_CHECKPOINT_SHA256 = (
    "a4475d79bec8e51107a716fa7d217df101326a189b92864d5a94b2a561cfde6b"
)
CHAMPION_ACTOR_STATE_SHA256 = (
    "507330807a24e5c9d721abb3bb8737938098cf48ca00a38e4165d13cbf75cc46"
)

# Historical candidate comparison (verified on disk) for transparent selection audit.
CANDIDATE_LEADERBOARD: list[dict[str, Any]] = [
    {
        "name": "v33d_backlineguard_final_optimal",
        "path": str(CHAMPION_CHECKPOINT),
        "sha256": CHAMPION_CHECKPOINT_SHA256,
        "fixed128_relaxed_c5": "98/128 (76.56%)",
        "fixed128_strict_c5": "86/128 (67.19%)",
        "fixed128_rel_rec": "106/113 (93.81%)",
        "fixed128_rnet": 0,
        "indep512_relaxed_c5": "406/512 (79.30%)",
        "indep512_strict_c5": "356/512 (69.53%)",
        "indep512_rel_rec": "427/449 (95.10%)",
        "combined640_relaxed_c5": "504/640 (78.75%)",
        "combined640_strict_c5": "442/640 (69.06%)",
        "selected": True,
        "selection_reason": (
            "Highest verified 640-episode end-to-end Complete5 (78.75% relaxed, "
            "69.06% strict), highest INDEPENDENT512 (79.30% / 69.53%), highest "
            "FIXED128 strict (67.19%), and 95.10% conditional recovery with 100% 1s survival."
        ),
    },
    {
        "name": "ppo_run03_iter02",
        "path": (
            "/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/"
            "v26a_recovery_opt/ppo_run03_dyna_wm/iter_02.pt"
        ),
        "fixed128_relaxed_c5": "100/128 (78.12%)",
        "fixed128_strict_c5": "77/128 (60.16%)",
        "fixed128_rel_rec": "103/113 (91.15%)",
        "fixed128_rnet": 0,
        "indep512_relaxed_c5": "unverified",
        "indep512_strict_c5": "unverified",
        "selected": False,
        "selection_reason": (
            "Highest single-panel FIXED128 relaxed Complete5 (100/128), but "
            "-7.03% lower on strict Complete5 (77 vs 86), nearly 2x more post-hit "
            "body-ground events (9 vs 5), and unverified on INDEPENDENT512."
        ),
    },
    {
        "name": "v35d_longpulltight",
        "path": (
            "/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/"
            "v26a_recovery_opt/v35_4regime_approach_wm/cand_V35d_LongPullTight.pt"
        ),
        "fixed128_relaxed_c5": "98/128 (76.56%)",
        "fixed128_strict_c5": "83/128 (64.84%)",
        "fixed128_rel_rec": "108/114 (94.74%)",
        "fixed128_rnet": 0,
        "indep512_relaxed_c5": "unverified",
        "indep512_strict_c5": "unverified",
        "selected": False,
        "selection_reason": "Lower strict Complete5 on FIXED128 (83 vs 86) and unverified on INDEPENDENT512.",
    },
    {
        "name": "ppo_run02_best",
        "path": (
            "/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/"
            "v26a_recovery_opt/ppo_run02_from_v5/best_val256.pt"
        ),
        "fixed128_relaxed_c5": "98/128 (76.56%)",
        "fixed128_strict_c5": "83/128 (64.84%)",
        "fixed128_rel_rec": "102/113 (90.27%)",
        "fixed128_rnet": 0,
        "indep512_relaxed_c5": "400/512 (78.12%)",
        "indep512_strict_c5": "315/512 (61.52%)",
        "selected": False,
        "selection_reason": "Outperformed by V33d on both relaxed (+6) and strict (+41) INDEPENDENT512.",
    },
    {
        "name": "v26a_approach_only_80plus",
        "path": "/home/autodrive/LZQW/experiments/E1_v2_approach_scale/final_optimal_80plus.pt",
        "fixed128_ball_side": "107/128 (83.59%)",
        "indep512_ball_side": "423/512 (82.62%)",
        "selected": False,
        "selection_reason": "Ball-side Approach-only champion before Recovery optimization.",
    },
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(state_dict: dict[str, torch.Tensor], prefixes: tuple[str, ...] | None = None) -> str:
    """Deterministic SHA256 digest of selected tensor names, shapes, dtypes, and raw bytes."""
    h = hashlib.sha256()
    keys = sorted(state_dict.keys())
    if prefixes is not None:
        keys = [k for k in keys if any(k == p or k.startswith(p) for p in prefixes)]
    for k in keys:
        t = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


@dataclass
class FrozenAuditReport:
    checkpoint_path: str
    checkpoint_sha256: str
    total_frozen_tensors: int
    approach_tensors: int
    recovery_tensors: int
    base_and_normalizer_tensors: int
    all_requires_grad_false: bool
    all_bitwise_unchanged: bool
    full_actor_sha256_before: str
    full_actor_sha256_after: str
    approach_sha256_before: str
    approach_sha256_after: str
    recovery_sha256_before: str
    recovery_sha256_after: str
    changed_keys: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class FrozenJumpSpikeGuard:
    """Freezes every parameter of the jump-spike actor and verifies zero bit mutation.

    Specifically guarantees:
      - ``actor.approach.*`` (Approach actor) is frozen & bitwise immutable
      - ``actor.recovery.*`` (Recovery actor) is frozen & bitwise immutable
      - ``actor.base.*``, ``actor.normalizer.*``, ``log_std`` are frozen & bitwise immutable
    """

    APPROACH_PREFIXES = ("actor.approach.",)
    RECOVERY_PREFIXES = ("actor.recovery.",)
    BASE_PREFIXES = ("actor.base.", "actor.normalizer.", "log_std")

    def __init__(self, actor: torch.nn.Module, checkpoint_path: Path | str):
        self.actor = actor
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.checkpoint_sha256 = (
            file_sha256(Path(self.checkpoint_path))
            if Path(self.checkpoint_path).is_file()
            else "in-memory"
        )
        self.freeze_all()
        self._snapshot: dict[str, torch.Tensor] = {
            k: v.detach().cpu().clone() for k, v in actor.state_dict().items()
        }
        self._full_sha_before = state_dict_sha256(self._snapshot)
        self._approach_sha_before = state_dict_sha256(self._snapshot, self.APPROACH_PREFIXES)
        self._recovery_sha_before = state_dict_sha256(self._snapshot, self.RECOVERY_PREFIXES)

    def freeze_all(self) -> None:
        self.actor.eval()
        for param in self.actor.parameters():
            param.requires_grad_(False)

    def verify(self, *, raise_on_mutation: bool = True) -> FrozenAuditReport:
        current = {k: v.detach().cpu() for k, v in self.actor.state_dict().items()}
        changed: list[str] = []
        if set(current.keys()) != set(self._snapshot.keys()):
            missing = sorted(set(self._snapshot.keys()) - set(current.keys()))
            extra = sorted(set(current.keys()) - set(self._snapshot.keys()))
            changed.extend([f"MISSING:{k}" for k in missing])
            changed.extend([f"EXTRA:{k}" for k in extra])
        for k, ref in self._snapshot.items():
            if k in current and not torch.equal(current[k], ref):
                changed.append(k)

        all_grad_false = all(not p.requires_grad for p in self.actor.parameters())
        approach_keys = [k for k in self._snapshot if k.startswith("actor.approach.")]
        recovery_keys = [k for k in self._snapshot if k.startswith("actor.recovery.")]
        base_keys = [
            k
            for k in self._snapshot
            if k == "log_std" or k.startswith(("actor.base.", "actor.normalizer."))
        ]
        report = FrozenAuditReport(
            checkpoint_path=self.checkpoint_path,
            checkpoint_sha256=self.checkpoint_sha256,
            total_frozen_tensors=len(self._snapshot),
            approach_tensors=len(approach_keys),
            recovery_tensors=len(recovery_keys),
            base_and_normalizer_tensors=len(base_keys),
            all_requires_grad_false=all_grad_false,
            all_bitwise_unchanged=(len(changed) == 0),
            full_actor_sha256_before=self._full_sha_before,
            full_actor_sha256_after=state_dict_sha256(current),
            approach_sha256_before=self._approach_sha_before,
            approach_sha256_after=state_dict_sha256(current, self.APPROACH_PREFIXES),
            recovery_sha256_before=self._recovery_sha_before,
            recovery_sha256_after=state_dict_sha256(current, self.RECOVERY_PREFIXES),
            changed_keys=changed,
        )
        if raise_on_mutation and (not report.all_bitwise_unchanged or not report.all_requires_grad_false):
            raise RuntimeError(
                f"Frozen jump-spike actor integrity violation! "
                f"requires_grad_false={report.all_requires_grad_false}, changed={changed}"
            )
        return report


def write_selection_manifest(output_path: Path) -> dict[str, Any]:
    """Write a reproducible JSON manifest documenting champion selection."""
    manifest = {
        "selected_champion": {
            "name": "v33d_backlineguard_final_optimal",
            "checkpoint": str(CHAMPION_CHECKPOINT),
            "expected_sha256": CHAMPION_CHECKPOINT_SHA256,
            "verified_sha256": (
                file_sha256(CHAMPION_CHECKPOINT) if CHAMPION_CHECKPOINT.is_file() else None
            ),
            "expected_actor_state_sha256": CHAMPION_ACTOR_STATE_SHA256,
        },
        "candidates": CANDIDATE_LEADERBOARD,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest
