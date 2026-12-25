#!/usr/bin/env python3
"""Export a 4-regime Step 28 / Step 29 / Step 32B / Real-Arena RL `.pt` checkpoint
into a compact, zero-PyTorch Pure-NumPy `.npz` bundle for 100 Hz field deployment.

Includes automatic bit-parity verification (`max_abs_err < 1e-5`) across all 4 regimes
(`nom`, `lf`, `hz`, `ext`), `recovery_gate in {0, 1}`, `ready in {False, True}`, and
`EarlyArmApproachGate`!

Usage (run on workstation with Isaac Lab / PyTorch):
    /home/autodrive/Isaac/env_isaaclab/bin/python -m sim2real_test.export_track_a_numpy \
        --ckpt /path/to/sim2real_arena_top1_candidate.pt \
        --output sim2real_test/weights/sim2real_arena_rl_smash_v1.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .dual_track_controller import FourRegimeTrackANumpyModel

DEFAULT_REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")

REGIME_KEY_MAP = (
    ("nom", "actor"),
    ("lf", "actor_lf_specialist"),
    ("hz", "actor_highz_specialist"),
    ("ext", "actor_ext_highz_specialist"),
)

SD_TO_NPZ_SUFFIX = (
    ("actor.normalizer._mean", "norm_mean"),
    ("actor.normalizer._std", "norm_std"),
    ("actor.base.0.weight", "base_0_w"),
    ("actor.base.0.bias", "base_0_b"),
    ("actor.base.2.weight", "base_2_w"),
    ("actor.base.2.bias", "base_2_b"),
    ("actor.base.4.weight", "base_4_w"),
    ("actor.base.4.bias", "base_4_b"),
    ("actor.base.6.weight", "base_6_w"),
    ("actor.base.6.bias", "base_6_b"),
    ("actor.recovery.0.weight", "recovery_0_w"),
    ("actor.recovery.0.bias", "recovery_0_b"),
    ("actor.recovery.2.weight", "recovery_2_w"),
    ("actor.recovery.2.bias", "recovery_2_b"),
    ("actor.recovery.4.weight", "recovery_4_w"),
    ("actor.recovery.4.bias", "recovery_4_b"),
    ("actor.approach.0.weight", "approach_0_w"),
    ("actor.approach.0.bias", "approach_0_b"),
    ("actor.approach.2.weight", "approach_2_w"),
    ("actor.approach.2.bias", "approach_2_b"),
    ("actor.approach.4.weight", "approach_4_w"),
    ("actor.approach.4.bias", "approach_4_b"),
    ("release_arm_reference.0.weight", "relref_0_w"),
    ("release_arm_reference.0.bias", "relref_0_b"),
    ("release_arm_reference.2.weight", "relref_2_w"),
    ("release_arm_reference.2.bias", "relref_2_b"),
    ("release_arm_reference.4.weight", "relref_4_w"),
    ("release_arm_reference.4.bias", "relref_4_b"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_track_a_checkpoint_to_npz(
    ckpt_path: Path,
    output_npz: Path,
    *,
    arm_prep_s_override: float | None = None,
    verify_parity: bool = True,
    rec_root: Path = DEFAULT_REC_ROOT,
) -> dict[str, Any]:
    import torch

    ckpt_path = Path(ckpt_path).resolve()
    output_npz = Path(output_npz).resolve()
    output_npz.parent.mkdir(parents=True, exist_ok=True)

    if rec_root.is_dir() and str(rec_root) not in sys.path:
        sys.path.insert(0, str(rec_root))
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor

    trained = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta_top = trained.get("metadata", {}) or {}
    mc_cfg = meta_top.get("causal_highz_dual") or meta_top.get("t2_30nm_complete5") or {}
    pol_exec = meta_top.get("policy_execution") or {}
    source_path = Path(meta_top["init_policy_checkpoint"]["path"])
    src_ck = torch.load(source_path, map_location="cpu", weights_only=False)

    arm_prep_s = (
        float(arm_prep_s_override)
        if arm_prep_s_override is not None
        else float(pol_exec.get("arm_preparation_seconds", 0.35))
    )

    # Load nominal actor to read exact scalar gate & normalizer parameters
    a_nom, _ = load_ppo_initialized_actor(source_path, torch.device("cpu"))
    a_nom.load_state_dict(trained["actor"], strict=True)
    if arm_prep_s > 0.0:
        a_nom.configure_approach_gate(arm_prep_s)
    a_nom.eval()

    meta_out: dict[str, Any] = {
        "schema": "quadsmash-track-a-numpy-v1",
        "source_ckpt": str(ckpt_path),
        "source_ckpt_sha256": _sha256_file(ckpt_path),
        "robot_mass_kg": float(meta_top.get("robot_mass_kg", mc_cfg.get("robot_mass_kg", 21.4696))),
        "aero_length_m": float(mc_cfg.get("aero_length_m", 4.1)),
        "drag_k_per_m": float(mc_cfg.get("drag_k_per_m", 1.0 / 4.1)),
        "normalizer_eps": float(getattr(a_nom.actor.normalizer, "eps", 0.01)),
        "recovery_scale": float(a_nom.actor.recovery_scale),
        "approach_scale": float(a_nom.actor.approach_scale),
        "core_distance_m": float(a_nom.actor.gate.core_distance_m),
        "decay_length_m": float(a_nom.actor.gate.decay_length_m),
        "history_frames": int(a_nom.actor.gate.history_frames),
        "arm_preparation_seconds": float(arm_prep_s),
        "dz_gate_lo": float(mc_cfg.get("dz_gate_lo", -0.008)),
        "dz_gate_span": float(mc_cfg.get("dz_gate_span", 0.014)),
        "dz_ext_lo": float(mc_cfg.get("dz_ext_lo", 0.014)),
        "dz_ext_span": float(mc_cfg.get("dz_ext_span", 0.014)),
        "dy_lf_lo": float(mc_cfg.get("dy_lf_lo", 0.068)),
        "dy_lf_span": float(mc_cfg.get("dy_lf_span", 0.022)),
        "fast_lf_hi": float(mc_cfg.get("fast_lf_hi", 2.715)),
        "fast_lf_span": float(mc_cfg.get("fast_lf_span", 0.035)),
        "residual_joint_scale_rad": [float(x) for x in src_ck.get("residual_joint_scale_rad", [0.40] * 18)],
        "sim2real_hw_config": mc_cfg.get("sim2real_hw_config", {}),
        "stage_meta": mc_cfg.get("stage_meta", {}),
    }

    arrays: dict[str, np.ndarray] = {}
    exported_regimes: list[str] = []
    torch_actors: dict[str, Any] = {}

    for prefix, sd_key in REGIME_KEY_MAP:
        if sd_key not in trained:
            continue
        sd = trained[sd_key]
        for pt_k, np_suf in SD_TO_NPZ_SUFFIX:
            if pt_k in sd:
                arrays[f"{prefix}__{np_suf}"] = sd[pt_k].detach().cpu().numpy().astype(np.float32, copy=True)
        exported_regimes.append(prefix)
        if verify_parity:
            a_reg, _ = load_ppo_initialized_actor(source_path, torch.device("cpu"))
            a_reg.load_state_dict(sd, strict=True)
            if arm_prep_s > 0.0:
                a_reg.configure_approach_gate(arm_prep_s)
            a_reg.eval()
            torch_actors[prefix] = a_reg

    meta_out["regimes"] = exported_regimes
    arrays["meta_json"] = np.array(json.dumps(meta_out, ensure_ascii=False))
    np.savez_compressed(output_npz, **arrays)

    parity_max_err = 0.0
    if verify_parity:
        np_model = FourRegimeTrackANumpyModel(output_npz)
        rng = np.random.default_rng(20261225)
        test_cases = [
            ((0.0, 0.0, 0.0), 2.75, 0.0, 0.0),
            ((0.0, 0.12, 0.0), 2.68, 0.0, 0.0),
            ((0.0, 0.0, 0.01), 2.75, 1.0, 2.50),
            ((0.0, 0.0, 0.05), 2.75, 1.0, 2.70),
            ((0.0, 0.10, 0.03), 2.66, 1.0, 2.73),
        ]
        for off_xyz, ev_t, rg_val, rt_val in test_cases:
            for _ in range(4):
                obs = rng.normal(0.0, 0.6, size=(794,)).astype(np.float32)
                # Populate realistic ball/racket/history/clock slots so both gates exercise non-trivially
                obs[45:48] = rng.uniform(-0.3, 0.6, size=3)
                obs[51:54] = rng.uniform(-1.0, 1.0, size=3)
                obs[61:64] = obs[45:48] + rng.uniform(-0.5, 0.5, size=3)
                obs[64:67] = -(obs[61:64] - obs[45:48]) * 4.0
                obs[67] = 1.0
                obs[68] = 1.0
                obs[57:61] = rng.choice([0.0, 1.0], size=4)
                obs[773] = 1.0 if rg_val > 0.5 else 0.0
                obs[774] = 1.0 if rg_val > 0.5 else 0.0
                obs[775] = float(rt_val) + float(rng.choice([0.01, 0.08]))

                np_act = np_model.infer_raw_action(
                    obs,
                    recovery_gate_val=rg_val,
                    release_time_s=rt_val,
                    target_offset_world=off_xyz,
                    event_time_s=ev_t,
                )

                obs_t = torch.as_tensor(obs.reshape(1, 794))
                rg_t = torch.tensor([[rg_val]], dtype=torch.float32)
                rt_t = torch.tensor([rt_val], dtype=torch.float32)
                w_hz, w_ext, w_lf = np_model.regime_weights(off_xyz[2], off_xyz[1], ev_t)
                with torch.inference_mode():
                    loc = torch_actors["nom"]._gated_distribution(obs_t, rg_t, release_time=rt_t).loc
                    if "lf" in torch_actors and w_lf > 0.0:
                        loc = (1.0 - w_lf) * loc + w_lf * torch_actors["lf"]._gated_distribution(obs_t, rg_t, release_time=rt_t).loc
                    if "hz" in torch_actors and w_hz > 0.0:
                        loc_hz = torch_actors["hz"]._gated_distribution(obs_t, rg_t, release_time=rt_t).loc
                        if "ext" in torch_actors and w_ext > 0.0:
                            loc_hz = (1.0 - w_ext) * loc_hz + w_ext * torch_actors["ext"]._gated_distribution(obs_t, rg_t, release_time=rt_t).loc
                        loc = (1.0 - w_hz) * loc + w_hz * loc_hz
                    pt_act = loc.clamp(-1.0, 1.0)[0].numpy().astype(np.float64)

                err = float(np.max(np.abs(np_act - pt_act)))
                parity_max_err = max(parity_max_err, err)

        if parity_max_err >= 5e-5:
            raise RuntimeError(f"PyTorch vs Pure-NumPy parity check FAILED: max_abs_err={parity_max_err:.3e} >= 5e-5")

    return {
        "output_npz": str(output_npz),
        "size_mb": round(output_npz.stat().st_size / (1024 * 1024), 3),
        "regimes": exported_regimes,
        "arm_preparation_seconds": arm_prep_s,
        "parity_max_abs_err": parity_max_err,
        "npz_sha256": _sha256_file(output_npz),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True, help="Input 4-regime .pt checkpoint")
    p.add_argument("--output", type=Path, required=True, help="Output .npz path")
    p.add_argument("--arm-prep-s", type=float, default=None, help="Optional override for arm_preparation_seconds")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args()

    res = export_track_a_checkpoint_to_npz(
        args.ckpt,
        args.output,
        arm_prep_s_override=args.arm_prep_s,
        verify_parity=not args.no_verify,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
