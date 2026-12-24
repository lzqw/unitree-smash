# Jump-Smash Complete Code & Experiments Archive (`2026-12-24`)

This branch (`release/jump-smash-all-code-and-experiments`) consolidates **all jump-smash controllers, training/evaluation pipelines, champion checkpoints, and paper experiments** for the **21.47 kg Unitree Go2 + AgileX PiPER** badminton jump-smash system at exact **16 kHz PhysX** (`L = 4.1 m` real feathered shuttlecock aerodynamics & legacy V37 suites).

---

## 1. Core Code & Champion Weights

| Directory | Contents |
|---|---|
| `REAL_SHUTTLE/` | Real feathered shuttlecock (`L = 4.1 m`) unified codebase: `real_shuttle_trajectories.py`, training (`train/`), gait Pareto & Action Corrector V2 + Stage-4 recovery (`gait_pareto/`), Exp. 1 (`exp1/`, `exp1_correct/`, `exp1_correct_v2/`), Exp. 2 (`exp2/`), paper table/plot scripts (`paper_scripts/`), and video capture/rendering scripts (`videos/`). |
| `REAL_SHUTTLE/champions/` | Champion weights: `step32b_real_shuttle_L41_champion.pt`, `eth_normal_hit_real_L41_champion.pt`, `step33_pareto_breakthrough/` (Action Corrector V2 + Stage-4), and `FROZEN_STEP32B_L41_OPTIMAL_20261222/`. |
| `REAL_SHUTTLE/exp1_correct_v2/` | Latest real-HW-capped Step 32C pipeline (`checkpoints/step32c_real_hw_stitched_champion.pt`), `run_exp1_correct.py`, `run_exp1_baselines_realhw.py`, `unitree_action_corrector_v2_clean.py`, plus `scratch_jump/`, `rally_jump/`, and `rally_legal/` baseline suites. |
| `experiments/E2_clean_move_highjump_c5/` | Full jump-smash controller & training lineage (Steps 2–31w): `clean_highjump_controller.py`, `simultaneous_jump_controller.py`, `fast_crouch_bridge_runner.py`, `sim2real_noise_dr.py`, `actuator_models/`, and `final_2147kg_calibrated_champion/` (`loco_v3`/`v4`, `bridge_v4`/`v5`, `step26j`–`step31w`). |
| `experiments/move_to_takeoff_jumpspike/` | Locomotion & takeoff planning modules (`basic_locomotion_policy.py`, `takeoff_planner.py`, `move_and_jumpspike_env.py`). |
| `EXP.1/` & `EXP2/` | Legacy V37 Exp. 1 (`Zone-FIXED128` & `HighClear128`) and Exp. 2 (`Jump-Smash vs. Ground Hit`) evaluation, sweep, and plotting suites. |
| `docs/iros2027/` | Paper audit, contribution tables, paired simulation & hardware evidence scripts (`audit.py`, `extract.py`, `figure.py`). |

---

## 2. Paper Experiments (`EXP-paper/`)

| Experiment Directory | Protocol & Headline Results |
|---|---|
| `EXP-paper/EXP1_correct_v2/` | **Latest Real-HW-Capped Exp. 1 (Step 32C, `L = 4.1 m`, 16 kHz, 40 ms obs latency)**: Monotonic decay across Zones A / B / C1 / C2 = **90.62% / 85.94% / 82.81% / 24.22%** Relaxed CSSR; Overall A+B+C1 (`N = 384`) = **86.46% [82.67, 89.52]** (`d = 0` anchor **89.84%**). Includes `METHODOLOGY_REPORT.md`, `table1_protocol.md`, relaxed & strict Table 1 (`.tex/.png/.pdf`), polar CSSR heatmaps, `full_7method_realhw/`, and paired PPO/AMP rally baselines. |
| `EXP-paper/EXP1_correct/` | **Exp. 1 Step 32B + Action Corrector V2 + Stage-4 (`L = 4.1 m`, 16 kHz)**: Zones A / B / C1 / C2 = **92.97% / 88.28% / 80.47% / 10.94%** Relaxed CSSR; Overall A+B+C1 (`N = 384`) = **87.24% [83.53, 90.21]** (`d = 0` anchor **89.06%**). |
| `EXP-paper/EXP2_new/` | **Latest Common-Target Controlled Exp. 2 (`L = 4.1 m`, 16 kHz, Panel A `[1.50, 2.30] m` & Panel B `[2.30, 3.10] m`, `N = 384` per region)**: Paired Jump-Smash vs. Grounded Whole-Body Hit — Panel A (`n = 228`): `T_pre = 1788.7` vs. `1888.2 ms` (`-99.5 ms`), `θ_out = -21.54°` vs. `+54.57°`, `v_out = 7.43` vs. `5.92 m/s`, `T_total = 2267.5` vs. `3007.2 ms` (`-739.7 ms`); Panel B (`n = 136`): `T_pre = 1794.9` vs. `1892.1 ms` (`-97.2 ms`), `θ_out = -12.64°` vs. `+42.18°`, `v_out = 8.96` vs. `6.65 m/s`, `T_total = 2341.1` vs. `2955.2 ms` (`-614.1 ms`). Includes full serve states, Table 2 (`.tex/.png/.pdf`), Fig. 1 full serve-to-landing trajectory, Fig. 2 `θ_out`-`v_out`-`T_total` scatter, and v1 3-panel audit figures. |
| `EXP-paper/EXP.2/` | **Exp. 2 V37 Tactical & Spatiotemporal Suite**: Minimalist 8-metric Table 2, tactical kinematics scatter, and spatiotemporal reachability envelopes. |
| `EXP-paper/REAL_SHUTTLE/` | **Real Feathered Shuttlecock (`L = 4.1 m`) Exp. 1, Exp. 2 & Gait-Return Pareto (`GAIT_PARETO/`)**: Tables, figures, paired statistics, and biomechanics comparisons. |
| `EXP-paper/EXP.1/` | **Exp. 1 Legacy V37 Suite**: Simultaneous `HighClear128` v3 tables, polar heatmaps, version progression, and sequential `EXP1A` archive. |

---

## 3. Excluded Non-Essential / Oversized Artifacts
To keep the repository fast and well within GitHub file-size limits, the following redundant/transient artifacts are excluded (all retained locally on the workstation):
- Intermediate training snapshots (`*_iter*.pt`, `*resume*.pt`), live in-progress training folder (`REAL_SHUTTLE/exp1_correct_v2/rally_legal/final/`), validation sweep scratch (`val_sweeps_16khz/`, `val128_calib_v2/`, `val128_ablations/`).
- Redundant `.zip` bundles, `__pycache__/`, `*.pyc`, and large rendered `.mp4` showcase videos / frame caches (video capture & rendering scripts are fully included under `REAL_SHUTTLE/videos/`).
