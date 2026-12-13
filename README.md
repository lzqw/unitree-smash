# QuadSmash: Whole-Body Badminton Jump-Smash & Receiving on Go2 + PiPER (21.47 kg)

Unified calibrated **`21.4696 kg` (`21.485 kg` PhysX)** Unitree Go2 EDU + AgileX PiPER 6-DoF Arm + AXFORCE80 Badminton Racket whole-body locomotion, oblique running-jump smash, and grounded receiving framework in exact **`16 kHz` PhysX** (`dt = 6.25e-5 s`, locked `V37` shuttlecock quadratic aerodynamic drag `k = 0.0254423 m^-1`, **100.0% real-robot Go2 69% SoC BMS safe** across all `11,808` verified Exp. 1 + Exp. 2 episodes).

---

## 1. Demo Videos (All Jump-Smash & Basic Grounded Receiving Showcases)

> All full-HD MP4 videos and individual mode clip bundles are hosted in GitHub Release [`showcase-20261213`](https://github.com/lzqw/unitree-smash/releases/tag/showcase-20261213). Click any animated preview or link below to view or download.

### 1.1 Multi-Mode Move & Oblique Jump-Smash Showcase (8 Modes, 3D Feathered Shuttlecock, 1080p 50 fps)

Demonstrates all 8 simultaneous `t = 0` launch-and-move jump-smash modes rendered with a 3D feathered shuttlecock under the exact locked `V37` aerodynamic trajectory.

[![8-Mode Jump-Smash Preview](docs/homepage_showcase/preview_jump_smash.gif)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/demo_jump_smash_all_modes_shuttlecock.mp4)

- **Full 8-Mode Compilation (1080p, 50 fps, 22 MB)**: [demo_jump_smash_all_modes_shuttlecock.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/demo_jump_smash_all_modes_shuttlecock.mp4)
- **Individual 3D-Shuttlecock Jump-Smash Mode Clips**:
  - [01 In-Place Anchor (`d = 0`)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/01_inplace_d0.mp4) · [02 Move Left → Jump-Smash](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/02_move_left_jump.mp4) · [03 Move Right → Jump-Smash](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/03_move_right_jump.mp4) · [04 Direct Oblique-Left Leap](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/04_oblique_left_direct.mp4)
  - [05 Direct Oblique-Right Leap](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/05_oblique_right_direct.mp4) · [06 Move Forward → Jump-Smash](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/06_move_forward_jump.mp4) · [07 Direct Oblique-Forward Leap](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/07_oblique_forward_direct.mp4) · [08 Near-Net Retreat → Jump-Smash](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/08_move_backward_retreat.mp4)
- **Additional Jump-Smash Showcases**:
  - **9-Action Move & Jump-Spike Showcase (1080p, 26 MB)**: [02_move_jump_spike_all_actions_headed.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/02_move_jump_spike_all_actions_headed.mp4) · [9 Individual Clips (.zip)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/clips_jump_smash_9actions_20261210.zip)
  - **Multi-Direction Jump-Smash Grid (3.4 MB)**: [jump_smash_directions.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/jump_smash_directions.mp4)

---

### 1.2 Basic Grounded Receiving & Multi-Shot Rally (11 Actions + 6-Shot Rally, 1080p 50 fps)

Demonstrates omnidirectional locomotion combined with 6-DoF arm whole-body ground hitting (`eth_normal_hit`, `champion_physx_v2.pt`) across deep clears, front-net drops, wide lateral lunges, high-overlap reaches, post-jump handovers, and a continuous 6-shot rally.

[![Normal-Hit Receiving Sim Preview](docs/homepage_showcase/preview_normal_hit_sim.gif)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/01_normal_hit_all_actions_headed.mp4)

- **Full 11-Action Compilation (1080p, 50 fps, 30 MB)**: [01_normal_hit_all_actions_headed.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/01_normal_hit_all_actions_headed.mp4) · [11 Individual Action Clips (.zip)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/clips_normal_hit_11actions_20261210.zip)
- **Complete Combined Capabilities Video (Normal-Hit + Move & Jump-Spike, 55 MB)**: [00_complete_showcase_headed.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/00_complete_showcase_headed.mp4)

---

### 1.3 Grounded Receiving Sim2Real Showcase (Go2 + PiPER Hardware & Mocap, 720p 30 fps)

Side-by-side simulation and real-robot / motion-capture evaluation on mid-court clears, low lifts, front-net drops, wide lateral lunges, and a 4-shot continuous receiving medley.

[![Normal-Hit Sim2Real Preview](docs/homepage_showcase/preview_normal_hit_sim2real.gif)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/06_test_eng7_normal_hit_showcase.mp4)

- **Full HD Sim2Real Showcase (720p, 30 fps, 6.3 MB)**: [06_test_eng7_normal_hit_showcase.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/06_test_eng7_normal_hit_showcase.mp4) · [7 Stage Sim2Real Clips (.zip)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/clips_sim2real_normal_hit_7stages_20261211.zip)

---

## 2. Exp. 1 — Simultaneous `t = 0` Jump-Smash Benchmark (Final v3, `6,816 × 16 kHz`)

Evaluated under the physically self-consistent **Simultaneous Launch & Move** contract on held-out `Zone-HighClear128`: at `t = 0.00 s`, the shuttlecock launches from the opponent backcourt ($T_{\text{flight}} \in [1.69, 1.91]\text{ s}$) simultaneously as the robot starts from rest ($v_0 = 0$) at its offset court spawn (`0.04 s` causal trajectory lock, zero pre-positioning, zero `snapshot.restore`, zero test-set leakage, all aborts retained in denominator, **`6,816 / 6,816 = 100.0%` BMS-safe**).

### 2.1 Main Benchmark & Component Ablations (Tables 1–2)

![Final v3 Jump-Smash Table 1](docs/homepage_showcase/table1_exp1_zone_relaxed.png)

![Final v3 Component Ablations Table 2](docs/homepage_showcase/table2_exp1_ablation.png)

- **Key Result**: Strict radial decay **`d = 0 (92.19%) > Zone A (89.06%) > Zone B (86.72%) > Zone C1 (74.22%) ≫ Zone C2 (25.00%)`**, **`Overall A+B+C1 = 83.33% [79.28, 86.73]`** (`0 / 384` body falls, `+48.17 pp` vs. Static Jump, exact McNemar $p = 2.72 \times 10^{-44}$).
- **Downloads**: [Table 1 PDF](docs/homepage_showcase/table1_exp1_zone_relaxed.pdf) · [Ablation Table PDF](docs/homepage_showcase/table2_exp1_ablation.pdf) · [Complete Exp. 1 v3 Results & Figures (.zip)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/exp1_simultaneous_highclear_v3_results_and_figures_20261212.zip)

### 2.2 Spatial Reachability Polar CSSR Heatmaps (Exact `16 kHz`)

![Final v3 Spatial Polar CSSR Heatmap](docs/homepage_showcase/polar_cssr_heatmap_ours.png)

![Static Jump vs Ours Polar CSSR Comparison](docs/homepage_showcase/polar_cssr_heatmap_static_vs_ours.png)

- **Downloads**: [Polar Heatmap PDF](docs/homepage_showcase/polar_cssr_heatmap_ours.pdf) · [Static vs. Ours Comparison PDF](docs/homepage_showcase/polar_cssr_heatmap_static_vs_ours.pdf)

---

## 3. Exp. 2 — Tactical Advantage of Jump-Smash vs. Ground Hit & Spatiotemporal Reachability (`4,992 × 16 kHz`)

Evaluates **Ours (`Jump-Smash, Step 31V`)** intercepting upstream in $z^* \in [1.70, 1.90]\text{ m}$ against **Ground Hit (`eth_normal_hit`, `champion_physx_v2.pt`)** autonomously intercepting along the **exact same falling `Zone-HighClear128` arcs** in its comfortable ground-hit window $z^* \in [0.78, 1.30]\text{ m}$ (`1,920` paired comparison episodes + `3,072` spatiotemporal sweep episodes = **`4,992 / 4,992 = 100.0%` BMS-safe**).

### 3.1 Cross-Modal Tactical Comparison Table (All 10 Metrics)

![Exp. 2 Cross-Modal Tactical Comparison Table](docs/homepage_showcase/table_exp2_tactical_comparison.png)

- **Core Physical Proof**: Both modalities exceed `80%` Legal Return Success (`LRS`) in Zones A & B (`Ground Hit Front-Drop: 100.0% / 100.0%`; `Ours: 89.84% / 89.06%`). However, hitting below the `1.524 m` net geometrically forces Ground Hit into upward lifts ($\theta_{\mathrm{out}} = +51.3^\circ$, $d_{\mathrm{land}} = 4.91\text{ m}$, $T_{\mathrm{opp}} = 1.198\text{ s}$, **`DSR = 0.00%`**). Jumping raises contact height by **`+0.63 m`** ($1.86\text{ m}$ vs. $1.23\text{ m}$, Wilcoxon $p = 1.25 \times 10^{-58}$), intercepts **`73 ms` earlier**, shifts launch angle by **`-80.4°`** to **$-29.3^\circ$**, increases exit speed by **`+0.58 m/s`**, shortens landing distance by **`-2.96 m`** ($1.95\text{ m}$), cuts opponent reaction time **`4.2×`** to **`0.287 s`** ($p = 1.47 \times 10^{-53}$), and lifts Downward Smash Rate (`DSR`) to **`84.90% [80.97, 88.13]`** ($d = 0$: **`93.75%`**, exact McNemar $p = 1.46 \times 10^{-98}$).
- **Downloads**: [Exp. 2 Table PDF](docs/homepage_showcase/table_exp2_tactical_comparison.pdf) · [Complete Exp. 2 Code, Results & Figures (.zip)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261213/exp2_tactical_and_spatiotemporal_results_20261213.zip)

### 3.2 Spatiotemporal Reachability Envelope & Tactical Kinematics Scatter Plots

![Exp. 2 Spatiotemporal Reachability Envelope Scatter](docs/homepage_showcase/fig_exp2_spatiotemporal_scatter.png)

![Exp. 2 Geometric Kinematics Scatter](docs/homepage_showcase/fig_exp2_tactical_kinematics_scatter.png)

![Exp. 2 Spatial LRS vs DSR and Court Landing Footprint](docs/homepage_showcase/fig_exp2_spatial_lrs_vs_dsr.png)

- **Downloads**: [Spatiotemporal Twin Scatter PDF](docs/homepage_showcase/fig_exp2_spatiotemporal_scatter.pdf) · [Ours Standalone Envelope PDF](docs/homepage_showcase/fig_exp2_spatiotemporal_envelope_ours.pdf) · [Tactical Kinematics Scatter PDF](docs/homepage_showcase/fig_exp2_tactical_kinematics_scatter.pdf) · [Spatial LRS vs. DSR PDF](docs/homepage_showcase/fig_exp2_spatial_lrs_vs_dsr.pdf)
- **Full Code, Tables, LaTeX, CSV, JSON & Reports Branch**: [`exp/exp1-zone-fixed128-results`](https://github.com/lzqw/unitree-smash/tree/exp/exp1-zone-fixed128-results)

---

<details>
<summary><b>Repository Structure & Legacy G00–G07 Engineering Documentation (Click to expand)</b></summary>

## Overview

This repository contains the Isaac Lab / GPU PhysX simulation environment, 794D observation / 18D action contract, native PPO training and independent evaluation pipelines, and hardware verification tools for the Unitree Go2 + standard AgileX PiPER + fixed racket system.

### Key Documentation
- `AGENTS.md`: Engineering constraints, evidence rules, and execution guidelines.
- `PLAN.md`: Stage dependencies and milestone checklist.
- `TRAINING_SPEC.md`: Algorithm, observation/action space, curriculum, and numerical contracts.
- `ACCEPTANCE.md`: Formal acceptance criteria and scope boundaries.
- `docs/GPT_HANDOFF_20261022.md` & `docs/HANDOFF_ARTIFACTS.md`: Early G00–G04 baseline handoff notes and artifact recovery instructions.
- `status/STATUS.json`, `status/NEXT.md`, `status/GPU_LEDGER.json`: Historical milestone status and GPU compute ledger.

### Verification Checks
```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tools/verify_goal.py --root . --goal G00
```

</details>
