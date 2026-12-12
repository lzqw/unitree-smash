# QuadSmash: Whole-Body Badminton Jump-Smash & Receiving on Go2 + PiPER (21.47 kg)

Unified calibrated **`21.4696 kg` (`21.485 kg` PhysX)** Unitree Go2 EDU + AgileX PiPER 6-DoF Arm + AXFORCE80 Badminton Racket whole-body locomotion, oblique running-jump smash, and grounded receiving framework in exact **`16 kHz` PhysX** (`dt = 6.25e-5 s`, locked `V37` shuttlecock quadratic aerodynamic drag `k = 0.0254423 m^-1`, **100.0% real-robot Go2 69% SoC BMS safe**).

---

## 1. Demo Videos

> Click any animated preview or link below to view / download the full-resolution **1080p 50 fps / 720p 30 fps** MP4 videos.

### 1.1 Multi-Mode Move & Oblique Jump-Smash Showcase (8 Modes, 3D Feathered Shuttlecock, 1080p 50 fps)

Demonstrates all 8 simultaneous `t = 0` launch-and-move jump-smash modes — **in-place jump-smash (`d = 0`), move-left jump-smash, move-right jump-smash, direct oblique-left leap, direct oblique-right leap, forward-approach jump-smash, direct oblique-forward leap, and near-net retreat jump-smash** — rendered with a 3D feathered shuttlecock under the exact locked `V37` aerodynamic trajectory.

[![8-Mode Jump-Smash Preview](docs/homepage_showcase/preview_jump_smash.gif)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/demo_jump_smash_all_modes_shuttlecock.mp4)

- **Full HD Video (1920×1080, 50 fps, 44.8 s, 22 MB)**: [demo_jump_smash_all_modes_shuttlecock.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/demo_jump_smash_all_modes_shuttlecock.mp4)

---

### 1.2 Full-Action Grounded Receiving & Multi-Shot Rally (Simulation, 1080p 50 fps)

Demonstrates omnidirectional locomotion combined with 6-DoF arm whole-body receiving across forehand/backhand clears, net drops, wide lateral lunges, post-jump handovers, and a continuous 6-shot rally.

[![Normal-Hit Receiving Sim Preview](docs/homepage_showcase/preview_normal_hit_sim.gif)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/01_normal_hit_all_actions_headed.mp4)

- **Full HD Video (1920×1080, 50 fps, 54.4 s, 29 MB)**: [01_normal_hit_all_actions_headed.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/01_normal_hit_all_actions_headed.mp4)

---

### 1.3 Grounded Receiving Sim2Real Showcase (Go2 + PiPER Hardware & Mocap, 720p 30 fps)

Side-by-side simulation and real-robot / motion-capture evaluation on mid-court clears, front-net drops, wide lateral lunges, and a 4-shot continuous receiving medley.

[![Normal-Hit Sim2Real Preview](docs/homepage_showcase/preview_normal_hit_sim2real.gif)](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/06_test_eng7_normal_hit_showcase.mp4)

- **Full HD Video (1280×720, 30 fps, 43.6 s, 6.1 MB)**: [06_test_eng7_normal_hit_showcase.mp4](https://github.com/lzqw/unitree-smash/releases/download/showcase-20261211/06_test_eng7_normal_hit_showcase.mp4)

---

## 2. Exp. 1 Simultaneous `t = 0` Jump-Smash Benchmark (Final v3)

Evaluated under the physically self-consistent **Simultaneous Launch & Move** contract on held-out `Zone-HighClear128`: at `t = 0.00 s`, the shuttlecock launches from the opponent backcourt ($T_{\text{flight}} \in [1.69, 1.91]\text{ s}$) simultaneously as the robot starts from rest ($v_0 = 0$) at its offset court spawn, with `0.04 s` causal trajectory lock, zero pre-positioning, zero `snapshot.restore`, zero test-set leakage, all unreachable aborts retained in the denominator, and **`6,816 / 6,816` (100.0%) Go2 69% SoC BMS-safe** episodes in exact `16 kHz` PhysX.

### 2.1 Main Benchmark Comparison (Table 1, Held-Out `HighClear128`, Exact `16 kHz`)

![Final v3 Jump-Smash Table 1](docs/homepage_showcase/table1_exp1_zone_relaxed.png)

| Method | Zone A `[0, 0.06) m` | Zone B `[0.06, 0.34) m` | Zone C1 `[0.34, 0.50] m` | Zone C2 `(0.50, 1.20] m` | Overall A+B+C1 (`N=384`) CSSR [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Static Jump (No-Move) | 75.78 | 29.69 | 0.00 | 0.00 | 35.16 [30.55, 40.06] |
| 15 kg Vendor Walk + Fast Bridge | 22.66 | 8.59 | 0.78 | 2.34 | 10.68 [7.97, 14.16] |
| Walk-Stop Direct (No Bridge) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] |
| Prior Sequential 2.0 s Bridge (M5) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] |
| Unadapted Step 29D + Fast Bridge | 18.75 | 14.84 | 14.84 | 6.25 | 16.15 [12.80, 20.16] |
| **Ours (`Step 31V`, Simultaneous + Causal Handoff)** | **89.06** | **86.72** | **74.22** | **25.00** | **83.33 [79.28, 86.73]** |
| *Ours Anchor Reference `d = 0` (`N=128`)* | — | — | — | — | *92.19 [86.22, 95.70]* |

- **Strict radial monotonicity & zero falls**: `d = 0 (92.19%) > Zone A (89.06%) > Zone B (86.72%) > Zone C1 (74.22%) ≫ Zone C2 (25.00%)`, with **0 / 384** body falls across A+B+C1 (`+48.17 pp` over Static Jump, exact paired McNemar $p = 2.72 \times 10^{-44}$).
- High-resolution PDFs: [Table 1 (Relaxed)](docs/homepage_showcase/table1_exp1_zone_relaxed.pdf) · [Table 2 (Component Ablations)](docs/homepage_showcase/table2_exp1_ablation.pdf)
- Full benchmark tables (Tables 1–4, LaTeX/CSV/JSON), polar sweep, report, and verified archive branch: [`exp/exp1-zone-fixed128-results`](https://github.com/lzqw/unitree-smash/tree/exp/exp1-zone-fixed128-results)

### 2.2 Component Ablations (Table 2, Exact Paired `N = 384`)

![Final v3 Component Ablations Table 2](docs/homepage_showcase/table2_exp1_ablation.png)

---

### 2.3 Spatial Reachability Polar CSSR Heatmaps (Exact `16 kHz`)

Polar coordinates strictly denote the robot's initial court-plane spawn offset relative to the takeoff anchor, $\Delta \boldsymbol{p}_0 = \boldsymbol{p}_{\text{base},xy}^{(0)} - \boldsymbol{p}_{\text{anchor},xy}^*$: `90°` (top) is **Near-Net Spawn (Backward Retreat)** capped by the physical `x = 1.50 m` net plane (hatched region), `270°` (bottom) is **Rear-Court Spawn (Forward Approach)**, and `180° / 0°` denote **Left-Court / Right-Court Spawns**.

![Final v3 Spatial Polar CSSR Heatmap](docs/homepage_showcase/polar_cssr_heatmap_ours.png)

![Static Jump vs Ours Polar CSSR Comparison](docs/homepage_showcase/polar_cssr_heatmap_static_vs_ours.png)

- High-resolution PDFs: [Polar CSSR Heatmap (Ours)](docs/homepage_showcase/polar_cssr_heatmap_ours.pdf) · [Static Jump vs. Ours Comparison](docs/homepage_showcase/polar_cssr_heatmap_static_vs_ours.pdf)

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
