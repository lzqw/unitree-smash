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

## 2. Current Exp. 1 Simultaneous `t = 0` Jump-Smash Results

Evaluated under the physically self-consistent **Simultaneous Launch & Move** contract: at `t = 0.00 s`, the shuttlecock launches from the opponent backcourt simultaneously as the robot starts from rest at its offset court spawn (zero pre-positioning, zero `snapshot.restore`, zero test-set leakage, all unreachable aborts retained in the denominator, **100.0% Go2 69% SoC BMS safe**, exact `16 kHz` PhysX).

### 2.1 Benchmark Table (Table 1 Snapshot, Held-Out `HighClear128`, Exact `16 kHz`)

![Current v2 Jump-Smash Table 1](docs/homepage_showcase/table1_current_v2_preview.png)

| Method | Zone A CSSR (%) | Zone B CSSR (%) | Zone C1 CSSR (%) | Zone C2 CSSR (%) | Overall A+B+C1 (`N=384`) CSSR [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Static Jump (No-Move, v1 bounds) | 23.44 | 0.00 | 0.00 | 0.00 | 7.81 [5.53, 10.93] |
| 15 kg Vendor Walk + Bridge (v1 bounds) | 0.78 | 0.00 | 0.00 | 0.00 | 0.26 [0.05, 1.46] |
| No-Bridge Direct Jump (v1 bounds) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] |
| Seq. 2.0 s Bridge M5 (v1 bounds) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] |
| Ours v1 (`loco_v3` + Bridge v4, v1 bounds) | 59.38 | 32.81 | 6.25 | 0.78 | 32.81 [28.31, 37.66] |
| **Ours v2 Current (Oblique + `loco_v4` + Bridge v5)** | **82.03** | **85.16** | **76.56** | **27.34** | **81.25 [77.04, 84.84]** |
| *Anchor Reference `d = 0` (`N=128`)* | — | — | — | — | *84.38 [77.10, 89.65]* |

- High-resolution PDF table: [docs/homepage_showcase/table1_current_v2_preview.pdf](docs/homepage_showcase/table1_current_v2_preview.pdf)
- Full benchmark artifacts & reports branch: [`exp/exp1-zone-fixed128-results`](https://github.com/lzqw/unitree-smash/tree/exp/exp1-zone-fixed128-results)

---

### 2.2 Spatial Reachability Polar CSSR Heatmap (Exact `16 kHz`)

Polar coordinates strictly denote the robot's initial court-plane spawn offset relative to the takeoff anchor, $\Delta \boldsymbol{p}_0 = \boldsymbol{p}_{\text{base},xy}^{(0)} - \boldsymbol{p}_{\text{anchor},xy}^*$: `90°` (top) is **Near-Net Spawn (Backward Retreat)** capped by the physical `x = 1.50 m` net plane (hatched region), `270°` (bottom) is **Rear-Court Spawn (Forward Approach)**, and `180° / 0°` denote **Left-Court / Right-Court Spawns**.

![Current v2 Spatial Polar CSSR Heatmap](docs/homepage_showcase/polar_cssr_heatmap_v2_current.png)

- High-resolution PDF heatmap: [docs/homepage_showcase/polar_cssr_heatmap_v2_current.pdf](docs/homepage_showcase/polar_cssr_heatmap_v2_current.pdf)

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
