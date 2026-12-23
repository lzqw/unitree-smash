# Exp. 1 (Corrected Monotonic & Symmetric Polar Contract) — Real Feathered Shuttlecock (`L = 4.1 m`, `16 kHz`)

This directory contains the complete exact-`16 kHz` PhysX evaluation data, LaTeX tables, rendered PNG/PDF tables, CSVs, and publication-grade polar CSSR heatmaps for **Experiment 1 (Simultaneous `t = 0` Serve & Move Jump-Smash)** under the unified **Step 32B + Clean Official-Unitree Action Corrector V2 + Stage-4 Upright Recovery** stack.

## Physical & Evaluation Contract (Zero Data Leakage)
- **Platform**: Calibrated `21.4696 kg` (`21.485 kg` PhysX) Unitree Go2 EDU + AgileX PiPER + 64-string AXFORCE80 racket, `100.0%` Go2 69% SoC BMS safe.
- **Authentic BWF Feathered Shuttlecock**: $m = 5.2\text{ g}$, $L = 4.1\text{ m}$, $k = 1/L = 0.243902\text{ m}^{-1}$, $v_T = 6.34\text{ m/s}$ across PhysX, causal reference controller, and online RK4 predictor.
- **Simultaneous Launch & Move (`t = 0.00 s`)**: Shuttle launch and robot motion from rest begin simultaneously with `0.04 s` causal observation delay and hardware-safe spatial abort guard `d_abort = 0.16 m`.
- **Zone Boundaries** (locked strictly on disjoint `val128`, evaluated once on held-out `FIXED128`):
  - **Zone A**: `[0, 0.06) m`
  - **Zone B**: `[0.06, 0.42) m`
  - **Zone C1**: `[0.42, 0.62] m`
  - **Zone C2**: `(0.62, 1.20] m`

## Main Results Summary (Held-Out `Real-Shuttle128`, Exact `16 kHz`)

### Table 1 (Relaxed Complete-5, %)
| Method | Zone A `[0, 0.06) m` (CSSR) | Zone B `[0.06, 0.42) m` (CSSR) | Zone C1 `[0.42, 0.62] m` (CSSR) | Zone C2 `(0.62, 1.20] m` (CSSR) | Overall A+B+C1 (`N=384`) CSSR [95% CI] | GNI (/100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Jump (No-Move) | 47.66 | 16.41 | 0.00 | 0.00 | 21.35 [17.55, 25.73] | — |
| 15 kg Vendor Walk + Fast Bridge | 39.06 | 20.31 | 1.56 | 4.69 | 20.31 [16.59, 24.62] | — |
| Walk-Stop Direct (No Bridge) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] | — |
| Prior Sequential 2.0 s Bridge (M5) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] | — |
| Unadapted Step 29D + Fast Bridge | 18.75 | 23.44 | 11.72 | 2.34 | 17.97 [14.45, 22.12] | — |
| Step 32B (Raw Sprint, No Action Corrector) | **92.97** | 87.50 | 73.44 | **16.41** | 84.64 [80.69, 87.90] | 49.68 |
| **Ours (Step 32B + Action Corrector V2 + Stage-4)** | **92.97** | **88.28** | **80.47** | 10.94 | **87.24 [83.53, 90.21]** | **72.08** |
| *Ours Anchor Reference (`d = 0, N = 128`)* | — | — | — | — | *89.06 [82.48, 93.37]* | — |

- **Strict Complete-5 Monotonic Decay**: `88.28% (A) > 86.72% (B) > 71.88% (C1) >> 7.81% (C2)`, Overall `82.29% [78.16, 85.78]`.
- **Polar Lattice (`polar41`, 57 nodes / 47 legal × 32 mirror-paired serves = 1,504 legal trials)**:
  - `r = 0.00 / 0.05 / 0.22 / 0.34 / 0.48 / 0.62 / 0.80 / 1.20 m` → `96.9% / 91.8% / 92.6% / 93.8% / 85.7% / 55.0% / 8.8% / 0.0%`
  - Left-right mirror symmetry $\Delta_{\mathrm{L-R}} = +1.0 / -1.0 / \pm 0.0 / +4.2\text{ pp}$ across `r = 0.05–0.48 m`.

## Preview

![Table 1 Relaxed](table1_exp1_zone_relaxed.png)
![Polar CSSR Heatmap Ours](polar_cssr_heatmap_ours.png)
![Polar CSSR Static vs Ours](polar_cssr_heatmap_static_vs_ours.png)

## Reproduction
```bash
# Run full held-out FIXED128 exact-16 kHz suite (Ours + Anchor + Polar41 + 6 Baselines)
bash REAL_SHUTTLE/exp1_correct/run_exp1_correct_suite.sh all

# Regenerate Table 1 (Relaxed & Strict), Table 3, CSVs, JSONs, and Polar Heatmaps
python REAL_SHUTTLE/exp1_correct/generate_exp1_correct_tables.py
python REAL_SHUTTLE/exp1_correct/plot_polar_cssr_exp1_correct.py
```
